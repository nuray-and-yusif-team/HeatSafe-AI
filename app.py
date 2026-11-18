"""HeatSafe AI — Streamlit research demonstration.
Requires models/heatsafe_cnn.pt, data/baku_demo.npz,
data/baku_population_2025.tif and data/grid.json.
"""
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
import torch
import torch.nn as nn
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.transform import Affine, array_bounds
from rasterio.warp import reproject, transform_bounds

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL_PATH = ROOT / "models" / "heatsafe_cnn.pt"
BANDS = ("B02", "B03", "B04", "B08", "B11", "B12")
SCL_ALLOWED = (4, 5)  # vegetation and non-vegetated land, as in training

st.set_page_config(page_title="HeatSafe AI", page_icon="🌡️", layout="wide")
st.markdown("# 🌡️ HeatSafe AI")
st.caption("Satellite-based urban land surface temperature mapping and population-aware prioritization")
st.info("Research prototype: predicted land surface temperature (LST) is not air temperature or a direct measure of human heat stress. Predictions are not operational heat alerts.")


class HeatSafeCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(6, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, x):
        return self.network(x)


@st.cache_resource
def load_model():
    # Only load the checkpoint produced by our own trusted Colab training run.
    ck = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model = HeatSafeCNN()
    model.load_state_dict(ck["model_state"])
    model.eval()
    mean = np.asarray(ck["band_mean"], dtype=np.float32).reshape(6, 1, 1)
    std = np.asarray(ck["band_std"], dtype=np.float32).reshape(6, 1, 1)
    if np.any(std <= 0):
        raise ValueError("Invalid checkpoint normalization statistics")
    return model, ck, mean, std


@st.cache_data
def load_baku():
    with np.load(DATA / "baku_demo.npz", allow_pickle=False) as z:
        return tuple(z[k].copy() for k in ("X", "Y", "M", "locations"))


@st.cache_data
def load_grid():
    return json.loads((DATA / "grid.json").read_text(encoding="utf-8"))


def predict_batch(patches, masks, model, ck, mean, std):
    output = []
    with torch.inference_mode():
        for i in range(0, len(patches), 8):
            x = patches[i:i+8].astype(np.float32, copy=False)
            m = masks[i:i+8].astype(bool)
            x = (x - mean[None]) / std[None]
            x = np.where(m[:, None], x, 0).astype(np.float32)
            y = model(torch.from_numpy(x)).numpy()[:, 0]
            output.append(y * float(ck["target_std"]) + float(ck["target_mean"]))
    return np.concatenate(output, axis=0)


def stitch(patches, masks, locations, shape):
    output = np.full(shape, np.nan, dtype=np.float32)
    for patch, mask, (r, c) in zip(patches, masks, locations):
        r, c = int(r), int(c)
        h, w = patch.shape
        if 0 <= r and 0 <= c and r + h <= shape[0] and c + w <= shape[1]:
            output[r:r+h, c:c+w] = np.where(mask, patch, np.nan)
    return output


def ndvi_from_bands(bands, mask):
    red, nir = bands[2], bands[3]
    result = (nir - red) / (nir + red + 1e-6)
    return np.where(mask, result, np.nan).astype(np.float32)


def show_map(arr, title, cmap, vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(8, 6))
    img = ax.imshow(np.ma.masked_invalid(arr), cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_axis_off()
    fig.colorbar(img, ax=ax, shrink=0.78)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def population_on_native_grid(lst, transform, crs, threshold, min_coverage=0.8):
    """Aggregate predicted LST and valid coverage TO native WorldPop pixels.

    WorldPop pixel values represent people, not density. Keeping counts on the
    native grid avoids incorrectly summing repeated/disaggregated counts.
    """
    with rasterio.open(DATA / "baku_population_2025.tif") as src:
        pop = src.read(1).astype(np.float64)
        dst_shape = pop.shape
        valid = np.isfinite(lst)
        safe_lst = np.where(valid, lst, 0).astype(np.float32)
        lst_mean = np.zeros(dst_shape, dtype=np.float32)
        coverage = np.zeros(dst_shape, dtype=np.float32)
        # Average only valid source pixels, while separately computing coverage.
        reproject(
            source=safe_lst,
            destination=lst_mean,
            src_transform=transform, src_crs=crs,
            dst_transform=src.transform, dst_crs=src.crs,
            src_nodata=None, dst_nodata=None,
            resampling=Resampling.average,
        )
        reproject(
            source=valid.astype(np.float32),
            destination=coverage,
            src_transform=transform, src_crs=crs,
            dst_transform=src.transform, dst_crs=src.crs,
            src_nodata=None, dst_nodata=None,
            resampling=Resampling.average,
        )
        # Correct average of LST*valid by average of valid.
        native_lst = np.divide(lst_mean, coverage, out=np.full(dst_shape, np.nan, dtype=np.float32), where=coverage > 0)
        pop_valid = np.isfinite(pop) & (pop >= 0)
        if src.nodata is not None:
            pop_valid &= pop != src.nodata
        eligible = pop_valid & (coverage >= min_coverage) & np.isfinite(native_lst)
        hot = eligible & (native_lst >= threshold)
        return {
            "population": pop,
            "native_lst": native_lst,
            "eligible": eligible,
            "hot": hot,
            "covered_pop": float(pop[eligible].sum()),
            "hot_pop": float(pop[hot].sum()),
            "coverage": coverage,
        }


def is_inside_baku_region(src_crs, src_transform, width, height, grid):
    """Check full raster extent against the original Baku model study grid."""
    if src_crs is None:
        return False
    try:
        bb = array_bounds(height, width, src_transform)
        study = array_bounds(grid["height"], grid["width"], Affine(*grid["transform"]))
        bounds = transform_bounds(src_crs, grid["crs"], *bb, densify_pts=21)
        eps = 100.0  # 100-metre tolerance for minor pixel-grid differences
        return (bounds[0] >= study[0]-eps and bounds[1] >= study[1]-eps and
                bounds[2] <= study[2]+eps and bounds[3] <= study[3]+eps)
    except Exception:
        return False


def run_upload_inference(bands, mask, model, ck, mean, std):
    h, w = mask.shape
    output = np.full((h, w), np.nan, dtype=np.float32)
    with torch.inference_mode():
        for r in range(0, h, 64):
            for c in range(0, w, 64):
                tile = bands[:, r:r+64, c:c+64]
                good = mask[r:r+64, c:c+64]
                th, tw = good.shape
                if not good.any():
                    continue
                x = np.zeros((6, 64, 64), dtype=np.float32)
                x[:, :th, :tw] = tile
                valid_pad = np.zeros((64, 64), dtype=bool)
                valid_pad[:th, :tw] = good
                x = (x - mean) / std
                x[:, ~valid_pad] = 0
                y = model(torch.from_numpy(x[None])).numpy()[0, 0]
                y = y * float(ck["target_std"]) + float(ck["target_mean"])
                output[r:r+th, c:c+tw] = np.where(good, y[:th, :tw], np.nan)
    return output


def to_geotiff_bytes(array, crs, transform):
    bio = io.BytesIO()
    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff", width=array.shape[1], height=array.shape[0],
            count=1, dtype="float32", crs=crs, transform=transform,
            nodata=-9999.0, compress="deflate",
        ) as dst:
            dst.write(np.where(np.isfinite(array), array, -9999.0).astype(np.float32), 1)
        return mem.read()


try:
    model, ck, band_mean, band_std = load_model()
    grid = load_grid()
except Exception as e:
    st.error(f"Required model or metadata could not be loaded: {e}")
    st.stop()

mode = st.sidebar.radio("Analysis mode", ("Baku Demo", "Upload & Analyze"))
threshold = st.sidebar.slider("LST threshold (°C)", 35.0, 50.0, 43.0, 0.5)
st.sidebar.caption("Thresholds apply to estimated satellite surface temperature, not air temperature.")

if mode == "Baku Demo":
    X, Y, M, locations = load_baku()
    shape = (int(grid["height"]), int(grid["width"]))
    transform = Affine(*grid["transform"])
    masks = M.astype(bool)
    pred = predict_batch(X, masks, model, ck, band_mean, band_std)
    lst = stitch(pred, masks, locations, shape)
    ndvi = stitch(
        np.stack([ndvi_from_bands(x, m) for x, m in zip(X, masks)]),
        masks, locations, shape,
    )
    valid = np.isfinite(lst)
    if not valid.any():
        st.error("No valid Baku demo pixels found")
        st.stop()
    pop = population_on_native_grid(lst, transform, grid["crs"], threshold)
    a, b, c, d = st.columns(4)
    a.metric("Mean predicted LST", f"{np.nanmean(lst):.2f} °C")
    b.metric("Hot valid pixels", f"{np.count_nonzero(lst >= threshold):,}")
    c.metric("Population in covered cells", f"{pop['covered_pop']:,.0f}")
    d.metric("Population in hot cells", f"{pop['hot_pop']:,.0f}")
    left, right = st.columns(2)
    with left:
        show_map(lst, "CNN-predicted LST (°C)", "inferno", 30, 55)
    with right:
        show_map(ndvi, "NDVI vegetation index", "RdYlGn", -0.2, 0.8)

    st.subheader("Population-aware priority zones")
    st.caption("WorldPop cells are scored by the number of residents in cells with mean predicted LST above the selected threshold. This is an illustrative ranking, not a public-health risk assessment.")
    # Group native WorldPop cells into manageable, transparent 20x20-cell zones.
    records = []
    block = 20
    native_lst, native_pop, eligible, hot = pop["native_lst"], pop["population"], pop["eligible"], pop["hot"]
    for r in range(0, native_lst.shape[0], block):
        for c in range(0, native_lst.shape[1], block):
            sl = np.s_[r:r+block, c:c+block]
            eligible_block = eligible[sl]
            if not eligible_block.any():
                continue
            hot_pop = float(native_pop[sl][hot[sl]].sum())
            if hot_pop <= 0:
                continue
            records.append({
                "Zone": f"WP row {r}, col {c}",
                "Mean predicted LST (°C)": round(float(np.nanmean(native_lst[sl][eligible_block])), 2),
                "Residents in hot cells": round(hot_pop),
                "Residents in covered cells": round(float(native_pop[sl][eligible_block].sum())),
            })
    if records:
        ranked = pd.DataFrame(records).sort_values("Residents in hot cells", ascending=False).head(10)
        st.dataframe(ranked, hide_index=True, use_container_width=True)
    else:
        st.info("No populated zones above the chosen LST threshold in sufficiently covered cells.")
    st.caption("Baku demo uses retained test patches, not a continuous citywide map. WorldPop cells require at least 80% valid predicted-pixel coverage. Sentinel-2 and Landsat observations are from different dates; temporal validation was limited.")

else:
    st.subheader("Upload & Analyze — Sentinel-2")
    st.write("Upload a **six-band, georeferenced GeoTIFF** with bands in this exact order: **B02, B03, B04, B08, B11, B12**. Values must be calibrated surface reflectance (roughly 0–1), not raw digital numbers. JPG and PNG are not suitable model inputs.")
    uploaded = st.file_uploader("Six-band reflectance GeoTIFF", type=("tif", "tiff"), key="bands")
    scl_file = st.file_uploader("Optional Sentinel-2 SCL mask (single-band GeoTIFF)", type=("tif", "tiff"), key="scl")
    st.caption("Recommended: upload the matching SCL raster. Only SCL classes 4 (vegetation) and 5 (non-vegetated land) are retained, matching the original training preparation. SCL must cover the same geographic area; it is reprojected to the six-band raster grid.")

    if uploaded is not None:
        try:
            with MemoryFile(uploaded.getvalue()) as mem:
                with mem.open() as src:
                    if src.count != 6:
                        st.error(f"Expected 6 bands; found {src.count}.")
                        st.stop()
                    if src.width * src.height > 4_000_000:
                        st.error("Raster exceeds 4 million pixels. Crop a smaller area for free-cloud analysis.")
                        st.stop()
                    if src.crs is None:
                        st.error("GeoTIFF must include a coordinate reference system (CRS).")
                        st.stop()
                    bands = src.read().astype(np.float32)
                    src_mask = src.dataset_mask() > 0
                    src_nodata = src.nodata
                    crs, transform = src.crs, src.transform
                    width, height = src.width, src.height
                    descriptions = src.descriptions

            if any(descriptions) and all(descriptions):
                observed = tuple(str(x).upper() for x in descriptions)
                if observed != BANDS:
                    st.warning("Band descriptions do not match B02, B03, B04, B08, B11, B12. Verify band order before interpreting results.")

            finite = np.all(np.isfinite(bands), axis=0)
            if src_nodata is not None and np.isfinite(src_nodata):
                finite &= np.all(bands != src_nodata, axis=0)
            reflectance_ok = np.all((bands >= -0.1) & (bands <= 1.5), axis=0)
            valid = src_mask & finite & reflectance_ok
            invalid_reflectance = int(np.count_nonzero(src_mask & finite & ~reflectance_ok))
            if invalid_reflectance:
                st.warning(f"Excluded {invalid_reflectance:,} pixels outside the expected reflectance range. Verify the input is calibrated reflectance, not raw DN.")

            if scl_file is not None:
                with MemoryFile(scl_file.getvalue()) as mem:
                    with mem.open() as scl_src:
                        if scl_src.count != 1 or scl_src.crs is None:
                            st.error("SCL must be a georeferenced, single-band GeoTIFF.")
                            st.stop()
                        scl = np.zeros((height, width), dtype=np.uint8)
                        reproject(
                            source=rasterio.band(scl_src, 1), destination=scl,
                            src_transform=scl_src.transform, src_crs=scl_src.crs,
                            src_nodata=scl_src.nodata,
                            dst_transform=transform, dst_crs=crs,
                            dst_nodata=0, resampling=Resampling.nearest,
                        )
                valid &= np.isin(scl, SCL_ALLOWED)
                st.success("SCL mask applied: only vegetation and non-vegetated land retained.")
            else:
                st.warning("No SCL mask supplied. Water, clouds and shadows may remain in the analysis. Results should not be interpreted as quality-controlled land temperatures.")

            if not valid.any():
                st.error("No valid pixels remain. Check reflectance scaling, nodata and SCL alignment.")
                st.stop()

            inside_baku = is_inside_baku_region(crs, transform, width, height, grid)
            if inside_baku:
                st.info("Location: within the Baku study area. The model has been evaluated on held-out Baku data, but results for this particular upload are not independently verified.")
            else:
                st.warning("Location: outside the original Baku study area (or overlapping its boundary). These predictions are experimental and have not been independently validated for this location.")

            with st.spinner("Running CNN inference..."):
                output = run_upload_inference(bands, valid, model, ck, band_mean, band_std)
                ndvi = ndvi_from_bands(bands, valid)

            a, b, c = st.columns(3)
            a.metric("Mean predicted LST", f"{np.nanmean(output):.2f} °C")
            b.metric("Valid land pixels", f"{np.count_nonzero(valid):,}")
            c.metric("Pixels above threshold", f"{np.count_nonzero(output >= threshold):,}")
            left, right = st.columns(2)
            with left:
                show_map(output, "Predicted LST (°C)", "inferno", 30, 55)
            with right:
                show_map(ndvi, "NDVI", "RdYlGn", -0.2, 0.8)

            st.download_button(
                "Download predicted LST GeoTIFF",
                data=to_geotiff_bytes(output, crs, transform),
                file_name="heatsafe_predicted_lst.tif",
                mime="image/tiff",
            )
            st.caption("Prediction is based on a model trained on limited 2025 Baku observations. It is not a direct satellite thermal measurement. Without an aligned SCL mask, water/cloud/shadow contamination is possible.")
        except Exception as e:
            st.error(f"Could not analyze the GeoTIFF: {e}")

st.divider()
st.caption("HeatSafe AI | Research demonstration | Sentinel-2 • Landsat • WorldPop • PyTorch")
