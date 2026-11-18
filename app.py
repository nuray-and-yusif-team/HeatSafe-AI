
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio
import streamlit as st
import torch
import torch.nn as nn

from rasterio.warp import reproject, Resampling
from rasterio.transform import Affine

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL = ROOT / "models" / "heatsafe_cnn.pt"

st.set_page_config(
    page_title="HeatSafe AI",
    page_icon="🌡️",
    layout="wide"
)

st.title("🌡️ HeatSafe AI")
st.caption(
    "Satellite-Based Urban Heat Mapping and "
    "Population-Aware Prioritization"
)

st.info(
    "Research prototype. Estimated land surface temperature "
    "(LST) is not air temperature or a direct measure of "
    "human heat stress. Generalization beyond Baku "
    "has not been validated."
)

class HeatSafeCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(6, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 1)
        )

    def forward(self, x):
        return self.network(x)

@st.cache_resource
def load_model():
    checkpoint = torch.load(
        MODEL, map_location="cpu", weights_only=False
    )
    model = HeatSafeCNN()
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint

@st.cache_data
def load_baku():
    with np.load(DATA / "baku_demo.npz") as z:
        return (
            z["X"].copy(),
            z["Y"].copy(),
            z["M"].copy(),
            z["locations"].copy()
        )

@st.cache_data
def load_grid():
    with open(DATA / "grid.json", encoding="utf-8") as f:
        return json.load(f)

def predict_patches(X, M, model, ck):
    mean = np.asarray(ck["band_mean"], dtype=np.float32)
    std = np.asarray(ck["band_std"], dtype=np.float32)

    Xn = (X - mean[None,:,None,None]) / std[None,:,None,None]
    Xn = np.where(M[:,None] > 0, Xn, 0).astype(np.float32)

    outputs = []
    with torch.no_grad():
        for i in range(0, len(Xn), 8):
            batch = torch.from_numpy(Xn[i:i+8])
            outputs.append(model(batch).numpy()[:,0])

    pred = np.concatenate(outputs)
    return pred * float(ck["target_std"]) + float(ck["target_mean"])

def stitch(patches, masks, locations, shape):
    output = np.full(shape, np.nan, dtype=np.float32)
    for patch, mask, (r,c) in zip(patches, masks, locations):
        r, c = int(r), int(c)
        output[r:r+64,c:c+64] = np.where(mask > 0, patch, np.nan)
    return output

def ndvi_patches(X, M):
    red = X[:,2]
    nir = X[:,3]
    ndvi = (nir-red)/(nir+red+1e-6)
    return np.where(M > 0, ndvi, np.nan)

def map_figure(arr, title, cmap, vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=13)
    ax.axis("off")
    fig.colorbar(im, ax=ax, shrink=0.75)
    fig.tight_layout()
    return fig

def align_population(shape, transform, crs):
    with rasterio.open(DATA / "baku_population_2025.tif") as src:
        pop = np.zeros(shape, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=pop,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=transform,
            dst_crs=crs,
            dst_nodata=0,
            resampling=Resampling.sum
        )
    return np.maximum(pop, 0)

model, ck = load_model()
mode = st.sidebar.radio(
    "Analysis mode",
    ["Baku Demo", "Upload & Analyze"]
)

threshold = st.sidebar.slider(
    "LST threshold (°C)",
    min_value=35.0,
    max_value=50.0,
    value=43.0,
    step=0.5
)

if mode == "Baku Demo":
    X, Y, M, locations = load_baku()
    grid = load_grid()

    shape = (grid["height"], grid["width"])
    transform = Affine(*grid["transform"])
    crs = grid["crs"]

    pred = predict_patches(X, M, model, ck)
    lst = stitch(pred, M, locations, shape)
    ndvi = stitch(ndvi_patches(X, M), M, locations, shape)

    valid = np.isfinite(lst)
    hot = valid & (lst >= threshold)

    population = align_population(shape, transform, crs)
    population = np.where(valid, population, 0)

    covered_population = float(population.sum())
    hot_population = float(population[hot].sum())

    a, b, c, d = st.columns(4)
    a.metric("Mean predicted LST", f"{np.nanmean(lst):.2f} °C")
    b.metric("Hot pixels", f"{hot.sum():,}")
    c.metric("Covered population", f"{covered_population:,.0f}")
    d.metric("Population in hot pixels", f"{hot_population:,.0f}")

    left, right = st.columns(2)

    with left:
        fig = map_figure(
            lst, "CNN-Predicted LST (°C)", "inferno", 30, 55
        )
        st.pyplot(fig)
        plt.close(fig)

    with right:
        fig = map_figure(
            ndvi, "Vegetation Index (NDVI)",
            "RdYlGn", -0.2, 0.8
        )
        st.pyplot(fig)
        plt.close(fig)

    # Non-overlapping 256x256 blocks
    rows = []
    block_size = 256

    for r in range(0, shape[0], block_size):
        for c in range(0, shape[1], block_size):
            section = lst[r:r+block_size,c:c+block_size]
            pop_section = population[
                r:r+block_size,c:c+block_size
            ]

            valid_section = np.isfinite(section)
            if valid_section.mean() < 0.5:
                continue

            hot_section = valid_section & (
                section >= threshold
            )
            exposed = float(pop_section[hot_section].sum())

            rows.append({
                "Zone": f"R{r}_C{c}",
                "Mean LST (°C)": round(
                    float(np.nanmean(section)), 2
                ),
                "Population in hot pixels": round(exposed),
                "Priority score": exposed
            })

    st.subheader("Population-Aware Priority Zones")
    if rows:
        ranked = pd.DataFrame(rows).sort_values(
            "Priority score", ascending=False
        )
        st.dataframe(
            ranked.head(10).drop(columns=["Priority score"]),
            hide_index=True,
            use_container_width=True
        )
    else:
        st.warning("No eligible priority zones.")

    st.caption(
        "Population exposure is estimated from WorldPop "
        "and predicted LST, not observed health outcomes. "
        "Results cover only retained valid patches."
    )

else:
    st.subheader("Upload Sentinel-2 GeoTIFF")

    st.write(
        "Upload a six-band GeoTIFF ordered as "
        "B02, B03, B04, B08, B11, B12. "
        "Bands must contain calibrated surface reflectance "
        "(approximately 0–1), not raw Sentinel-2 DN."
    )

    uploaded = st.file_uploader(
        "Select multispectral GeoTIFF",
        type=["tif", "tiff"]
    )

    if uploaded is not None:
        from rasterio.io import MemoryFile

        try:
            with MemoryFile(uploaded.getvalue()) as mem:
                with mem.open() as src:
                    if src.count != 6:
                        st.error("Exactly 6 bands are required.")
                        st.stop()
                    if src.width * src.height > 4_000_000:
                        st.error(
                            "Image too large for free-cloud demo. "
                            "Use a smaller region (max 4 million pixels)."
                        )
                        st.stop()
                    Xfull = src.read().astype(np.float32)
                    nodata = src.nodata

            valid = np.all(np.isfinite(Xfull), axis=0)
            if nodata is not None:
                valid &= np.all(Xfull != nodata, axis=0)

            # Avoid unsupported raw DN input
            valid &= np.all(
                (Xfull >= -0.1) & (Xfull <= 1.5),
                axis=0
            )

            if not valid.any():
                st.error(
                    "No valid reflectance pixels detected. "
                    "Check band order and calibration."
                )
                st.stop()

            # Tile-based inference with 64x64 patches
            H, W = Xfull.shape[1:]
            output = np.full((H, W), np.nan, dtype=np.float32)

            mean = np.asarray(ck["band_mean"], dtype=np.float32)
            std = np.asarray(ck["band_std"], dtype=np.float32)

            with torch.no_grad():
                for r in range(0, H, 64):
                    for c in range(0, W, 64):
                        tile = Xfull[:,r:r+64,c:c+64]
                        mask = valid[r:r+64,c:c+64]
                        h, w = tile.shape[1:]

                        padded = np.zeros(
                            (6,64,64), dtype=np.float32
                        )
                        padded[:,:h,:w] = tile

                        padded_mask = np.zeros(
                            (64,64), dtype=bool
                        )
                        padded_mask[:h,:w] = mask

                        normalized = (
                            padded - mean[:,None,None]
                        ) / std[:,None,None]

                        normalized[:,~padded_mask] = 0

                        inp = torch.from_numpy(
                            normalized[None]
                        )

                        pred = model(inp).numpy()[0,0]
                        pred = (
                            pred * float(ck["target_std"])
                            + float(ck["target_mean"])
                        )

                        output[r:r+h,c:c+w] = np.where(
                            mask, pred[:h,:w], np.nan
                        )

            red = Xfull[2]
            nir = Xfull[3]
            ndvi = (nir-red)/(nir+red+1e-6)
            ndvi = np.where(valid, ndvi, np.nan)

            left, right = st.columns(2)
            with left:
                fig = map_figure(
                    output, "Predicted LST (°C)",
                    "inferno", 30, 55
                )
                st.pyplot(fig)
                plt.close(fig)
            with right:
                fig = map_figure(
                    ndvi, "NDVI", "RdYlGn", -0.2, 0.8
                )
                st.pyplot(fig)
                plt.close(fig)

            st.metric(
                "Mean predicted LST",
                f"{np.nanmean(output):.2f} °C"
            )
            st.metric(
                "Pixels above threshold",
                f"{np.sum(output >= threshold):,}"
            )

            st.warning(
                "Out-of-region predictions are experimental "
                "and have not been independently validated."
            )

        except Exception as e:
            st.error(f"Unable to process image: {e}")

st.divider()
st.caption(
    "HeatSafe AI | Research demonstration | "
    "Sentinel-2 • Landsat • WorldPop • PyTorch"
)
