# Forest Change Monitor — Dual Attention Siamese U-Net

An open, login-free satellite deforestation monitoring platform built with **PyTorch**, **Streamlit**, and public cloud-native geospatial APIs (**Sentinel-2 L2A STAC**, **ESA WorldCover 2020**, **Hansen Global Forest Change**, and **Copernicus GLO-30 DEM**) — requiring **no Google Earth Engine account and no API keys**.

The system streams multi-date 10 m Sentinel-2 (RGB + NIR + 20 m SWIR) imagery over HTTPS, eliminates cloud contamination through a transparent 5-stage pipeline (`nanmedian` compositing + `+1000 DN` baseline calibration), detects forest-cover loss via a **Dual Attention-Based Siamese U-Net** (spatial + channel CBAM and decoder attention gates), attributes cleared patches to **8 physical drivers without extra training**, and renders interactive **3D Copernicus terrain analytics**.

![Global Coverage Map](assets/fig_global_map.jpg)

---

## Key Features

- **Keyless Cloud-Native Streaming (`open_data.py`, `geo.py`)**
  - Streams Sentinel-2 L2A (`B2`, `B3`, `B4`, `B8`, `B11`, `B12`, `SCL`) via Element84 Earth Search STAC, ESA WorldCover 2020, Hansen GFC reference maps, and 30 m Copernicus GLO-30 DEM GeoTIFFs directly over HTTPS.
  - Handles post-2022 Sentinel-2 `+1000 DN` radiometric offset alignment automatically from scene metadata.
- **Transparent 5-Stage Cloud Removal & Per-Pass Inspector (`app.py`, `open_data.py`)**
  - Exposes *1. Raw Input → 2. SCL Cloud Mask → 3. Clouds Removed → 4. Median Composite → 5. Final Enhanced* for both baseline ($T_1$) and comparison ($T_2$) windows, with per-capture-date cloudy/clear pass inspection.
- **Switchable Change Detection Models (`model.py`, `train.py`)**
  - **Dual Attention Siamese U-Net (`exp2_attn`):** Shared 5-level encoders `[32, 64, 128, 256, 512]`, Convolutional Block Attention Modules (CBAM: Channel + Spatial Attention), and attention-gated U-Net decoder (`8,988,895` params).
  - **Baseline Siamese U-Net (`exp1`):** Standard tied-encoder U-Net (`8,812,865` params).
  - **NDVI Differencing Baseline:** Classical spectral vegetation threshold comparison.
- **Post-Processing & Zero-Training 8-Category Attribution (`postprocess.py`, `terrain.py`)**
  - Filters detections against ESA WorldCover tree cover and a `0.5 ha` Minimum Mapping Unit (MMU).
  - Classifies each lost forest patch into **8 physical drivers** (*Wildfire / Burn Scar, Selective Logging, Clear-Cut Logging, Agricultural Clearing, Urban / Quarry / Mining, Road / Linear Corridor, Landslide / Slope Erosion, Flooding*) using SWIR (`dNBR`, `NDBI`, `B12`), optical indices (`NDVI`, `NDWI`), 30 m hillslope, and patch compactness.
- **Interactive 4-Tab Dashboard & Exports (`app.py`, `export_data.py`)**
  - Live `Streamlit` dashboard with 3D PyDeck elevation columns, Hansen GFC metric comparisons, training/validation telemetry, and one-click **GeoTIFF, GeoJSON, CSV, HTML, and Markdown** exports.

<p align="center">
  <img src="assets/fig_siamese_unet.jpg" width="38%" alt="Dual Attention Siamese U-Net Architecture"/>
  &nbsp;&nbsp;&nbsp;
  <img src="assets/fig_model_barchart.jpg" width="56%" alt="Model Evaluation Comparison"/>
</p>

---

## Experimental Results (Disjoint Continent Splits)

Training, validation, and testing use strictly separate regions (`4-band` Sentinel-2 inputs benchmarked against Hansen Global Forest Change reference labels):

| Split | Region(s) | Patches | Highlights (`exp2_attn` vs. Baseline `exp1` & NDVI) |
|---|---|---|---|
| **Training** | Rondônia, Novo Progresso, Riau, Western Ghats | `1,084` | **`97.20%`** Accuracy · **`0.965`** AUC · **`74.6%`** 1-px tolerant F1 (`0.511` IoU) |
| **Validation** | Kalimantan, Indonesia | `254` | **`+77.7%`** F1 gain over `exp1` (**`0.359`** vs. `0.202`, IoU `0.219`) |
| **Unseen Test** | Bolivia (disjoint continent) | `300` | **`92.13%`** Accuracy · **`0.814`** AUC · **`85.5%`** 1-px precision · **`0.00 ha`** false alarms · `+57%` more loss detected vs. `exp1` |
| **Live Verification** | Navi Mumbai & Karnala, India | `90 tiles` (`58,982.40 ha`) | `12,218.85 ha` starting forest · `100%` retention (`0.0 vs 0.0 ha` Hansen match) · `-9.3 m` to `406.5 m` 3D DEM |

Pretrained checkpoints (`runs/exp1/best.pt` and `runs/exp2_attn/best.pt`) are included directly in this repository so inference and the dashboard run out of the box.

---

## Quick Start

### 1. Run the Interactive Dashboard Locally
```bash
git clone https://github.com/0mkarnarkar/Forest_Change_Monitor.git
cd Forest_Change_Monitor

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py
```
No API keys or logins needed — switch between live Sentinel-2 region presets, custom coordinates, or built-in **Offline Demo Mode**.

### 2. Run the Automated Test Suite
```bash
pytest -q
```
Includes **36 automated offline tests** across STAC pagination, SCL cloud masking, `+1000 DN` offset correction, UTM tiling, Dual Attention forward/resume checks, Copernicus DEM fallback, cause attribution, and exports (`tests/test_core.py`, `test_model.py`, `test_open_data.py`, `test_run.py`, `test_terrain.py`).

### 3. Train / Evaluate from Scratch
```bash
python run_all.py --quick      # small quick end-to-end test run
python run_all.py --retrain    # full export -> train -> evaluate -> dashboard
```
Or open [Forest_Monitor_Colab.ipynb](Forest_Monitor_Colab.ipynb) in Google Colab on a T4 GPU.

---

## Repository Structure

- `app.py` — 4-tab Streamlit UI (cloud removal stages, AI detection overlays, cause categorization, 3D PyDeck terrain, validation charts)
- `model.py` — `Dual Attention` (CBAM + Attention Gates) & `Baseline` Siamese U-Net architectures
- `open_data.py`, `geo.py`, `pipeline.py` — Keyless STAC/COG streaming, UTM alignment, multi-temporal composites
- `terrain.py`, `postprocess.py`, `export_data.py` — 0.5 ha MMU filtering, Copernicus DEM streaming, 8-category driver attribution, GeoJSON/GeoTIFF/report exporters
- `tests/` — 36 offline unit tests verifying data loading, model checkpoints, terrain fallback, and exports
- `Forest_Monitor_Colab.ipynb` — Google Colab T4 training notebook
