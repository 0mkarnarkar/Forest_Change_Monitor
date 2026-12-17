"""Interactive Dashboard:  streamlit run app.py"""
import base64
import io
import json
from datetime import date
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
import streamlit as st
import config as C
import postprocess as P

PRESETS = {
    "Kharghar Hills, Navi Mumbai (Fast · 4 tiles)": dict(
        bbox=(73.045, 19.035, 73.070, 19.060), w1=(date(2020, 1, 1), date(2020, 3, 31)), w2=(date(2023, 1, 1), date(2023, 3, 31))),
    "Navi Mumbai Central (Small · 9 tiles)": dict(
        bbox=(73.040, 19.030, 73.080, 19.070), w1=(date(2020, 1, 1), date(2020, 3, 31)), w2=(date(2023, 1, 1), date(2023, 3, 31))),
    "Navi Mumbai Full (72 tiles)": dict(
        bbox=(72.97, 18.96, 73.14, 19.16), w1=(date(2020, 1, 1), date(2020, 3, 31)), w2=(date(2023, 1, 1), date(2023, 3, 31))),
    "Navi Mumbai + Karnala (90 tiles)": dict(
        bbox=(72.97, 18.87, 73.15, 19.08), w1=(date(2020, 1, 1), date(2020, 3, 31)), w2=(date(2023, 1, 1), date(2023, 3, 31))),
    "Western Ghats, India": dict(
        bbox=(76.95, 10.05, 77.15, 10.25), w1=(date(2020, 1, 1), date(2020, 3, 15)), w2=(date(2023, 1, 1), date(2023, 3, 15))),
    "Rondônia, Brazil": dict(
        bbox=(-63.30, -10.20, -63.10, -10.00), w1=(date(2020, 6, 1), date(2020, 9, 15)), w2=(date(2023, 6, 1), date(2023, 9, 15))),
    "Bolivia (Test Region)": dict(
        bbox=(-62.00, -15.95, -61.80, -15.75), w1=(date(2020, 6, 1), date(2020, 9, 15)), w2=(date(2023, 6, 1), date(2023, 9, 15))),
    "Kalimantan, Indonesia": dict(
        bbox=(111.55, -1.45, 111.75, -1.25), w1=(date(2020, 6, 1), date(2020, 9, 30)), w2=(date(2023, 6, 1), date(2023, 9, 30))),
}

CAUSE_ICONS = {
    "Flooding / Water Submergence": "🔵",
    "Wildfire / Burn Scar": "🟠",
    "Landslide / Slope Erosion": "🟤",
    "Road / Linear Corridor": "🩷",
    "Urban / Quarry / Mining": "🟣",
    "Selective Logging / Stress": "🟡",
    "Large Clear-Cut Logging": "🔴",
    "Agricultural / Cropland Clearing": "🟢",
}


def rgb_raw(x):
    """Linear unstretched reflectance [0, 0.35] showing raw satellite radiance before enhancement."""
    img = x[[2, 1, 0]].transpose(1, 2, 0)
    return (np.clip(img / 0.35, 0, 1) * 255).astype("uint8")


def rgb(x):
    """Contrast-enhanced RGB: 2%-98% percentile stretch with gentle gamma=0.90 clarity."""
    img = x[[2, 1, 0]].transpose(1, 2, 0)
    valid = img[img.sum(-1) > 0]
    lo, hi = np.percentile(valid if len(valid) else img, (2, 98))
    stretched = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    return (np.power(stretched, 0.90) * 255).astype("uint8")


def cloud_detect_overlay(raw_x, cloud_mask):
    """Highlight SCL-detected cloud and shadow pixels in magenta over raw unstretched imagery."""
    out = rgb_raw(raw_x).astype("float32")
    m = np.asarray(cloud_mask, dtype=bool)
    if m.any():
        magenta = np.array([236, 72, 153], "float32")
        out[m] = 0.35 * out[m] + 0.65 * magenta
    return out.clip(0, 255).astype("uint8")


def cloud_removed_view(raw_x, cloud_mask):
    """Show checkerboard NaN gaps where cloudy pixels were discarded prior to median compositing."""
    out = rgb_raw(raw_x).copy()
    m = np.asarray(cloud_mask, dtype=bool)
    if m.any():
        h, w = m.shape
        yy, xx = np.ogrid[:h, :w]
        checker = (((yy // 8) + (xx // 8)) % 2) == 0
        gap_rgb = np.where(checker[..., None], np.array([30, 41, 59], "uint8"), np.array([51, 65, 85], "uint8"))
        out[m] = gap_rgb[m]
    return out


def forest_overlay(t1, forest):
    base = rgb(t1).astype("float32")
    m = forest.astype(bool)[..., None]
    tint = np.array([34, 197, 94], "float32")
    return np.where(m, 0.68 * base + 0.32 * tint, 0.50 * base).clip(0, 255).astype("uint8")


def loss_overlay(t2, mask):
    out = rgb(t2).astype("float32")
    m = mask.astype(bool)
    if m.any():
        out[m] = 0.30 * out[m] + 0.70 * np.array([239, 68, 68], "float32")
    return out.clip(0, 255).astype("uint8")


def cause_overlay(t2, label_map, patches, cause_meta):
    """Highlight every detected deforestation patch in solid category color over a dimmed map."""
    base_rgb = rgb(t2).astype("float32")
    gray = base_rgb.mean(-1, keepdims=True) * 0.45
    out = np.repeat(gray, 3, axis=-1)
    if label_map is not None and patches:
        pad_px = 2 if max(label_map.shape) >= 1000 else 1
        any_mask = (label_map > 0)
        for p in patches:
            lid = p.get("_label_id")
            col = np.array(cause_meta.get(p.get("cause", ""), [239, 68, 68, 240])[:3], "float32")
            m = (label_map == lid)
            if m.any():
                rim = binary_dilation(m, iterations=pad_px) & ~any_mask
                out[rim] = 0.20 * out[rim] + 0.80 * col
                out[m] = col
    return out.clip(0, 255).astype("uint8")


def prob_overlay(t2, prob, forest=None):
    """Overlay AI change confidence hotspots over dimmed grayscale satellite imagery."""
    base_rgb = rgb(t2).astype("float32")
    gray = base_rgb.mean(-1, keepdims=True) * 0.60
    bg = np.repeat(gray, 3, axis=-1)
    p = np.clip(prob, 0, 1)
    if forest is not None:
        p = np.where(forest, p, p * 0.15)
    intensity = np.clip((p - 0.25) / 0.65, 0, 1)[..., None]
    amber = np.array([245, 158, 11], "float32")
    red = np.array([239, 68, 68], "float32")
    heat = np.where(intensity < 0.5, amber, amber + (red - amber) * ((intensity - 0.5) * 2))
    alpha = 0.85 * intensity
    return ((1.0 - alpha) * bg + alpha * heat).clip(0, 255).astype("uint8")


def attn_overlay(t2, attn):
    """Overlay normalized CBAM + Skip Attention spatial spotlight over dimmed imagery."""
    base_rgb = rgb(t2).astype("float32")
    bg = np.repeat(base_rgb.mean(-1, keepdims=True) * 0.55, 3, axis=-1)
    a = np.asarray(attn, "float32")
    lo, hi = np.percentile(a, (5, 99)) if np.any(a > 0) else (0.0, 1.0)
    norm = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)[..., None]
    cyan = np.array([6, 182, 212], "float32")
    bright = np.array([250, 204, 21], "float32")
    heat = np.where(norm < 0.6, cyan, cyan + (bright - cyan) * ((norm - 0.6) / 0.4))
    alpha = 0.82 * norm
    return ((1.0 - alpha) * bg + alpha * heat).clip(0, 255).astype("uint8")


def _ckpt_rank_and_label(run_name):
    lo = run_name.lower()
    if "attn" in lo:
        return 0, f"Dual Attention Siamese U-Net ({run_name})"
    if "ndvi" in lo:
        return 2, "NDVI Differencing Baseline"
    return 1, f"Baseline Siamese U-Net ({run_name})"


def discover_checkpoints():
    """Find saved checkpoints under runs/*/best.pt, prioritizing Dual Attention models first."""
    paths = sorted(Path("runs").glob("*/best.pt"), key=lambda p: (_ckpt_rank_and_label(p.parent.name)[0], p.parent.name))
    found = []
    for p in paths:
        _, label = _ckpt_rank_and_label(p.parent.name)
        found.append((label, str(p)))
    if not found:
        found.append(("Baseline Siamese U-Net (runs/exp1/best.pt)", "runs/exp1/best.pt"))
    return found


def to_data_uri(arr, max_px=1024):
    """Inline JPEG data URI so large arrays render cleanly across browsers."""
    im = Image.fromarray(arr)
    im.thumbnail((max_px, max_px))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

st.set_page_config(
    page_title="Forest Change Monitor",
    page_icon="🌳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
.legend-row { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; margin: 4px 0 12px 0; font-size: 0.88rem; }
.legend-pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px; border: 1px solid rgba(148,163,184,0.35); }
.dot-green { width: 10px; height: 10px; border-radius: 50%; background: #22c55e; display: inline-block; }
.dot-red { width: 10px; height: 10px; border-radius: 50%; background: #ef4444; display: inline-block; }
.dot-amber { width: 10px; height: 10px; border-radius: 50%; background: #f59e0b; display: inline-block; }
.dot-cyan { width: 10px; height: 10px; border-radius: 50%; background: #06b6d4; display: inline-block; }
.card-title { font-weight: 600; font-size: 0.95rem; margin-bottom: 6px; }
</style>
""", unsafe_allow_html=True)


def render_cause_section(r, tr_obj, cause_meta, has_dem_slope=True):
    """Render shared Cause Category Map, color legend pills & Category Breakdown Table."""
    tm = tr_obj["metrics"]
    if not tm.get("cause_summary"):
        return
    swir_txt = "Sentinel-2 SWIR (B11/B12 dNBR & NDBI) + Optical (NDVI/NDWI)" if tm.get("swir_used") else "Optical Indices (NDVI/NDWI)"
    slope_txt = " + Copernicus DEM Slope" if has_dem_slope else " + Shape Geometry *(run Tab 2 → **Analyze 3D Terrain** to add 30 m hillslope)*"
    st.caption(f"Classified via **{swir_txt}{slope_txt}**.")
    cc_map, cc_tbl = st.columns([1.05, 1.35])
    render_image_card(
        cc_map,
        "Cause Category Map",
        cause_overlay(r["t2"], tr_obj.get("label_map"), tr_obj["patches"], cause_meta),
        "Darkened satellite backdrop so each patch's category color stands out clearly",
    )
    pills = []
    for c in tm["cause_summary"]:
        rgba = cause_meta.get(c["cause"], [239, 68, 68, 240])
        hex_col = f"rgb({rgba[0]},{rgba[1]},{rgba[2]})"
        pills.append(
            f'<span class="legend-pill"><span style="width:10px;height:10px;border-radius:50%;background:{hex_col};display:inline-block;"></span> {c["cause"]}</span>'
        )
    cc_map.markdown(f'<div class="legend-row">{"".join(pills)}</div>', unsafe_allow_html=True)
    with cc_tbl.container(border=True):
        st.markdown('<div class="card-title">Predicted Category Breakdown</div>', unsafe_allow_html=True)
        st.table([
            {
                "Category": f"{CAUSE_ICONS.get(c['cause'], '⚪')} {c['cause']}",
                "Patches": c["patches"],
                "Area (ha)": f"{c['area_ha']:,.2f}",
                "Share": f"{c['share_pct']:.1f}%",
            }
            for c in tm["cause_summary"]
        ])


def render_image_card(col, title, arr, caption):
    with col.container(border=True):
        st.markdown(f'<div class="card-title">{title}</div>', unsafe_allow_html=True)
        st.image(to_data_uri(arr), width="stretch")
        st.caption(caption)


# ---- HEADER ----
st.title("Forest Change Monitor")
st.caption("Deep Learning-Based Cloud Removal and Forest Cover Change Detection in Satellite Images")

# ---- SIDEBAR ----
with st.sidebar:
    st.header("Analysis Setup")
    demo = st.toggle("Offline Demo Mode (sample data)", value=False,
                     help="Run offline with built-in sample imagery—no internet needed.")

    area_label = "Synthetic Sample Area (512 × 512)"
    if not demo:
        st.subheader("1. Select Location")
        mode = st.radio("Choose by", ["Preset", "Search Name", "Coordinates"], horizontal=True)
        default_w1, default_w2 = (date(2020, 1, 1), date(2020, 3, 31)), (date(2023, 1, 1), date(2023, 3, 31))
        date_key = mode

        if mode == "Preset":
            import geo
            pname = st.selectbox("Location", list(PRESETS))
            p = PRESETS[pname]
            lon0, lat0, lon1, lat1 = p["bbox"]
            default_w1, default_w2 = p["w1"], p["w2"]
            date_key = f"preset_{pname}"
            _, orig, _ = geo.make_grid((lon0, lat0, lon1, lat1))
            area_label = pname
            st.caption(f"Grid: **{len(orig)} tiles** (`{lon0:.3f}, {lat0:.3f}` → `{lon1:.3f}, {lat1:.3f}`)")
        elif mode == "Search Name":
            import geo, open_data as O
            q = st.text_input("City, forest, or landmark", value=st.session_state.get("search_q", "Navi Mumbai"))
            km = st.slider("Box size (km × km)", 3, 20, 5)
            if st.button("Find Location", width="stretch"):
                try:
                    _, disp, slat, slon = geo.geocode_place(q, km=km, ssl_context=O._ssl_context())
                    st.session_state.search_q = q
                    st.session_state.search_center = (slat, slon)
                    st.session_state.search_disp = disp
                except Exception as ex:
                    st.warning(f"Could not find '{q}' ({ex}); keeping previous location.")
            slat, slon = st.session_state.get("search_center", (19.048, 73.058))
            lon0, lat0, lon1, lat1 = geo.bbox_from_center(slon, slat, km=km)
            _, orig, _ = geo.make_grid((lon0, lat0, lon1, lat1))
            area_label = st.session_state.get("search_disp", "Kharghar Hills, Navi Mumbai").split(",")[0]
            st.caption(f"{st.session_state.get('search_disp', 'Kharghar Hills, Navi Mumbai')} · **{len(orig)} tiles**")
        else:
            import geo
            c1, c2 = st.columns(2)
            lon0, lat0 = c1.number_input("Lon min", value=73.045, format="%.4f"), c2.number_input("Lat min", value=19.035, format="%.4f")
            lon1, lat1 = c1.number_input("Lon max", value=73.070, format="%.4f"), c2.number_input("Lat max", value=19.060, format="%.4f")
            _, orig, _ = geo.make_grid((lon0, lat0, lon1, lat1))
            area_label = f"Custom ({lon0:.2f}, {lat0:.2f})"
            st.caption(f"Grid: **{len(orig)} tiles** (max {C.MAX_TILES})")

        st.subheader("2. Select Dates")
        w1 = st.date_input("Before (baseline period)", default_w1, key=f"w1_{date_key}")
        w2 = st.date_input("After (comparison period)", default_w2, key=f"w2_{date_key}")
        show_cloudy = st.checkbox("Show original cloudy photos", value=True)
        hansen = st.checkbox("Compare with Hansen map (2021–2023)", value=True,
                             help="Uncheck when analyzing 2024–2026 dates, as Hansen reference data ends at 2023.")
    else:
        show_cloudy = st.checkbox("Show original cloudy photos", value=True)

    ckpt_choices = discover_checkpoints()
    st.subheader("3. AI Model")
    default_idx = next((i for i, (lbl, _) in enumerate(ckpt_choices) if "Attention" in lbl), 0)
    choice_labels = [lbl for lbl, _ in ckpt_choices] + ["Custom checkpoint path..."]
    sel_model = st.selectbox("Model Architecture", choice_labels, index=default_idx)
    if sel_model == "Custom checkpoint path...":
        ckpt = st.text_input("AI Model Checkpoint", "runs/exp1/best.pt")
    else:
        ckpt = dict(ckpt_choices)[sel_model]
    if not any("Attention" in lbl for lbl, _ in ckpt_choices):
        st.caption("Tip: Train Attention model (`python3 train.py --attention --pos-weight 4.0 --epochs 40 --out runs/exp2_attn`) to unlock it here.")

    with st.expander("Advanced Settings", expanded=False):
        min_ha = st.number_input("Ignore patches smaller than (ha)", 0.0, 10.0, C.MIN_LOSS_HA, 0.1)
        thr_override = st.checkbox("Custom AI sensitivity threshold")
        thr = st.slider("Detection threshold", 0.05, 0.95, 0.50, 0.05) if thr_override else None
        max_cloud = st.slider("Max cloud cover per scene (%)", 10, 90, C.MAX_CLOUD, 5) if not demo else C.MAX_CLOUD

    go = st.button("Analyze Forest Change", type="primary", width="stretch")

# ---- RUN PIPELINE ----
if go:
    st.session_state.pop("terrain_res", None)
    st.session_state.pop("quick_cause_res", None)
    st.session_state.pop("scene_cache", None)
    try:
        if demo:
            from pipeline import run_demo
            with st.spinner("Running offline demo analysis..."):
                res = run_demo(ckpt if ckpt and __import__("os").path.exists(ckpt) else None, thr, min_ha=min_ha)
                res["meta"] = {"area": area_label, "w1": "Synthetic T1", "w2": "Synthetic T2", "is_demo": True}
                st.session_state.res = res
        else:
            from pipeline import run_pipeline
            if len(w1) != 2 or len(w2) != 2:
                st.error("Please select both a start and end date for Before and After windows.")
                st.stop()
            bar = st.progress(0.0, "Fetching Sentinel-2 satellite imagery...")
            res = run_pipeline(
                (lon0, lat0, lon1, lat1), tuple(map(str, w1)), tuple(map(str, w2)), ckpt, thr, min_ha,
                with_hansen=hansen, max_cloud=max_cloud, include_raw=show_cloudy,
                progress=lambda i, n: bar.progress(i / n, f"Processing tile {i} of {n}..."))
            bar.empty()
            res["meta"] = {
                "area": area_label, "w1": f"{w1[0]} to {w1[1]}", "w2": f"{w2[0]} to {w2[1]}",
                "is_demo": False, "bbox": (lon0, lat0, lon1, lat1),
            }
            st.session_state.res = res
    except Exception as e:
        net = type(e).__name__ in ("URLError", "HTTPError", "TimeoutError", "ConnectionError", "RasterioIOError") or "urlopen" in str(e)
        st.error("Could not reach the open-data satellite servers (Earth Search / AWS / Hansen). "
                 f"Please check your internet connection and try again. ({e})" if net else f"{type(e).__name__}: {e}")

# ---- MAIN DISPLAY ----
r = st.session_state.get("res")
if not r:
    st.info("Select a location and date range in the left sidebar, then click **Analyze Forest Change** to begin.")
    c1, c2, c3 = st.columns(3)
    with c1.container(border=True):
        st.markdown("#### 1. Pick Any Location")
        st.write("Choose a ready-made preset (such as Navi Mumbai or Rondônia), search any city or forest by name, or enter coordinates—no API keys needed.")
    with c2.container(border=True):
        st.markdown("#### 2. Remove Clouds")
        st.write("Multiple Sentinel-2 satellite passes are filtered for clouds and shadows, then merged into clean, cloud-free Before and After images.")
    with c3.container(border=True):
        st.markdown("#### 3. Detect Forest Loss")
        st.write("Our Siamese U-Net compares Before vs. After to highlight lost trees in red, filter tiny specks, and export GIS maps and statistics.")
else:
    s = r["stats"]
    meta = r.get("meta", {})
    if meta:
        st.success(f"**Area:** {meta.get('area')}  |  **Before:** {meta.get('w1')}  |  **After:** {meta.get('w2')}  |  **Model:** {r.get('model_type', 'Baseline Siamese U-Net')}")

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    k1.container(border=True).metric("Forest Lost", f"{s['loss_ha']:,.1f} ha",
                                     help="Total area where trees were lost between Before and After.")
    k2.container(border=True).metric("Starting Forest", f"{s.get('forest_t1_ha', 0):,.0f} ha",
                                     help="Total forest baseline area at the Before date.")
    k3.container(border=True).metric("Share of Forest Lost", f"{s.get('loss_pct_of_forest', 0):.2f}%",
                                     help="Percentage of starting forest detected as lost.")
    k4.container(border=True).metric("Cloud-Free Coverage", f"{r.get('valid_pct', 100):.0f}%",
                                     help="Percentage of the region with clear satellite observations on both dates.")

    if r.get("valid_pct", 100) < 99:
        st.warning(f"Only {r['valid_pct']:.0f}% of the selected area had cloud-free data on both dates; cloudy pixels are excluded.")
    if r.get("forest_source", "").startswith("NDVI"):
        st.info("ESA WorldCover map was unreachable; forest baseline was estimated automatically from vegetation greenness (NDVI > 0.6).")

    tab_main, tab_terrain, tab_details, tab_acc = st.tabs([
        "Visual Analysis & Downloads",
        "3D Terrain & Metrics",
        "Summary Table & Map Guide",
        "Accuracy & Validation",
    ])

    with tab_main:
        st.subheader("Step 1 · Cloud Removal & Image Preprocessing")
        has_raw = show_cloudy and r.get("raw_t1") is not None and r.get("raw_t2") is not None
        if has_raw:
            periods = [
                ("Before Period (T1)", "t1", r["raw_t1"], r["t1"], r.get("cloud_mask_t1"),
                 r.get("raw_date_t1", ""), r.get("scenes_t1") or []),
                ("After Period (T2)", "t2", r["raw_t2"], r["t2"], r.get("cloud_mask_t2"),
                 r.get("raw_date_t2", ""), r.get("scenes_t2") or []),
            ]
            scene_cache = st.session_state.setdefault("scene_cache", {})
            for period_label, tag, raw_arr, clean_arr, cmask, raw_date, scenes in periods:
                st.markdown(f"**{period_label} — Cloud Removal & Enhancement**")
                if scenes:
                    n_tot = len(scenes)
                    n_cloudy = sum(1 for sc in scenes if sc["cloud_pct"] >= 1.0)
                    n_clear = n_tot - n_cloudy
                    if n_cloudy == 0:
                        st.info(f"☀️ No cloudy image was captured for this region in this timeline ({n_tot} clear passes, all < 1% cloud).")
                    else:
                        st.caption(f"🛰️ {n_tot} satellite passes captured in this window (**{n_cloudy} cloudy**, **{n_clear} clear**) — choose any date to inspect:")
                    def_idx = next((i for i, sc in enumerate(scenes) if sc["date"] == raw_date), 0)
                    sel_idx = st.selectbox(
                        f"Select captured Sentinel-2 date ({period_label})",
                        range(n_tot),
                        index=def_idx,
                        format_func=lambda i, scs=scenes: (
                            f"{scs[i]['date']} — {'☁️ Cloudy' if scs[i]['cloud_pct'] >= 1.0 else '☀️ Clear'} "
                            f"({scs[i]['cloud_pct']:.1f}% scene cloud)"
                            + ("  [partial coverage]" if scs[i].get("coverage", 5) < 5 else "")
                        ),
                        key=f"scene_pick_{tag}",
                    )
                    sel_sc = scenes[sel_idx]
                    if sel_sc["date"] and sel_sc["date"] != raw_date:
                        ckey = f"{tag}_{sel_sc['date']}"
                        if ckey not in scene_cache:
                            import open_data as O
                            g_prev = dict(transform=r["transform"], width=clean_arr.shape[2], height=clean_arr.shape[1], epsg=r["epsg"])
                            try:
                                with st.spinner(f"Loading Sentinel-2 capture {sel_sc['date']}..."):
                                    scene_cache[ckey] = O.preview_scene(sel_sc["items"], g_prev, clean_arr)
                            except Exception as ex:
                                st.warning(f"Could not fetch pass {sel_sc['date']} ({ex}); showing default pass.")
                                scene_cache[ckey] = (raw_arr, cmask)
                        raw_arr, cmask = scene_cache[ckey]
                if cmask is None:
                    cmask = np.zeros(clean_arr.shape[1:], dtype=bool)
                cloud_pct = float(100.0 * np.asarray(cmask, dtype=bool).mean())
                p1, p2, p3, p4, p5 = st.columns(5)
                render_image_card(p1, "1. Raw Input", rgb_raw(raw_arr),
                                  "Scaled reflectance [0–0.35] after +1000 DN alignment (unenhanced)")
                render_image_card(p2, "2. SCL Cloud Mask", cloud_detect_overlay(raw_arr, cmask),
                                  f"Magenta flags SCL clouds/shadows ({cloud_pct:.1f}% local box)")
                render_image_card(p3, "3. Clouds Removed", cloud_removed_view(raw_arr, cmask),
                                  "Flagged pixels discarded as NaN gaps before compositing")
                render_image_card(p4, "4. Median Composite", rgb_raw(clean_arr),
                                  "Multi-date nanmedian fills cloud gaps cleanly (unstretched)")
                render_image_card(p5, "5. Final Enhanced", rgb(clean_arr),
                                  "2%–98% contrast stretch + gamma clarity (fed to UI & AI)")
        else:
            c1, c2, c3, c4 = st.columns(4)
            render_image_card(c1, "Before · Unenhanced", rgb_raw(r["t1"]), "Cleaned composite before contrast stretch")
            render_image_card(c2, "Before · Enhanced", rgb(r["t1"]), "Final enhanced cloud-free image (2%–98% stretch)")
            render_image_card(c3, "After · Unenhanced", rgb_raw(r["t2"]), "Cleaned composite before contrast stretch")
            render_image_card(c4, "After · Enhanced", rgb(r["t2"]), "Final enhanced cloud-free image (2%–98% stretch)")

        st.subheader("Step 2 · Deforestation Analysis (AI Detection)")
        has_attn = r.get("attn") is not None
        cols_s2 = st.columns(4 if has_attn else 3)
        render_image_card(cols_s2[0], "1. Starting Forest Baseline", forest_overlay(r["t1"], r["forest"]),
                          f"Green marks forest areas ({r.get('forest_source') or 'Mask'})")
        render_image_card(cols_s2[1], "2. Detected Forest Loss", loss_overlay(r["t2"], r["mask"]),
                          f"Red marks lost patches (≥ {min_ha:.1f} ha, threshold {r['threshold']:.2f})")
        render_image_card(cols_s2[2], "3. AI Change Hotspots", prob_overlay(r["t2"], r["prob"], r["forest"]),
                          "Amber/red glow shows where the AI sensed change")
        if has_attn:
            render_image_card(cols_s2[3], "4. AI Spatial Attention Map", attn_overlay(r["t2"], r["attn"]),
                              "Cyan/gold spotlight shows CBAM + Skip Gate focus")

        attn_pill = ' <span class="legend-pill"><span class="dot-cyan"></span> Attention Focus Spotlight</span>' if has_attn else ''
        st.markdown(f"""
        <div class="legend-row">
            <span class="legend-pill"><span class="dot-green"></span> Starting Forest (T1)</span>
            <span class="legend-pill"><span class="dot-red"></span> Detected Forest Loss</span>
            <span class="legend-pill"><span class="dot-amber"></span> Change Hotspot Intensity</span>{attn_pill}
        </div>
        """, unsafe_allow_html=True)

        if s["loss_ha"] == 0:
            st.info(f"No contiguous deforestation patches ≥ {min_ha:.1f} ha exceeded the sensitivity threshold ({r['threshold']:.2f}). "
                    "To explore subtler changes, open **Advanced Settings** in the sidebar and enable a lower **Custom AI sensitivity threshold**.")

        if "vs_hansen" in r:
            v = r["vs_hansen"]
            st.subheader("Step 3 · Comparison with Global Reference Map (Hansen GFC)")
            with st.container(border=True):
                vc1, vc2, vc3, vc4 = st.columns(4)
                vc1.metric("Precision", f"{v['precision']:.2f}", help="Share of predicted loss pixels matching Hansen 2021–2023 loss.")
                vc2.metric("Recall", f"{v['recall']:.2f}", help="Share of Hansen loss pixels captured by the model.")
                vc3.metric("Agreement (F1 / 1px Tol.)", f"{v['f1']:.2f} / {v['tolerant_f1']:.2f}",
                           help="Strict and 1-pixel boundary-tolerant F1 score.")
                vc4.metric("Reference vs. Predicted", f"{v['hansen_loss_ha']:,.1f} vs {s['loss_ha']:,.1f} ha")

        import terrain as TR
        st.subheader("Step 4 · Predicted Deforestation Categories")
        full_tr = st.session_state.get("terrain_res")
        if full_tr is not None:
            cause_res, has_dem_slope = full_tr, True
        else:
            if "quick_cause_res" not in st.session_state:
                st.session_state.quick_cause_res = TR.analyze_terrain(
                    np.zeros(r["mask"].shape, "float32"), r["t1"], r["t2"], r["prob"], r["mask"],
                    r["forest"], r["transform"], r["epsg"],
                    swir_t1=r.get("swir_t1"), swir_t2=r.get("swir_t2"),
                )
            cause_res, has_dem_slope = st.session_state.quick_cause_res, False
        if cause_res["metrics"].get("cause_summary"):
            render_cause_section(r, cause_res, TR.CAUSE_META, has_dem_slope=has_dem_slope)
        else:
            st.info(f"No contiguous deforestation patches ≥ {min_ha:.1f} ha detected to categorize.")

        st.subheader("Download Maps & Report")
        from pipeline import write_geotiff
        d1, d2, d3 = st.columns(3)
        d1.download_button("Download Map (GeoTIFF)", write_geotiff(None, r["mask"], r["transform"], r["epsg"]),
                           "forest_loss.tif", width="stretch")
        d2.download_button("Download Polygons (GeoJSON)", json.dumps(P.to_geojson(r["mask"], r["transform"], r["epsg"])),
                           "forest_loss.geojson", width="stretch")
        d3.download_button("Download Summary (JSON)", json.dumps(s, indent=2),
                           "stats.json", width="stretch")

    with tab_terrain:
        import pandas as pd
        import pydeck as pdk
        import terrain as TR

        st.subheader("3D Terrain & Deforestation Metrics")
        st.write(
            "Visualizes your detected forest cover and deforestation over **Copernicus 30m 3D Terrain** "
            "alongside all numeric metrics drawn directly from the deforestation output."
        )

        tr_c1, tr_c2 = st.columns([1, 2])
        exag = tr_c1.slider("3D Elevation Exaggeration", 1.0, 5.0, 2.5, 0.5)
        run_tr = tr_c2.button("Analyze 3D Terrain", type="primary", width="stretch")

        if run_tr:
            try:
                if meta.get("is_demo"):
                    with st.spinner("Loading 3D terrain & categorizing deforestation patches..."):
                        dem = TR.synthetic_dem(r["mask"].shape)
                        st.session_state.terrain_res = TR.analyze_terrain(
                            dem, r["t1"], r["t2"], r["prob"], r["mask"], r["forest"], r["transform"], r["epsg"],
                            swir_t1=r.get("swir_t1"), swir_t2=r.get("swir_t2"),
                        )
                else:
                    H_m, W_m = r["mask"].shape
                    with st.spinner("Streaming Copernicus 30m 3D elevation (AWS) & categorizing deforestation patches..."):
                        try:
                            dem = TR.fetch_dem(meta["bbox"], r["transform"], W_m, H_m, r["epsg"])
                            dem_fallback_msg = None
                        except Exception as ex:
                            dem = TR.np.zeros((H_m, W_m), "float32")
                            dem_fallback_msg = (
                                f"Could not reach Copernicus 30m DEM ({ex}). "
                                "Showing 0.0 m flat elevation fallback so all deforestation, patch, NDVI, and map-pin reports remain available."
                            )
                    tr_res = TR.analyze_terrain(
                        dem, r["t1"], r["t2"], r["prob"], r["mask"], r["forest"], r["transform"], r["epsg"],
                        swir_t1=r.get("swir_t1"), swir_t2=r.get("swir_t2"),
                    )
                    if dem_fallback_msg:
                        tr_res["dem_warning"] = dem_fallback_msg
                    st.session_state.terrain_res = tr_res
            except Exception as ex:
                st.error(f"Could not compute terrain & deforestation metrics ({ex}).")

        tr = st.session_state.get("terrain_res")
        if tr:
            if tr.get("dem_warning"):
                st.warning(tr["dem_warning"])
            tm = tr["metrics"]
            tk1, tk2, tk3, tk4 = st.columns(4)
            tk1.container(border=True).metric("Forest Lost", f"{tm['loss_ha']:,.2f} ha",
                                              help=f"{tm['loss_pct']:.2f}% of starting forest ({tm['loss_pixels']:,} pixels).")
            tk2.container(border=True).metric("Forest Retained", f"{tm['forest_retained_ha']:,.2f} ha",
                                              help=f"{tm['forest_retained_pct']:.2f}% of starting {tm['forest_t1_ha']:,.2f} ha forest retained.")
            tk3.container(border=True).metric("Cleared Patches", f"{tm['patch_count']}",
                                              help=f"Largest: {tm['largest_patch_ha']:.2f} ha · Mean: {tm['mean_patch_ha']:.2f} ha.")
            tk4.container(border=True).metric("Mean AI Confidence", f"{tm['mean_conf_pct']:.1f}%",
                                              help=f"Peak confidence: {tm['max_conf_pct']:.1f}% · Avg NDVI drop: {tm['ndvi_drop_mean']:.3f}.")

            cells, cell_radius, c_lat, c_lon, _ = TR.build_3d_cells(
                tr["dem"], r["prob"], r["mask"], r["forest"], r["transform"], r["epsg"], patches=tr["patches"]
            )

            st.markdown("#### 1. 3D Terrain Map (Forest vs. Deforestation Categories)")
            st.pydeck_chart(
                pdk.Deck(
                    layers=[
                        pdk.Layer(
                            "ColumnLayer",
                            data=cells,
                            get_position=["lon", "lat"],
                            get_elevation="height_m",
                            elevation_scale=exag,
                            radius=cell_radius,
                            disk_resolution=4,
                            angle=45,
                            get_fill_color="color",
                            pickable=True,
                            auto_highlight=True,
                        ),
                    ],
                    initial_view_state=pdk.ViewState(latitude=c_lat, longitude=c_lon, zoom=12, pitch=52, bearing=-25),
                    tooltip={
                        "html": "<b>{status}</b><br/>Category: <b>{cause}</b><br/>Elevation: <b>{elev_m} m</b> · AI Confidence: <b>{conf_pct}%</b>",
                        "style": {"backgroundColor": "#0f172a", "color": "#f8fafc", "fontSize": "12px"},
                    },
                ),
                width="stretch",
            )
            st.caption("Drag + Shift/Right-drag to tilt and rotate in 3D. Green = Intact Forest · Loss columns are color-coded by cause category (Fire=Orange, Clear-Cut=Red, Urban/Mining=Purple, Flood=Blue, Road=Pink, Slope=Amber, Agri=Teal, Stress=Yellow).")

            if tm.get("cause_summary"):
                st.markdown("#### 2. Deforestation Cause Categorization (Zero-Training Physical Rules)")
                render_cause_section(r, tr, TR.CAUSE_META, has_dem_slope=True)

            st.markdown("#### 3. Complete Numeric Metrics (Drawn From Deforestation Output)")
            nc1, nc2 = st.columns(2)
            with nc1.container(border=True):
                st.markdown('<div class="card-title">Forest Area & Patch Numbers</div>', unsafe_allow_html=True)
                st.table([
                    {"Metric": "Total Selected Area", "Value": f"{tm['total_area_ha']:,.2f} ha"},
                    {"Metric": "Starting Forest (T1)", "Value": f"{tm['forest_t1_ha']:,.2f} ha ({tm['forest_cover_t1_pct']:.2f}% of area)"},
                    {"Metric": "Forest Retained (T2)", "Value": f"{tm['forest_retained_ha']:,.2f} ha ({tm['forest_retained_pct']:.2f}%)"},
                    {"Metric": "Total Forest Lost", "Value": f"{tm['loss_ha']:,.2f} ha ({tm['loss_pct']:.2f}% of forest · {tm['area_loss_pct']:.2f}% of area)"},
                    {"Metric": "Detected Loss Pixels (10 m)", "Value": f"{tm['loss_pixels']:,}"},
                    {"Metric": "Total Cleared Patches", "Value": f"{tm['patch_count']}"},
                    {"Metric": "Largest / Mean / Smallest Patch",
                     "Value": f"{tm['largest_patch_ha']:.2f} / {tm['mean_patch_ha']:.2f} / {tm['smallest_patch_ha']:.2f} ha"},
                ])
            with nc2.container(border=True):
                st.markdown('<div class="card-title">Vegetation, Fragmentation & Elevation Numbers</div>', unsafe_allow_html=True)
                st.table([
                    {"Metric": "Forest Fragments (Before → After)", "Value": f"{tm['fragments_before']} → {tm['fragments_after']}"},
                    {"Metric": "Mean / Max AI Confidence", "Value": f"{tm['mean_conf_pct']:.1f}% / {tm['max_conf_pct']:.1f}%"},
                    {"Metric": "Mean NDVI Before Loss", "Value": f"{tm['ndvi_before_mean']:.3f}"},
                    {"Metric": "Mean NDVI After Loss", "Value": f"{tm['ndvi_after_mean']:.3f}"},
                    {"Metric": "Mean NDVI Drop", "Value": f"{tm['ndvi_drop_mean']:.3f}"},
                    {"Metric": "Terrain Elevation Range", "Value": f"{tm['elev_min_m']:.1f} – {tm['elev_max_m']:.1f} m"},
                    {"Metric": "Mean Elevation of Loss", "Value": f"{tm['loss_elev_mean_m']:.1f} m"},
                ])

            if tr["patches"]:
                st.markdown("#### 4. Per-Patch Numeric & Category Breakdown")
                tdf = pd.DataFrame([
                    {
                        "Patch": p["patch_id"],
                        "Category": p.get("cause", "-"),
                        "Area (ha)": p["area_ha"],
                        "Loss Share (%)": p["loss_share_pct"],
                        "Elev (m)": p["elev_mean_m"],
                        "Slope (°)": p.get("slope_mean_deg", 0.0),
                        "Mean Conf (%)": p["mean_conf_pct"],
                        "NDVI Drop": p["ndvi_drop"],
                        "Evidence": p.get("cause_reason", ""),
                        "Pin": p["maps_url"],
                    }
                    for p in tr["patches"]
                ])
                st.dataframe(
                    tdf, width="stretch", hide_index=True,
                    column_config={"Pin": st.column_config.LinkColumn("Maps", display_text="Open")},
                )

            st.markdown("#### 5. Final Insights Report")
            rep = TR.build_insights_report(
                meta, tm, tr["patches"],
                valid_pct=r.get("valid_pct", 100.0),
                forest_source=r.get("forest_source", ""),
                vs_hansen=r.get("vs_hansen"),
                threshold=r.get("threshold"),
            )
            with st.container(border=True):
                st.info(rep["headline"])
                for line in rep["insights"]:
                    st.markdown(f"- {line}")

            dc1, dc2, dc3, dc4 = st.columns(4)
            dc1.download_button(
                "Final Insights Report (HTML)",
                rep["html"],
                "final_insights_report.html",
                mime="text/html",
                width="stretch",
            )
            dc2.download_button(
                "Final Insights Report (MD)",
                rep["markdown"],
                "final_insights_report.md",
                mime="text/markdown",
                width="stretch",
            )
            dc3.download_button(
                "Patch Numbers (CSV)",
                TR.patches_to_csv(tr["patches"]),
                "deforestation_patch_metrics.csv",
                mime="text/csv",
                width="stretch",
            )
            dc4.download_button(
                "3D Terrain Polygons (GeoJSON)",
                json.dumps(TR.terrain_geojson(r["mask"], tr["patches"], r["transform"], r["epsg"])),
                "forest_terrain_metrics.geojson",
                mime="application/geo+json",
                width="stretch",
            )

    with tab_details:
        st.subheader("Run Summary & Settings Used")
        forest_t1 = s.get("forest_t1_ha", 0.0)
        retained = max(forest_t1 - s["loss_ha"], 0.0)
        summary_rows = [
            {"Metric": "Location Analyzed", "Value": meta.get("area", "Selected Region")},
            {"Metric": "Model Architecture", "Value": r.get("model_type", "Baseline Siamese U-Net")},
            {"Metric": "Before Window", "Value": meta.get("w1", "-")},
            {"Metric": "After Window", "Value": meta.get("w2", "-")},
            {"Metric": "Starting Forest (T1)", "Value": f"{forest_t1:,.2f} ha"},
            {"Metric": "Forest Retained", "Value": f"{retained:,.2f} ha"},
            {"Metric": "Detected Forest Loss", "Value": f"{s['loss_ha']:,.2f} ha ({s.get('loss_pct_of_forest', 0):.2f}%)"},
            {"Metric": "Cloud-Free Valid Area", "Value": f"{r.get('valid_pct', 100):.1f}%"},
            {"Metric": "Forest Mask Source", "Value": r.get("forest_source") or "Mask"},
            {"Metric": "AI Sensitivity Threshold", "Value": f"{r['threshold']:.2f}"},
            {"Metric": "Minimum Patch Size Filter", "Value": f"{min_ha:.1f} ha"},
            {"Metric": "Map Projection", "Value": f"EPSG:{r['epsg']} (10 m/pixel)"},
        ]
        st.table(summary_rows)
        tr_tab3 = st.session_state.get("terrain_res") or st.session_state.get("quick_cause_res")
        if tr_tab3 and tr_tab3["metrics"].get("cause_summary"):
            st.markdown("**Predicted Deforestation Cause Summary:**")
            st.table([
                {
                    "Cause Category": c["cause"],
                    "Patches": c["patches"],
                    "Area (ha)": f"{c['area_ha']:,.2f}",
                    "Share": f"{c['share_pct']:.1f}%",
                }
                for c in tr_tab3["metrics"]["cause_summary"]
            ])
        st.markdown("""
        **How to read these results:**
        * **Original vs. Cloud-Free Photos:** Multi-temporal compositing combines clear observations across dates to remove clouds before analysis.
        * **Starting Forest Baseline:** Non-forest areas (roads, buildings, water) are masked out using ESA WorldCover 2020 so only real forest areas are evaluated.
        * **Minimum Patch Filter:** Isolated pixel specks smaller than the chosen minimum patch size (default `0.5 ha`) are filtered out to avoid noise.
        """)

    with tab_acc:
        st.subheader("1. Live Area Accuracy (Current Run)")
        if "vs_hansen" in r and r.get("hansen") is not None:
            v = r["vs_hansen"]
            mask_b = r["mask"].astype(bool)
            hans_b = r["hansen"].astype(bool)
            tp_px = int((mask_b & hans_b).sum())
            fp_px = int((mask_b & ~hans_b).sum())
            fn_px = int((~mask_b & hans_b).sum())
            tn_px = int((~mask_b & ~hans_b).sum())
            total_px = max(mask_b.size, 1)
            pixel_acc = 100.0 * (tp_px + tn_px) / total_px
            ha_per_px = (C.RES ** 2) / 10000.0

            ac1, ac2, ac3, ac4 = st.columns(4)
            ac1.container(border=True).metric("Overall Pixel Accuracy", f"{pixel_acc:.2f}%",
                                              help="Percentage of all 10 m pixels where AI prediction and Hansen reference agree.")
            ac2.container(border=True).metric("Precision / Recall", f"{v['precision']:.2f} / {v['recall']:.2f}",
                                              help="Precision = correctness of predicted loss; Recall = share of true loss found.")
            ac3.container(border=True).metric("F1 / 1-px Tolerant F1", f"{v['f1']:.2f} / {v['tolerant_f1']:.2f}",
                                              help="F1 balances precision and recall; 1-px tolerant allows 10 m border shift vs 30 m Hansen.")
            ac4.container(border=True).metric("IoU Score", f"{v['iou']:.2f}",
                                              help="Intersection over Union between predicted and Hansen loss masks.")

            if v["hansen_loss_ha"] == 0 and s["loss_ha"] == 0:
                st.info("Both the AI model and Hansen reference report **0.0 ha** of deforestation here (100% agreement on no-loss). "
                        "Precision/Recall/F1 show `0.00` only because there are zero positive loss pixels to divide by.")

            st.table([
                {"Agreement Category": "True Positive (Correct Loss)", "Pixels": f"{tp_px:,}", "Area (ha)": f"{tp_px * ha_per_px:,.2f}"},
                {"Agreement Category": "True Negative (Correct Stable Land)", "Pixels": f"{tn_px:,}", "Area (ha)": f"{tn_px * ha_per_px:,.2f}"},
                {"Agreement Category": "False Positive (False Alarm)", "Pixels": f"{fp_px:,}", "Area (ha)": f"{fp_px * ha_per_px:,.2f}"},
                {"Agreement Category": "False Negative (Missed Loss)", "Pixels": f"{fn_px:,}", "Area (ha)": f"{fn_px * ha_per_px:,.2f}"},
            ])
        else:
            st.info("Live accuracy metrics require **Compare with Hansen map (2021–2023)** to be checked in the sidebar. "
                    "(Keep it unchecked for 2024–2026 dates since Hansen labels stop at 2023.)")

        st.divider()
        st.subheader("2. Trained Model Benchmark (Held-Out Test Set & Training History)")
        run_dir = Path(ckpt).parent if ckpt else Path("runs/exp1")
        eval_file = run_dir / "eval_clear.json"
        log_file = run_dir / "log.json"
        prev_file = run_dir / "preview.png"

        if eval_file.exists():
            ev = json.loads(eval_file.read_text())
            px = ev["pixel"]
            tol = ev["tolerant"]
            bc1, bc2, bc3, bc4, bc5 = st.columns(5)
            bc1.container(border=True).metric("Test Patches", f"{ev['n_patches']}",
                                              help="Unseen held-out test patches (never seen during training).")
            acc_val = f"{100.0 * px['accuracy']:.2f}%" if "accuracy" in px else "—"
            auc_val = f"{px['auc']:.3f}" if "auc" in px else "—"
            bc2.container(border=True).metric("Accuracy / AUC", f"{acc_val} / {auc_val}",
                                              help="Overall pixel accuracy and ROC-AUC across all unseen test pixels.")
            bc3.container(border=True).metric("Test Pixel Precision", f"{100.0 * px['precision']:.1f}%",
                                              help="Accuracy of positive forest-loss predictions on the test region.")
            bc4.container(border=True).metric("Test F1 / IoU", f"{100.0 * px['f1']:.1f}% / {px['iou']:.3f}")
            bc5.container(border=True).metric("1-px Tolerant F1", f"{100.0 * tol['f1']:.1f}%",
                                              help="F1 allowing 1-pixel alignment tolerance against 30 m Hansen labels.")
            area_parts = [f"{reg.title()}: {vals['predicted']:.0f} ha predicted vs {vals['hansen']:.0f} ha Hansen"
                          for reg, vals in ev.get("area_ha", {}).items()]
            st.caption(f"Validated threshold: `{ev.get('threshold', r['threshold']):.2f}` · "
                       f"False alarms on zero-loss patches: `{ev.get('false_alarm_ha_on_no_loss_patches', 0):.1f} ha` · "
                       + "; ".join(area_parts))
        else:
            st.caption(f"No held-out evaluation file found at `{eval_file}`.")

        def _eval_table_rows(fname):
            rows = []
            for ef in sorted(Path("runs").glob(f"*/{fname}"), key=lambda p: _ckpt_rank_and_label(p.parent.name)[0]):
                ev_m = json.loads(ef.read_text())
                mpx, mtol = ev_m["pixel"], ev_m["tolerant"]
                _, mlbl = _ckpt_rank_and_label(ef.parent.name)
                rows.append({
                    "Model": mlbl,
                    "Accuracy": f"{100.0 * mpx['accuracy']:.1f}%" if "accuracy" in mpx else "—",
                    "Precision": f"{100.0 * mpx['precision']:.1f}%",
                    "Recall": f"{100.0 * mpx['recall']:.1f}%",
                    "F1-score": f"{100.0 * mpx['f1']:.1f}%",
                    "1-px Tol. F1": f"{100.0 * mtol['f1']:.1f}%",
                    "AUC": f"{mpx['auc']:.3f}" if "auc" in mpx else "—",
                    "No-Loss False Alarms": f"{ev_m.get('false_alarm_ha_on_no_loss_patches', 0):.2f} ha",
                })
            return rows

        train_rows = _eval_table_rows("eval_train.json")
        if train_rows:
            st.markdown("**3A. Training Split Evaluation (1,084 Patches — Amazon, Indonesia, India)**")
            st.table(train_rows)

        test_rows = _eval_table_rows("eval_clear.json")
        if test_rows:
            st.markdown("**3B. Unseen Held-Out Testing Split Evaluation (300 Patches — Bolivia)**")
            st.table(test_rows)

        if log_file.exists():
            logs = json.loads(log_file.read_text())
            if logs:
                best_ep = max(logs, key=lambda e: e.get("val_f1", 0))
                st.write(f"**Training Progress ({len(logs)} epochs):** Best validation at **Epoch {best_ep['epoch']}** — "
                         f"Val F1 `{best_ep['val_f1']:.3f}`, Val IoU `{best_ep['val_iou']:.3f}`, "
                         f"Optimal Threshold `{best_ep['val_threshold']:.2f}`.")
                ch1, ch2 = st.columns(2)
                with ch1.container(border=True):
                    st.markdown('<div class="card-title">Training vs. Validation Loss</div>', unsafe_allow_html=True)
                    st.line_chart({
                        "Train Loss": [e["train_loss"] for e in logs],
                        "Val Loss": [e["val_loss"] for e in logs],
                    })
                with ch2.container(border=True):
                    st.markdown('<div class="card-title">Validation F1 & IoU per Epoch</div>', unsafe_allow_html=True)
                    st.line_chart({
                        "Val F1": [e["val_f1"] for e in logs],
                        "Val IoU": [e["val_iou"] for e in logs],
                    })

        if prev_file.exists():
            with st.expander("View Validation Sample Predictions (Before | After | Hansen | AI Prediction)"):
                st.image(to_data_uri(np.array(Image.open(prev_file).convert("RGB")), max_px=1600), width="stretch")
