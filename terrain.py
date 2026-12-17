"""3D Terrain Visualization & Pure Numeric Deforestation Metrics (Copernicus GLO-30 DEM)."""
import csv
import html
import io
import math
import os
import shutil
import tempfile
import urllib.request
import numpy as np
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from rasterio.features import shapes
from scipy.ndimage import binary_erosion, find_objects, gaussian_filter, label
import config as C
import open_data as O

CAUSE_META = {
    "Flooding / Water Submergence": [56, 189, 248, 240],
    "Wildfire / Burn Scar": [255, 115, 0, 240],
    "Landslide / Slope Erosion": [217, 119, 6, 240],
    "Road / Linear Corridor": [244, 63, 165, 240],
    "Urban / Quarry / Mining": [192, 132, 252, 240],
    "Selective Logging / Stress": [250, 204, 21, 240],
    "Large Clear-Cut Logging": [239, 68, 68, 240],
    "Agricultural / Cropland Clearing": [45, 212, 191, 240],
}


def dem_tiles(bbox):
    """Return sorted 1x1 deg (lat_sw, lon_sw) Copernicus DEM tile indices intersecting bbox."""
    lon0, lat0, lon1, lat1 = bbox
    lat_start = math.floor(min(lat0, lat1))
    lat_end = math.floor(max(lat0, lat1) - 1e-9)
    lon_start = math.floor(min(lon0, lon1))
    lon_end = math.floor(max(lon0, lon1) - 1e-9)
    lat_end = max(lat_end, lat_start)
    lon_end = max(lon_end, lon_start)
    return [(la, lo) for la in range(lat_start, lat_end + 1) for lo in range(lon_start, lon_end + 1)]


def dem_url(lat_sw, lon_sw):
    """Build public AWS Copernicus GLO-30 COG URL for a 1x1 deg southwest tile origin."""
    ns = f"N{lat_sw:02d}" if lat_sw >= 0 else f"S{-lat_sw:02d}"
    ew = f"E{lon_sw:03d}" if lon_sw >= 0 else f"W{-lon_sw:03d}"
    stem = f"Copernicus_DSM_COG_10_{ns}_00_{ew}_00_DEM"
    return f"{C.DEM_BASE.rstrip('/')}/{stem}/{stem}.tif"


def _download_dem_tile(url):
    """Stream-download a remote DEM tile to local temp cache when GDAL /vsicurl/ drops HTTP."""
    cache_dir = os.path.join(tempfile.gettempdir(), "copernicus_dem_cache")
    os.makedirs(cache_dir, exist_ok=True)
    fname = url.rstrip("/").split("/")[-1]
    dst = os.path.join(cache_dir, fname)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    tmp = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "forest-change-monitor/1.0"})
    with urllib.request.urlopen(req, timeout=60, context=O._ssl_context()) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f)
    os.replace(tmp, dst)
    return dst


def fetch_dem(bbox, transform, width, height, epsg):
    """Read Copernicus 30m DEM resampled onto the exact UTM mosaic grid (metres above sea level)."""
    g = dict(transform=transform, width=int(width), height=int(height), epsg=int(epsg))
    out = np.zeros((g["height"], g["width"]), "float32")
    filled = np.zeros((g["height"], g["width"]), bool)
    tiles = dem_tiles(bbox)
    ok = 0
    last_err = None

    for la, lo in tiles:
        url = dem_url(la, lo)
        try:
            try:
                arr = O.read_on_grid(url, g, resampling=Resampling.bilinear).astype("float32")
            except RasterioIOError:
                if not str(url).startswith(("http://", "https://")):
                    raise
                local_tif = _download_dem_tile(url)
                arr = O.read_on_grid(local_tif, g, resampling=Resampling.bilinear).astype("float32")
            write_mask = (~filled) & np.isfinite(arr)
            if ok == 0:
                out[:] = np.where(np.isfinite(arr), arr, 0.0)
                filled |= np.isfinite(arr) & (arr != 0)
            else:
                out = np.where(write_mask & (arr != 0), arr, out)
                filled |= (arr != 0)
            ok += 1
        except Exception as e:
            last_err = e
            continue

    if ok == 0:
        raise RuntimeError(f"Could not read Copernicus 30m DEM for this area ({last_err}).")
    return out


def synthetic_dem(shape, seed=7):
    """Generate realistic 3D elevation (metres) for Offline Demo Mode."""
    h, w = shape
    rng = np.random.default_rng(seed + 303)
    yy, xx = np.mgrid[0:h, 0:w].astype("float32")
    ny, nx = yy / max(h, 1), xx / max(w, 1)
    ridge = (
        180.0 * np.sin(2.4 * np.pi * nx + 0.5 * np.sin(2.0 * np.pi * ny))
        + 110.0 * np.cos(1.8 * np.pi * ny - 0.6 * nx)
        + 75.0 * np.exp(-(((nx - 0.35) ** 2 + (ny - 0.40) ** 2) / 0.05))
        + 90.0 * np.exp(-(((nx - 0.72) ** 2 + (ny - 0.65) ** 2) / 0.06))
    )
    fine = gaussian_filter(rng.normal(0.0, 18.0, size=(h, w)).astype("float32"), sigma=6.0)
    dem = ridge + fine
    dem = dem - dem.min() + 45.0
    return dem.astype("float32")


def _norm_diff(a, b):
    a_f, b_f = a.astype("float32"), b.astype("float32")
    denom = a_f + b_f
    out = np.zeros_like(a_f, dtype="float32")
    valid = np.abs(denom) > 1e-6
    out[valid] = np.clip((a_f[valid] - b_f[valid]) / denom[valid], -1.0, 1.0)
    return out


def _compute_ndvi(img):
    return _norm_diff(img[3], img[2])


def _classify_patch(area_ha, compactness, slope_mean, ndvi_after, ndvi_drop, ndwi_after,
                    vis_before, vis_after, dnbr=None, nbr_after=None, swir2_delta=None,
                    ndbi_before=None, ndbi_after=None):
    """Rule-based physical cause attribution from spectral indices, Copernicus slope & geometry."""
    if ndwi_after > 0.05 and vis_after < 0.12:
        return "Flooding / Water Submergence", f"NDWI {ndwi_after:+.2f} · dark water surface"
    if (dnbr is not None and nbr_after is not None and swir2_delta is not None
            and dnbr > 0.35 and nbr_after < -0.05 and swir2_delta > 0.03 and vis_after < 0.12):
        return "Wildfire / Burn Scar", f"dNBR {dnbr:+.2f} · NBR {nbr_after:+.2f} · dark char"
    if slope_mean >= 18.0 and ndvi_drop >= 0.12:
        return "Landslide / Slope Erosion", f"Steep slope {slope_mean:.1f}° · NDVI drop {ndvi_drop:.2f}"
    if compactness < 0.26 and area_ha < 8.0:
        return "Road / Linear Corridor", f"Elongated shape ({compactness:.2f}) · {area_ha:.2f} ha"
    if dnbr is not None and ndbi_after is not None and ndbi_before is not None:
        if ndbi_after > 0.05 and (ndbi_after - ndbi_before) > 0.10 and vis_after > 0.11:
            return "Urban / Quarry / Mining", f"NDBI {ndbi_after:+.2f} · bright surf {vis_after:.2f}"
    elif vis_after > 0.18 and (vis_after - vis_before) > 0.06 and ndvi_after < 0.20:
        return "Urban / Quarry / Mining", f"High brightness {vis_after:.2f} · NDVI {ndvi_after:.2f}"
    if ndvi_after >= 0.35 and ndvi_drop < 0.28:
        return "Selective Logging / Stress", f"Partial canopy ({ndvi_after:.2f}) · drop {ndvi_drop:.2f}"
    if area_ha >= 5.0 and ndvi_drop >= 0.22:
        return "Large Clear-Cut Logging", f"Large block ({area_ha:.1f} ha) · NDVI drop {ndvi_drop:.2f}"
    return "Agricultural / Cropland Clearing", f"Gentle slope {slope_mean:.1f}° · NDVI drop {ndvi_drop:.2f}"


def analyze_terrain(dem, t1, t2, prob, mask, forest, transform, epsg, res=C.RES, swir_t1=None, swir_t2=None):
    """Compute numeric deforestation, vegetation, terrain slope, cause category, and elevation metrics."""
    mask_b = mask.astype(bool)
    forest_b = forest.astype(bool) if forest is not None else np.ones_like(mask_b, dtype=bool)
    ha_per_px = (res * res) / 10000.0

    ndvi1 = _compute_ndvi(t1)
    ndvi2 = _compute_ndvi(t2)
    ndvi_drop = ndvi1 - ndvi2
    ndwi2 = _norm_diff(t2[1], t2[3])
    vis1 = t1[:3].mean(0).astype("float32")
    vis2 = t2[:3].mean(0).astype("float32")

    gy, gx = np.gradient(dem.astype("float32"), float(res), float(res))
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy))).astype("float32")

    has_swir = (swir_t1 is not None and swir_t2 is not None
                and swir_t1.shape[0] >= 2 and swir_t2.shape[0] >= 2)
    if has_swir:
        nbr1 = _norm_diff(t1[3], swir_t1[1])
        nbr2 = _norm_diff(t2[3], swir_t2[1])
        dnbr = nbr1 - nbr2
        swir2_d = swir_t2[1].astype("float32") - swir_t1[1].astype("float32")
        ndbi1 = _norm_diff(swir_t1[0], t1[3])
        ndbi2 = _norm_diff(swir_t2[0], t2[3])
    else:
        nbr2, dnbr, swir2_d, ndbi1, ndbi2 = None, None, None, None, None

    total_area_ha = float(mask_b.size * ha_per_px)
    forest_t1_ha = float(forest_b.sum() * ha_per_px)
    loss_ha = float(mask_b.sum() * ha_per_px)
    retained_ha = max(forest_t1_ha - loss_ha, 0.0)
    loss_pct = (100.0 * loss_ha / forest_t1_ha) if forest_t1_ha > 0 else 0.0
    retained_pct = (100.0 * retained_ha / forest_t1_ha) if forest_t1_ha > 0 else 0.0
    area_loss_pct = (100.0 * loss_ha / total_area_ha) if total_area_ha > 0 else 0.0
    forest_cover_t1_pct = (100.0 * forest_t1_ha / total_area_ha) if total_area_ha > 0 else 0.0
    forest_cover_t2_pct = (100.0 * retained_ha / total_area_ha) if total_area_ha > 0 else 0.0

    _, frag_before = label(forest_b)
    _, frag_after = label(forest_b & ~mask_b)

    lab, _ = label(mask_b)
    tr = Transformer.from_crs(epsg, 4326, always_xy=True)
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
    patches = []
    for idx, sl in enumerate(find_objects(lab), start=1):
        if sl is None:
            continue
        sub = (lab[sl] == idx)
        px = int(sub.sum())
        if px == 0:
            continue
        area_ha = px * ha_per_px
        e_vals = dem[sl][sub]
        p_vals = prob[sl][sub]
        n1_vals = ndvi1[sl][sub]
        n2_vals = ndvi2[sl][sub]
        nd_vals = ndvi_drop[sl][sub]
        s_vals = slope_deg[sl][sub]
        nw2_vals = ndwi2[sl][sub]
        v1_vals = vis1[sl][sub]
        v2_vals = vis2[sl][sub]

        perim_px = int((sub & ~binary_erosion(sub, structure=cross, border_value=0)).sum())
        compactness = float((4.0 * math.pi * px * (res ** 2)) / max((perim_px * res) ** 2, 1.0))

        dnbr_m = float(dnbr[sl][sub].mean()) if has_swir else None
        nbr2_m = float(nbr2[sl][sub].mean()) if has_swir else None
        sw2d_m = float(swir2_d[sl][sub].mean()) if has_swir else None
        ndbi1_m = float(ndbi1[sl][sub].mean()) if has_swir else None
        ndbi2_m = float(ndbi2[sl][sub].mean()) if has_swir else None

        cause, reason = _classify_patch(
            area_ha=area_ha, compactness=compactness, slope_mean=float(s_vals.mean()),
            ndvi_after=float(n2_vals.mean()), ndvi_drop=float(nd_vals.mean()),
            ndwi_after=float(nw2_vals.mean()), vis_before=float(v1_vals.mean()), vis_after=float(v2_vals.mean()),
            dnbr=dnbr_m, nbr_after=nbr2_m, swir2_delta=sw2d_m, ndbi_before=ndbi1_m, ndbi_after=ndbi2_m,
        )

        rs, cs = np.nonzero(sub)
        x, y = transform @ (sl[1].start + float(cs.mean()) + 0.5, sl[0].start + float(rs.mean()) + 0.5)
        lon, lat = tr.transform(x, y)

        patches.append({
            "_label_id": idx,
            "area_ha": round(area_ha, 2),
            "loss_share_pct": round(100.0 * area_ha / loss_ha, 2) if loss_ha > 0 else 0.0,
            "cause": cause,
            "cause_reason": reason,
            "elev_mean_m": round(float(e_vals.mean()), 1),
            "slope_mean_deg": round(float(s_vals.mean()), 1),
            "mean_conf_pct": round(100.0 * float(p_vals.mean()), 1),
            "max_conf_pct": round(100.0 * float(p_vals.max()), 1),
            "ndvi_before": round(float(n1_vals.mean()), 3),
            "ndvi_after": round(float(n2_vals.mean()), 3),
            "ndvi_drop": round(float(nd_vals.mean()), 3),
            "ndwi_after": round(float(nw2_vals.mean()), 3),
            "dnbr": round(dnbr_m, 3) if dnbr_m is not None else None,
            "ndbi_after": round(ndbi2_m, 3) if ndbi2_m is not None else None,
            "lat": round(float(lat), 5),
            "lon": round(float(lon), 5),
            "maps_url": f"https://www.google.com/maps?q={lat:.5f},{lon:.5f}",
        })

    patches.sort(key=lambda p: p["area_ha"], reverse=True)
    by_cause = {}
    for rank, p in enumerate(patches, start=1):
        p["patch_id"] = f"P-{rank:03d}"
        c_entry = by_cause.setdefault(p["cause"], {"cause": p["cause"], "patches": 0, "area_ha": 0.0})
        c_entry["patches"] += 1
        c_entry["area_ha"] += p["area_ha"]
    cause_summary = []
    for c_entry in sorted(by_cause.values(), key=lambda x: x["area_ha"], reverse=True):
        c_entry["area_ha"] = round(c_entry["area_ha"], 2)
        c_entry["share_pct"] = round(100.0 * c_entry["area_ha"] / loss_ha, 1) if loss_ha > 0 else 0.0
        cause_summary.append(c_entry)

    areas = [p["area_ha"] for p in patches]
    metrics = {
        "total_area_ha": round(total_area_ha, 2),
        "forest_t1_ha": round(forest_t1_ha, 2),
        "forest_cover_t1_pct": round(forest_cover_t1_pct, 2),
        "forest_retained_ha": round(retained_ha, 2),
        "forest_retained_pct": round(retained_pct, 2),
        "forest_cover_t2_pct": round(forest_cover_t2_pct, 2),
        "loss_ha": round(loss_ha, 2),
        "loss_pct": round(loss_pct, 2),
        "area_loss_pct": round(area_loss_pct, 2),
        "loss_pixels": int(mask_b.sum()),
        "patch_count": len(patches),
        "largest_patch_ha": round(max(areas), 2) if areas else 0.0,
        "mean_patch_ha": round(float(np.mean(areas)), 2) if areas else 0.0,
        "smallest_patch_ha": round(min(areas), 2) if areas else 0.0,
        "fragments_before": int(frag_before),
        "fragments_after": int(frag_after),
        "mean_conf_pct": round(100.0 * float(prob[mask_b].mean()), 1) if mask_b.any() else 0.0,
        "max_conf_pct": round(100.0 * float(prob[mask_b].max()), 1) if mask_b.any() else 0.0,
        "ndvi_before_mean": round(float(ndvi1[mask_b].mean()), 3) if mask_b.any() else 0.0,
        "ndvi_after_mean": round(float(ndvi2[mask_b].mean()), 3) if mask_b.any() else 0.0,
        "ndvi_drop_mean": round(float(ndvi_drop[mask_b].mean()), 3) if mask_b.any() else 0.0,
        "elev_min_m": round(float(dem.min()), 1),
        "elev_max_m": round(float(dem.max()), 1),
        "loss_elev_mean_m": round(float(dem[mask_b].mean()), 1) if mask_b.any() else 0.0,
        "loss_slope_mean_deg": round(float(slope_deg[mask_b].mean()), 1) if mask_b.any() else 0.0,
        "swir_used": has_swir,
        "cause_summary": cause_summary,
    }

    return {
        "dem": dem,
        "patches": patches,
        "metrics": metrics,
        "label_map": lab,
    }


def build_3d_cells(dem, prob, mask, forest, transform, epsg, res=C.RES, max_grid=80, patches=None):
    """Downsample terrain + forest + detected loss (color-coded by cause when provided) into 3D columns."""
    H, W = dem.shape
    stride = max(1, math.ceil(max(H, W) / max_grid))
    tr = Transformer.from_crs(epsg, 4326, always_xy=True)

    rs = np.arange(stride // 2, H, stride)
    cs = np.arange(stride // 2, W, stride)
    rr, cc = np.meshgrid(rs, cs, indexing="ij")
    xs, ys = transform @ (cc.ravel() + 0.5, rr.ravel() + 0.5)
    lons, lats = tr.transform(xs, ys)

    elevs = dem[rr, cc].ravel()
    min_elev = float(np.min(dem))
    cause_by_lid = {p["_label_id"]: p.get("cause", "") for p in (patches or []) if "_label_id" in p}
    lab_grid = label(mask.astype(bool))[0] if cause_by_lid else None

    cells = []
    for k in range(len(lons)):
        r0 = max(0, int(rr.ravel()[k]) - stride // 2)
        r1 = min(H, r0 + stride)
        c0 = max(0, int(cc.ravel()[k]) - stride // 2)
        c1 = min(W, c0 + stride)

        is_loss = bool(mask[r0:r1, c0:c1].any())
        is_forest = bool(forest[r0:r1, c0:c1].mean() >= 0.5) if forest is not None else False
        conf_pct = round(100.0 * float(prob[r0:r1, c0:c1].max()), 1)
        el_val = float(elevs[k])

        if is_loss:
            status = "Detected Forest Loss"
            cause = "Unclassified Clearing"
            color = [239, 68, 68, 235]
            if lab_grid is not None:
                lids = lab_grid[r0:r1, c0:c1]
                nz = lids[lids > 0]
                if len(nz):
                    top_lid = int(np.bincount(nz).argmax())
                    cause = cause_by_lid.get(top_lid, cause)
                    color = CAUSE_META.get(cause, color)
        elif is_forest:
            shade = int(np.clip(115 + (el_val - min_elev) * 0.15, 100, 175))
            status, cause, color = "Intact Forest", "Intact Tree Cover", [34, shade, 84, 195]
        else:
            status, cause, color = "Non-Forest Land", "Non-Forest / Urban / Water", [100, 116, 139, 115]

        cells.append({
            "lon": float(lons[k]),
            "lat": float(lats[k]),
            "elev_m": round(el_val, 1),
            "height_m": round(max(el_val - min_elev, 1.0), 1),
            "conf_pct": conf_pct,
            "status": status,
            "cause": cause,
            "color": color,
        })

    cell_radius_m = max(12.0, stride * res * 0.58)
    center_lat = float(np.mean(lats))
    center_lon = float(np.mean(lons))
    return cells, cell_radius_m, center_lat, center_lon, min_elev


def terrain_geojson(mask, patches, transform, epsg):
    """Export cleared forest polygons annotated with numeric deforestation metrics."""
    mask_b = mask.astype(bool)
    lab, n = label(mask_b)
    if n == 0 or not patches:
        return {"type": "FeatureCollection", "features": []}

    by_id = {p["_label_id"]: p for p in patches}
    tr = Transformer.from_crs(epsg, 4326, always_xy=True)

    def conv(ring):
        xs, ys = zip(*ring)
        lo, la = tr.transform(xs, ys)
        return [[float(a), float(b)] for a, b in zip(lo, la)]

    feats = []
    for geom, val in shapes(lab.astype("int32"), mask=mask_b, transform=transform):
        p = by_id.get(int(val))
        if not p:
            continue
        props = {k: v for k, v in p.items() if not k.startswith("_")}
        feats.append({
            "type": "Feature",
            "properties": props,
            "geometry": {"type": "Polygon", "coordinates": [conv(r) for r in geom["coordinates"]]},
        })
    return {"type": "FeatureCollection", "features": feats}


def patches_to_csv(patches):
    """Export per-patch numeric metrics & cause categories to CSV."""
    cols = [
        "patch_id", "cause", "cause_reason", "area_ha", "loss_share_pct",
        "elev_mean_m", "slope_mean_deg", "mean_conf_pct", "max_conf_pct",
        "ndvi_before", "ndvi_after", "ndvi_drop", "ndwi_after", "dnbr", "ndbi_after",
        "lat", "lon", "maps_url",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for p in patches:
        writer.writerow({c: p.get(c, "") for c in cols})
    return buf.getvalue()


def build_insights_report(meta, metrics, patches, valid_pct=100.0, forest_source="", vs_hansen=None, threshold=None):
    """Build a structured Final Insights Report (bullet takeaways, Markdown, and printable HTML)."""
    area = str(meta.get("area", "Selected Region"))
    w1 = str(meta.get("w1", "-"))
    w2 = str(meta.get("w2", "-"))
    m = metrics

    headline = (
        f"**{m['loss_pct']:.2f}%** of the starting forest was lost "
        f"(**{m['loss_ha']:,.2f} ha** out of **{m['forest_t1_ha']:,.2f} ha**), "
        f"representing **{m['area_loss_pct']:.2f}%** of the total **{m['total_area_ha']:,.2f} ha** selected area."
    )

    insights = [
        f"Forest cover in the selected area changed from **{m['forest_cover_t1_pct']:.2f}%** "
        f"({m['forest_t1_ha']:,.2f} ha) to **{m['forest_cover_t2_pct']:.2f}%** ({m['forest_retained_ha']:,.2f} ha), "
        f"with **{m['forest_retained_pct']:.2f}%** of the starting forest retained.",
    ]

    if m["patch_count"] == 0:
        insights.append("No contiguous deforestation patches exceeded the minimum patch filter; **0.00 ha** of forest loss detected.")
    else:
        top = patches[0]
        insights.append(
            f"Loss is distributed across **{m['patch_count']}** distinct patches "
            f"(average **{m['mean_patch_ha']:.2f} ha**, range **{m['smallest_patch_ha']:.2f}–{m['largest_patch_ha']:.2f} ha**). "
            f"The largest patch (**{top['patch_id']}**, **{top['area_ha']:.2f} ha**) accounts for **{top['loss_share_pct']:.1f}%** of all loss."
        )
        insights.append(
            f"Inside cleared areas, mean vegetation greenness (NDVI) dropped from **{m['ndvi_before_mean']:.3f}** "
            f"to **{m['ndvi_after_mean']:.3f}** (mean drop **{m['ndvi_drop_mean']:.3f}**), "
            f"with mean AI detection confidence of **{m['mean_conf_pct']:.1f}%** (peak **{m['max_conf_pct']:.1f}%**)."
        )
        insights.append(
            f"Intact forest fragmentation shifted from **{m['fragments_before']}** to **{m['fragments_after']}** separate forest patches, "
            f"across terrain elevations of **{m['elev_min_m']:.1f}–{m['elev_max_m']:.1f} m** "
            f"(mean loss elevation: **{m['loss_elev_mean_m']:.1f} m**, mean slope: **{m.get('loss_slope_mean_deg', 0.0):.1f}°**)."
        )
        csum = m.get("cause_summary") or []
        if csum:
            cause_txt = ", ".join(f"**{c['cause']}** ({c['area_ha']:.2f} ha, {c['share_pct']:.1f}%)" for c in csum)
            mode_note = "optical + SWIR (B11/B12) + DEM slope + shape" if m.get("swir_used") else "optical indices + DEM slope + shape (SWIR offline fallback)"
            insights.append(f"Attributed loss categories ({mode_note}): {cause_txt}.")

    insights.append(
        f"Satellite data quality: **{valid_pct:.1f}%** cloud-free valid coverage on both dates; "
        f"forest baseline from **{forest_source or 'Mask'}**"
        + (f" at AI threshold **{threshold:.2f}**." if threshold is not None else ".")
    )

    if vs_hansen:
        insights.append(
            f"Reference comparison (Hansen GFC 2021–2023): predicted **{m['loss_ha']:,.2f} ha** vs. Hansen **{vs_hansen['hansen_loss_ha']:,.2f} ha** "
            f"(Precision **{vs_hansen['precision']:.2f}**, Recall **{vs_hansen['recall']:.2f}**, F1 **{vs_hansen['f1']:.2f}**)."
        )

    top_rows_md = "\n".join(
        f"| {p['patch_id']} | {p.get('cause', '-')} | {p['area_ha']:.2f} | {p['loss_share_pct']:.1f}% | "
        f"{p['elev_mean_m']:.1f} | {p.get('slope_mean_deg', 0.0):.1f}° | {p['mean_conf_pct']:.1f}% | "
        f"{p['ndvi_before']:.3f} → {p['ndvi_after']:.3f} | {p['lat']:.5f}, {p['lon']:.5f} |"
        for p in patches[:10]
    ) or "| - | - | 0.00 | 0.0% | - | - | - | - | - |"

    md_lines = [
        f"# Final Deforestation Insights Report — {area}",
        "",
        f"- **Before Window:** {w1}",
        f"- **After Window:** {w2}",
        f"- **Deforestation Rate (% of Starting Forest):** {m['loss_pct']:.2f}% ({m['loss_ha']:,.2f} / {m['forest_t1_ha']:,.2f} ha)",
        f"- **Deforestation Share (% of Selected Area):** {m['area_loss_pct']:.2f}% ({m['loss_ha']:,.2f} / {m['total_area_ha']:,.2f} ha)",
        f"- **Forest Retained:** {m['forest_retained_ha']:,.2f} ha ({m['forest_retained_pct']:.2f}%)",
        "",
        "## Key Insights",
        *[f"- {line.replace('**', '')}" for line in insights],
        "",
        "## Top Affected Patches",
        "| Patch | Likely Category | Area (ha) | Loss Share | Elev (m) | Slope | Mean Conf | NDVI (Before → After) | Coordinates |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
        top_rows_md,
    ]
    markdown_text = "\n".join(md_lines)

    # Standalone printable HTML report
    insight_lis = "".join(
        f"<li>{html.escape(line).replace('**', '')}</li>" for line in insights
    )
    patch_trs = "".join(
        f"<tr><td><strong>{html.escape(p['patch_id'])}</strong></td>"
        f"<td><strong>{html.escape(p.get('cause', '-'))}</strong><br/><small style='color:#475569'>{html.escape(p.get('cause_reason', ''))}</small></td>"
        f"<td>{p['area_ha']:.2f}</td>"
        f"<td>{p['loss_share_pct']:.1f}%</td>"
        f"<td>{p['elev_mean_m']:.1f} m / {p.get('slope_mean_deg', 0.0):.1f}&deg;</td>"
        f"<td>{p['mean_conf_pct']:.1f}%</td>"
        f"<td>{p['ndvi_before']:.3f} &rarr; {p['ndvi_after']:.3f}</td>"
        f"<td><a href='{html.escape(p['maps_url'])}'>{p['lat']:.5f}, {p['lon']:.5f}</a></td></tr>"
        for p in patches[:25]
    ) or "<tr><td colspan='8'>No cleared patches detected.</td></tr>"

    html_text = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Final Insights Report — {html.escape(area)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 32px; color: #0f172a; line-height: 1.55; }}
  h1, h2 {{ color: #14532d; }}
  .meta {{ background: #f0fdf4; border: 1px solid #bbf7d0; padding: 12px 16px; border-radius: 8px; margin-bottom: 18px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 20px; }}
  .card {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px; background: #fff; }}
  .val {{ font-size: 1.35rem; font-weight: 700; }}
  .lbl {{ font-size: 0.78rem; color: #475569; text-transform: uppercase; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.9rem; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; }}
  th {{ background: #f8fafc; }}
  @media print {{ body {{ margin: 12px; }} }}
</style>
</head>
<body>
  <h1>Final Deforestation Insights Report</h1>
  <div class="meta">
    <strong>Selected Area:</strong> {html.escape(area)} &nbsp;|&nbsp;
    <strong>Before:</strong> {html.escape(w1)} &nbsp;|&nbsp;
    <strong>After:</strong> {html.escape(w2)}
  </div>
  <div class="grid">
    <div class="card"><div class="lbl">Deforestation (% of Forest)</div><div class="val">{m['loss_pct']:.2f}%</div></div>
    <div class="card"><div class="lbl">Loss (% of Selected Area)</div><div class="val">{m['area_loss_pct']:.2f}%</div></div>
    <div class="card"><div class="lbl">Forest Lost / Retained</div><div class="val">{m['loss_ha']:,.2f} / {m['forest_retained_ha']:,.2f} ha</div></div>
    <div class="card"><div class="lbl">Patches / Mean Conf</div><div class="val">{m['patch_count']} / {m['mean_conf_pct']:.1f}%</div></div>
  </div>
  <h2>Key Findings</h2>
  <ul>{insight_lis}</ul>
  <h2>Affected Patches (Top 25)</h2>
  <table>
    <thead>
      <tr><th>Patch</th><th>Likely Category &amp; Evidence</th><th>Area (ha)</th><th>Loss Share</th><th>Elev / Slope</th><th>AI Conf</th><th>NDVI (Before &rarr; After)</th><th>Coordinates</th></tr>
    </thead>
    <tbody>{patch_trs}</tbody>
  </table>
</body>
</html>"""

    return {
        "headline": headline,
        "insights": insights,
        "markdown": markdown_text,
        "html": html_text,
    }
