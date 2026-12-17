"""Keyless open-data access. No account, no API key, no Google Earth Engine.

  * Sentinel-2 L2A COGs: public AWS bucket, scene list from the free Earth Search STAC catalogue.
  * Hansen Global Forest Change and ESA WorldCover: public files, read window-by-window over HTTPS
    (nothing big is downloaded; only the pixels each tile needs).
Every function that touches the network takes plain URLs/paths, so tests can point them at local files.
"""
import json
import math
import os
import ssl
import time
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from rasterio.vrt import WarpedVRT
import config as C
import geo


def _ca_bundle():
    for var in ("SSL_CERT_FILE", "CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE"):
        p = os.environ.get(var)
        if p and os.path.exists(p):
            return p
    try:
        import certifi
        p = certifi.where()
        if p and os.path.exists(p):
            return p
    except Exception:
        pass
    return "/etc/ssl/cert.pem" if os.path.exists("/etc/ssl/cert.pem") else None


def _ssl_context():
    """Fallback CA bundle for macOS Python builds without system certs linked."""
    if ssl.get_default_verify_paths().cafile is None:
        ca = _ca_bundle()
        if ca:
            return ssl.create_default_context(cafile=ca)
    return None


GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.tiff",
                GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="1", GDAL_HTTP_TIMEOUT="60",
                GDAL_HTTP_MULTIPLEX="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
                VSI_CACHE="TRUE", VSI_CACHE_SIZE="67108864")
if not os.environ.get("CURL_CA_BUNDLE") and not os.environ.get("SSL_CERT_FILE"):
    _ca = _ca_bundle()
    if _ca:
        GDAL_ENV["CURL_CA_BUNDLE"] = _ca


# ---------------------------------------------------------------- catalogue
def _http_json(url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60, context=_ssl_context()) as r:
        return json.load(r)


def search_scenes(bbox, start, end, max_cloud=C.MAX_CLOUD, limit_total=300):
    """Sentinel-2 L2A scenes intersecting bbox in [start, end], least cloudy first."""
    body = {"collections": [C.S2_COLLECTION], "bbox": list(bbox), "limit": 100,
            "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
            "query": {"eo:cloud_cover": {"lt": max_cloud}},
            "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}]}
    url, items = C.STAC_URL.rstrip("/") + "/search", []
    while url and len(items) < limit_total:
        res = _http_json(url, body)
        items += res.get("features", [])
        nxt = [l for l in res.get("links", []) if l.get("rel") == "next"]
        url = None
        if nxt and res.get("features"):
            url = nxt[0]["href"]
            if "body" in nxt[0]:
                body = {**body, **nxt[0]["body"]} if nxt[0].get("merge") else nxt[0]["body"]
            elif nxt[0].get("method", "POST").upper() == "GET":
                body = None
    items.sort(key=lambda it: it["properties"].get("eo:cloud_cover", 100))
    return items


def _point_in_ring(x, y, ring):
    inside = False
    for i in range(len(ring)):
        x1, y1 = ring[i][0], ring[i][1]
        x2, y2 = ring[i - 1][0], ring[i - 1][1]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-18) + x1):
            inside = not inside
    return inside


def _seg_intersects_box(p1, p2, w, s, e, n):
    x1, y1 = p1[0], p1[1]
    x2, y2 = p2[0], p2[1]
    dx, dy = x2 - x1, y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x1 - w), (dx, e - x1), (-dy, y1 - s), (dy, n - y1)):
        if abs(p) < 1e-18:
            if q < 0:
                return False
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return False
                t0 = max(t0, r)
            else:
                if r < t0:
                    return False
                t1 = min(t1, r)
    return t0 <= t1


def _ring_intersects_box(ring, w, s, e, n):
    if any(w <= pt[0] <= e and s <= pt[1] <= n for pt in ring):
        return True
    if _point_in_ring((w + e) * 0.5, (s + n) * 0.5, ring):
        return True
    if any(_point_in_ring(cx, cy, ring) for cx in (w, e) for cy in (s, n)):
        return True
    for i in range(len(ring)):
        if _seg_intersects_box(ring[i - 1], ring[i], w, s, e, n):
            return True
    return False


def _geom_intersects_box(geom, lonlat):
    if not geom:
        return True
    w, s, e, n = lonlat
    gtype = geom.get("type")
    coords = geom.get("coordinates") or []
    if gtype == "Polygon" and coords:
        return _ring_intersects_box(coords[0], w, s, e, n)
    if gtype == "MultiPolygon":
        return any(poly and _ring_intersects_box(poly[0], w, s, e, n) for poly in coords)
    return True


def _coverage_score(geom, lonlat):
    """Count how many of the 5 tile sample points (4 corners + center) fall inside geom (0..5)."""
    if not geom:
        return 5
    w, s, e, n = lonlat
    pts = [(w, s), (w, n), (e, s), (e, n), ((w + e) * 0.5, (s + n) * 0.5)]
    gtype = geom.get("type")
    coords = geom.get("coordinates") or []
    rings = [coords[0]] if gtype == "Polygon" and coords else [p[0] for p in coords if p] if gtype == "MultiPolygon" else []
    if not rings:
        return 5
    return sum(1 for x, y in pts if any(_point_in_ring(x, y, r) for r in rings))


def _mgrs_key(it):
    props = it.get("properties") or {}
    if props.get("grid:code"):
        return props["grid:code"]
    if props.get("s2:mgrs_tile"):
        return props["s2:mgrs_tile"]
    sid = str(it.get("id", ""))
    parts = sid.split("_")
    return parts[1] if len(parts) >= 3 and len(parts[1]) == 5 else ""


def pick(items, lonlat, n=C.MAX_SCENES):
    """Scenes whose footprint intersects the tile; exhaust full-coverage MGRS groups before partial edge slivers."""
    w, s, e, nn = lonlat
    matched = [it for it in items
               if not (it["bbox"][2] < w or it["bbox"][0] > e or it["bbox"][3] < s or it["bbox"][1] > nn)
               and _geom_intersects_box(it.get("geometry"), lonlat)]
    if len(matched) <= 1:
        return matched[:n]
    groups = {}
    for it in matched:
        groups.setdefault(_mgrs_key(it), []).append(it)
    full_groups, part_groups = [], []
    for g in groups.values():
        g.sort(key=lambda x: (-_coverage_score(x.get("geometry"), lonlat),
                              x.get("properties", {}).get("eo:cloud_cover", 100)))
        top_cov = _coverage_score(g[0].get("geometry"), lonlat)
        (full_groups if top_cov == 5 else part_groups).append((top_cov, g[0].get("properties", {}).get("eo:cloud_cover", 100), g))
    full_groups.sort(key=lambda t: (-t[0], t[1]))
    part_groups.sort(key=lambda t: (-t[0], t[1]))

    def _interleave(grp_tuples, limit):
        out, idx, gs = [], 0, [t[2] for t in grp_tuples]
        while len(out) < limit:
            added = False
            for g in gs:
                if idx < len(g):
                    out.append(g[idx])
                    added = True
                    if len(out) >= limit:
                        break
            if not added:
                break
            idx += 1
        return out

    out = _interleave(full_groups, n)
    if len(out) < n and part_groups:
        out.extend(_interleave(part_groups, n - len(out)))
    return out[:n]


# ---------------------------------------------------------------- reading
def tile_grid(x0, y0, epsg, pad=0):
    tr, w, h = geo.grid_affine(x0, y0, pad=pad)
    return dict(transform=tr, width=w, height=h, epsg=epsg)


def read_on_grid(href, g, resampling=Resampling.nearest, retries=3):
    """Read one band of any GeoTIFF/COG (URL or path) resampled onto the tile's exact UTM pixel grid."""
    attempts = retries if str(href).startswith(("http://", "https://", "/vsicurl/")) else 1
    for attempt in range(attempts):
        env = dict(GDAL_ENV)
        if attempt > 0:
            env.update(GDAL_HTTP_MULTIPLEX="NO", GDAL_HTTP_VERSION="1.1", VSI_CACHE="FALSE")
        try:
            with rasterio.Env(**env):
                with rasterio.open(href) as src:
                    with WarpedVRT(src, crs=f"EPSG:{g['epsg']}", transform=g["transform"], width=g["width"],
                                   height=g["height"], resampling=resampling, nodata=0) as vrt:
                        return vrt.read(1)
        except RasterioIOError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.5 * (2 ** attempt))


def _scale_offset(item, key):
    """DN -> reflectance. Sentinel-2 processing baseline >= 04.00 adds +1000 DN, EXCEPT Earth Search COGs with
    earthsearch:boa_offset_applied=True already have that offset removed in the pixels even though raster:bands
    still reports offset=-0.1. Do not subtract 0.1 twice."""
    rb = (item["assets"][key].get("raster:bands") or [{}])[0]
    scale = float(rb.get("scale", 1e-4))
    if item.get("properties", {}).get("earthsearch:boa_offset_applied") is True:
        return scale, 0.0
    if "scale" in rb or "offset" in rb:
        return scale, float(rb.get("offset", 0.0))
    try:
        off = -0.1 if float(str(item["properties"].get("s2:processing_baseline", "0"))) >= 4.0 else 0.0
    except ValueError:
        off = 0.0
    return scale, off


BANDS = ("blue", "green", "red", "nir")   # = B2, B3, B4, B8
SWIR_BANDS = ("swir16", "swir22")         # = B11, B12 (20m SWIR)


def _read_scene_bands(it, g, need_raw=False, bands=BANDS, resampling=Resampling.nearest):
    """Read SCL and raw/masked reflectance bands for one scene on grid g."""
    assets = it.get("assets") or {}
    if "scl" not in assets or not all(k in assets for k in bands):
        h, w = g["height"], g["width"]
        return np.zeros((h, w), bool), np.zeros((h, w), bool), 0.0, None, None
    scl = read_on_grid(assets["scl"]["href"], g)
    if not (scl > 0).any():
        return np.zeros(scl.shape, bool), np.zeros(scl.shape, bool), 0.0, None, None
    valid = np.isin(scl, C.SCL_KEEP)
    cloudy = np.isin(scl, (3, 8, 9, 10))
    if not valid.any() and not need_raw:
        return valid, cloudy, 0.0, None, None
    with ThreadPoolExecutor(len(bands)) as ex:
        dns = list(ex.map(lambda key: read_on_grid(assets[key]["href"], g, resampling=resampling), bands))
    raw_bands, masked_bands, cov = [], [], 1.0
    for key, dn in zip(bands, dns):
        sc, off = _scale_offset(it, key)
        nz = dn > 0
        cov = min(cov, float(nz.mean()))
        refl = dn.astype("float32") * sc + off
        raw_bands.append(np.where(nz, refl, np.nan))
        masked_bands.append(np.where(nz & valid, refl, np.nan))
    return valid, cloudy, cov, np.stack(raw_bands, 0), np.stack(masked_bands, 0)


def _composite_bands(items, g, bands=BANDS, resampling=Resampling.nearest, return_raw=False, min_looks=3, details=None):
    """Per-pixel median of cloud-free observations for an arbitrary band list."""
    h, w, nb = g["height"], g["width"], len(bands)
    stack = np.full((max(len(items), 1), nb, h, w), np.nan, "float32")
    count = np.zeros((h, w), "int16")
    had_cloud = np.zeros((h, w), bool)
    read_ok, valid_scenes, io_err = 0, 0, None
    raw_best, raw_mask, raw_date, raw_score, last_idx = None, None, "", (1.0, 1.01), -1

    def _consider_raw(raw_arr, valid, cloudy, cov, it=None):
        nonlocal raw_best, raw_mask, raw_date, raw_score
        if raw_arr is None or cov <= 0:
            return
        # Prefer scenes covering >=90% of the tile, then lowest clear fraction (most clouds)
        score = (0 if cov >= 0.9 else 1 - cov, float(valid.mean()))
        if score < raw_score:
            raw_best, raw_mask, raw_score = raw_arr, cloudy.copy(), score
            raw_date = str((it or {}).get("properties", {}).get("datetime", ""))[:10]

    def _fetch_one(idx_it):
        idx, it = idx_it
        try:
            return idx, _read_scene_bands(it, g, need_raw=return_raw, bands=bands, resampling=resampling), None
        except RasterioIOError as e:
            return idx, None, e

    # Read scenes in adaptive parallel batches until non-cloud pixels have >= min_looks clear looks
    pos = 0
    while pos < len(items):
        bsz = max(1, min_looks - valid_scenes) if valid_scenes < min_looks else len(items) - pos
        batch = list(enumerate(items[pos:pos + bsz], start=pos))
        pos += bsz
        with ThreadPoolExecutor(min(len(batch), 3)) as ex:
            results = list(ex.map(_fetch_one, batch))
        for idx, res, err in results:
            last_idx = max(last_idx, idx)
            if err is not None:
                io_err = err
                continue
            valid, cloudy, cov, raw_arr, masked_arr = res
            read_ok += 1
            if return_raw:
                _consider_raw(raw_arr, valid, cloudy, cov, items[idx])
            if not valid.any() or cov <= 0:
                continue
            valid_scenes += 1
            stack[idx] = masked_arr
            count += valid
            had_cloud |= cloudy
        done_frac = (count >= min_looks).mean()
        if valid_scenes >= min_looks and done_frac > 0.98:
            stack = stack[: last_idx + 1]
            break
    if items and read_ok == 0 and io_err is not None:
        raise io_err
    if return_raw and raw_score[1] > 0.95 and last_idx + 1 < len(items):
        cloudy_unread = [it for it in items[last_idx + 1:]
                         if it.get("properties", {}).get("eo:cloud_cover", 0) >= 2.0]
        # Prefer moderate clouds (10-45%) so both clouds and ground landmarks appear in Step 1-3
        cloudy_unread.sort(key=lambda it: (
            0 if 10.0 <= it.get("properties", {}).get("eo:cloud_cover", 0) <= 45.0 else 1,
            abs(it.get("properties", {}).get("eo:cloud_cover", 0) - 25.0),
        ))
        for it in cloudy_unread[:4]:
            try:
                valid, cloudy, cov, raw_arr, _ = _read_scene_bands(it, g, need_raw=True, bands=bands, resampling=resampling)
            except RasterioIOError:
                continue
            _consider_raw(raw_arr, valid, cloudy, cov, it)
            if raw_score[0] == 0 and raw_score[1] <= 0.95:
                break
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(stack, axis=0)
    med_clean = np.nan_to_num(med, nan=0.0).clip(0, 1).astype("float32")
    if details is not None:
        details["cloud_mask"] = raw_mask if raw_mask is not None else np.zeros((h, w), bool)
        details["had_cloud"] = had_cloud
        details["raw_date"] = raw_date
        details["valid_scenes"] = valid_scenes
    if not return_raw:
        return med_clean
    if raw_best is None:
        raw_clean = med_clean.copy()
    else:
        raw_clean = np.where(np.isfinite(raw_best), raw_best, med_clean).clip(0, 1).astype("float32")
    return med_clean, raw_clean


def composite(items, g, return_raw=False, min_looks=3, details=None):
    """Per-pixel median of cloud-free 4-band observations -> (4, H, W) reflectance 0-1."""
    return _composite_bands(items, g, bands=BANDS, resampling=Resampling.nearest,
                            return_raw=return_raw, min_looks=min_looks, details=details)


def composite_swir(items, g, min_looks=3):
    """Per-pixel cloud-free median of 20m SWIR bands (B11, B12) resampled to grid g -> (2, H, W) or None."""
    if not items or not any(all(k in (it.get("assets") or {}) for k in SWIR_BANDS) for it in items):
        return None
    det = {}
    arr = _composite_bands(items, g, bands=SWIR_BANDS, resampling=Resampling.bilinear,
                           return_raw=False, min_looks=min_looks, details=det)
    return arr if det.get("valid_scenes", 0) > 0 else None


def _stitch_raw(ranked_items, g, fallback_med):
    """Mosaic raw unmasked reflectance + SCL cloud mask across ranked candidate items onto grid g."""
    canvas = np.full((4, g["height"], g["width"]), np.nan, "float32")
    mask_canvas = np.zeros((g["height"], g["width"]), bool)
    first_date = ""
    for it in ranked_items:
        try:
            _, cloudy, cov, raw_arr, _ = _read_scene_bands(it, g, need_raw=True)
        except RasterioIOError:
            continue
        if raw_arr is None or cov <= 0:
            continue
        if not first_date:
            first_date = str((it.get("properties") or {}).get("datetime", ""))[:10]
        fill = (~np.isfinite(canvas[0])) & np.isfinite(raw_arr[0])
        canvas = np.where(fill[None], raw_arr, canvas)
        mask_canvas = np.where(fill, cloudy, mask_canvas)
        if np.isfinite(canvas).mean() > 0.98:
            break
    raw_clean = np.where(np.isfinite(canvas), canvas, fallback_med).clip(0, 1).astype("float32")
    return raw_clean, mask_canvas, first_date


def summarize_scene_dates(items, lonlat):
    """Group intersecting STAC scenes by acquisition date for user preview selection."""
    w, s, e, n = lonlat
    by_date = {}
    for it in items:
        bb = it.get("bbox")
        if bb and (bb[2] < w or bb[0] > e or bb[3] < s or bb[1] > n):
            continue
        if not _geom_intersects_box(it.get("geometry"), lonlat):
            continue
        dt = str((it.get("properties") or {}).get("datetime", "") or it.get("id", ""))[:10]
        by_date.setdefault(dt, []).append(it)
    out = []
    for dt in sorted(by_date):
        grp = sorted(by_date[dt], key=lambda x: (-_coverage_score(x.get("geometry"), lonlat),
                                                 x.get("properties", {}).get("eo:cloud_cover", 100)))
        cov = _coverage_score(grp[0].get("geometry"), lonlat)
        cloud_pct = float((grp[0].get("properties") or {}).get("eo:cloud_cover", 0.0))
        out.append({"date": dt, "cloud_pct": cloud_pct, "coverage": cov, "items": grp})
    return out


def preview_scene(items, g, fallback_med):
    """Fetch raw unmasked reflectance + SCL cloud mask for a single user-selected scene/date group."""
    raw_clean, mask_canvas, _ = _stitch_raw(items[:4], g, fallback_med)
    return raw_clean, mask_canvas


def mosaic_raw(items, lonlat, g, fallback_med, details=None):
    """Build one seamless full-area raw scene preview (no per-tile checkerboard seams)."""
    picked = pick(items, lonlat, n=max(24, len(items)))
    # Prefer full-coverage scenes with visible clouds (10-45%, then >=2%) before completely clear (<2%) scenes
    ranked = sorted(
        picked,
        key=lambda it: (
            -_coverage_score(it.get("geometry"), lonlat),
            0 if 10.0 <= it.get("properties", {}).get("eo:cloud_cover", 0) <= 45.0 else (
                1 if it.get("properties", {}).get("eo:cloud_cover", 0) >= 2.0 else 2),
            abs(it.get("properties", {}).get("eo:cloud_cover", 0) - 25.0),
        ),
    )
    raw_clean, mask_canvas, first_date = _stitch_raw(ranked[:4], g, fallback_med)
    if details is not None:
        details["cloud_mask"] = mask_canvas
        details["raw_date"] = first_date
    return raw_clean


# ---------------------------------------------------------------- Hansen labels
def _lat10(top):
    return f"{abs(top):02d}{'N' if top >= 0 else 'S'}"


def _lon10(left):
    return f"{abs(left):03d}{'E' if left >= 0 else 'W'}"


def hansen_url(layer, top, left):
    v = C.HANSEN_VERSION
    return f"{C.HANSEN_BASE}/GFC-{v}/Hansen_GFC-{v}_{layer}_{_lat10(top)}_{_lon10(left)}.tif"


def hansen_tiles(lonlat):
    """Hansen 10-degree tiles are named by their top-left corner (e.g. 10S_070W covers 20S-10S, 70W-60W)."""
    lon0, lat0, lon1, lat1 = lonlat
    lefts = range(int(math.floor(lon0 / 10) * 10), int(math.floor(lon1 / 10) * 10) + 1, 10)
    tops = range(int(math.ceil(lat0 / 10) * 10), int(math.ceil(lat1 / 10) * 10) + 1, 10)
    return [(t, l) for t in tops for l in lefts]


def hansen_mask(lonlat, g):
    """Bool (H, W): forest loss in LOSS_YEARS on pixels that had > TREECOVER_MIN % tree cover in 2000."""
    out, ok, last = np.zeros((g["height"], g["width"]), bool), 0, None
    for top, left in hansen_tiles(lonlat):
        try:
            ly = read_on_grid(hansen_url("lossyear", top, left), g)
            tc = read_on_grid(hansen_url("treecover2000", top, left), g)
        except Exception as e:     # tile may not exist (ocean) or the network failed
            last = e
            continue
        ok += 1
        out |= (ly >= C.LOSS_YEARS[0]) & (ly <= C.LOSS_YEARS[1]) & (tc > C.TREECOVER_MIN)
    if not ok:
        raise RuntimeError(f"Could not read any Hansen tile for this area ({last}). Check your internet connection.")
    return out


# ---------------------------------------------------------------- forest mask
def worldcover_url(lat_ll, lon_ll):
    return (f"{C.WORLDCOVER_BASE}/ESA_WorldCover_10m_2020_v100_"
            f"{'N' if lat_ll >= 0 else 'S'}{abs(lat_ll):02d}{'E' if lon_ll >= 0 else 'W'}{abs(lon_ll):03d}_Map.tif")


def forest_mask(lonlat, g, t1=None):
    """Tree-cover pixels (ESA WorldCover 2020). Falls back to NDVI > 0.6 on the 'before' image if unavailable."""
    lon0, lat0, lon1, lat1 = lonlat
    out, ok = np.zeros((g["height"], g["width"]), bool), 0
    for lat in range(int(math.floor(lat0 / 3) * 3), int(math.floor(lat1 / 3) * 3) + 1, 3):
        for lon in range(int(math.floor(lon0 / 3) * 3), int(math.floor(lon1 / 3) * 3) + 1, 3):
            try:
                out |= read_on_grid(worldcover_url(lat, lon), g) == 10
                ok += 1
            except Exception:
                pass
    if ok:
        return out, "ESA WorldCover 2020"
    if t1 is not None:
        nd = (t1[3] - t1[2]) / np.maximum(t1[3] + t1[2], 1e-6)
        return nd > 0.6, "NDVI>0.6 fallback (WorldCover unavailable)"
    raise RuntimeError("Could not read ESA WorldCover and no fallback image was given.")
