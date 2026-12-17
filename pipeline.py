"""End-to-end inference: area + two date windows -> cloud-free images + loss map + statistics."""
import numpy as np
import config as C, geo, open_data as O, postprocess as P
from metrics import counts, prf_iou, tolerant_counts, tolerant_prf

PADSL = slice(C.PAD, C.PAD + C.PATCH)


def ndvi_baseline(t1, t2):
    """Non-learned fallback (NIR/Red vegetation-index drop). Used only when no checkpoint is given."""
    nd = lambda x: (x[3] - x[2]) / np.maximum(x[3] + x[2], 1e-6)
    return np.clip((nd(t1) - nd(t2)) / 0.5, 0, 1).astype("float32")


def _tile(x0, y0, epsg, sc1, sc2, with_hansen, include_raw=False):
    from concurrent.futures import ThreadPoolExecutor
    g = O.tile_grid(x0, y0, epsg, pad=C.PAD)
    ll = geo.tile_lonlat(x0, y0, epsg, pad=C.PAD)
    with ThreadPoolExecutor(3) as ex:
        f1 = ex.submit(O.composite, O.pick(sc1, ll, n=12), g, include_raw, 3)
        f2 = ex.submit(O.composite, O.pick(sc2, ll, n=12), g, include_raw, 3)
        fh = ex.submit(O.hansen_mask, ll, g) if with_hansen else None
        if include_raw:
            t1, raw_t1 = f1.result()
            t2, raw_t2 = f2.result()
        else:
            t1, raw_t1 = f1.result(), None
            t2, raw_t2 = f2.result(), None
        hans = fh.result() if fh else None
    forest, src = O.forest_mask(ll, g, t1)
    return t1, t2, raw_t1, raw_t2, forest, hans, src


def _run_mosaic_fast(origins, info, epsg, sc1, sc2, model, stats, device, with_hansen, include_raw, progress):
    """Fetch the full padded mosaic once for small grids (<= 16 tiles) instead of repeating COG opens per tile."""
    from concurrent.futures import ThreadPoolExecutor
    from affine import Affine
    from pyproj import Transformer
    from model import predict_prob_and_attention
    gx0, gy0, nx, ny = info
    H, W = geo.mosaic_shape(info)
    gw, gh = W + 2 * C.PAD, H + 2 * C.PAD
    tr_full = geo.mosaic_transform(info)
    tr_pad = Affine(tr_full.a, 0, tr_full.c - C.PAD * C.RES, 0, tr_full.e, tr_full.f + C.PAD * C.RES)
    g = dict(transform=tr_pad, width=gw, height=gh, epsg=epsg)
    pt = Transformer.from_crs(epsg, 4326, always_xy=True)
    a = pt.transform(gx0 - C.PAD * C.RES, gy0 - C.PAD * C.RES)
    b = pt.transform(gx0 + (W + C.PAD) * C.RES, gy0 + (H + C.PAD) * C.RES)
    ll = (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
    d1 = {} if include_raw else None
    d2 = {} if include_raw else None
    n_pick = len(sc1) if include_raw else 12
    n_pick2 = len(sc2) if include_raw else 12
    with ThreadPoolExecutor(2) as ex:
        f1 = ex.submit(O.composite, O.pick(sc1, ll, n=max(12, n_pick)), g, include_raw, 3, d1)
        f2 = ex.submit(O.composite, O.pick(sc2, ll, n=max(12, n_pick2)), g, include_raw, 3, d2)
        if include_raw:
            t1p, r1p = f1.result()
            t2p, r2p = f2.result()
        else:
            t1p, r1p = f1.result(), None
            t2p, r2p = f2.result(), None
    hp = O.hansen_mask(ll, g) if with_hansen else None
    fp, src = O.forest_mask(ll, g, t1p)
    T1 = t1p[:, C.PAD:C.PAD + H, C.PAD:C.PAD + W]
    T2 = t2p[:, C.PAD:C.PAD + H, C.PAD:C.PAD + W]
    RAW1 = r1p[:, C.PAD:C.PAD + H, C.PAD:C.PAD + W] if include_raw else None
    RAW2 = r2p[:, C.PAD:C.PAD + H, C.PAD:C.PAD + W] if include_raw else None
    CMASK1 = d1["cloud_mask"][C.PAD:C.PAD + H, C.PAD:C.PAD + W] if include_raw and d1 and "cloud_mask" in d1 else None
    CMASK2 = d2["cloud_mask"][C.PAD:C.PAD + H, C.PAD:C.PAD + W] if include_raw and d2 and "cloud_mask" in d2 else None
    RDATE1 = d1.get("raw_date", "") if d1 else ""
    RDATE2 = d2.get("raw_date", "") if d2 else ""
    FOREST = fp[C.PAD:C.PAD + H, C.PAD:C.PAD + W]
    HANS = hp[C.PAD:C.PAD + H, C.PAD:C.PAD + W] if hp is not None else None
    VALID = (T1.sum(0) > 0) & (T2.sum(0) > 0)
    PROB = np.zeros((H, W), "float32")
    ATTN = None
    for done, (x0, y0) in enumerate(origins, 1):
        ix = (x0 - gx0) // geo.TILE_M
        iy = (y0 - gy0) // geo.TILE_M
        r0 = (ny - 1 - iy) * C.PATCH
        c0 = ix * C.PATCH
        tw = t1p[:, r0:r0 + C.PATCH + 2 * C.PAD, c0:c0 + C.PATCH + 2 * C.PAD]
        tw2 = t2p[:, r0:r0 + C.PATCH + 2 * C.PAD, c0:c0 + C.PATCH + 2 * C.PAD]
        prob, attn = predict_prob_and_attention(model, stats, tw, tw2, device)
        geo.place(PROB, prob[PADSL, PADSL], x0, y0, info)
        if attn is not None:
            if ATTN is None:
                ATTN = np.zeros((H, W), "float32")
            geo.place(ATTN, attn[PADSL, PADSL], x0, y0, info)
        if progress:
            progress(done, len(origins))
    return T1, T2, RAW1, RAW2, CMASK1, CMASK2, RDATE1, RDATE2, PROB, ATTN, FOREST, HANS, VALID, src


def _finish(T1, T2, PROB, FOREST, HANS, threshold, min_ha, use_forest, transform, epsg, valid=None, forest_source="",
            raw_t1=None, raw_t2=None, cloud_mask_t1=None, cloud_mask_t2=None, raw_date_t1="", raw_date_t2="",
            scenes_t1=None, scenes_t2=None, swir_t1=None, swir_t2=None, attn=None, model_type="Baseline Siamese U-Net"):
    if valid is not None:
        PROB = np.where(valid, PROB, 0).astype("float32")
        if attn is not None:
            attn = np.where(valid, attn, 0).astype("float32")
    mask = P.clean_mask(PROB, threshold, FOREST if use_forest else None, min_ha)
    out = dict(t1=T1, t2=T2, raw_t1=raw_t1, raw_t2=raw_t2, cloud_mask_t1=cloud_mask_t1, cloud_mask_t2=cloud_mask_t2,
               raw_date_t1=raw_date_t1, raw_date_t2=raw_date_t2,
               scenes_t1=scenes_t1 or [], scenes_t2=scenes_t2 or [],
               swir_t1=swir_t1, swir_t2=swir_t2,
               prob=PROB, attn=attn, mask=mask, forest=FOREST, hansen=HANS,
               transform=transform, epsg=epsg, threshold=threshold, stats=P.loss_stats(mask, FOREST),
               forest_source=forest_source, model_type=model_type,
               valid_pct=100.0 if valid is None else float(100 * valid.mean()))
    if HANS is not None:
        tp, fp, fn = counts(mask, HANS)
        out["vs_hansen"] = dict(**prf_iou(tp, fp, fn), **{"tolerant_" + k: v for k, v in tolerant_prf(*tolerant_counts(mask, HANS)).items()},
                                hansen_loss_ha=float(HANS.sum() * C.RES ** 2 / 1e4))
    return out


def _fetch_swir_if_loss(mask, sc1, sc2, bbox, transform, H, W, epsg):
    """Fetch 20m SWIR bands (B11, B12) for burn/built-up categorization only when loss pixels exist."""
    if not mask.any():
        return None, None
    from concurrent.futures import ThreadPoolExecutor
    g = dict(transform=transform, width=W, height=H, epsg=epsg)
    try:
        with ThreadPoolExecutor(2) as ex:
            f1 = ex.submit(O.composite_swir, O.pick(sc1, bbox, n=12), g)
            f2 = ex.submit(O.composite_swir, O.pick(sc2, bbox, n=12), g)
            return f1.result(), f2.result()
    except Exception:
        return None, None


def run_pipeline(bbox, win1, win2, ckpt, threshold=None, min_ha=C.MIN_LOSS_HA, use_forest=True, with_hansen=False,
                 max_cloud=C.MAX_CLOUD, progress=None, device=None, workers=6, include_raw=False):
    """bbox=(lon0,lat0,lon1,lat1); win1/win2=('YYYY-MM-DD','YYYY-MM-DD'). Uses only public open data."""
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from model import load_checkpoint, predict_prob_and_attention, pick_device
    device = pick_device(device)
    model, stats, thr = load_checkpoint(ckpt, device)
    model_type = "Attention-Based Siamese U-Net" if getattr(model, "use_attention", False) else "Baseline Siamese U-Net"
    threshold = thr if threshold is None else threshold
    epsg, origins, info = geo.make_grid(bbox)
    if len(origins) > C.MAX_TILES:
        raise ValueError(f"Area needs {len(origins)} tiles (max {C.MAX_TILES}, about 25 x 25 km). Select a smaller area.")
    m = 0.03   # search a little beyond the box: edge tiles reach outside it
    wide = (bbox[0] - m, bbox[1] - m, bbox[2] + m, bbox[3] + m)
    sc1, sc2 = O.search_scenes(wide, *win1, max_cloud=max_cloud), O.search_scenes(wide, *win2, max_cloud=max_cloud)
    if not sc1 or not sc2:
        raise RuntimeError(f"No Sentinel-2 scenes found with < {max_cloud}% cloud for "
                           f"{'the first' if not sc1 else 'the second'} date window. Widen the window or raise the cloud limit.")
    scenes_t1 = O.summarize_scene_dates(sc1, bbox) if include_raw else []
    scenes_t2 = O.summarize_scene_dates(sc2, bbox) if include_raw else []
    if len(origins) <= 16:
        T1, T2, RAW1, RAW2, CMASK1, CMASK2, RDATE1, RDATE2, PROB, ATTN, FOREST, HANS, VALID, src = _run_mosaic_fast(
            origins, info, epsg, sc1, sc2, model, stats, device, with_hansen, include_raw, progress)
        out = _finish(T1, T2, PROB, FOREST, HANS, threshold, min_ha, use_forest, geo.mosaic_transform(info), epsg,
                      VALID, src, RAW1, RAW2, CMASK1, CMASK2, RDATE1, RDATE2, scenes_t1, scenes_t2,
                      attn=ATTN, model_type=model_type)
        H_m, W_m = out["mask"].shape
        out["swir_t1"], out["swir_t2"] = _fetch_swir_if_loss(out["mask"], sc1, sc2, bbox, out["transform"], H_m, W_m, epsg)
        return out
    H, W = geo.mosaic_shape(info)
    T1, T2 = np.zeros((4, H, W), "float32"), np.zeros((4, H, W), "float32")
    PROB, FOREST = np.zeros((H, W), "float32"), np.zeros((H, W), bool)
    ATTN = None
    HANS = np.zeros((H, W), bool) if with_hansen else None
    VALID, srcs = np.zeros((H, W), bool), set()
    fetch = lambda o: (o, _tile(o[0], o[1], epsg, sc1, sc2, with_hansen, include_raw=False))
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(origins), workers * 2):           # bounded look-ahead keeps memory small
            for (x0, y0), (t1, t2, _, _, forest, hans, src) in ex.map(fetch, origins[i:i + workers * 2]):
                prob, attn = predict_prob_and_attention(model, stats, t1, t2, device)
                valid = (t1.sum(0) > 0) & (t2.sum(0) > 0)
                pairs = [(T1, t1), (T2, t2), (PROB, prob), (FOREST, forest), (VALID, valid)]
                if attn is not None:
                    if ATTN is None:
                        ATTN = np.zeros((H, W), "float32")
                    pairs.append((ATTN, attn))
                for arr, s in pairs:
                    geo.place(arr, s[..., PADSL, PADSL], x0, y0, info)
                if with_hansen:
                    geo.place(HANS, hans[PADSL, PADSL], x0, y0, info)
                srcs.add(src)
                done += 1
                if progress:
                    progress(done, len(origins))
    RAW1, RAW2, CMASK1, CMASK2, RDATE1, RDATE2 = None, None, None, None, "", ""
    if include_raw:
        mosaic_g = dict(transform=geo.mosaic_transform(info), width=W, height=H, epsg=epsg)
        d1, d2 = {}, {}
        with ThreadPoolExecutor(2) as ex:
            fr1 = ex.submit(O.mosaic_raw, sc1, bbox, mosaic_g, T1, d1)
            fr2 = ex.submit(O.mosaic_raw, sc2, bbox, mosaic_g, T2, d2)
            RAW1, RAW2 = fr1.result(), fr2.result()
        CMASK1, CMASK2 = d1.get("cloud_mask"), d2.get("cloud_mask")
        RDATE1, RDATE2 = d1.get("raw_date", ""), d2.get("raw_date", "")
    out = _finish(T1, T2, PROB, FOREST, HANS, threshold, min_ha, use_forest, geo.mosaic_transform(info), epsg,
                  VALID, "; ".join(sorted(srcs)), RAW1, RAW2, CMASK1, CMASK2, RDATE1, RDATE2, scenes_t1, scenes_t2,
                  attn=ATTN, model_type=model_type)
    out["swir_t1"], out["swir_t2"] = _fetch_swir_if_loss(out["mask"], sc1, sc2, bbox, out["transform"], H, W, epsg)
    return out


def run_demo(ckpt=None, threshold=None, size=512, seed=7, min_ha=C.MIN_LOSS_HA):
    """Offline demo on synthetic data (no Earth Engine). Uses the checkpoint if given, else the NDVI baseline."""
    from synthetic import synthetic_pair, _smooth_noise
    from affine import Affine
    t1, t2, gt = synthetic_pair(seed, size, size, loss_prob=1.0)
    rng = np.random.default_rng(seed + 100)
    c1 = np.clip((_smooth_noise(rng, size, size, cell=48) - 0.55) / 0.25, 0, 1)[None]
    c2 = np.clip((_smooth_noise(rng, size, size, cell=48) - 0.52) / 0.25, 0, 1)[None]
    raw_t1 = (t1 * (1 - c1) + 0.75 * c1).clip(0, 1).astype("float32")
    raw_t2 = (t2 * (1 - c2) + 0.75 * c2).clip(0, 1).astype("float32")
    if ckpt:
        from model import load_checkpoint, predict_prob_and_attention
        model, stats, thr = load_checkpoint(ckpt, "cpu")
        prob, attn = predict_prob_and_attention(model, stats, t1, t2, "cpu")
        threshold = thr if threshold is None else threshold
        model_type = "Attention-Based Siamese U-Net" if getattr(model, "use_attention", False) else "Baseline Siamese U-Net"
    else:
        prob, attn, threshold, model_type = ndvi_baseline(t1, t2), None, (0.5 if threshold is None else threshold), "NDVI Baseline"
    forest = np.ones((size, size), bool)
    return _finish(t1, t2, prob, forest, gt.astype(bool), threshold, min_ha, True,
                   Affine(10, 0, 500000, 0, -10, 1000000), 32643, raw_t1=raw_t1, raw_t2=raw_t2,
                   cloud_mask_t1=(c1[0] > 0.15), cloud_mask_t2=(c2[0] > 0.15), attn=attn, model_type=model_type)


def write_geotiff(path_or_none, arr, transform, epsg, dtype="uint8"):
    import rasterio
    from rasterio.io import MemoryFile
    arr = arr[None] if arr.ndim == 2 else arr
    prof = dict(driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0], dtype=dtype,
                crs=f"EPSG:{epsg}", transform=transform, compress="lzw")
    if path_or_none:
        with rasterio.open(path_or_none, "w", **prof) as ds:
            ds.write(arr.astype(dtype))
        return None
    with MemoryFile() as mf:
        with mf.open(**prof) as ds:
            ds.write(arr.astype(dtype))
        return mf.read()
