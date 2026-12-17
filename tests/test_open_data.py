"""Runs the real open-data code paths against LOCAL fake files (no internet needed)."""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pytest
import rasterio
from affine import Affine
from pyproj import Transformer
import config as C, geo, open_data as O

BBOX = (-63.30, -10.20, -63.25, -10.15)
REFL = (0.04, 0.06, 0.03, 0.35)


def _write(path, arr, transform, crs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype=arr.dtype, crs=crs, transform=transform) as ds:
        ds.write(arr, 1)


def make_scene(tmp, name, epsg, extent, baseline="04.00", cloud_block=None, with_meta=True, cc=10.0):
    xmin, ymin, xmax, ymax = extent
    w, h = int((xmax - xmin) / 10), int((ymax - ymin) / 10)
    tr = Affine(10, 0, xmin, 0, -10, ymax)
    off = -0.1 if float(baseline) >= 4 else 0.0
    scl = np.full((h, w), 4, "uint8")
    if cloud_block:
        r0, r1, c0, c1 = cloud_block
        scl[r0:r1, c0:c1] = 9
    assets = {}
    for key, r in zip(O.BANDS, REFL):
        dn = np.full((h, w), round((r - off) / 1e-4), "uint16")
        if cloud_block:
            dn[r0:r1, c0:c1] = 8000
        p = tmp / f"{name}_{key}.tif"
        _write(p, dn, tr, f"EPSG:{epsg}")
        assets[key] = {"href": str(p)}
        if with_meta:
            assets[key]["raster:bands"] = [{"scale": 1e-4, "offset": off}]
    p = tmp / f"{name}_scl.tif"
    _write(p, scl, tr, f"EPSG:{epsg}")
    assets["scl"] = {"href": str(p)}
    t = Transformer.from_crs(epsg, 4326, always_xy=True)
    (lo0, la0), (lo1, la1) = t.transform(xmin, ymin), t.transform(xmax, ymax)
    return {"id": name, "bbox": [min(lo0, lo1), min(la0, la1), max(lo0, lo1), max(la0, la1)],
            "properties": {"eo:cloud_cover": cc, "s2:processing_baseline": baseline}, "assets": assets}


def extent_for(origins, margin=1500):
    xs, ys = [o[0] for o in origins], [o[1] for o in origins]
    return (min(xs) - margin, min(ys) - margin, max(xs) + C.PATCH * C.RES + margin, max(ys) + C.PATCH * C.RES + margin)


@pytest.fixture
def world(tmp_path, monkeypatch):
    epsg, origins, info = geo.make_grid(BBOX)
    ext = extent_for(origins)
    scenes = [make_scene(tmp_path, "A", epsg, ext, "04.00", cc=5),
              make_scene(tmp_path, "B", epsg, ext, "02.12", cloud_block=(100, 400, 100, 400), with_meta=False, cc=20),
              make_scene(tmp_path, "C", epsg, ext, "04.00", cc=30)]
    # Hansen + WorldCover fake files (only a small area is covered; outside reads as 0)
    lon_c = np.mean([BBOX[0], BBOX[2]])
    t = Affine(0.00025, 0, -63.40, 0, -0.00025, -10.05)
    n = 1000
    cols = -63.40 + 0.00025 * (np.arange(n) + 0.5)
    ly = np.where(cols[None, :] < lon_c, 22, 0).astype("uint8").repeat(n, 0)
    v = C.HANSEN_VERSION
    _write(tmp_path / f"GFC-{v}" / f"Hansen_GFC-{v}_lossyear_10S_070W.tif", ly, t, "EPSG:4326")
    _write(tmp_path / f"GFC-{v}" / f"Hansen_GFC-{v}_treecover2000_10S_070W.tif", np.full((n, n), 80, "uint8"), t, "EPSG:4326")
    _write(tmp_path / "ESA_WorldCover_10m_2020_v100_S12W066_Map.tif", np.full((n, n), 10, "uint8"), t, "EPSG:4326")
    monkeypatch.setattr(C, "HANSEN_BASE", str(tmp_path))
    monkeypatch.setattr(C, "WORLDCOVER_BASE", str(tmp_path))
    return dict(epsg=epsg, origins=origins, info=info, scenes=scenes, lon_c=lon_c, tmp=tmp_path)


def test_tile_names_and_urls():
    assert O.hansen_tiles((-63.3, -10.2, -63.25, -10.15)) == [(-10, -70)]
    assert O.hansen_url("lossyear", -10, -70).endswith("GFC-2023-v1.11/Hansen_GFC-2023-v1.11_lossyear_10S_070W.tif")
    assert O.hansen_url("treecover2000", 10, 80).endswith("treecover2000_10N_080E.tif")
    assert O.worldcover_url(-12, -66).endswith("v100_S12W066_Map.tif")
    assert O.worldcover_url(3, 6).endswith("v100_N03E006_Map.tif")


def test_scale_offset_uses_metadata_or_processing_baseline():
    it = {"assets": {"red": {"raster:bands": [{"scale": 1e-4, "offset": -0.1}]}}, "properties": {}}
    assert O._scale_offset(it, "red") == (1e-4, -0.1)
    applied = {"assets": {"red": {"raster:bands": [{"scale": 1e-4, "offset": -0.1}]}},
               "properties": {"s2:processing_baseline": "05.09", "earthsearch:boa_offset_applied": True}}
    assert O._scale_offset(applied, "red") == (1e-4, 0.0)
    old = {"assets": {"red": {}}, "properties": {"s2:processing_baseline": "02.12"}}
    new = {"assets": {"red": {}}, "properties": {"s2:processing_baseline": "05.10"}}
    assert O._scale_offset(old, "red")[1] == 0.0 and O._scale_offset(new, "red")[1] == -0.1


def test_composite_removes_cloud_and_applies_baseline_offsets(world):
    x0, y0 = world["origins"][0]
    g = O.tile_grid(x0, y0, world["epsg"])
    comp = O.composite(world["scenes"], g)
    assert comp.shape == (4, 256, 256)
    for b, r in enumerate(REFL):                      # 2020-style (offset 0) and 2023-style (-0.1) scenes agree
        assert np.allclose(comp[b], r, atol=2e-3), (b, comp[b].min(), comp[b].max())
    found = False                                      # the cloudy scene ALONE: cloud pixels must become "no data", not bright
    for (x, y) in world["origins"]:
        c1 = O.composite([world["scenes"][1]], O.tile_grid(x, y, world["epsg"]))
        if (c1.sum(0) == 0).any():
            found = True
            assert c1.max() < 0.5                      # cloud DN (8000 -> 0.8) never leaks in
            assert np.allclose(c1[3][c1.sum(0) > 0], 0.35, atol=2e-3)   # old-baseline scene (offset 0) read correctly
            break
    assert found, "test fixture cloud block did not intersect any tile"


def test_search_scenes_paging_and_sorting(monkeypatch):
    calls = []

    def fake(url, body=None):
        calls.append((url, body))
        if len(calls) == 1:
            return {"features": [{"id": "a", "properties": {"eo:cloud_cover": 40}}, {"id": "b", "properties": {"eo:cloud_cover": 5}}],
                    "links": [{"rel": "next", "href": url, "body": {"page": 2}, "merge": True}]}
        return {"features": [{"id": "c", "properties": {"eo:cloud_cover": 20}}], "links": []}
    monkeypatch.setattr(O, "_http_json", fake)
    items = O.search_scenes(BBOX, "2023-06-01", "2023-09-15")
    assert [i["id"] for i in items] == ["b", "c", "a"]
    assert calls[0][1]["collections"] == ["sentinel-2-l2a"] and calls[1][1]["page"] == 2 and "bbox" in calls[1][1]

    get_calls = []

    def fake_get(url, body=None):
        get_calls.append((url, body))
        if len(get_calls) == 1:
            return {"features": [{"id": "x", "properties": {"eo:cloud_cover": 10}}],
                    "links": [{"rel": "next", "href": "https://example.test/next?tok=1", "method": "GET"}]}
        return {"features": [{"id": "y", "properties": {"eo:cloud_cover": 5}}], "links": []}
    monkeypatch.setattr(O, "_http_json", fake_get)
    items2 = O.search_scenes(BBOX, "2023-06-01", "2023-09-15")
    assert [i["id"] for i in items2] == ["y", "x"]
    assert get_calls[1] == ("https://example.test/next?tok=1", None)


def test_ssl_context_fallback_when_default_cafile_missing(monkeypatch):
    import ssl
    monkeypatch.setattr(ssl, "get_default_verify_paths",
                        lambda: ssl.DefaultVerifyPaths(None, None, "SSL_CERT_FILE", "", "SSL_CERT_DIR", ""))
    ctx = O._ssl_context()
    assert isinstance(ctx, ssl.SSLContext)


def test_hansen_and_forest_masks(world):
    t = Transformer.from_crs(world["epsg"], 4326, always_xy=True)
    straddling = [(x, y) for x, y in world["origins"]
                  if t.transform(x, y)[0] < world["lon_c"] < t.transform(x + 2560, y)[0]]
    assert straddling, "fixture boundary does not fall inside any tile"
    x0, y0 = straddling[0]
    g = O.tile_grid(x0, y0, world["epsg"])
    ll = geo.tile_lonlat(x0, y0, world["epsg"])
    m = O.hansen_mask(ll, g)
    assert m[:, :20].mean() > 0.9 and m[:, -20:].mean() < 0.1     # west of the boundary = loss, east = none
    forest, src = O.forest_mask(ll, g)
    assert forest.mean() > 0.9 and src.startswith("ESA")
    # tree-cover threshold: pixels with <= 30 % cover in 2000 must not count as forest loss
    tc = world["tmp"] / f"GFC-{C.HANSEN_VERSION}" / f"Hansen_GFC-{C.HANSEN_VERSION}_treecover2000_10S_070W.tif"
    with rasterio.open(tc, "r+") as ds:
        ds.write(np.full((ds.height, ds.width), 20, "uint8"), 1)
    assert not O.hansen_mask(ll, g).any()


def test_forest_mask_falls_back_to_ndvi(world, monkeypatch):
    monkeypatch.setattr(C, "WORLDCOVER_BASE", str(world["tmp"] / "missing"))
    x0, y0 = world["origins"][0]
    g = O.tile_grid(x0, y0, world["epsg"])
    t1 = np.zeros((4, 256, 256), "float32"); t1[2] = 0.03; t1[3] = 0.35
    f, src = O.forest_mask(geo.tile_lonlat(x0, y0, world["epsg"]), g, t1)
    assert f.all() and src.startswith("NDVI")


def test_export_patch_writes_training_file(world, tmp_path):
    import export_data
    x0, y0 = world["origins"][0]
    out = tmp_path / "out"; out.mkdir()
    res = export_data.export_patch("testregion", {}, x0, y0, world["epsg"], world["scenes"], world["scenes"], out)
    assert res == "ok"
    z = np.load(out / f"testregion_{x0}_{y0}.npz")
    assert z["t1"].shape == (4, 256, 256) and z["mask"].dtype == np.uint8 and np.allclose(z["t1"][3], 0.35, atol=2e-3)
    assert export_data.export_patch("testregion", {}, x0, y0, world["epsg"], world["scenes"], world["scenes"], out) == "exists"


def test_full_pipeline_end_to_end_on_local_files(world, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from model import SiameseUNet
    import pipeline
    ck = tmp_path / "ck.pt"
    torch.save(dict(model=SiameseUNet(base=8).state_dict(), stats=dict(mean=[0.1] * 4, std=[0.1] * 4), threshold=0.5, base=8), ck)
    monkeypatch.setattr(O, "search_scenes", lambda *a, **k: world["scenes"])
    seen = []
    r = pipeline.run_pipeline(BBOX, ("2020-06-01", "2020-09-15"), ("2023-06-01", "2023-09-15"), str(ck),
                              with_hansen=True, workers=2, progress=lambda i, n: seen.append((i, n)))
    H, W = geo.mosaic_shape(world["info"])
    assert r["t1"].shape == (4, H, W) and r["mask"].shape == (H, W) and r["hansen"].shape == (H, W)
    assert r["valid_pct"] == 100.0 and r["forest_source"] == "ESA WorldCover 2020"
    assert seen[-1][0] == seen[-1][1] == len(world["origins"])
    assert {"loss_ha", "forest_t1_ha", "loss_pct_of_forest"} <= set(r["stats"]) and "f1" in r["vs_hansen"]
    assert r["hansen"].any()                              # the half-loss fake Hansen file was read through the whole chain


def test_composite_skips_failed_scene_and_raises_if_all_fail(world, monkeypatch):
    from rasterio.errors import RasterioIOError
    x0, y0 = world["origins"][0]
    g = O.tile_grid(x0, y0, world["epsg"])
    bad = {"id": "BAD", "properties": {}, "assets": {k: {"href": "missing_bad.tif"} for k in ("scl", *O.BANDS)}}
    comp = O.composite([bad, world["scenes"][0]], g)
    assert np.allclose(comp[3], REFL[3], atol=2e-3)
    with pytest.raises(RasterioIOError):
        O.composite([bad], g)

    calls = {"n": 0}
    real_open = rasterio.open

    def flaky_open(href, *a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RasterioIOError("Read failed. See previous exception for details.")
        return real_open(world["scenes"][0]["assets"]["scl"]["href"], *a, **kw)

    monkeypatch.setattr(rasterio, "open", flaky_open)
    monkeypatch.setattr(O.time, "sleep", lambda *_: None)
    arr = O.read_on_grid("https://example.test/scl.tif", g, retries=2)
    assert calls["n"] == 2 and arr.shape == (256, 256)


def test_composite_return_raw_and_pipeline_include_raw(world, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from model import SiameseUNet
    import pipeline
    # Ensure at least one tile intersects the cloud block in scenes[1]
    found_cloudy = False
    for x0, y0 in world["origins"]:
        med, raw = O.composite(world["scenes"], O.tile_grid(x0, y0, world["epsg"]), return_raw=True)
        assert med.shape == raw.shape == (4, 256, 256)
        if raw.max() > 0.6 and med.max() < 0.5:
            found_cloudy = True
            break
    assert found_cloudy, "raw scene should retain cloud pixels removed in median composite"

    ck = tmp_path / "ck.pt"
    torch.save(dict(model=SiameseUNet(base=8).state_dict(), stats=dict(mean=[0.1] * 4, std=[0.1] * 4), threshold=0.5, base=8), ck)
    monkeypatch.setattr(O, "search_scenes", lambda *a, **k: world["scenes"])
    r = pipeline.run_pipeline(BBOX, ("2020-06-01", "2020-09-15"), ("2023-06-01", "2023-09-15"), str(ck),
                              workers=2, include_raw=True)
    H, W = geo.mosaic_shape(world["info"])
    assert r["raw_t1"].shape == (4, H, W) and r["raw_t2"].shape == (4, H, W)
    assert r["raw_t1"].max() > 0.6 and r["t1"].max() < 0.5
    assert r["cloud_mask_t1"].shape == (H, W) and r["cloud_mask_t1"].any()
    assert len(r["scenes_t1"]) >= 1 and len(r["scenes_t2"]) >= 1

    demo = pipeline.run_demo(size=128)
    assert demo["raw_t1"].shape == (4, 128, 128) and demo["raw_t2"].shape == (4, 128, 128)
    assert demo["cloud_mask_t1"].shape == (128, 128) and demo["cloud_mask_t1"].any()


def test_pick_filters_by_exact_geometry_polygon():
    # Diagonal half-swath polygon inside a wider bbox: tile at top-left should be excluded
    half_swath = {
        "id": "PARTIAL",
        "bbox": [72.0, 18.0, 73.2, 19.2],
        "geometry": {"type": "Polygon", "coordinates": [[[72.0, 18.0], [72.5, 18.0], [72.5, 19.2], [72.0, 19.2], [72.0, 18.0]]]},
    }
    full = {
        "id": "FULL",
        "bbox": [72.9, 18.8, 73.5, 19.2],
        "geometry": {"type": "Polygon", "coordinates": [[[72.9, 18.8], [73.5, 18.8], [73.5, 19.2], [72.9, 19.2], [72.9, 18.8]]]},
    }
    picked = O.pick([half_swath, full], (73.07, 18.95, 73.10, 18.98), n=5)
    assert [it["id"] for it in picked] == ["FULL"]

    # When one MGRS granule only clips a corner and another covers 100%, full coverage comes first
    sliver = {
        "id": "S2A_43QBA_20200101_0_L2A",
        "properties": {"eo:cloud_cover": 0.0},
        "bbox": [72.0, 18.0, 73.075, 18.955],
        "geometry": {"type": "Polygon", "coordinates": [[[72.0, 18.0], [73.075, 18.0], [73.075, 18.955], [72.0, 18.955], [72.0, 18.0]]]},
    }
    full_b = {
        "id": "S2A_43QBB_20200102_0_L2A",
        "properties": {"eo:cloud_cover": 0.5},
        "bbox": [73.0, 18.8, 73.5, 19.2],
        "geometry": {"type": "Polygon", "coordinates": [[[73.0, 18.8], [73.5, 18.8], [73.5, 19.2], [73.0, 19.2], [73.0, 18.8]]]},
    }
    full_b2 = {
        "id": "S2A_43QBB_20200112_0_L2A",
        "properties": {"eo:cloud_cover": 1.0},
        "bbox": [73.0, 18.8, 73.5, 19.2],
        "geometry": {"type": "Polygon", "coordinates": [[[73.0, 18.8], [73.5, 18.8], [73.5, 19.2], [73.0, 19.2], [73.0, 18.8]]]},
    }
    picked2 = O.pick([sliver, full_b, full_b2], (73.07, 18.95, 73.10, 18.98), n=3)
    assert [it["id"] for it in picked2[:2]] == ["S2A_43QBB_20200102_0_L2A", "S2A_43QBB_20200112_0_L2A"]


def test_mosaic_raw_builds_full_grid_without_seams(world):
    H, W = geo.mosaic_shape(world["info"])
    g = dict(transform=geo.mosaic_transform(world["info"]), width=W, height=H, epsg=world["epsg"])
    fallback = np.zeros((4, H, W), "float32")
    raw = O.mosaic_raw(world["scenes"], BBOX, g, fallback)
    assert raw.shape == (4, H, W) and raw.max() > 0.6


def test_summarize_and_preview_scene(world):
    H, W = geo.mosaic_shape(world["info"])
    g = dict(transform=geo.mosaic_transform(world["info"]), width=W, height=H, epsg=world["epsg"])
    # Clone two scenes with explicit datetimes (one clear, one cloudy)
    clear_it = {**world["scenes"][0], "id": "s0", "properties": {**world["scenes"][0].get("properties", {}), "datetime": "2020-01-10T05:00:00Z", "eo:cloud_cover": 0.0}}
    cloudy_it = {**world["scenes"][1], "id": "s1", "properties": {**world["scenes"][1].get("properties", {}), "datetime": "2020-02-14T05:00:00Z", "eo:cloud_cover": 22.0}}
    dates = O.summarize_scene_dates([cloudy_it, clear_it], BBOX)
    assert [d["date"] for d in dates] == ["2020-01-10", "2020-02-14"]
    assert dates[0]["cloud_pct"] == 0.0 and dates[1]["cloud_pct"] == 22.0
    raw_c, cmask_c = O.preview_scene(dates[1]["items"], g, np.zeros((4, H, W), "float32"))
    assert raw_c.shape == (4, H, W) and cmask_c.shape == (H, W) and cmask_c.any()
