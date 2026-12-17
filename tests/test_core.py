"""Offline tests (no torch / Earth Engine needed):  python -m pytest tests -q"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import config as C, geo, metrics, postprocess as P
from synthetic import synthetic_pair, make_synthetic_dataset


def test_grid_is_aligned_and_covers_bbox():
    bbox = (-63.3, -10.2, -62.8, -9.7)
    epsg, origins, info = geo.make_grid(bbox)
    assert epsg == 32720  # UTM 20S
    assert all(x % geo.TILE_M == 0 and y % geo.TILE_M == 0 for x, y in origins)
    assert len(origins) == info[2] * info[3] > 100
    g = geo.grid_for(*origins[0], epsg, pad=C.PAD)
    assert g["dimensions"]["width"] == 288 and 288 % 16 == 0
    assert g["affineTransform"]["translateX"] == origins[0][0] - C.PAD * C.RES


def test_mosaic_places_tiles_north_up():
    epsg, origins, info = geo.make_grid((101.5, 0.3, 101.6, 0.4))
    H, W = geo.mosaic_shape(info)
    m = np.zeros((H, W), "int32")
    for k, (x, y) in enumerate(origins, 1):
        geo.place(m, np.full((C.PATCH, C.PATCH), k), x, y, info)
    assert (m > 0).all() and len(np.unique(m)) == len(origins)
    top = max(y for _, y in origins)
    k_top = [k for k, (x, y) in enumerate(origins, 1) if y == top][0]
    assert m[0, :C.PATCH * info[2]].max() >= k_top
    t = geo.mosaic_transform(info)
    assert t.a == 10 and t.e == -10


def test_synthetic_and_baseline_detects_loss():
    from pipeline import ndvi_baseline
    t1, t2, gt = synthetic_pair(3, loss_prob=1.0)
    assert t1.shape == (4, 256, 256) and gt.sum() > 0
    pred = P.clean_mask(ndvi_baseline(t1, t2), 0.5, min_ha=0.1)
    f1 = metrics.prf_iou(*metrics.counts(pred, gt))["f1"]
    assert f1 > 0.8, f1


def test_metrics_and_tolerance():
    gt = np.zeros((20, 20), bool); gt[5:10, 5:10] = True
    pred = np.roll(gt, 1, axis=1)
    strict = metrics.prf_iou(*metrics.counts(pred, gt))["f1"]
    tol = metrics.tolerant_prf(*metrics.tolerant_counts(pred, gt, 1))["f1"]
    assert tol == 1.0 and strict < 1.0


def test_postprocess_min_mapping_unit_and_stats():
    prob = np.zeros((100, 100), "float32")
    prob[10:20, 10:20] = 0.9      # 100 px = 1 ha
    prob[50:53, 50:53] = 0.9      # 9 px  = 0.09 ha -> removed at 0.5 ha MMU
    forest = np.ones((100, 100), bool)
    m = P.clean_mask(prob, 0.5, forest, min_ha=0.5)
    assert m.sum() == 100
    s = P.loss_stats(m, forest)
    assert abs(s["loss_ha"] - 1.0) < 1e-9 and abs(s["forest_t1_ha"] - 100.0) < 1e-9
    forest[10:20, 10:20] = False
    assert P.clean_mask(prob, 0.5, forest, min_ha=0.5).sum() == 0


def test_geotiff_and_geojson_roundtrip():
    from pipeline import write_geotiff
    from affine import Affine
    m = np.zeros((64, 64), bool); m[10:30, 10:30] = True
    tr = Affine(10, 0, 500000, 0, -10, 1000000)
    raw = write_geotiff(None, m, tr, 32643)
    from rasterio.io import MemoryFile
    with MemoryFile(raw) as mf, mf.open() as ds:
        assert ds.read(1).sum() == 400 and ds.crs.to_epsg() == 32643
    gj = P.to_geojson(m, tr, 32643)
    assert len(gj["features"]) == 1
    lon, lat = gj["features"][0]["geometry"]["coordinates"][0][0]
    assert 70 < lon < 80 and 8 < lat < 11


def test_synthetic_dataset_files(tmp_path):
    d = make_synthetic_dataset(tmp_path, 4, 2, 2)
    f = next((d / "train").glob("*.npz"))
    z = np.load(f)
    assert z["t1"].shape == (4, 256, 256) and z["mask"].dtype == np.uint8


def test_bbox_from_center_and_geocode(monkeypatch):
    b = geo.bbox_from_center(73.05, 19.06, km=15.0)
    _, origins, _ = geo.make_grid(b)
    assert 1 <= len(origins) <= C.MAX_TILES
    import io, json, urllib.request

    class FakeResp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): pass

    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: FakeResp(json.dumps([{"lat": "19.033", "lon": "73.029", "display_name": "Navi Mumbai"}]).encode()))
    box, name, lat, lon = geo.geocode_place("Navi Mumbai", km=15.0)
    assert name == "Navi Mumbai" and abs(lat - 19.033) < 1e-4 and box[0] < lon < box[2]
