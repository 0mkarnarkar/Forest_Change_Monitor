"""Offline tests for 3D Terrain Visualization & Numeric Deforestation Metrics."""
import csv
import io
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import rasterio
from affine import Affine
import config as C
from pipeline import run_demo
import terrain as TR


def test_dem_tiles_and_urls():
    assert TR.dem_tiles((73.045, 19.035, 73.070, 19.060)) == [(19, 73)]
    assert TR.dem_url(19, 73).endswith(
        "Copernicus_DSM_COG_10_N19_00_E073_00_DEM/Copernicus_DSM_COG_10_N19_00_E073_00_DEM.tif"
    )
    assert TR.dem_url(-10, -70).endswith(
        "Copernicus_DSM_COG_10_S10_00_W070_00_DEM/Copernicus_DSM_COG_10_S10_00_W070_00_DEM.tif"
    )


def test_fetch_dem_on_local_fake_cog(tmp_path, monkeypatch):
    stem = "Copernicus_DSM_COG_10_N19_00_E073_00_DEM"
    tif_path = tmp_path / stem / f"{stem}.tif"
    tif_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((100, 100), 250.0, "float32")
    tr_ll = Affine(0.01, 0, 73.0, 0, -0.01, 20.0)
    with rasterio.open(tif_path, "w", driver="GTiff", height=100, width=100, count=1,
                       dtype="float32", crs="EPSG:4326", transform=tr_ll) as ds:
        ds.write(arr, 1)

    monkeypatch.setattr(C, "DEM_BASE", str(tmp_path))
    utm_tr = Affine(10, 0, 294000, 0, -10, 2108000)
    dem = TR.fetch_dem((73.045, 19.035, 73.070, 19.060), utm_tr, 64, 64, 32643)
    assert dem.shape == (64, 64)
    assert np.allclose(dem, 250.0, atol=1.0)


def test_analyze_terrain_numeric_metrics_and_exports():
    H, W = 100, 100
    dem = np.linspace(50.0, 350.0, H, dtype="float32")[:, None].repeat(W, axis=1)
    t1 = np.zeros((4, H, W), "float32")
    t1[2], t1[3] = 0.03, 0.36  # high forest NDVI
    t2 = t1.copy()

    forest = np.ones((H, W), bool)
    mask = np.zeros((H, W), bool)
    prob = np.zeros((H, W), "float32")

    # Patch 1: 20x20 = 400 px = 4.00 ha
    mask[10:30, 10:30] = True
    prob[10:30, 10:30] = 0.90
    t2[2, 10:30, 10:30] = 0.16
    t2[3, 10:30, 10:30] = 0.18

    # Patch 2: 10x10 = 100 px = 1.00 ha
    mask[60:70, 60:70] = True
    prob[60:70, 60:70] = 0.80
    t2[2, 60:70, 60:70] = 0.14
    t2[3, 60:70, 60:70] = 0.16

    tr = Affine(10, 0, 500000, 0, -10, 1000000)
    res = TR.analyze_terrain(dem, t1, t2, prob, mask, forest, tr, 32643)

    m = res["metrics"]
    assert m["total_area_ha"] == 100.0
    assert m["forest_t1_ha"] == 100.0
    assert m["loss_ha"] == 5.0
    assert m["forest_retained_ha"] == 95.0
    assert m["loss_pct"] == 5.0
    assert m["patch_count"] == 2
    assert m["largest_patch_ha"] == 4.0 and m["smallest_patch_ha"] == 1.0 and m["mean_patch_ha"] == 2.5
    assert m["mean_conf_pct"] == 88.0 and m["max_conf_pct"] == 90.0
    assert m["ndvi_before_mean"] > m["ndvi_after_mean"] and m["ndvi_drop_mean"] > 0.5
    assert m["elev_min_m"] == 50.0 and m["elev_max_m"] == 350.0

    assert [p["patch_id"] for p in res["patches"]] == ["P-001", "P-002"]
    assert res["patches"][0]["loss_share_pct"] == 80.0

    cells, rad, _, _, min_el = TR.build_3d_cells(dem, prob, mask, forest, tr, 32643, max_grid=40)
    assert len(cells) > 100 and rad >= 12.0 and min_el == 50.0
    assert any(c["status"] == "Detected Forest Loss" for c in cells)
    assert any(c["status"] == "Intact Forest" for c in cells)

    gj = TR.terrain_geojson(mask, res["patches"], tr, 32643)
    assert len(gj["features"]) == 2
    assert {"patch_id", "area_ha", "loss_share_pct", "mean_conf_pct", "ndvi_drop"} <= set(gj["features"][0]["properties"])

    rows = list(csv.DictReader(io.StringIO(TR.patches_to_csv(res["patches"]))))
    assert len(rows) == 2 and rows[0]["patch_id"] == "P-001"

    assert m["area_loss_pct"] == 5.0
    assert m["forest_cover_t1_pct"] == 100.0 and m["forest_cover_t2_pct"] == 95.0

    rep = TR.build_insights_report(
        {"area": "Kharghar <Hills>", "w1": "2020-01-01 to 2020-03-31", "w2": "2023-01-01 to 2023-03-31"},
        m, res["patches"], valid_pct=98.5, forest_source="WorldCover",
        vs_hansen={"hansen_loss_ha": 4.8, "precision": 0.91, "recall": 0.89, "f1": 0.90},
        threshold=0.50,
    )
    assert "5.00%" in rep["headline"]
    assert len(rep["insights"]) >= 5
    assert "Kharghar <Hills>" in rep["markdown"] and "P-001" in rep["markdown"]
    assert "Kharghar &lt;Hills&gt;" in rep["html"] and "5.00%" in rep["html"]


def test_synthetic_dem_and_empty_mask():
    demo_res = run_demo(ckpt=None, size=128)
    dem = TR.synthetic_dem(demo_res["mask"].shape)
    out = TR.analyze_terrain(
        dem, demo_res["t1"], demo_res["t2"], demo_res["prob"], demo_res["mask"],
        demo_res["forest"], demo_res["transform"], demo_res["epsg"]
    )
    assert out["metrics"]["patch_count"] == len(out["patches"]) > 0

    empty_mask = np.zeros_like(demo_res["mask"], bool)
    out_empty = TR.analyze_terrain(
        dem, demo_res["t1"], demo_res["t2"], demo_res["prob"], empty_mask,
        demo_res["forest"], demo_res["transform"], demo_res["epsg"]
    )
    assert out_empty["patches"] == [] and out_empty["metrics"]["loss_ha"] == 0.0


def test_fetch_dem_falls_back_to_http_download(tmp_path, monkeypatch):
    from rasterio.errors import RasterioIOError
    import open_data as O

    stem = "Copernicus_DSM_COG_10_S16_00_W062_00_DEM"
    local_tif = tmp_path / f"{stem}.tif"
    arr = np.full((100, 100), 310.0, "float32")
    tr_ll = Affine(0.01, 0, -62.0, 0, -0.01, -15.0)
    with rasterio.open(local_tif, "w", driver="GTiff", height=100, width=100, count=1,
                       dtype="float32", crs="EPSG:4326", transform=tr_ll) as ds:
        ds.write(arr, 1)

    real_read = O.read_on_grid

    def mock_read(href, g, resampling=None, retries=3):
        if str(href).startswith("https://"):
            raise RasterioIOError("Read failed. See previous exception for details.")
        return real_read(href, g, resampling=resampling, retries=retries)

    monkeypatch.setattr(O, "read_on_grid", mock_read)
    monkeypatch.setattr(TR, "_download_dem_tile", lambda url: str(local_tif))
    utm_tr = Affine(10, 0, 615000, 0, -10, 8240000)
    dem = TR.fetch_dem((-61.90, -15.90, -61.80, -15.80), utm_tr, 64, 64, 32720)
    assert dem.shape == (64, 64) and np.allclose(dem, 310.0, atol=1.0)


def test_cause_categorization_with_swir_terrain_and_shape():
    H, W = 120, 120
    dem = np.full((H, W), 100.0, "float32")
    # Make rows 90..115 very steep (~26 deg) for landslide test
    for r in range(90, 118):
        dem[r, :] = 100.0 + (r - 90) * 5.0

    t1 = np.zeros((4, H, W), "float32")
    t1[1], t1[2], t1[3] = 0.05, 0.03, 0.40  # lush forest baseline
    t2 = t1.copy()
    sw1 = np.zeros((2, H, W), "float32")
    sw1[0], sw1[1] = 0.12, 0.08
    sw2 = sw1.copy()

    mask = np.zeros((H, W), bool)
    prob = np.zeros((H, W), "float32")
    forest = np.ones((H, W), bool)

    # 1. Flooding patch: high NDWI_after (green > nir)
    mask[5:15, 5:15] = True
    prob[5:15, 5:15] = 0.9
    t2[1, 5:15, 5:15], t2[3, 5:15, 5:15] = 0.14, 0.02

    # 2. Wildfire burn scar patch: high dNBR (t1 nir=0.40, sw1 b12=0.08 -> nbr1=0.67; t2 nir=0.08, sw2 b12=0.22 -> nbr2=-0.47 => dnbr=1.14)
    mask[20:32, 20:32] = True
    prob[20:32, 20:32] = 0.9
    t2[2, 20:32, 20:32], t2[3, 20:32, 20:32] = 0.06, 0.08
    sw2[1, 20:32, 20:32] = 0.22

    # 3. Road / linear corridor (2x50 ribbon -> low compactness)
    mask[42:44, 10:60] = True
    prob[42:44, 10:60] = 0.85
    t2[2, 42:44, 10:60], t2[3, 42:44, 10:60] = 0.14, 0.16

    # 4. Urban / mining patch: bright + high NDBI_after > 0.05 & delta > 0.10
    mask[55:65, 55:65] = True
    prob[55:65, 55:65] = 0.88
    t2[:3, 55:65, 55:65] = 0.24
    t2[3, 55:65, 55:65] = 0.12
    sw2[0, 55:65, 55:65] = 0.30

    # 5. Landslide on steep slope (rows 95..105)
    mask[95:105, 80:95] = True
    prob[95:105, 80:95] = 0.87
    t2[2, 95:105, 80:95], t2[3, 95:105, 80:95] = 0.14, 0.16

    tr = Affine(10, 0, 500000, 0, -10, 1000000)
    res = TR.analyze_terrain(dem, t1, t2, prob, mask, forest, tr, 32643, swir_t1=sw1, swir_t2=sw2)
    causes = {p["cause"] for p in res["patches"]}
    assert {
        "Flooding / Water Submergence",
        "Wildfire / Burn Scar",
        "Road / Linear Corridor",
        "Urban / Quarry / Mining",
        "Landslide / Slope Erosion",
    } <= causes
    assert res["metrics"]["swir_used"] is True
    assert len(res["metrics"]["cause_summary"]) >= 5

    cells, *_ = TR.build_3d_cells(dem, prob, mask, forest, tr, 32643, max_grid=60, patches=res["patches"])
    loss_cells = [c for c in cells if c["status"] == "Detected Forest Loss"]
    assert loss_cells and any(c["cause"] == "Wildfire / Burn Scar" for c in loss_cells)
