"""Central settings. Edit this file, not the scripts."""
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data"
RAW = DATA / "raw"          # exported patches: RAW/<split>/*.npz
SYNTH = DATA / "synthetic"  # fake data for smoke tests / demo

# ---- Open data (no account, no API key, no Google Earth Engine) --------------
# Sentinel-2 L2A cloud-optimised GeoTIFFs live in a public AWS bucket; the free Earth Search catalogue lists them.
STAC_URL = "https://earth-search.aws.element84.com/v1"
S2_COLLECTION = "sentinel-2-l2a"
MAX_CLOUD = 60            # skip scenes with more than this % cloud cover
MAX_SCENES = 8            # scenes read per tile and date (least cloudy first)
SCL_KEEP = (2, 4, 5, 6, 7)   # Scene Classification: dark/shadow area, vegetation, bare soil, water, unclassified (drops cloud/cloud-shadow/snow)
# Hansen Global Forest Change: plain public files. Change the version to match your dates.
HANSEN_VERSION = "2023-v1.11"
HANSEN_BASE = "https://storage.googleapis.com/earthenginepartners-hansen"
# ESA WorldCover 2020 (class 10 = trees), used to ignore non-forest pixels
WORLDCOVER_BASE = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map"
# Copernicus GLO-30 Digital Elevation Model (30m), public AWS Open Data
DEM_BASE = "https://copernicus-dem-30m.s3.amazonaws.com"

# ---- Imagery ------------------------------------------------------------
S2_BANDS_ALL = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]
S2_USE = ["B2", "B3", "B4", "B8"]                        # bands the Siamese U-Net sees
S2_USE_IDX = [S2_BANDS_ALL.index(b) for b in S2_USE]
S1_BANDS = ["VV", "VH"]
PATCH = 256       # core patch size in pixels
RES = 10          # metres per pixel
PAD = 16          # extra context pixels fetched around each tile at inference (256+32=288, divisible by 16)

# ---- Labels (Hansen lossyear codes: 21 = 2021 ... 23 = 2023) --------------
T1_YEAR, T2_YEAR = 2020, 2023
LOSS_YEARS = (21, 23)
TREECOVER_MIN = 30

# ---- Training regions (EDIT: verify each has real loss in 2021-2023 on the Hansen map) ----
# bbox = (lon_min, lat_min, lon_max, lat_max); season = dry-season window used for BOTH years.
REGIONS = {
    "rondonia":     dict(bbox=(-63.3, -10.2, -62.8, -9.7),  season=("06-01", "09-15"), split="train"),
    "novo_progresso": dict(bbox=(-55.5, -8.0, -55.0, -7.5), season=("06-01", "09-15"), split="train"),
    "riau":         dict(bbox=(101.5, 0.3, 102.0, 0.8),     season=("06-01", "09-30"), split="train"),
    "western_ghats": dict(bbox=(76.9, 10.0, 77.2, 10.3),    season=("01-01", "03-15"), split="train"),
    "kalimantan":   dict(bbox=(111.5, -1.5, 112.0, -1.0),   season=("06-01", "09-30"), split="val"),
    "bolivia":      dict(bbox=(-62.0, -16.0, -61.5, -15.5), season=("06-01", "09-15"), split="test"),
}
MAX_PATCHES_PER_REGION = 300

# ---- Post-processing ----------------------------------------------------
MIN_LOSS_HA = 0.5
MAX_TILES = 100   # ~25 x 25 km per request (each tile reads many remote files, so keep areas modest)
