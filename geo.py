"""Grid maths (no Earth Engine needed, so it can be unit-tested offline)."""
import math
import numpy as np
from pyproj import Transformer
import config as C

TILE_M = C.PATCH * C.RES  # 2560 m


def utm_epsg(lon, lat):
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def make_grid(bbox, tile_m=TILE_M):
    """Aligned tile origins (lower-left, UTM metres) covering a lon/lat bbox."""
    lon0, lat0, lon1, lat1 = bbox
    epsg = utm_epsg((lon0 + lon1) / 2, (lat0 + lat1) / 2)
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    xa, ya = tr.transform(lon0, lat0)
    xb, yb = tr.transform(lon1, lat1)
    xmin, xmax = sorted((xa, xb))
    ymin, ymax = sorted((ya, yb))
    gx0 = int(math.floor(xmin / tile_m) * tile_m)
    gy0 = int(math.floor(ymin / tile_m) * tile_m)
    xs = np.arange(gx0, xmax, tile_m)
    ys = np.arange(gy0, ymax, tile_m)
    origins = [(int(x), int(y)) for y in ys for x in xs]
    return epsg, origins, (gx0, gy0, len(xs), len(ys))


def grid_for(x0, y0, epsg, size=C.PATCH, pad=0, res=C.RES):
    """Earth Engine `computePixels` grid for the tile whose lower-left corner is (x0, y0)."""
    w = size + 2 * pad
    return {
        "dimensions": {"width": w, "height": w},
        "affineTransform": {"scaleX": res, "shearX": 0, "translateX": x0 - pad * res,
                            "shearY": 0, "scaleY": -res, "translateY": y0 + size * res + pad * res},
        "crsCode": f"EPSG:{epsg}",
    }


def tile_lonlat(x0, y0, epsg, pad=0, size=C.PATCH, res=C.RES):
    """(lon_min, lat_min, lon_max, lat_max) of a tile (with padding) for collection filtering."""
    tr = Transformer.from_crs(epsg, 4326, always_xy=True)
    a = tr.transform(x0 - pad * res, y0 - pad * res)
    b = tr.transform(x0 + (size + pad) * res, y0 + (size + pad) * res)
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))


def mosaic_shape(grid_info, size=C.PATCH):
    _, _, nx, ny = grid_info
    return ny * size, nx * size


def place(mosaic, tile, x0, y0, grid_info, size=C.PATCH):
    """Write a (…, size, size) core tile into the mosaic (north at the top)."""
    gx0, gy0, nx, ny = grid_info
    ix = (x0 - gx0) // TILE_M
    iy = (y0 - gy0) // TILE_M
    r = (ny - 1 - iy) * size
    c = ix * size
    mosaic[..., r:r + size, c:c + size] = tile


def mosaic_transform(grid_info, res=C.RES, size=C.PATCH):
    from affine import Affine
    gx0, gy0, nx, ny = grid_info
    return Affine(res, 0, gx0, 0, -res, gy0 + ny * size * res)


def grid_affine(x0, y0, size=C.PATCH, pad=0, res=C.RES):
    """Affine transform + pixel size of the tile (with padding), for rasterio."""
    from affine import Affine
    w = size + 2 * pad
    return Affine(res, 0, x0 - pad * res, 0, -res, y0 + size * res + pad * res), w, w


def bbox_from_center(lon, lat, km=15.0):
    """Return a (lon_min, lat_min, lon_max, lat_max) box of roughly km x km around (lon, lat)."""
    dlat = (km / 2.0) / 111.32
    dlon = (km / 2.0) / max(111.32 * math.cos(math.radians(lat)), 1e-6)
    return (round(lon - dlon, 4), round(lat - dlat, 4), round(lon + dlon, 4), round(lat + dlat, 4))


def geocode_place(query, km=15.0, ssl_context=None):
    """Resolve a place name via OpenStreetMap Nominatim -> (bbox, display_name, lat, lon)."""
    import json, urllib.parse, urllib.request
    url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(
        {"q": query, "format": "json", "limit": 1})
    req = urllib.request.Request(url, headers={"User-Agent": "forest-change-monitor/1.0"})
    with urllib.request.urlopen(req, timeout=15, context=ssl_context) as r:
        hits = json.load(r)
    if not hits:
        raise LookupError(f"Could not find location '{query}'. Try a nearby city or check spelling.")
    h = hits[0]
    lat, lon = float(h["lat"]), float(h["lon"])
    return bbox_from_center(lon, lat, km=km), h.get("display_name", query), lat, lon
