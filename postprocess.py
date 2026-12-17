import numpy as np
from scipy.ndimage import label
import config as C


def clean_mask(prob, threshold, forest=None, min_ha=C.MIN_LOSS_HA, res=C.RES):
    """Threshold -> keep forest pixels only -> drop blobs smaller than the minimum mapping unit."""
    m = prob >= threshold
    if forest is not None:
        m &= forest.astype(bool)
    min_px = int(np.ceil(min_ha * 10000 / (res * res)))
    lab, n = label(m)
    if n:
        sizes = np.bincount(lab.ravel())
        keep = sizes >= min_px
        keep[0] = False
        m = keep[lab]
    return m


def loss_stats(mask, forest=None, res=C.RES):
    ha = res * res / 10000.0
    out = {"loss_ha": float(mask.sum() * ha)}
    if forest is not None:
        f = float(forest.astype(bool).sum() * ha)
        out["forest_t1_ha"] = f
        out["loss_pct_of_forest"] = 100.0 * out["loss_ha"] / f if f > 0 else 0.0
    return out


def to_geojson(mask, transform, epsg):
    """Vectorise the loss mask to a lon/lat GeoJSON FeatureCollection."""
    from rasterio.features import shapes
    from pyproj import Transformer
    tr = Transformer.from_crs(epsg, 4326, always_xy=True)

    def conv(ring):
        xs, ys = zip(*ring)
        lo, la = tr.transform(xs, ys)
        return [[float(a), float(b)] for a, b in zip(lo, la)]

    feats = []
    for geom, val in shapes(mask.astype("uint8"), mask=mask.astype(bool), transform=transform):
        if val == 1:
            feats.append({"type": "Feature", "properties": {},
                          "geometry": {"type": "Polygon", "coordinates": [conv(r) for r in geom["coordinates"]]}})
    return {"type": "FeatureCollection", "features": feats}
