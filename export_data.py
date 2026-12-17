"""Build the training dataset from open data (no accounts/keys):
   for each region -> aligned patches t1 (4,H,W), t2 (4,H,W) cloud-free composites + Hansen loss mask.

   python export_data.py --max-patches 60        # quick
   python export_data.py                         # full
"""
import argparse, random, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import config as C, geo, open_data as O


def export_patch(region, spec, x0, y0, epsg, sc1, sc2, out_dir):
    path = out_dir / f"{region}_{x0}_{y0}.npz"
    if path.exists():
        return "exists"
    g = O.tile_grid(x0, y0, epsg)
    ll = geo.tile_lonlat(x0, y0, epsg)
    t1 = O.composite(O.pick(sc1, ll), g)
    t2 = O.composite(O.pick(sc2, ll), g)
    if (t1.sum(0) == 0).mean() > 0.05 or (t2.sum(0) == 0).mean() > 0.05:
        return "skipped: not enough cloud-free data"
    mask = O.hansen_mask(ll, g)
    np.savez_compressed(path, t1=t1, t2=t2, mask=mask.astype("uint8"))
    return "ok"


def _count_loss(out_dir, prefix):
    pos = 0
    files = list(out_dir.glob(f"{prefix}_*.npz"))
    for f in files:
        with np.load(f) as d:
            pos += int(d["mask"].any())
    return len(files), pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-patches", type=int, default=C.MAX_PATCHES_PER_REGION)
    ap.add_argument("--regions", nargs="*", default=list(C.REGIONS))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    for region in args.regions:
        spec = C.REGIONS[region]
        s, e = spec["season"]
        w1, w2 = (f"{C.T1_YEAR}-{s}", f"{C.T1_YEAR}-{e}"), (f"{C.T2_YEAR}-{s}", f"{C.T2_YEAR}-{e}")
        try:
            sc1, sc2 = O.search_scenes(spec["bbox"], *w1), O.search_scenes(spec["bbox"], *w2)
        except Exception as ex:
            print(f"{region}: catalogue search failed ({ex}); check your internet connection"); continue
        epsg, origins, _ = geo.make_grid(spec["bbox"])
        random.Random(0).shuffle(origins)
        origins = origins[: args.max_patches]
        out = C.RAW / spec["split"]
        out.mkdir(parents=True, exist_ok=True)
        print(f"{region}: {len(sc1)} scenes ({C.T1_YEAR}), {len(sc2)} scenes ({C.T2_YEAR}); {len(origins)} patches -> {out}", flush=True)
        if not sc1 or not sc2:
            print("  no scenes found for one of the dates; skipping region"); continue

        def work(o):
            try:
                return export_patch(region, spec, o[0], o[1], epsg, sc1, sc2, out)
            except Exception as ex:
                return f"error: {str(ex)[:70]}"
        with ThreadPoolExecutor(args.workers) as ex:
            res = list(ex.map(work, origins))
        n_total, n_loss = _count_loss(out, region)
        print("  ", {k: res.count(k) for k in sorted(set(res))}, f"| total={n_total} with_loss={n_loss}", flush=True)
    for split in ("train", "val"):
        if not list((C.RAW / split).glob("*.npz")):
            sys.exit(f"No .npz patches exported in {C.RAW / split}. Check network/regions in config.py.")


if __name__ == "__main__":
    main()
