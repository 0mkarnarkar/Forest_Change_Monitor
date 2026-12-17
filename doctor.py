"""Checks the setup BEFORE the long steps run.
   python doctor.py            # also tests the internet data sources with one tiny real read
   python doctor.py --offline  # skip the network test
"""
import argparse, importlib, sys
import config as C

OK, WARN, FAIL = "[ OK ]", "[WARN]", "[FAIL]"
problems = []


def say(tag, msg):
    print(f"{tag} {msg}", flush=True)
    if tag == FAIL:
        problems.append(msg)


def network_test():
    import numpy as np
    import geo, open_data as O
    name, spec = next(iter(C.REGIONS.items()))
    s, e = spec["season"]
    try:
        items = O.search_scenes(spec["bbox"], f"{C.T2_YEAR}-{s}", f"{C.T2_YEAR}-{e}")
    except Exception as ex:
        say(FAIL, f"Sentinel-2 catalogue (Earth Search) not reachable: {str(ex)[:150]}. Check your internet / proxy.")
        return
    if not items:
        say(FAIL, "Catalogue reachable but returned no scenes for the first region/date; widen the season in config.py.")
        return
    say(OK, f"Sentinel-2 catalogue: {len(items)} scenes for '{name}' in {C.T2_YEAR}")
    epsg, origins, _ = geo.make_grid(spec["bbox"])
    x0, y0 = origins[len(origins) // 2]
    g = O.tile_grid(x0, y0, epsg)
    g.update(width=64, height=64)                      # a small corner is enough for a test
    ll = geo.tile_lonlat(x0, y0, epsg)
    sel = O.pick(items, ll, 2)
    try:
        arr = O.composite(sel, g)
        cov = 100 * (arr.sum(0) > 0).mean()
        say(OK if cov > 50 else WARN, f"Sentinel-2 pixels read from AWS: {cov:.0f}% of a 64x64 test window have clear data; "
                                      f"mean red reflectance {arr[2][arr[2] > 0].mean():.3f} (expect ~0.02-0.08 over forest)"
            if cov else "Sentinel-2 test window had no clear pixels (try again / another region)")
    except Exception as ex:
        say(FAIL, f"Could not read Sentinel-2 files from AWS: {str(ex)[:150]}")
    try:
        m = O.hansen_mask(ll, g)
        say(OK, f"Hansen forest-loss file read ({int(m.sum())} loss pixels in the test window; 0 is normal for a small window)")
    except Exception as ex:
        say(FAIL, f"Could not read Hansen data: {str(ex)[:150]}. If the file is missing, check HANSEN_VERSION/HANSEN_BASE in config.py.")
    try:
        _, srcname = O.forest_mask(ll, g)
        say(OK, f"Forest mask source: {srcname}")
    except Exception:
        say(WARN, "ESA WorldCover not reachable: the dashboard will estimate forest from NDVI instead.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    for mod, pip in [("numpy", "numpy"), ("scipy", "scipy"), ("torch", "torch"), ("rasterio", "rasterio"),
                     ("pyproj", "pyproj"), ("PIL", "pillow"), ("streamlit", "streamlit")]:
        try:
            importlib.import_module(mod)
            say(OK, f"package {mod}")
        except Exception:
            say(WARN if mod == "streamlit" else FAIL, f"package {mod} missing -> pip install {pip}")
    try:
        import torch
        if torch.cuda.is_available():
            say(OK, f"GPU (CUDA): {torch.cuda.get_device_name(0)}")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            say(OK, "GPU (Apple MPS): available for local training")
        else:
            say(WARN, "No GPU found. Training on CPU takes many hours. Use free Google Colab or Kaggle (no extra setup).")
    except Exception:
        pass
    if not a.offline:
        network_test()
    print()
    if problems:
        print(f"{len(problems)} problem(s) must be fixed first.")
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
