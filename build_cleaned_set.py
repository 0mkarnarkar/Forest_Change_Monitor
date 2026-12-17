"""Run your cloud-removal model on the exported cloudy patches (c1, c2) and store the results as t1_cr / t2_cr,
   so the Siamese U-Net can be trained/tested on cloud-removal outputs.
   python build_cleaned_set.py [--identity]
"""
import argparse
import numpy as np
import config as C
from cloud_adapter import CloudRemover


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(C.RAW))
    ap.add_argument("--identity", action="store_true", help="skip the model (baseline: raw cloudy image)")
    a = ap.parse_args()
    rem = CloudRemover("identity" if a.identity else "custom")
    done, err = 0, []
    for f in sorted(__import__("pathlib").Path(a.data).glob("*/*.npz")):
        d = dict(np.load(f))
        if "c1" not in d or "c2" not in d:
            continue
        d["t1_cr"] = rem(d["c1"][:13], d["c1"][13:15])
        d["t2_cr"] = rem(d["c2"][:13], d["c2"][13:15])
        err.append(float(np.abs(d["t1_cr"] - d["t1"]).mean() + np.abs(d["t2_cr"] - d["t2"]).mean()) / 2)
        np.savez_compressed(f, **d)
        done += 1
    print(f"cleaned {done} patches; mean |cleaned - real clear composite| = {np.mean(err) if err else float('nan'):.4f}")


if __name__ == "__main__":
    main()
