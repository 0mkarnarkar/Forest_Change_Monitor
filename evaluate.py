"""Held-out evaluation. Reports pixel metrics, boundary-tolerant metrics and per-region area agreement.
   python evaluate.py --ckpt runs/exp1/best.pt --split test --source clear      # upper bound (real clear images)
   python evaluate.py --ckpt runs/exp1/best.pt --split test --source cleaned    # end-to-end with cloud-removal outputs
"""
import argparse, json
from collections import defaultdict
import numpy as np
import torch
import config as C
from dataset import list_files, has_cleaned
from model import load_checkpoint, predict_prob, pick_device
from metrics import counts, prf_iou, tolerant_counts, tolerant_prf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=str(C.RAW))
    ap.add_argument("--split", default="test")
    ap.add_argument("--source", default="clear", choices=["clear", "cleaned"])
    ap.add_argument("--tol", type=int, default=1)
    a = ap.parse_args()
    dev = pick_device()
    model, stats, thr = load_checkpoint(a.ckpt, dev)
    files = list_files(a.data, a.split)
    if a.source == "cleaned":
        files = [f for f in files if has_cleaned(f)]
    assert files, f"No .npz patches in {a.data}/{a.split} (source={a.source})"
    tot = np.zeros(3); tol = np.zeros(4)
    per = defaultdict(lambda: [0, 0])  # region -> [pred_px, gt_px]
    stable_fp = 0
    for f in files:
        d = np.load(f)
        k1, k2 = ("t1_cr", "t2_cr") if a.source == "cleaned" else ("t1", "t2")
        pred = predict_prob(model, stats, d[k1], d[k2], dev) >= thr
        gt = d["mask"].astype(bool)
        tot += counts(pred, gt); tol += tolerant_counts(pred, gt, a.tol)
        region = f.stem.rsplit("_", 2)[0]
        per[region][0] += int(pred.sum()); per[region][1] += int(gt.sum())
        if not gt.any():
            stable_fp += int(pred.sum())
    ha = C.RES ** 2 / 10000
    rep = dict(n_patches=len(files), threshold=thr, source=a.source,
               pixel=prf_iou(*tot), tolerant=tolerant_prf(*tol),
               area_ha={r: dict(predicted=v[0] * ha, hansen=v[1] * ha) for r, v in per.items()},
               false_alarm_ha_on_no_loss_patches=stable_fp * ha)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
