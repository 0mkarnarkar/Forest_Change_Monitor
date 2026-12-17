"""Train the Siamese U-Net.
   python train.py --data data/raw --source mixed --epochs 60
   python train.py --synthetic --epochs 3        # smoke test, no Earth Engine needed
"""
import argparse, contextlib, json, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
import config as C
from dataset import ChangeDataset, list_files, compute_stats, sampler_weights, _mask_any
from model import SiameseUNet, pick_device
from metrics import prf_iou


def loss_fn(logits, y, pos_weight):
    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return bce + dice


@torch.no_grad()
def validate(model, loader, device, pos_weight, ths):
    model.eval()
    tp, fp, fn = (np.zeros(len(ths)) for _ in range(3))
    tot, n = 0.0, 0
    for x1, x2, y in loader:
        x1, x2, y = x1.to(device), x2.to(device), y.to(device)
        lg = model(x1, x2)
        tot += loss_fn(lg, y, pos_weight).item() * len(y); n += len(y)
        p, gt = torch.sigmoid(lg), y > 0.5
        for i, t in enumerate(ths):
            pr = p > t
            tp[i] += (pr & gt).sum().item(); fp[i] += (pr & ~gt).sum().item(); fn[i] += (~pr & gt).sum().item()
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    b = int(f1.argmax())
    return dict(loss=tot / max(n, 1), threshold=float(ths[b]), **prf_iou(tp[b], fp[b], fn[b]))


def save_preview(model, ds, device, path, stats, thr, n=4):
    from PIL import Image
    model.eval(); rows = []
    mean = np.array(stats["mean"])[:, None, None]; std = np.array(stats["std"])[:, None, None]
    rgb = lambda x: (np.clip((x * std + mean)[[2, 1, 0]].transpose(1, 2, 0) / 0.2, 0, 1) * 255).astype("uint8")
    pos = [i for i, f in enumerate(ds.files) if _mask_any(f)]
    neg = [i for i in range(len(ds)) if i not in set(pos)]
    order = (pos + neg)[: min(n, len(ds))]
    with torch.no_grad():
        for i in order:
            x1, x2, y = ds[i]
            p = torch.sigmoid(model(x1[None].to(device), x2[None].to(device)))[0, 0].cpu().numpy()
            g = lambda a: np.stack([(a * 255).astype("uint8")] * 3, -1)
            rows.append(np.concatenate([rgb(x1.numpy()), rgb(x2.numpy()), g(y[0].numpy()), g(p > thr)], 1))
    Image.fromarray(np.concatenate(rows, 0)).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(C.RAW))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--source", default="mixed", choices=["clear", "cleaned", "mixed"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--attention", action="store_true", help="Enable CBAM + decoder skip Attention Gates")
    ap.add_argument("--pos-weight", type=float, default=10.0)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", default=None, help="Path to checkpoint (best.pt or last.pt) to resume training")
    ap.add_argument("--out", default="runs/exp1")
    a = ap.parse_args()

    ck = torch.load(a.resume, map_location="cpu", weights_only=False) if a.resume else None
    if ck is not None:
        a.base = ck.get("base", a.base)
        a.attention = bool(ck.get("attention", any(k.startswith(("cbam.", "att_gates.")) for k in ck["model"])))

    if a.synthetic:
        from synthetic import make_synthetic_dataset
        a.data = str(make_synthetic_dataset()); a.source = "clear"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tr, va = list_files(a.data, "train"), list_files(a.data, "val")
    assert tr and va, f"No .npz patches in {a.data}/train and /val"
    if not any(_mask_any(f) for f in tr):
        print("WARNING: training split has 0 loss pixels; check regions/LOSS_YEARS in config.py.", flush=True)
    if not any(_mask_any(f) for f in va):
        print("WARNING: validation split has 0 loss pixels; val F1 will stay 0.", flush=True)
    stats = ck["stats"] if (ck is not None and "stats" in ck) else compute_stats(tr)
    dev = pick_device()
    ds_tr = ChangeDataset(tr, stats, True, a.source)
    ds_va = ChangeDataset(va, stats, False, "clear")
    w = sampler_weights(ds_tr.files)
    dl_tr = DataLoader(ds_tr, a.bs, sampler=WeightedRandomSampler(w, len(w), replacement=True),
                       num_workers=a.workers, drop_last=len(ds_tr) > a.bs)
    dl_va = DataLoader(ds_va, a.bs, num_workers=a.workers)
    model = SiameseUNet(base=a.base, use_attention=a.attention).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: min(1.0, (e + 1) / 2) * 0.5 * (1 + math.cos(math.pi * e / a.epochs)))
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp) if amp else None
    pw = torch.tensor(a.pos_weight, device=dev)
    ths = np.linspace(0.1, 0.9, 17)
    start_ep, best, bad, log = 0, -1.0, 0, []
    log_path = out / "log.json"
    if ck is not None:
        model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        if log_path.exists():
            log = json.loads(log_path.read_text())
        start_ep = ck["epoch"] + 1 if "epoch" in ck else (max(e["epoch"] for e in log) + 1 if log else 0)
        best = float(ck.get("best", max((e.get("val_f1", -1.0) for e in log), default=-1.0)))
        bad = int(ck.get("bad", 0))
        for _ in range(start_ep):
            sched.step()
    print(f"{'resuming' if ck else 'training'} {'Attention ' if a.attention else ''}SiameseUNet on {dev} "
          f"({len(tr)} train, {len(va)} val, start_ep={start_ep}/{a.epochs})", flush=True)
    for ep in range(start_ep, a.epochs):
        model.train(); run, n = 0.0, 0
        for x1, x2, y in dl_tr:
            x1, x2, y = x1.to(dev), x2.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda") if amp else contextlib.nullcontext():
                lg = model(x1, x2)
            loss = loss_fn(lg.float(), y, pw)
            if scaler is not None:
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                loss.backward(); opt.step()
            run += loss.item() * len(y); n += len(y)
        sched.step()
        v = validate(model, dl_va, dev, pw, ths)
        log.append(dict(epoch=ep, train_loss=run / n, **{f"val_{k}": x for k, x in v.items()}))
        print(f"ep {ep:3d} train {run/n:.4f} | val loss {v['loss']:.4f} F1 {v['f1']:.3f} IoU {v['iou']:.3f} thr {v['threshold']:.2f}")
        if v["f1"] > best:
            best, bad = float(v["f1"]), 0
            torch.save(dict(model=model.state_dict(), stats=stats, threshold=float(v["threshold"]),
                            base=a.base, attention=bool(a.attention)), out / "best.pt")
            save_preview(model, ds_va, dev, out / "preview.png", stats, v["threshold"])
        else:
            bad += 1
        torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), epoch=ep, best=float(best), bad=bad,
                        stats=stats, threshold=float(v["threshold"]), base=a.base, attention=bool(a.attention)), out / "last.pt")
        json.dump(log, open(log_path, "w"), indent=1)
        if bad >= a.patience:
            print("early stop"); break
    print(f"best val F1 {best:.3f} -> {out/'best.pt'}")


if __name__ == "__main__":
    main()
