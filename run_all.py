"""One command for the whole project.

   python run_all.py --quick       # small first run
   python run_all.py               # full run
   python run_all.py --synthetic   # offline self-test with fake data
   python run_all.py --dry-run     # print what would run

No account, API key or sign-in is needed: data comes from public open-data files.
Stages (each is skipped if its output already exists, so you can re-run after an interruption):
  doctor -> export data -> train -> evaluate -> REPORT.md -> dashboard
"""
import argparse, json, os, subprocess, sys
from pathlib import Path
import config as C

PY = sys.executable


def run(cmd, env, dry, stdout=None):
    print("\n$", " ".join(map(str, cmd)), flush=True)
    if dry:
        return
    out = open(stdout, "w") if stdout else None
    r = subprocess.run(list(map(str, cmd)), env=env, stdout=out)
    if out:
        out.close()
    if r.returncode:
        sys.exit(f"\nStage failed (exit {r.returncode}): {' '.join(map(str, cmd))}")


def report(out_dir, data_dir, synthetic):
    L = ["# Forest Change Monitor: run report", ""]
    L.append(f"- Data: `{data_dir}`; patches " + ", ".join(
        f"{s}={len(list(Path(data_dir, s).glob('*.npz')))}" for s in ("train", "val", "test")))
    L.append("- Cloud handling: per-pixel median of cloud-masked Sentinel-2 scenes (no cloud-removal network)")
    if synthetic:
        L.append("- **SYNTHETIC DATA: these numbers only prove the code runs; they say nothing about real accuracy.**")
    log = out_dir / "log.json"
    if log.exists():
        best = max(json.load(open(log)), key=lambda e: e["val_f1"])
        L.append(f"- Best validation: epoch {best['epoch']}, F1 {best['val_f1']:.3f}, IoU {best['val_iou']:.3f}, "
                 f"threshold {best['val_threshold']:.2f}")
    for src in ("clear",):
        f = out_dir / f"eval_{src}.json"
        if f.exists():
            e = json.load(open(f))
            L += ["", f"## Test set, input = {src} images ({e['n_patches']} patches)",
                  f"- Pixel: precision {e['pixel']['precision']:.3f}, recall {e['pixel']['recall']:.3f}, "
                  f"F1 {e['pixel']['f1']:.3f}, IoU {e['pixel']['iou']:.3f}",
                  f"- Boundary-tolerant (1 px): precision {e['tolerant']['precision']:.3f}, recall {e['tolerant']['recall']:.3f}, F1 {e['tolerant']['f1']:.3f}",
                  f"- False-alarm area on patches with no Hansen loss: {e['false_alarm_ha_on_no_loss_patches']:.1f} ha",
                  "- Area agreement (ha): " + "; ".join(f"{r}: predicted {v['predicted']:.0f} vs Hansen {v['hansen']:.0f}" for r, v in e["area_ha"].items())]
    L += ["", "## Reading these numbers",
          "- Hansen labels are noisy 30 m Landsat; F1 of roughly 0.6-0.8 is realistic, not 0.95.",
          "- Test region(s) were never seen in training. Look at `preview.png` for sample predictions."]
    (out_dir / "REPORT.md").write_text("\n".join(L))
    print("\n" + "\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="60 patches/region, 15 epochs")
    ap.add_argument("--synthetic", action="store_true", help="offline self-test on fake data")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--out", default=None)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--workers", type=int, default=8, help="parallel downloads")
    ap.add_argument("--no-dashboard", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    env = dict(os.environ)
    out = Path(a.out or ("runs/synthetic" if a.synthetic else "runs/exp1"))
    if not a.dry_run:
        out.mkdir(parents=True, exist_ok=True)
    data = C.SYNTH if a.synthetic else C.RAW

    # 1. doctor
    run([PY, "doctor.py"] + (["--offline"] if a.synthetic else []), env, a.dry_run)

    # 2. data
    if a.synthetic:
        from synthetic import make_synthetic_dataset
        if not a.dry_run:
            make_synthetic_dataset()
    else:
        run([PY, "export_data.py", "--max-patches", 60 if a.quick else C.MAX_PATCHES_PER_REGION,
             "--workers", a.workers], env, a.dry_run)

    # 3. train
    ckpt = out / "best.pt"
    if ckpt.exists() and not a.retrain:
        print(f"\nSkipping training: {ckpt} exists (use --retrain to redo).")
    else:
        try:
            import torch
            cuda = torch.cuda.is_available()
            gpu = cuda or (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        except Exception:
            cuda, gpu = False, False
        epochs = a.epochs or (3 if a.synthetic else 15 if a.quick else 60)
        cmd = [PY, "train.py", "--data", data, "--source", "clear",
               "--epochs", epochs, "--out", out, "--base", 32 if gpu else 16, "--bs", 8 if gpu else 4,
               "--workers", 2 if cuda else 0]
        run(cmd, env, a.dry_run)

    # 4. evaluate
    run([PY, "evaluate.py", "--ckpt", ckpt, "--data", data, "--source", "clear"], env, a.dry_run, out / "eval_clear.json")

    # 5. report
    if not a.dry_run:
        report(out, data, a.synthetic)

    # 6. dashboard
    if a.no_dashboard or a.dry_run:
        print(f"\nDone. Dashboard: streamlit run app.py   (checkpoint: {ckpt})")
    else:
        print("\nStarting the dashboard (Ctrl+C to stop)...")
        subprocess.run([PY, "-m", "streamlit", "run", "app.py"], env=env)


if __name__ == "__main__":
    main()
