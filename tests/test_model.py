"""Needs PyTorch:  python -m pytest tests/test_model.py -q"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pytest
torch = pytest.importorskip("torch")
import numpy as np
from model import SiameseUNet, load_checkpoint, predict_prob, predict_prob_and_attention
from train import loss_fn


def test_forward_shape_and_one_step():
    m = SiameseUNet(base=8)
    x1, x2 = torch.randn(2, 4, 64, 64), torch.randn(2, 4, 64, 64)
    y = (torch.rand(2, 1, 64, 64) > 0.9).float()
    out = m(x1, x2)
    assert out.shape == (2, 1, 64, 64)
    assert m.last_attention is None
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    l0 = loss_fn(out, y, torch.tensor(10.))
    l0.backward(); opt.step()
    assert torch.isfinite(l0)


def test_attention_forward_checkpoint_and_demo(tmp_path):
    from pipeline import run_demo
    m = SiameseUNet(base=8, use_attention=True)
    x1, x2 = torch.randn(2, 4, 64, 64), torch.randn(2, 4, 64, 64)
    y = (torch.rand(2, 1, 64, 64) > 0.9).float()
    out = m(x1, x2)
    assert out.shape == (2, 1, 64, 64)
    assert m.last_attention is not None and m.last_attention.shape == (2, 1, 64, 64)
    assert 0.0 <= float(m.last_attention.min()) and float(m.last_attention.max()) <= 1.0
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    l0 = loss_fn(out, y, torch.tensor(4.0))
    l0.backward(); opt.step()
    assert torch.isfinite(l0)

    stats = dict(mean=[0.1] * 4, std=[0.1] * 4)
    ck = tmp_path / "attn_best.pt"
    torch.save(dict(model=m.state_dict(), stats=stats, threshold=0.5, base=8, attention=True), ck)
    loaded, _, _ = load_checkpoint(str(ck), "cpu")
    assert loaded.use_attention is True
    p, att = predict_prob_and_attention(loaded, stats, np.random.rand(4, 64, 64).astype("float32"),
                                        np.random.rand(4, 64, 64).astype("float32"))
    assert p.shape == (64, 64) and att is not None and att.shape == (64, 64)
    assert 0.0 <= att.min() and att.max() <= 1.0

    demo = run_demo(ckpt=str(ck), size=64)
    assert demo["attn"] is not None and demo["attn"].shape == (64, 64)
    assert demo["model_type"] == "Attention-Based Siamese U-Net"


def test_predict_prob_range():
    m = SiameseUNet(base=8).eval()
    stats = dict(mean=[0.1] * 4, std=[0.1] * 4)
    p = predict_prob(m, stats, np.random.rand(4, 64, 64).astype("float32"), np.random.rand(4, 64, 64).astype("float32"))
    assert p.shape == (64, 64) and 0 <= p.min() and p.max() <= 1
    p2, att2 = predict_prob_and_attention(m, stats, np.random.rand(4, 64, 64).astype("float32"),
                                          np.random.rand(4, 64, 64).astype("float32"))
    assert p2.shape == (64, 64) and att2 is None


def test_resume_training_saves_last_and_continues(tmp_path):
    import json, subprocess
    for sp, n in (("train", 4), ("val", 2)):
        d = tmp_path / sp
        d.mkdir()
        for i in range(n):
            a = np.random.rand(4, 16, 16).astype("float32")
            m = np.zeros((16, 16), "uint8")
            m[:4, :4] = 1
            np.savez_compressed(d / f"r{i}_0_0.npz", t1=a, t2=a, mask=m)
    out = tmp_path / "run"
    r1 = subprocess.run([sys.executable, "train.py", "--data", str(tmp_path), "--base", "8", "--attention",
                         "--epochs", "1", "--bs", "2", "--workers", "0", "--out", str(out)],
                        capture_output=True, text=True)
    assert r1.returncode == 0, r1.stderr
    assert (out / "best.pt").exists() and (out / "last.pt").exists()
    r2 = subprocess.run([sys.executable, "train.py", "--data", str(tmp_path), "--epochs", "2", "--bs", "2",
                         "--workers", "0", "--resume", str(out / "last.pt"), "--out", str(out)],
                        capture_output=True, text=True)
    assert r2.returncode == 0, r2.stderr
    log = json.loads((out / "log.json").read_text())
    assert [e["epoch"] for e in log] == [0, 1]


def test_pick_device_and_compute_stats(tmp_path, monkeypatch):
    from model import pick_device
    from dataset import compute_stats
    assert pick_device("cpu").type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if getattr(torch.backends, "mps", None) is not None:
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        assert pick_device().type == "mps"
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert pick_device().type == "cpu"

    files = []
    for i, val in enumerate((0.1, 0.1, 0.9)):
        p = tmp_path / f"r{i}_0_0.npz"
        arr = np.full((4, 8, 8), val, "float32")
        np.savez_compressed(p, t1=arr, t2=arr, mask=np.zeros((8, 8), "uint8"))
        files.append(p)
    stats = compute_stats(files, max_files=2)
    assert abs(stats["mean"][0] - 0.5) < 1e-5
    assert all(np.isfinite(s) and s > 0 for s in stats["std"])
