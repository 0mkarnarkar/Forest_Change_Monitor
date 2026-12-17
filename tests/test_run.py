import sys, types, subprocess, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np


def test_cloud_adapter_identity_and_custom():
    import cloud_adapter, config as C
    s2, s1 = np.random.rand(13, 32, 32).astype("float32"), np.random.rand(2, 32, 32).astype("float32")
    assert cloud_adapter.CloudRemover("identity")(s2, s1).shape == (4, 32, 32)
    fake = types.ModuleType("my_cloud_model")
    fake.load = lambda: "model"
    fake.predict = lambda m, a, b: a * 0.5
    old = sys.modules.get("my_cloud_model")
    sys.modules["my_cloud_model"] = fake
    try:
        out = cloud_adapter.CloudRemover("custom")(s2, s1)
        assert np.allclose(out, (s2 * 0.5)[C.S2_USE_IDX])
        assert cloud_adapter.custom_available() is True
    finally:
        if old is not None:
            sys.modules["my_cloud_model"] = old
        else:
            sys.modules.pop("my_cloud_model", None)


def test_custom_not_available_by_default():
    import cloud_adapter
    assert cloud_adapter.custom_available() is False


def test_run_all_dry_run():
    r = subprocess.run([sys.executable, "run_all.py", "--synthetic", "--dry-run", "--no-dashboard"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "train.py" in r.stdout and "evaluate.py" in r.stdout
    assert "runs/synthetic" in r.stdout

    r2 = subprocess.run([sys.executable, "run_all.py", "--dry-run", "--no-dashboard"],
                        cwd=ROOT, capture_output=True, text=True)
    assert r2.returncode == 0, r2.stderr
    assert "runs/exp1" in r2.stdout
