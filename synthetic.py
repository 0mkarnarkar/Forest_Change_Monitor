"""Synthetic forest/clear-cut patches so every script can be smoke-tested offline."""
import numpy as np
import config as C


def _smooth_noise(rng, h, w, cell=16):
    small = rng.random((h // cell + 2, w // cell + 2)).astype("float32")
    big = np.kron(small, np.ones((cell, cell), "float32"))[:h, :w]
    return big


def synthetic_pair(seed, h=C.PATCH, w=C.PATCH, loss_prob=0.6):
    """Return t1, t2 (4,h,w reflectance 0-1; bands B2,B3,B4,B8) and a binary loss mask (h,w)."""
    rng = np.random.default_rng(seed)
    tex = _smooth_noise(rng, h, w)
    forest = np.stack([0.03 + 0.01 * tex, 0.05 + 0.02 * tex, 0.03 + 0.01 * tex, 0.35 + 0.1 * tex])
    t1 = forest + rng.normal(0, 0.005, forest.shape)
    mask = np.zeros((h, w), "uint8")
    if rng.random() < loss_prob:
        for _ in range(rng.integers(1, 5)):
            r, c = rng.integers(0, h - 40), rng.integers(0, w - 40)
            rh, rw = rng.integers(12, 60), rng.integers(12, 60)
            mask[r:r + rh, c:c + rw] = 1
    bare = np.stack([0.10 + 0.02 * tex, 0.12 + 0.02 * tex, 0.15 + 0.03 * tex, 0.22 + 0.04 * tex])
    t2 = np.where(mask[None] > 0, bare, forest) + rng.normal(0, 0.005, forest.shape)
    gain = rng.uniform(0.9, 1.1)          # seasonal / radiometric difference on one date
    t2 = t2 * gain
    return t1.astype("float32").clip(0, 1), t2.astype("float32").clip(0, 1), mask


def make_synthetic_dataset(out_dir=C.SYNTH, n_train=64, n_val=16, n_test=16, seed=0):
    from pathlib import Path
    out_dir = Path(out_dir)
    k = seed
    for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        d = out_dir / split
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            t1, t2, m = synthetic_pair(k)
            np.savez_compressed(d / f"synth{split}_{i:04d}.npz", t1=t1, t2=t2, mask=m)
            k += 1
    return out_dir
