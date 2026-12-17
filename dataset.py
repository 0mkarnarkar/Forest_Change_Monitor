import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from model import normalize


def list_files(root, split):
    return sorted(Path(root, split).glob("*.npz"))


def has_cleaned(f):
    with np.load(f) as d:
        return "t1_cr" in d.files and "t2_cr" in d.files


def compute_stats(files, max_files=300):
    if not files:
        raise ValueError("Cannot compute stats from an empty file list.")
    idx = np.linspace(0, len(files) - 1, min(len(files), max_files), dtype=int)
    s, s2, n = np.zeros(4), np.zeros(4), 0
    for i in idx:
        with np.load(files[int(i)]) as d:
            for k in ("t1", "t2"):
                x = d[k].astype("float64")
                s += x.sum((1, 2)); s2 += (x ** 2).sum((1, 2)); n += x.shape[1] * x.shape[2]
    mean = s / n
    var = np.maximum(s2 / n - mean ** 2, 0.0)
    return {"mean": mean.tolist(), "std": np.maximum(np.sqrt(var), 1e-6).tolist()}


def _mask_any(f):
    with np.load(f) as d:
        return d["mask"].any()


def sampler_weights(files):
    """~50% of each batch contains loss pixels."""
    has = np.array([bool(_mask_any(f)) for f in files])
    n_pos, n_neg = max(has.sum(), 1), max((~has).sum(), 1)
    return np.where(has, 0.5 / n_pos, 0.5 / n_neg)


class ChangeDataset(Dataset):
    """source: 'clear' (real composites) | 'cleaned' (cloud-removal outputs) | 'mixed' (random per sample)."""

    def __init__(self, files, stats, train=False, source="clear", p_cleaned=0.5):
        if source == "cleaned":
            files = [f for f in files if has_cleaned(f)]
            if not files:
                raise RuntimeError("No cleaned patches found. Run build_cleaned_set.py first.")
        self.files, self.stats, self.train, self.source, self.p = files, stats, train, source, p_cleaned

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with np.load(self.files[i]) as d:
            use_clean = "t1_cr" in d.files and (self.source == "cleaned" or
                                                (self.source == "mixed" and random.random() < self.p))
            t1, t2 = (d["t1_cr"], d["t2_cr"]) if use_clean else (d["t1"], d["t2"])
            m = d["mask"].astype("float32")[None]
        if self.train:
            k = random.randint(0, 3)
            t1, t2, m = (np.rot90(a, k, axes=(1, 2)) for a in (t1, t2, m))
            if random.random() < 0.5:
                t1, t2, m = (a[:, :, ::-1] for a in (t1, t2, m))
            if random.random() < 0.5:   # radiometric jitter on ONE date only (season / sensor differences)
                t2 = t2 * random.uniform(0.9, 1.1) + random.uniform(-0.01, 0.01)
        t1, t2 = normalize(np.ascontiguousarray(t1), self.stats), normalize(np.ascontiguousarray(t2), self.stats)
        return torch.from_numpy(t1), torch.from_numpy(t2), torch.from_numpy(np.ascontiguousarray(m))
