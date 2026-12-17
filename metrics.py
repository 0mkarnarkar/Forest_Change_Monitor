import numpy as np
from scipy.ndimage import binary_dilation


def prf_iou(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    return dict(precision=p, recall=r, f1=f1, iou=iou)


def counts(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    return int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())


def tolerant_counts(pred, gt, tol=1):
    """Boundary-tolerant matching (Hansen is 30 m, predictions 10 m).
    Returns (tp_for_precision, n_pred, tp_for_recall, n_gt)."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    st = np.ones((2 * tol + 1, 2 * tol + 1), bool)
    gt_d, pr_d = binary_dilation(gt, st), binary_dilation(pred, st)
    return int((pred & gt_d).sum()), int(pred.sum()), int((gt & pr_d).sum()), int(gt.sum())


def tolerant_prf(tpp, npred, tpr, ngt):
    p = tpp / max(npred, 1)
    r = tpr / max(ngt, 1)
    return dict(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9))
