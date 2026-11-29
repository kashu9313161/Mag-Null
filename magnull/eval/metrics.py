"""Classification metrics for P8 results (plain numpy, written out explicitly)."""

import numpy as np


def report(y: np.ndarray, pred: np.ndarray, classes: list[str]) -> dict:
    """Accuracy, macro-F1, per-class precision / recall / F1 / support, and the
    confusion matrix (rows = true class, columns = predicted, order = `classes`)."""
    y, pred = np.asarray(y), np.asarray(pred)
    idx = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(y, pred):
        if t in idx and p in idx:
            cm[idx[t], idx[p]] += 1
    per = {}
    for c, i in idx.items():
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[c] = dict(precision=round(float(prec), 4), recall=round(float(rec), 4),
                      f1=round(float(f1), 4), support=int(cm[i, :].sum()))
    return dict(accuracy=round(float(np.mean(y == pred)), 4) if len(y) else None,
                macro_f1=round(float(np.mean([v["f1"] for v in per.values()])), 4),
                per_class=per, confusion=dict(classes=classes, matrix=cm.tolist()), n=int(len(y)))


def accuracy_by_bins(y, pred, value, edges) -> list[dict]:
    """Accuracy per bin of `value` (e.g. true SNR in dB); NaN values are skipped."""
    y, pred, value = np.asarray(y), np.asarray(pred), np.asarray(value, dtype=float)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (value >= lo) & (value < hi)
        out.append(dict(lo=float(lo), hi=float(hi), n=int(m.sum()),
                        accuracy=round(float(np.mean(y[m] == pred[m])), 4) if m.any() else None))
    return out


def accuracy_by_group(y, pred, group) -> dict:
    y, pred, group = np.asarray(y), np.asarray(pred), np.asarray(group)
    return {str(g): dict(n=int((group == g).sum()),
                         accuracy=round(float(np.mean(y[group == g] == pred[group == g])), 4))
            for g in sorted(set(group))}
