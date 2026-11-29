"""P8 classification evaluation: GBT baseline vs the rule baseline (sim-trained).

    python -m magnull.eval.train_classifier            # uses data/ml/sim_v1.npz
    python -m magnull.eval.train_classifier --table data/ml/sim_quick.npz

Protocol (every number in docs/results/p8_classification.json comes from here):
  1. Ambiguous bursts are excluded; classes = 4 families + clutter.
  2. Grouped 5-fold CV on the CV pool only (ml.splits.group_kfold, by session).
     Inside each training fold, 25 % of its sessions are held out
     (ml.splits.group_holdout) to fit isotonic calibration; the model is fitted
     on the rest. Test-fold predictions are collected out-of-fold.
  3. The frozen TEST sessions are scored once by a model trained on the whole
     CV pool (calibrated on a held-out 25 % of CV sessions). Never used for tuning.
  4. Reported for both: per-class precision / recall / F1, confusion matrix,
     ECE and Brier before / after calibration, accuracy vs true SNR (5 dB bins),
     accuracy for single- vs multi-emitter sessions. The rule baseline is scored
     on the same rows, on the coarse task, next to the GBT mapped to that task.
The model is labelled "sim-trained": it has only seen simulated families.
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from magnull.eval.datasets import AMBIGUOUS, load
from magnull.eval.metrics import accuracy_by_bins, accuracy_by_group, report
from magnull.ml.calibration import IsotonicCalibrator, brier, ece
from magnull.ml.models import COARSE, make_gbt, rule_baseline
from magnull.ml.splits import check_disjoint, group_holdout, group_kfold

SNR_EDGES = np.arange(0, 30, 5.0)        # 0-5, 5-10, ..., 20-25 dB (true in-band SNR)
N_FOLDS = 5


def _git() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:                                           # noqa: BLE001
        return "unknown"


def proba(model, X, classes) -> np.ndarray:
    """Probabilities in `classes` order; a class the model never saw in training
    (possible for rare clutter in a small fold) gets probability 0."""
    p = model.predict_proba(X)
    out = np.zeros((len(X), len(classes)))
    for j, c in enumerate(model.classes_):
        out[:, classes.index(c)] = p[:, j]
    return out


def fit_calibrated(X, y, groups, idx, classes, seed=0):
    """Fit GBT on part of `idx` and isotonic calibration on held-out sessions of it."""
    fit, val = group_holdout(groups, idx, frac=0.25, seed=seed)
    model = make_gbt(seed).fit(X[fit], y[fit])
    cal = IsotonicCalibrator().fit(proba(model, X[val], classes),
                                   np.array([classes.index(c) for c in y[val]]))
    return model, cal


def scores(y_idx, raw, cal) -> dict:
    return dict(ece_before=round(ece(raw, y_idx), 4), ece_after=round(ece(cal, y_idx), 4),
                brier_before=round(brier(raw, y_idx), 4), brier_after=round(brier(cal, y_idx), 4))


def block(name, y, pred, probs_raw, probs_cal, classes, snr, scene, X) -> dict:
    yi = np.array([classes.index(c) for c in y])
    coarse_true = np.array([COARSE[c] for c in y])
    coarse_gbt = np.array([COARSE[c] for c in pred])
    coarse_classes = ["hopper", "wideband", "swept", "other"]
    return dict(
        split=name,
        gbt=dict(report(y, pred, classes), calibration=scores(yi, probs_raw, probs_cal),
                 accuracy_vs_true_snr_db=accuracy_by_bins(y, pred, snr, SNR_EDGES),
                 accuracy_by_scene_type=accuracy_by_group(y, pred, scene)),
        coarse_task=dict(
            note="hopper / wideband / swept / other: the most the rule baseline can say",
            gbt=report(coarse_true, coarse_gbt, coarse_classes),
            rule_baseline=report(coarse_true, rule_baseline(X), coarse_classes)),
    )


def evaluate(table: Path, n_folds: int = N_FOLDS) -> dict:
    t = load(table)
    keep = t["label"] != AMBIGUOUS
    X, y = t["X"][keep], t["label"][keep]
    groups, split = t["session_id"][keep], t["split"][keep]
    snr, scene = t["true_snr_db"][keep], t["scene_type"][keep]
    classes = sorted(set(y))
    cv_idx, test_idx = np.flatnonzero(split == "cv"), np.flatnonzero(split == "test")
    check_disjoint(groups, cv_idx, test_idx)

    # ---- grouped CV, out-of-fold
    raw_oof = np.zeros((len(y), len(classes)))
    cal_oof = np.zeros_like(raw_oof)
    folds = group_kfold(groups[cv_idx], n_splits=n_folds)
    for k, (tr, te) in enumerate(folds):
        tr, te = cv_idx[tr], cv_idx[te]
        check_disjoint(groups, tr, te)
        model, cal = fit_calibrated(X, y, groups, tr, classes, seed=k)
        raw = proba(model, X[te], classes)
        raw_oof[te], cal_oof[te] = raw, cal.transform(raw)
    pred_cv = np.array(classes)[cal_oof[cv_idx].argmax(1)]
    cv = block("cv_out_of_fold", y[cv_idx], pred_cv, raw_oof[cv_idx], cal_oof[cv_idx], classes,
               snr[cv_idx], scene[cv_idx], X[cv_idx])

    # ---- frozen test, model trained on the whole CV pool
    model, cal = fit_calibrated(X, y, groups, cv_idx, classes, seed=99)
    raw_t = proba(model, X[test_idx], classes)
    cal_t = cal.transform(raw_t)
    pred_t = np.array(classes)[cal_t.argmax(1)]
    test = block("frozen_test", y[test_idx], pred_t, raw_t, cal_t, classes, snr[test_idx],
                 scene[test_idx], X[test_idx])

    return dict(model="gradient-boosted trees (HistGradientBoostingClassifier), isotonic-calibrated",
                label="sim-trained", classes=classes, n_folds=n_folds,
                excluded_ambiguous=int((~keep).sum()),
                rows=dict(cv=int(len(cv_idx)), test=int(len(test_idx))),
                sessions=dict(cv=int(len(set(groups[cv_idx]))), test=int(len(set(groups[test_idx])))),
                cv=cv, test=test, dataset_hash=str(t["dataset_hash"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", default="data/ml/sim_v1.npz", type=Path)
    ap.add_argument("--out", default="docs/results/p8_classification.json", type=Path)
    args = ap.parse_args(argv)
    t0 = time.time()
    res = evaluate(args.table)
    res.update(command=f"python -m magnull.eval.train_classifier --table {args.table}",
               git_commit=_git(), seconds=round(time.time() - t0, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for s in ("cv", "test"):
        g, c = res[s]["gbt"], res[s]["coarse_task"]
        print(f"{s}: GBT acc {g['accuracy']} macro-F1 {g['macro_f1']} | ECE {g['calibration']['ece_before']}"
              f"->{g['calibration']['ece_after']} | coarse: GBT {c['gbt']['accuracy']} vs rules "
              f"{c['rule_baseline']['accuracy']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
