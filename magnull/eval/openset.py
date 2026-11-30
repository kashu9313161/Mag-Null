"""P8 open-set evaluation (leave-one-class-out) + the deployable chosen model.

    python -m magnull.eval.openset          -> docs/results/p8_openset.json
                                               data/ml/chosen_model.pkl (gitignored)

Leave-one-class-out (CV pool only; the frozen test set is not touched):
  for each family X:
    * X is removed from TRAINING entirely (its bursts are never fitted on).
    * Grouped 5-fold CV by session. In each outer fold the model (GBT, no class
      weights) is trained on the other three families of the training fold,
      with sigmoid calibration cross-fitted inside the fold (inner grouped
      3-fold). tau is chosen on those inner out-of-fold calibrated
      probabilities: the level keeping 95 % of known validation bursts. The
      tau-selection data is checked to contain no X (`check_no_heldout`).
    * On the outer test fold: X's bursts should be rejected as "unknown"; known
      bursts should be accepted and correctly classified; clutter bursts should
      be rejected too.
  Reported per held-out class: unknown rejection rate, known false-rejection
  rate, accuracy on accepted known bursts, AUROC (known vs unknown by top
  probability), clutter rejection rate; and tau per fold.

The deployable model: the chosen variant (GBT, no weights, sigmoid) trained on
all CV families, with tau from its cross-fitted out-of-fold probabilities,
saved for the Tampere and false-alarm evaluations. Label: "sim-trained".
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from magnull.eval.datasets import AMBIGUOUS, CLUTTER, load
from magnull.eval.train_classifier import N_FOLDS, _git, cross_fitted, proba
from magnull.ml.openset import UNKNOWN, auroc, check_no_heldout, predict_open, select_tau
from magnull.ml.splits import check_disjoint, group_kfold

CALIBRATOR = "sigmoid"          # the variant chosen on CV in the classification step
BALANCED = False
KEEP = 0.95                     # tau keeps 95 % of known validation bursts
MODEL_PATH = Path("data/ml/chosen_model.pkl")


def _rate(mask) -> float | None:
    mask = np.asarray(mask)
    return round(float(mask.mean()), 4) if mask.size else None


def leave_one_class_out(t: dict, heldout: str, n_folds: int = N_FOLDS) -> dict:
    lab, X, groups, split = t["label"], t["X"], t["session_id"], t["split"]
    cv = split == "cv"
    fam = cv & (lab != AMBIGUOUS) & (lab != CLUTTER)
    known_classes = sorted(set(lab[fam]) - {heldout})
    known_idx = np.flatnonzero(fam & (lab != heldout))
    folds = group_kfold(groups[known_idx], n_splits=n_folds)
    per_fold, conf_k, conf_u = [], [], []
    for k, (tr, te) in enumerate(folds):
        tr = known_idx[tr]
        test_sessions = set(groups[known_idx[te]])
        in_test = np.isin(groups, list(test_sessions)) & cv
        te_known = np.flatnonzero(in_test & fam & (lab != heldout))
        te_unknown = np.flatnonzero(in_test & (lab == heldout))
        te_clutter = np.flatnonzero(in_test & (lab == CLUTTER))
        check_disjoint(groups, tr, np.concatenate([te_known, te_unknown, te_clutter]))
        check_no_heldout(lab[tr], heldout)                       # never trained on X
        model, cals, oof = cross_fitted(X, lab, groups, tr, known_classes, BALANCED, seed=k,
                                        return_oof=True)
        cal = cals[CALIBRATOR]
        check_no_heldout(lab[tr], heldout)                       # tau data = inner OOF of tr
        tau = select_tau(cal.transform(oof).max(1), KEEP)
        pk = cal.transform(proba(model, X[te_known], known_classes))
        pu = cal.transform(proba(model, X[te_unknown], known_classes))
        pc = cal.transform(proba(model, X[te_clutter], known_classes))
        pred_k = predict_open(pk, known_classes, tau)
        accepted = pred_k != UNKNOWN
        per_fold.append(dict(
            fold=k + 1, tau=round(tau, 4), n_known=int(len(te_known)), n_unknown=int(len(te_unknown)),
            unknown_rejected=_rate(predict_open(pu, known_classes, tau) == UNKNOWN),
            known_false_rejection=_rate(~accepted),
            accuracy_on_accepted_known=_rate(pred_k[accepted] == lab[te_known][accepted]),
            clutter_rejected=_rate(predict_open(pc, known_classes, tau) == UNKNOWN)))
        conf_k.append(pk.max(1))
        conf_u.append(pu.max(1))
    ck, cu = np.concatenate(conf_k), np.concatenate(conf_u)

    def mean_of(key):
        v = [f[key] for f in per_fold if f[key] is not None]
        return round(float(np.mean(v)), 4) if v else None
    return dict(heldout=heldout, trained_on=known_classes, folds=per_fold,
                mean_unknown_rejected=mean_of("unknown_rejected"),
                mean_known_false_rejection=mean_of("known_false_rejection"),
                mean_accuracy_on_accepted_known=mean_of("accuracy_on_accepted_known"),
                mean_clutter_rejected=mean_of("clutter_rejected"),
                auroc_known_vs_unknown=round(auroc(ck, cu), 4),
                mean_confidence=dict(known=round(float(ck.mean()), 4), unknown=round(float(cu.mean()), 4)))


def train_chosen(t: dict) -> dict:
    """The deployable sim-trained model: all CV families, sigmoid, tau from OOF."""
    lab, X, groups = t["label"], t["X"], t["session_id"]
    fam = (t["split"] == "cv") & (lab != AMBIGUOUS) & (lab != CLUTTER)
    idx = np.flatnonzero(fam)
    classes = sorted(set(lab[idx]))
    model, cals, oof = cross_fitted(X, lab, groups, idx, classes, BALANCED, seed=7, return_oof=True)
    cal = cals[CALIBRATOR]
    return dict(model=model, calibrator=cal, classes=classes,
                tau=select_tau(cal.transform(oof).max(1), KEEP), keep=KEEP,
                label="sim-trained", dataset_hash=str(t["dataset_hash"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", default="data/ml/sim_v1.npz", type=Path)
    ap.add_argument("--out", default="docs/results/p8_openset.json", type=Path)
    ap.add_argument("--model-out", default=MODEL_PATH, type=Path)
    args = ap.parse_args(argv)
    t0 = time.time()
    t = load(args.table)
    classes = sorted(set(t["label"][(t["label"] != AMBIGUOUS) & (t["label"] != CLUTTER)]))
    loco = []
    for c in classes:
        loco.append(leave_one_class_out(t, c))
        r = loco[-1]
        print(f"held out {c}: rejected {r['mean_unknown_rejected']}, known false-rejection "
              f"{r['mean_known_false_rejection']}, AUROC {r['auroc_known_vs_unknown']}", flush=True)
    chosen = train_chosen(t)
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.model_out, "wb") as f:
        pickle.dump(chosen, f)
    res = dict(label="sim-trained", model=f"GBT (no class weights) + {CALIBRATOR} calibration",
               tau_rule=f"keeps {KEEP:.0%} of known-class validation bursts (inner OOF, no held-out class)",
               leave_one_class_out=loco,
               deployable=dict(tau=round(chosen["tau"], 4), classes=chosen["classes"],
                               saved_to=str(args.model_out)),
               test_set="not used (locked)", dataset_hash=str(t["dataset_hash"]),
               command="python -m magnull.eval.openset", git_commit=_git(),
               seconds=round(time.time() - t0, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"deployable tau = {chosen['tau']:.3f}; wrote {args.out} and {args.model_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
