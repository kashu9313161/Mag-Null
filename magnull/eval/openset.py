"""P8 open-set evaluation (leave-one-class-out) + the deployable chosen model.

    python -m magnull.eval.openset          -> docs/results/p8_openset_v3.json
                                               data/ml/chosen_model.pkl (gitignored)

Two rejection rules are evaluated side by side on the same folds:
  max_prob   (P8a baseline): unknown if top calibrated probability < tau;
             tau keeps 95 % of known validation bursts.
  combined   unknown if top probability < tau_p OR feature-space surprise
             > tau_d (ml.openset.DistanceScorer); together they keep 95 % of
             known validation bursts (ml.openset.select_combined).

Leave-one-class-out (CV pool only; the frozen test set is not touched):
  for each family X:
    * X is removed from TRAINING entirely (its bursts are never fitted on).
    * Grouped 5-fold CV by session. In each outer fold the model (GBT, no class
      weights) is trained on the other families of the training fold, with
      sigmoid calibration cross-fitted inside the fold (inner grouped 3-fold).
      The thresholds are chosen on the inner out-of-fold scores of the
      training fold: calibrated probabilities, and surprise from a distance
      model fitted on the other inner folds. That data contains no X
      (`check_no_heldout`).
    * On the outer test fold: X's bursts should be rejected as "unknown"; known
      bursts should be accepted and correctly classified; clutter bursts should
      be rejected too.
    * Contact level: tracker contacts in the test fold with >= 3 bursts in the
      table, true class = majority label (evaluation only). A contact is
      unknown if its aggregated confidence < tau (max_prob) or, for combined,
      also if its median burst surprise > tau_d.
  Reported per held-out class and rule: unknown rejection, known false
  rejection, accuracy on accepted known bursts, clutter rejection, the same for
  contacts, and AUROC (known vs unknown) for each score.

The deployable model: the chosen variant trained on all CV families, with both
rules' thresholds from its inner out-of-fold scores, saved for the Tampere and
false-alarm evaluations. Label: "sim-trained".
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from magnull.eval.datasets import AMBIGUOUS, CLUTTER, load
from magnull.eval.train_classifier import N_FOLDS, N_INNER, _git, cross_fitted, proba
from magnull.ml.openset import (UNKNOWN, auroc, check_no_heldout, contact_decision, make_scorer,
                                predict_open, predict_open_combined, select_combined, select_tau)
from magnull.ml.splits import check_disjoint, group_kfold

CALIBRATOR = "sigmoid"          # the variant chosen on CV in the classification step
BALANCED = False
KEEP = 0.95                     # both rules keep 95 % of known validation bursts
MIN_CONTACT_BURSTS = 3
MODEL_PATH = Path("data/ml/chosen_model.pkl")
RULES = ("max_prob", "combined")


def _rate(mask) -> float | None:
    mask = np.asarray(mask)
    return round(float(mask.mean()), 4) if mask.size else None


def fit_open_model(X, lab, groups, idx, classes, seed: int) -> dict:
    """Classifier + calibrator + distance scorer on rows idx, and both rules'
    thresholds from grouped inner out-of-fold scores of idx (never in-sample)."""
    model, cals, oof = cross_fitted(X, lab, groups, idx, classes, BALANCED, seed=seed, return_oof=True)
    cal = cals[CALIBRATOR]
    conf = cal.transform(oof).max(1)
    surprise = np.zeros(len(idx))
    for a, b in group_kfold(groups[idx], n_splits=N_INNER, seed=seed):   # same inner folds
        surprise[b] = make_scorer().fit(X[idx[a]], lab[idx[a]], classes).score(X[idx[b]])
    tau_p, tau_d = select_combined(conf, surprise, KEEP)
    return dict(model=model, calibrator=cal, scorer=make_scorer().fit(X[idx], lab[idx], classes),
                classes=classes, tau=select_tau(conf, KEEP), tau_p=tau_p, tau_d=tau_d, keep=KEEP)


def open_scores(m: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(calibrated probabilities, surprise) for feature rows X."""
    p = m["calibrator"].transform(proba(m["model"], X, m["classes"]))
    s = m["scorer"].score(X) if len(X) else np.zeros(0)
    return p, s


def decide(m: dict, p: np.ndarray, s: np.ndarray, rule: str) -> np.ndarray:
    if rule == "max_prob":
        return predict_open(p, m["classes"], m["tau"])
    return predict_open_combined(p, m["classes"], s, m["tau_p"], m["tau_d"])


def decide_contact(m: dict, p: np.ndarray, s: np.ndarray, rule: str) -> str:
    if rule == "max_prob":
        return contact_decision(p, m["classes"], m["tau"])[0]
    return contact_decision(p, m["classes"], m["tau_p"], s, m["tau_d"])[0]


def leave_one_class_out(t: dict, heldout: str, n_folds: int = N_FOLDS) -> dict:
    lab, X, groups, split = t["label"], t["X"], t["session_id"], t["split"]
    contact = t["contact_id"]
    cv = split == "cv"
    fam = cv & (lab != AMBIGUOUS) & (lab != CLUTTER)
    known_classes = sorted(set(lab[fam]) - {heldout})
    known_idx = np.flatnonzero(fam & (lab != heldout))
    folds = group_kfold(groups[known_idx], n_splits=n_folds)
    per_fold = []
    pooled = {"known": ([], []), "unknown": ([], [])}          # (confidence, surprise)
    for k, (tr, te) in enumerate(folds):
        tr = known_idx[tr]
        in_test = np.isin(groups, list(set(groups[known_idx[te]]))) & cv
        te_known = np.flatnonzero(in_test & fam & (lab != heldout))
        te_unknown = np.flatnonzero(in_test & (lab == heldout))
        te_clutter = np.flatnonzero(in_test & (lab == CLUTTER))
        check_disjoint(groups, tr, np.concatenate([te_known, te_unknown, te_clutter]))
        check_no_heldout(lab[tr], heldout)              # never trained on, thresholds never see X
        m = fit_open_model(X, lab, groups, tr, known_classes, seed=k)
        (pk, sk), (pu, su), (pc, sc) = (open_scores(m, X[r]) for r in (te_known, te_unknown, te_clutter))
        fold = dict(fold=k + 1, tau=round(m["tau"], 4), tau_p=round(m["tau_p"], 4),
                    tau_d=round(m["tau_d"], 3), n_known=int(len(te_known)), n_unknown=int(len(te_unknown)))
        te_fam = np.concatenate([te_known, te_unknown])
        scores = {i: (p, s) for i, p, s in zip(te_fam, np.concatenate([pk, pu]), np.concatenate([sk, su]))}
        for rule in RULES:
            pred_k = decide(m, pk, sk, rule)
            acc = pred_k != UNKNOWN
            c_known, c_unknown = [], []
            for cid in set(contact[te_fam]) - {""}:
                rows = te_fam[contact[te_fam] == cid]
                if len(rows) < MIN_CONTACT_BURSTS:
                    continue
                labels, counts = np.unique(lab[rows], return_counts=True)
                p = np.stack([scores[i][0] for i in rows])
                s = np.array([scores[i][1] for i in rows])
                rejected = decide_contact(m, p, s, rule) == UNKNOWN
                (c_unknown if labels[counts.argmax()] == heldout else c_known).append(rejected)
            fold[rule] = dict(
                unknown_rejected=_rate(decide(m, pu, su, rule) == UNKNOWN),
                known_false_rejection=_rate(~acc),
                accuracy_on_accepted_known=_rate(pred_k[acc] == lab[te_known][acc]),
                clutter_rejected=_rate(decide(m, pc, sc, rule) == UNKNOWN),
                unknown_contacts_rejected=_rate(c_unknown), unknown_contacts=len(c_unknown),
                known_contacts_false_rejection=_rate(c_known), known_contacts=len(c_known))
        per_fold.append(fold)
        for key, p, s in (("known", pk, sk), ("unknown", pu, su)):
            pooled[key][0].append(p.max(1))
            pooled[key][1].append(s)
    ck, sk_all = (np.concatenate(v) for v in pooled["known"])
    cu, su_all = (np.concatenate(v) for v in pooled["unknown"])

    def mean_of(rule, key):
        v = [f[rule][key] for f in per_fold if f[rule][key] is not None]
        return round(float(np.mean(v)), 4) if v else None
    keys = [k for k in per_fold[0]["combined"] if not k.endswith("contacts")]
    return dict(heldout=heldout, trained_on=known_classes, folds=per_fold,
                mean={rule: {key: mean_of(rule, key) for key in keys} for rule in RULES},
                auroc_known_vs_unknown=dict(confidence=round(auroc(ck, cu), 4),
                                            surprise=round(auroc(-sk_all, -su_all), 4)),
                mean_confidence=dict(known=round(float(ck.mean()), 4), unknown=round(float(cu.mean()), 4)),
                median_surprise=dict(known=round(float(np.median(sk_all)), 3),
                                     unknown=round(float(np.median(su_all)), 3)))


def train_chosen(t: dict) -> dict:
    """The deployable sim-trained model: all CV families, both rules' thresholds."""
    lab, X, groups = t["label"], t["X"], t["session_id"]
    idx = np.flatnonzero((t["split"] == "cv") & (lab != AMBIGUOUS) & (lab != CLUTTER))
    m = fit_open_model(X, lab, groups, idx, sorted(set(lab[idx])), seed=7)
    return dict(m, label="sim-trained", dataset_hash=str(t["dataset_hash"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", default="data/ml/sim_v3.npz", type=Path)
    ap.add_argument("--out", default="docs/results/p8_openset_v3.json", type=Path)
    ap.add_argument("--model-out", default=MODEL_PATH, type=Path)
    args = ap.parse_args(argv)
    t0 = time.time()
    t = load(args.table)
    classes = sorted(set(t["label"][(t["label"] != AMBIGUOUS) & (t["label"] != CLUTTER)]))
    loco = []
    for c in classes:
        loco.append(leave_one_class_out(t, c))
        r = loco[-1]
        b, a = r["mean"]["max_prob"], r["mean"]["combined"]
        print(f"held out {c}: rejected {b['unknown_rejected']} -> {a['unknown_rejected']}, known false-"
              f"rejection {b['known_false_rejection']} -> {a['known_false_rejection']}, AUROC "
              f"conf {r['auroc_known_vs_unknown']['confidence']} / surprise "
              f"{r['auroc_known_vs_unknown']['surprise']}", flush=True)
    chosen = train_chosen(t)
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.model_out, "wb") as f:
        pickle.dump(chosen, f)
    res = dict(label="sim-trained", model=f"GBT (no class weights) + {CALIBRATOR} calibration",
               rules=dict(max_prob=f"unknown if top probability < tau; tau keeps {KEEP:.0%} of known "
                                   "validation bursts (P8a baseline)",
                          combined=f"unknown if top probability < tau_p OR surprise > tau_d; together "
                                   f"they keep {KEEP:.0%} of known validation bursts; surprise = "
                                   "-log10 chi-square tail of the Mahalanobis distance to the nearest "
                                   "class (ml/openset.py)"),
               threshold_data="inner out-of-fold scores of the training fold; no held-out class",
               leave_one_class_out=loco,
               deployable=dict(tau=round(chosen["tau"], 4), tau_p=round(chosen["tau_p"], 4),
                               tau_d=round(chosen["tau_d"], 3), classes=chosen["classes"],
                               saved_to=str(args.model_out)),
               test_set="not used (locked)", dataset_hash=str(t["dataset_hash"]),
               command="python -m magnull.eval.openset", git_commit=_git(),
               seconds=round(time.time() - t0, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"deployable: tau {chosen['tau']:.3f}; tau_p {chosen['tau_p']:.3f}, tau_d {chosen['tau_d']:.2f}; "
          f"wrote {args.out} and {args.model_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
