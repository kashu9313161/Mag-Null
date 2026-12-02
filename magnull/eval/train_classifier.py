"""P8 classification evaluation: GBT variants vs the rule baseline (sim-trained).

    python -m magnull.eval.train_classifier                        # CV only
    python -m magnull.eval.train_classifier --score-test --reason "..."   # + frozen test, logged

Protocol (every number in docs/results/p8_classification.json comes from here):
  1. Training and macro-F1 use the dataset FAMILIES only. Ambiguous bursts are
     excluded. Clutter (false detections) is reported separately: how often it
     occurs and which family it gets assigned, with what confidence (open-set
     rejection is evaluated in its own step).
  2. Grouped 5-fold CV on the CV pool only (ml.splits, by session). For each
     outer fold, calibrators are CROSS-FITTED inside the training fold: grouped
     3-fold inner CV gives out-of-fold probabilities for the whole training fold,
     every calibrator is fitted on those, and the final model is refit on the
     whole training fold. No calibrator ever sees the outer test fold.
  3. Variants: class weights {none, balanced} x calibrator {none, temperature
     (on log-probs), sigmoid, isotonic}. The chosen variant is the lowest CV
     Brier among variants within 0.01 of the best CV macro-F1 (ECE reported too).
     Every variant's CV numbers are recorded.
  4. The frozen TEST sessions are only scored with --score-test and a reason;
     every scoring is appended to `test_evaluations` (time, commit, reason).
  5. Also reported: per-class P/R/F1, confusion matrix, accuracy vs true SNR with
     burst counts per bin, single- vs multi-emitter accuracy, 95 % bootstrap CIs
     over SESSIONS for accuracy and macro-F1, CV vs test scene mix and SNR
     distribution, rule baseline on the coarse task, and contact-level accuracy
     (tracker contacts, summed calibrated log-probabilities) after 1, 5, 20 bursts.
  6. When the table has more classes than P8a's four (dataset v3 adds two
     non-drone families): "does adding classes hurt the original four?" On the
     SAME outer folds, the chosen variant is also trained on the P8a four only,
     and both models are scored on the P8a-four rows (a P8a burst predicted as
     a new family counts as wrong). Per-fold paired difference, same noise rule.
"""

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from magnull.eval.datasets import AMBIGUOUS, CLUTTER, FAMILIES, NON_DRONE_FAMILIES, P8A_FAMILIES, load
from magnull.eval.metrics import accuracy_by_bins, accuracy_by_group, report
from magnull.ml import cnn
from magnull.ml.calibration import CALIBRATORS, apply_temperature, brier, ece, fit_temperature, softmax
from magnull.ml.models import COARSE, make_gbt, rule_baseline
from magnull.ml.splits import check_disjoint, group_holdout, group_kfold

SNR_EDGES = np.arange(0, 30, 5.0)        # 0-5, ..., 20-25 dB (true in-band SNR)
N_FOLDS, N_INNER = 5, 3
F1_TOLERANCE = 0.01
CONTACT_K = (1, 5, 20)
N_BOOT = 1000


def _git() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:                                           # noqa: BLE001
        return "unknown"


def proba(model, X, classes) -> np.ndarray:
    """Probabilities in `classes` order (a class absent from training gets 0)."""
    out = np.zeros((len(X), len(classes)))
    if len(X) == 0:
        return out
    p = model.predict_proba(X)
    for j, c in enumerate(model.classes_):
        out[:, classes.index(c)] = p[:, j]
    return out


def cross_fitted(X, y, groups, idx, classes, balanced, seed, return_oof=False):
    """(final model fitted on idx, {calibrator name: fitted calibrator}[, inner OOF probs]).
    Calibrators are fitted on grouped inner out-of-fold probabilities of idx."""
    oof = np.zeros((len(idx), len(classes)))
    for k, (a, b) in enumerate(group_kfold(groups[idx], n_splits=N_INNER, seed=seed)):
        m = make_gbt(seed * 10 + k, balanced).fit(X[idx[a]], y[idx[a]])
        oof[b] = proba(m, X[idx[b]], classes)
    yi = np.array([classes.index(c) for c in y[idx]])
    cals = {name: cls().fit(oof, yi) for name, cls in CALIBRATORS.items()}
    final = make_gbt(seed, balanced).fit(X[idx], y[idx])
    return (final, cals, oof) if return_oof else (final, cals)


def macro_f1(y, pred, classes) -> float:
    return report(y, pred, classes)["macro_f1"]


def bootstrap_ci(y, pred, groups, classes, n=N_BOOT, seed=0) -> dict:
    """95 % CI of accuracy and macro-F1, resampling SESSIONS with replacement."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    by = {g: np.flatnonzero(groups == g) for g in uniq}
    acc, f1 = [], []
    for _ in range(n):
        idx = np.concatenate([by[g] for g in rng.choice(uniq, len(uniq))])
        acc.append(np.mean(y[idx] == pred[idx]))
        f1.append(macro_f1(y[idx], pred[idx], classes))
    q = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    return dict(accuracy_95ci=q(acc), macro_f1_95ci=q(f1), resampled_unit="session", n_boot=n)


def contact_level(probs, y, contact, start, classes) -> dict:
    """Accuracy of the contact's class after its first k bursts, from summed
    calibrated log-probabilities. Contacts come from the TRACKER; their true class
    is the majority family of their bursts (evaluation only)."""
    out = {f"after_{k}": {} for k in CONTACT_K}
    totals = {k: [0, 0] for k in CONTACT_K}
    per = {k: {c: [0, 0] for c in classes} for k in CONTACT_K}
    for cid in np.unique(contact[contact != ""]):
        idx = np.flatnonzero(contact == cid)
        idx = idx[np.argsort(start[idx])]
        labels, counts = np.unique(y[idx], return_counts=True)
        truth = labels[counts.argmax()]
        logp = np.cumsum(np.log(np.clip(probs[idx], 1e-9, 1.0)), axis=0)
        for k in CONTACT_K:
            if len(idx) >= k:
                ok = classes[int(logp[k - 1].argmax())] == truth
                totals[k][0] += ok; totals[k][1] += 1
                per[k][truth][0] += ok; per[k][truth][1] += 1
    for k in CONTACT_K:
        c, n = totals[k]
        out[f"after_{k}"] = dict(contacts=n, accuracy=round(c / n, 4) if n else None,
                                 per_class={cl: dict(contacts=v[1], accuracy=round(v[0] / v[1], 4) if v[1] else None)
                                            for cl, v in per[k].items()})
    out["note"] = "contacts = live tracker output; only bursts present in the (per-session capped) table are used"
    return out


def mix(t, rows) -> dict:
    scene = t["scene_type"][rows]
    snr = t["true_snr_db"][rows]
    hist = [int(((snr >= lo) & (snr < hi)).sum()) for lo, hi in zip(SNR_EDGES[:-1], SNR_EDGES[1:])]
    return dict(rows=int(len(rows)), multi_share=round(float(np.mean(scene == "multi")), 4),
                snr_bins_db=[[float(a), float(b)] for a, b in zip(SNR_EDGES[:-1], SNR_EDGES[1:])],
                snr_bin_counts=hist, snr_median_db=round(float(np.nanmedian(snr)), 2))


def full_block(name, y, pred, raw, cal, classes, snr, scene, X, groups) -> dict:
    yi = np.array([classes.index(c) for c in y])
    coarse_classes = ["hopper", "wideband", "swept", "other"]
    return dict(
        split=name,
        gbt=dict(report(y, pred, classes),
                 calibration=dict(ece_before=round(ece(raw, yi), 4), ece_after=round(ece(cal, yi), 4),
                                  brier_before=round(brier(raw, yi), 4), brier_after=round(brier(cal, yi), 4)),
                 bootstrap=bootstrap_ci(y, pred, groups, classes),
                 accuracy_vs_true_snr_db=accuracy_by_bins(y, pred, snr, SNR_EDGES),
                 accuracy_by_scene_type=accuracy_by_group(y, pred, scene)),
        coarse_task=dict(
            note="hopper / wideband / swept / other: the most the rule baseline can say",
            gbt=report(np.array([COARSE[c] for c in y]), np.array([COARSE[c] for c in pred]), coarse_classes),
            rule_baseline=report(np.array([COARSE[c] for c in y]), rule_baseline(X), coarse_classes)))


def clutter_report(probs, classes) -> dict:
    if len(probs) == 0:
        return dict(count=0)
    pred = np.array(classes)[probs.argmax(1)]
    return dict(count=int(len(probs)),
                predicted_as={c: int((pred == c).sum()) for c in classes},
                mean_confidence=round(float(probs.max(1).mean()), 4),
                note="families only were trained; open-set rejection is evaluated separately")


TRAINING_DATA = dict(
    source="simulator only (magnull.eval.datasets, dataset version in dataset_hash)",
    label="sim-trained",
    classes=list(FAMILIES),
    non_drone_classes=list(NON_DRONE_FAMILIES),
    class_meaning="ILLUSTRATIVE simulated waveform families with overlapping parameter ranges; "
                  "not drone models and not real protocols",
    not_trained_on="any real RF recording; clutter (false detections) and ambiguous bursts are "
                   "excluded from training",
    validity="numbers describe performance on the simulator's families only; real-RF performance "
             "is unmeasured until phase 8b (DroneDetect)")

CNN_NOTE = ("The CNN sees one burst's 32x64 spectrogram patch only, so it has none of the "
            "inter-burst timing (hop interval, duty cycle, channel count) that separates the "
            "overlapping hopper families, and ~12k training patches is little data for learning "
            "from pixels; the GBT gets those timing features directly.")


def fold_stats(per_fold: list[dict]) -> dict:
    """Mean and standard deviation over outer folds for each metric."""
    out = {}
    for m in per_fold[0]:
        v = np.array([f[m] for f in per_fold], dtype=float)
        out[m] = dict(mean=round(float(v.mean()), 4), std=round(float(v.std(ddof=1)), 4),
                      per_fold=[round(float(x), 4) for x in v])
    return out


def fold_metrics(probs, lab, rows_by_fold, classes) -> list[dict]:
    """Accuracy / macro-F1 / ECE / Brier on each outer fold's family rows."""
    out = []
    for rows in rows_by_fold:
        p, y = probs[rows], lab[rows]
        yi = np.array([classes.index(c) for c in y])
        pred = np.array(classes)[p.argmax(1)]
        out.append(dict(accuracy=float(np.mean(pred == y)), macro_f1=macro_f1(y, pred, classes),
                        ece=ece(p, yi), brier=brier(p, yi)))
    return out


def paired_vs(chosen: list[dict], other: list[dict]) -> dict:
    """Per-fold paired difference (other - chosen). 'within_noise' when the mean
    difference is smaller than 2 standard errors of the per-fold differences."""
    out = {}
    for m in chosen[0]:
        d = np.array([o[m] - c[m] for o, c in zip(other, chosen)])
        se = d.std(ddof=1) / np.sqrt(len(d))
        out[m] = dict(mean_diff=round(float(d.mean()), 4), se=round(float(se), 4),
                      within_noise=bool(abs(d.mean()) < 2 * se))
    return out


def cnn_cv(t, folds, cv_fam, fam, clutter, classes, groups) -> dict:
    """Same outer grouped folds as the GBT. Inside each training fold, 25 % of its
    sessions are held out for early stopping AND temperature scaling (logits ->
    calibrated probabilities); the outer test fold is never seen."""
    lab, patches = t["label"], t["patches"]
    raw = np.zeros((len(lab), len(classes)))
    cal = np.zeros_like(raw)
    epochs, temps, fold_rows = [], [], []
    for k, (tr, te) in enumerate(folds):
        tr = cv_fam[tr]
        te_rows = np.flatnonzero(np.isin(groups, list(set(groups[cv_fam[te]]))) & (fam | clutter))
        fit, val = group_holdout(groups, tr, frac=0.25, seed=k)
        yi = lambda idx: np.array([classes.index(c) for c in lab[idx]])
        model = cnn.PatchCNN(len(classes), seed=k).fit(patches[fit], yi(fit), patches[val], yi(val))
        temp = fit_temperature(model.predict_logits(patches[val]), yi(val))
        logits = model.predict_logits(patches[te_rows])
        raw[te_rows], cal[te_rows] = softmax(logits), apply_temperature(logits, temp)
        epochs.append(model.epochs_run)
        fold_rows.append(cv_fam[te])
        temps.append(round(temp, 3))
    y = lab[cv_fam]
    pred = np.array(classes)[cal[cv_fam].argmax(1)]
    yi_cv = np.array([classes.index(c) for c in y])
    clutter_cv = np.intersect1d(np.flatnonzero(t["split"] == "cv"), np.flatnonzero(clutter))
    return dict(
        model="small CNN on 32x64 spectrogram patches (ml/cnn.py), temperature-scaled",
        why_it_underperforms=CNN_NOTE,
        per_fold=fold_metrics(cal, lab, fold_rows, classes),
        epochs_per_fold=epochs, temperature_per_fold=temps,
        cv=dict(report(y, pred, classes),
                calibration=dict(ece_before=round(ece(raw[cv_fam], yi_cv), 4),
                                 ece_after=round(ece(cal[cv_fam], yi_cv), 4),
                                 brier_before=round(brier(raw[cv_fam], yi_cv), 4),
                                 brier_after=round(brier(cal[cv_fam], yi_cv), 4)),
                bootstrap=bootstrap_ci(y, pred, groups[cv_fam], classes),
                accuracy_vs_true_snr_db=accuracy_by_bins(y, pred, t["true_snr_db"][cv_fam], SNR_EDGES),
                accuracy_by_scene_type=accuracy_by_group(y, pred, t["scene_type"][cv_fam]),
                clutter=clutter_report(cal[clutter_cv], classes),
                contact_level=contact_level(cal[cv_fam], y, t["contact_id"][cv_fam],
                                            t["start_s"][cv_fam], classes)))


def added_classes_check(X, lab, groups, folds, cv_fam, classes, p_all, balanced, cal_name) -> dict:
    """Section 6 of the protocol: the all-classes model vs a P8a-four model,
    both scored on the P8a-four rows of each outer test fold."""
    four = list(P8A_FAMILIES)
    is_four = np.isin(lab, four)
    per_all, per_four = [], []
    for k, (tr, te) in enumerate(folds):
        tr4 = cv_fam[tr][is_four[cv_fam[tr]]]
        rows = cv_fam[te][is_four[cv_fam[te]]]
        model, cals = cross_fitted(X, lab, groups, tr4, four, balanced, seed=k)
        p4 = cals[cal_name].transform(proba(model, X[rows], four))
        y = lab[rows]
        for per, pred in ((per_four, np.array(four)[p4.argmax(1)]),
                          (per_all, np.array(classes)[p_all[rows].argmax(1)])):
            per.append(dict(accuracy=float(np.mean(pred == y)), macro_f1=macro_f1(y, pred, four)))
    return dict(rows="P8a-four bursts of each outer CV test fold", p8a_four_model=fold_stats(per_four),
                all_classes_model=fold_stats(per_all),
                all_minus_four_paired=paired_vs(per_four, per_all),
                note="negative mean_diff = adding classes cost accuracy on the original four")


def evaluate(table: Path, n_folds: int = N_FOLDS, score_test: bool = False,
             with_cnn: bool = False) -> dict:
    t = load(table)
    lab = t["label"]
    fam = (lab != AMBIGUOUS) & (lab != CLUTTER)
    clutter = lab == CLUTTER
    X, groups, split = t["X"], t["session_id"], t["split"]
    classes = sorted(set(lab[fam]))
    cv_all, test_all = np.flatnonzero(split == "cv"), np.flatnonzero(split == "test")
    check_disjoint(groups, cv_all, test_all)
    cv_fam = np.intersect1d(cv_all, np.flatnonzero(fam))

    variants = [(w, c) for w in (False, True) for c in CALIBRATORS]
    oof = {v: np.zeros((len(lab), len(classes))) for v in variants}
    raw_oof = {w: np.zeros((len(lab), len(classes))) for w in (False, True)}
    folds = group_kfold(groups[cv_fam], n_splits=n_folds)
    fold_groups = [set(groups[cv_fam[te]]) for _, te in folds]
    for k, (tr, te) in enumerate(folds):
        tr = cv_fam[tr]
        te_rows = np.flatnonzero(np.isin(groups, list(fold_groups[k])) & (fam | clutter))  # + clutter
        check_disjoint(groups, tr, te_rows)
        for w in (False, True):
            model, cals = cross_fitted(X, lab, groups, tr, classes, w, seed=k)
            raw = proba(model, X[te_rows], classes)
            raw_oof[w][te_rows] = raw
            for c, cal in cals.items():
                oof[(w, c)][te_rows] = cal.transform(raw)

    yi = np.array([classes.index(c) for c in lab[cv_fam]])
    rows_by_fold = [cv_fam[te] for _, te in folds]
    per_fold_v = {v: fold_metrics(oof[v], lab, rows_by_fold, classes) for v in variants}
    table_v = []
    for w, c in variants:
        p = oof[(w, c)][cv_fam]
        pred = np.array(classes)[p.argmax(1)]
        table_v.append(dict(class_weight="balanced" if w else "none", calibrator=c,
                            accuracy=round(float(np.mean(pred == lab[cv_fam])), 4),
                            macro_f1=macro_f1(lab[cv_fam], pred, classes),
                            ece=round(ece(p, yi), 4), brier=round(brier(p, yi), 4),
                            folds=fold_stats(per_fold_v[(w, c)])))
    best_f1 = max(v["macro_f1"] for v in table_v)
    chosen = min((v for v in table_v if v["macro_f1"] >= best_f1 - F1_TOLERANCE), key=lambda v: v["brier"])
    w_ch, c_ch = chosen["class_weight"] == "balanced", chosen["calibrator"]

    p_cv = oof[(w_ch, c_ch)]
    pred_cv = np.array(classes)[p_cv[cv_fam].argmax(1)]
    cv = full_block("cv_out_of_fold", lab[cv_fam], pred_cv, raw_oof[w_ch][cv_fam], p_cv[cv_fam], classes,
                    t["true_snr_db"][cv_fam], t["scene_type"][cv_fam], X[cv_fam], groups[cv_fam])
    cv["clutter"] = clutter_report(p_cv[np.intersect1d(cv_all, np.flatnonzero(clutter))], classes)
    cv["contact_level"] = contact_level(p_cv[cv_fam], lab[cv_fam], t["contact_id"][cv_fam],
                                        t["start_s"][cv_fam], classes)

    chosen_key = (w_ch, c_ch)
    noise = {f"{'balanced' if w else 'none'}+{c}": paired_vs(per_fold_v[chosen_key], per_fold_v[(w, c)])
             for w, c in variants if (w, c) != chosen_key}
    res = dict(model="gradient-boosted trees (HistGradientBoostingClassifier)", label="sim-trained",
               training_data=TRAINING_DATA, variants_vs_chosen_paired_folds=noise,
               noise_rule="per-fold paired difference; within noise if |mean| < 2 standard errors (5 folds)",
               classes=classes, n_folds=n_folds, inner_folds_for_calibration=N_INNER,
               selection_rule=f"lowest CV Brier among variants within {F1_TOLERANCE} of best CV macro-F1",
               variants_cv=table_v, chosen=chosen,
               excluded=dict(ambiguous=int((lab == AMBIGUOUS).sum())),
               sessions=dict(cv=int(len(set(groups[cv_all]))), test=int(len(set(groups[test_all])))),
               mix=dict(cv=mix(t, cv_fam), test=mix(t, np.intersect1d(test_all, np.flatnonzero(fam)))),
               cv=cv, dataset_hash=str(t["dataset_hash"]))

    if set(classes) > set(P8A_FAMILIES):
        res["added_classes_vs_p8a_four"] = added_classes_check(
            X, lab, groups, folds, cv_fam, classes, oof[chosen_key], w_ch, c_ch)

    if with_cnn:
        res["cnn"] = cnn_cv(t, folds, cv_fam, fam, clutter, classes, groups)
        res["cnn"]["folds"] = fold_stats(res["cnn"]["per_fold"])
        res["cnn"]["vs_chosen_paired_folds"] = paired_vs(per_fold_v[chosen_key], res["cnn"].pop("per_fold"))
        g, c = res["cv"]["gbt"], res["cnn"]["cv"]
        res["gbt_vs_cnn_cv"] = {name: dict(accuracy=b["accuracy"], macro_f1=b["macro_f1"],
                                           ece=b["calibration"]["ece_after"],
                                           brier=b["calibration"]["brier_after"],
                                           contacts_after_20=b["contact_level"]["after_20"]["accuracy"])
                                for name, b in (("gbt", {**g, "contact_level": res["cv"]["contact_level"]}),
                                                ("cnn", c))}

    if score_test:
        test_fam = np.intersect1d(test_all, np.flatnonzero(fam))
        model, cals = cross_fitted(X, lab, groups, cv_fam, classes, w_ch, seed=99)
        raw_t = proba(model, X[test_fam], classes)
        p_t = cals[c_ch].transform(raw_t)
        pred_t = np.array(classes)[p_t.argmax(1)]
        test = full_block("frozen_test", lab[test_fam], pred_t, raw_t, p_t, classes,
                          t["true_snr_db"][test_fam], t["scene_type"][test_fam], X[test_fam],
                          groups[test_fam])
        test_clutter = np.intersect1d(test_all, np.flatnonzero(clutter))
        test["clutter"] = clutter_report(cals[c_ch].transform(proba(model, X[test_clutter], classes)),
                                         classes)
        test["contact_level"] = contact_level(p_t, lab[test_fam], t["contact_id"][test_fam],
                                              t["start_s"][test_fam], classes)
        res["test"] = test
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", default="data/ml/sim_v3.npz", type=Path)
    ap.add_argument("--out", default="docs/results/p8_classification_v3.json", type=Path)
    ap.add_argument("--score-test", action="store_true", help="score the frozen test set (logged)")
    ap.add_argument("--reason", default="", help="required with --score-test")
    ap.add_argument("--cnn", action="store_true", help='also train the CNN (needs pip install -e ".[cnn]")')
    args = ap.parse_args(argv)
    if args.score_test and not args.reason.strip():
        ap.error("--score-test needs --reason: every look at the frozen test set is logged")
    previous = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    log = previous.get("test_evaluations", [])
    if not log and "test" in previous:          # the commit-5 run scored test before the log existed
        commit = previous.get("git_commit", "unknown")
        try:
            when = subprocess.run(["git", "show", "-s", "--format=%cI", commit], capture_output=True,
                                  text=True, check=True).stdout.strip()
        except Exception:                                       # noqa: BLE001
            when = "unknown"
        log.append(dict(timestamp=when, git_commit=commit, dataset_hash=previous.get("dataset_hash"),
                        reason="commit 5: first GBT baseline, scored before the test-set lock "
                               "(results superseded)"))
    t0 = time.time()
    if args.cnn and not cnn.available():
        ap.error('--cnn needs torch: pip install -e ".[cnn]"')
    res = evaluate(args.table, score_test=args.score_test, with_cnn=args.cnn)
    if args.score_test:
        log.append(dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        git_commit=_git(), reason=args.reason, dataset_hash=res["dataset_hash"],
                        chosen=res["chosen"]))
    elif "test" in previous:                    # keep the last logged test result, unchanged
        res["test"] = previous["test"]
        res["test_previous_note"] = ("frozen test NOT re-scored in this run; 'test' is the last "
                                     "logged scoring (see test_evaluations)")
    cmd = f"python -m magnull.eval.train_classifier --table {args.table}"
    if args.score_test:
        cmd += f' --score-test --reason "{args.reason}"'
    res.update(test_evaluations=log, command=cmd, git_commit=_git(), seconds=round(time.time() - t0, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("chosen:", res["chosen"])
    if "added_classes_vs_p8a_four" in res:
        print("adding classes vs P8a four:", json.dumps(res["added_classes_vs_p8a_four"]["all_minus_four_paired"]))
    if "gbt_vs_cnn_cv" in res:
        print("GBT vs CNN (CV):", json.dumps(res["gbt_vs_cnn_cv"]))
    for v in res["variants_cv"]:
        print(" ", v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
