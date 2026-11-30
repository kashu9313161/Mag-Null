"""Why does one CV fold score lower? Composition analysis (no training).

    python -m magnull.eval.fold_analysis     -> docs/results/p8_fold_analysis.json

For each outer CV fold (the same grouped folds as train_classifier) it reports
sessions, multi-emitter share, true-SNR distribution and class mix, plus the
accuracy the fold WOULD get if every class kept its pooled CV recall
("class-mix expected accuracy"). Comparing that with the fold's measured
accuracy separates "this fold holds more of the hard classes" from everything
else (SNR, specific sessions). Inputs: the dataset table and the measured
per-fold accuracy / per-class recall in p8_classification.json.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from magnull.eval.datasets import AMBIGUOUS, CLUTTER, load
from magnull.eval.train_classifier import N_FOLDS, _git
from magnull.ml.splits import group_kfold


def main() -> int:
    t = load(Path("data/ml/sim_v1.npz"))
    res_c = json.loads(Path("docs/results/p8_classification.json").read_text(encoding="utf-8"))
    recall = {c: v["recall"] for c, v in res_c["cv"]["gbt"]["per_class"].items()}
    measured = res_c["chosen"]["folds"]["accuracy"]["per_fold"]
    lab = t["label"]
    cv = np.flatnonzero((t["split"] == "cv") & (lab != AMBIGUOUS) & (lab != CLUTTER))
    g = t["session_id"]
    folds = []
    for k, (_, te) in enumerate(group_kfold(g[cv], n_splits=N_FOLDS)):
        r = cv[te]
        mix = Counter(lab[r].tolist())
        n = len(r)
        expected = sum(recall[c] * m for c, m in mix.items()) / n
        snr = t["true_snr_db"][r]
        folds.append(dict(
            fold=k + 1, sessions=int(len(set(g[r]))), rows=int(n),
            multi_row_share=round(float(np.mean(t["scene_type"][r] == "multi")), 3),
            hopper_share=round((mix["fhss_fast"] + mix["fhss_slow"]) / n, 3),
            class_mix={c: int(v) for c, v in sorted(mix.items())},
            true_snr_median_db=round(float(np.nanmedian(snr)), 2),
            true_snr_below_5db_share=round(float(np.mean(snr < 5)), 3),
            measured_accuracy=measured[k], class_mix_expected_accuracy=round(expected, 4),
            unexplained_gap=round(measured[k] - expected, 4)))
    low = min(folds, key=lambda f: f["measured_accuracy"])
    others = [f for f in folds if f is not low]
    res = dict(
        folds=folds, lowest_fold=low["fold"],
        finding=(f"Fold {low['fold']} has the highest hopper share ({low['hopper_share']:.0%} vs "
                 f"{min(f['hopper_share'] for f in others):.0%}-{max(f['hopper_share'] for f in others):.0%}) "
                 f"and the lowest median true SNR ({low['true_snr_median_db']} dB). Class mix alone "
                 f"predicts {low['class_mix_expected_accuracy']:.3f}, so it explains "
                 f"{res_c['chosen']['folds']['accuracy']['mean'] - low['class_mix_expected_accuracy']:.3f} "
                 f"of the drop; the remaining {-low['unexplained_gap']:.3f} is consistent with its "
                 f"lower SNR but is NOT proven by this analysis (it needs per-session predictions)."),
        command="python -m magnull.eval.fold_analysis", git_commit=_git(),
        dataset_hash=str(t["dataset_hash"]))
    out = Path("docs/results/p8_fold_analysis.json")
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(res["finding"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
