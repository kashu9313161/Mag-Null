"""P8 baselines: rule baseline mapping, metrics, and the grouped evaluation run."""

import numpy as np
import pytest

from magnull.eval.datasets import DatasetConfig, build
from magnull.eval.metrics import accuracy_by_bins, report
from magnull.eval.train_classifier import evaluate
from magnull.ml.features import FEATURE_NAMES
from magnull.ml.models import rule_baseline


def row(bw, ratio, channels):
    x = np.full(len(FEATURE_NAMES), np.nan, dtype=np.float32)
    x[FEATURE_NAMES.index("log_bandwidth")] = np.log(bw)
    x[FEATURE_NAMES.index("extent_ratio")] = ratio
    x[FEATURE_NAMES.index("n_channels")] = channels
    return x


def test_rule_baseline_follows_waveform_type_order():
    X = np.stack([row(500e3, 1.0, 12), row(8e6, 1.0, 1), row(3e6, 0.05, 1),
                  row(500e3, 1.0, np.nan), row(500e3, 1.0, 2)])
    assert list(rule_baseline(X)) == ["hopper", "wideband", "swept", "other", "other"]


def test_report_counts_and_f1():
    r = report(np.array(["a", "a", "b", "b"]), np.array(["a", "b", "b", "b"]), ["a", "b"])
    assert r["accuracy"] == 0.75 and r["confusion"]["matrix"] == [[1, 1], [0, 2]]
    assert r["per_class"]["a"] == dict(precision=1.0, recall=0.5, f1=pytest.approx(0.6667, abs=1e-4),
                                       support=2)


def test_accuracy_by_bins_skips_nan():
    b = accuracy_by_bins(["a", "a", "b"], ["a", "b", "b"], [1.0, 6.0, np.nan], [0, 5, 10])
    assert [(x["n"], x["accuracy"]) for x in b] == [(1, 1.0), (1, 0.0)]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    cfg = DatasetConfig(name="tiny_eval", single_per_family=3, multi_per_family=2,
                        test_fraction=0.34, duration_s=0.15, max_bursts_per_label=25)
    path, _ = build(cfg, tmp_path_factory.mktemp("ml"), quiet=True)
    return path


def test_grouped_evaluation_runs_and_reports_everything(tiny):
    res = evaluate(tiny, n_folds=3, score_test=True)
    assert res["label"] == "sim-trained" and res["dataset_hash"]
    assert "clutter" not in res["classes"]                       # families only
    assert len(res["variants_cv"]) == 8 and res["chosen"] in res["variants_cv"]
    for split in ("cv", "test"):
        g = res[split]["gbt"]
        assert set(g["calibration"]) == {"ece_before", "ece_after", "brier_before", "brier_after"}
        assert g["bootstrap"]["resampled_unit"] == "session"
        assert all("n" in b for b in g["accuracy_vs_true_snr_db"])
        assert "rule_baseline" in res[split]["coarse_task"]
        assert "after_1" in res[split]["contact_level"]
    assert set(res["mix"]) == {"cv", "test"}


def test_cv_only_run_does_not_touch_the_test_set(tiny):
    res = evaluate(tiny, n_folds=3)
    assert "test" not in res


def test_scoring_test_requires_a_reason(tiny, tmp_path):
    from magnull.eval.train_classifier import main
    with pytest.raises(SystemExit):
        main(["--table", str(tiny), "--out", str(tmp_path / "r.json"), "--score-test"])


def test_contact_level_accumulates_evidence():
    from magnull.eval.train_classifier import contact_level
    classes = ["a", "b"]
    # one contact of class a: first burst says b weakly, the next four say a
    probs = np.array([[0.4, 0.6]] + [[0.8, 0.2]] * 4)
    r = contact_level(probs, np.array(["a"] * 5), np.array(["s/C1"] * 5), np.arange(5.0), classes)
    assert r["after_1"]["accuracy"] == 0.0 and r["after_5"]["accuracy"] == 1.0
    assert r["after_20"]["contacts"] == 0
