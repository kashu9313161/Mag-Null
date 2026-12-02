"""P8 open set: tau selection, unknown output, AUROC, and the held-out guard."""

import numpy as np
import pytest

from magnull.ml.openset import (UNKNOWN, DistanceScorer, HeldOutLeak, auroc, check_no_heldout,
                                contact_decision, predict_open, predict_open_combined, select_combined,
                                select_tau)


def test_tau_keeps_the_target_share_of_known_validation_bursts():
    conf = np.linspace(0.3, 1.0, 1000)
    tau = select_tau(conf, keep=0.95)
    assert np.mean(conf >= tau) == pytest.approx(0.95, abs=0.002)


def test_low_confidence_becomes_unknown():
    probs = np.array([[0.9, 0.1], [0.55, 0.45]])
    assert list(predict_open(probs, ["a", "b"], tau=0.7)) == ["a", UNKNOWN]


def test_auroc_known_cases():
    assert auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert auroc([0.1, 0.2], [0.9, 0.8]) == 0.0
    assert auroc([0.5, 0.5], [0.5, 0.5]) == 0.5


def test_tau_selection_data_must_not_contain_the_held_out_class():
    check_no_heldout(np.array(["fhss_fast", "oven"]), heldout="fhss_slow")
    with pytest.raises(HeldOutLeak):
        check_no_heldout(np.array(["fhss_fast", "fhss_slow"]), heldout="fhss_slow")


def test_leave_one_class_out_never_trains_on_the_held_out_class(tmp_path):
    from magnull.eval.datasets import DatasetConfig, build, load
    from magnull.eval.openset import leave_one_class_out, train_chosen
    cfg = DatasetConfig(name="tiny_open", single_per_family=3, multi_per_family=2,
                        test_fraction=0.34, duration_s=0.15, max_bursts_per_label=25)
    path, _ = build(cfg, tmp_path, quiet=True)
    t = load(path)
    r = leave_one_class_out(t, "oven", n_folds=3)
    assert "oven" not in r["trained_on"] and len(r["folds"]) == 3
    assert all(0.0 <= f["tau"] <= 1.0 and 0.0 <= f["tau_p"] <= 1.0 for f in r["folds"])
    assert set(r["mean"]) == {"max_prob", "combined"}
    assert set(r["auroc_known_vs_unknown"]) == {"confidence", "surprise"}
    m = train_chosen(t)
    assert m["label"] == "sim-trained" and 0.0 < m["tau"] <= 1.0 and m["tau_p"] <= m["tau"]
    assert np.all(np.isfinite(m["scorer"].score(t["X"][:50])))


def _two_blobs(n=400, seed=0):
    """Two Gaussian classes in 3 'handcrafted' + 2 'context' features."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0, 1, (n, 5)), rng.normal(6, 1, (n, 5))])
    y = np.array(["a"] * n + ["b"] * n)
    return X, y


def test_distance_is_small_near_a_class_and_large_far_from_all():
    X, y = _two_blobs()
    sc = DistanceScorer([0, 1, 2], [3, 4]).fit(X, y, ["a", "b"])
    near = sc.score(np.array([[0.1, -0.2, 0.0, 0.3, 0.1], [6.0, 6.1, 5.9, 6.0, 6.2]]))
    far = sc.score(np.array([[30.0, -30.0, 30.0, 0.0, 0.0]]))      # far from both classes
    assert np.all(near < 2) and far[0] > 10


def test_missing_context_uses_the_handcrafted_regime():
    X, y = _two_blobs()
    sc = DistanceScorer([0, 1, 2], [3, 4]).fit(X, y, ["a", "b"])
    row = np.array([[0.0, 0.0, 0.0, np.nan, np.nan]])
    assert np.isfinite(sc.score(row)[0]) and sc.score(row)[0] < 2
    # Context that is wildly off only counts when it is present
    assert sc.score(np.array([[0.0, 0.0, 0.0, 40.0, 40.0]]))[0] > 10


def test_combined_thresholds_keep_the_target_share():
    rng = np.random.default_rng(1)
    conf, surprise = rng.uniform(0.3, 1.0, 5000), rng.exponential(1.0, 5000)
    tau_p, tau_d = select_combined(conf, surprise, keep=0.95)
    kept = (conf >= tau_p) & (surprise <= tau_d)
    assert kept.mean() == pytest.approx(0.95, abs=0.003)
    assert np.mean(conf < tau_p) == pytest.approx(0.025, abs=0.003)   # half the budget


def test_either_test_can_reject():
    probs = np.array([[0.9, 0.1], [0.55, 0.45], [0.95, 0.05]])
    out = predict_open_combined(probs, ["a", "b"], np.array([0.5, 0.5, 9.0]), tau_p=0.7, tau_d=3.0)
    assert list(out) == ["a", UNKNOWN, UNKNOWN]


def test_contact_rejected_on_median_surprise_even_when_confident():
    probs = np.tile([0.8, 0.2], (10, 1))                    # aggregated posterior ~1.0
    assert contact_decision(probs, ["a", "b"], 0.5)[0] == "a"            # baseline accepts
    lab, conf, med = contact_decision(probs, ["a", "b"], 0.5, np.full(10, 8.0), 3.0)
    assert lab == UNKNOWN and conf > 0.99 and med == 8.0
