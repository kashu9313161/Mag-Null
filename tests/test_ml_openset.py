"""P8 open set: tau selection, unknown output, AUROC, and the held-out guard."""

import numpy as np
import pytest

from magnull.ml.openset import UNKNOWN, HeldOutLeak, auroc, check_no_heldout, predict_open, select_tau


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
    assert all(0.0 <= f["tau"] <= 1.0 for f in r["folds"])
    m = train_chosen(t)
    assert m["label"] == "sim-trained" and 0.0 < m["tau"] <= 1.0
