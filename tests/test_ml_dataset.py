"""P8 labelled sim dataset: labelling rules, frozen test split, determinism."""

from dataclasses import replace

import numpy as np
import pytest

from magnull.dsp.detect import Burst
from magnull.eval.datasets import (AMBIGUOUS, CLUTTER, FAMILIES, DatasetConfig, SessionSpec, build,
                                   dataset_hash, label_detection, load, session_specs)
from magnull.sources.simulator import TruthBurst

TINY = DatasetConfig(name="tiny", single_per_family=2, multi_per_family=1, test_fraction=0.5,
                     duration_s=0.15, max_bursts_per_label=30)


def det(t0, t1, f, bw=400e3):
    return Burst(t0, t1, f, bw, f - bw / 2, f + bw / 2, -40.0, 15.0, 50, bw)


TRUTH = {"fhss_fast#0": [TruthBurst(0.0, 0.004, 1e6, 500e3)],
         "fhss_fast#1": [TruthBurst(0.010, 0.014, -3e6, 500e3)],
         "ofdm_video#2": [TruthBurst(0.0, 0.002, 1.1e6, 8e6)]}
FAM = {"fhss_fast#0": "fhss_fast", "fhss_fast#1": "fhss_fast", "ofdm_video#2": "ofdm_video"}


def test_unmatched_detection_is_clutter():
    assert label_detection(det(0.05, 0.051, 5e6), TRUTH, FAM, 0.0) == CLUTTER


def test_overlap_with_two_families_is_ambiguous_but_one_family_is_not():
    # 2 MHz wide, 1.5-3.5 ms: the hop covers 25 % of its box, the OFDM burst 25 %
    edge = det(0.0015, 0.0035, 1.0e6, bw=2e6)
    assert label_detection(edge, TRUTH, FAM, 0.0) == AMBIGUOUS
    assert label_detection(edge, TRUTH, FAM, 0.0, strict=True) == AMBIGUOUS
    assert label_detection(det(0.011, 0.013, -3e6), TRUTH, FAM, 0.0) == "fhss_fast"


def test_dominant_overlap_takes_the_covering_family():
    # fully inside the hop's box (and touching the OFDM burst): >= 70 % covered by the hop
    inside = det(0.0005, 0.0015, 1.0e6, bw=300e3)
    assert label_detection(inside, TRUTH, FAM, 0.0, strict=True) == AMBIGUOUS     # old rule
    assert label_detection(inside, TRUTH, FAM, 0.0) in ("fhss_fast", "ofdm_video")
    assert label_detection(inside, TRUTH, FAM, 0.0) != AMBIGUOUS


def test_frozen_test_sessions_never_enter_the_cv_pool():
    specs = session_specs(DatasetConfig())
    cv = {s.session_id for s in specs if s.split == "cv"}
    test = {s.session_id for s in specs if s.split == "test"}
    assert cv and test and not cv & test
    assert not {s.seed for s in specs if s.split == "cv"} & {s.seed for s in specs if s.split == "test"}


def test_sessions_are_balanced_per_family_with_at_least_20_each():
    specs = session_specs(DatasetConfig())
    for fam in FAMILIES:
        mine = [s for s in specs if s.family == fam]
        assert len(mine) >= 20
        assert {s.scene_type for s in mine} == {"single", "multi"}
    assert len({len([s for s in specs if s.family == f]) for f in FAMILIES}) == 1


def test_hash_changes_with_any_session_parameter():
    specs = session_specs(TINY)
    h = dataset_hash(TINY, specs)
    assert dataset_hash(TINY, specs) == h
    assert dataset_hash(replace(TINY, base_seed=7), session_specs(replace(TINY, base_seed=7))) != h


@pytest.fixture(scope="module")
def tiny_table(tmp_path_factory):
    d = tmp_path_factory.mktemp("ml")
    path, summary = build(TINY, d, quiet=True)
    return d, path, summary


def test_build_twice_gives_same_hash_and_identical_table(tiny_table, tmp_path):
    _, path, summary = tiny_table
    path2, summary2 = build(TINY, tmp_path, quiet=True)            # fresh build elsewhere
    a, b = load(path), load(path2)
    assert summary["dataset_hash"] == summary2["dataset_hash"]
    for k in ("X", "patches", "label", "label_strict", "contact_id", "session_id", "split",
              "true_snr_db"):
        np.testing.assert_array_equal(a[k], b[k])


def test_table_columns_and_split_hygiene(tiny_table):
    _, path, summary = tiny_table
    t = load(path)
    n = len(t["label"])
    assert n > 0 and t["X"].shape[0] == t["patches"].shape[0] == n
    assert set(t["split"]) == {"cv", "test"}
    assert not set(t["session_id"][t["split"] == "cv"]) & set(t["session_id"][t["split"] == "test"])
    assert set(t["scene_type"]) <= {"single", "multi"}
    assert summary["dataset_hash"] == str(t["dataset_hash"])
    assert summary["relabel"]["ambiguous_after"] <= summary["relabel"]["ambiguous_before"]
    assert (t["contact_id"] != "").mean() > 0.5                   # tracker contacts recorded
    for c, info in summary["classes"].items():
        assert info["bursts"] > 0 and info["sessions"] > 0
        assert 0.0 <= info["nan_context_fraction"] <= 1.0


def test_non_drone_narrow_families_sit_on_one_fixed_channel():
    from magnull.eval.datasets import NON_DRONE_FAMILIES, emitters_for
    specs = [s for s in session_specs(DatasetConfig()) if s.scene_type == "single"
             and s.family in ("fixed_carrier", "pulsed_carrier")]
    assert {"fixed_carrier", "pulsed_carrier"} <= set(NON_DRONE_FAMILIES) and specs
    for s in specs:
        (cfg,), fam_of, _ = emitters_for(s)
        assert len(cfg.channels_hz) == 1 and fam_of[cfg.label] == s.family
        if s.family == "pulsed_carrier":
            assert 0.01 <= cfg.hop_interval_s <= 0.2 and cfg.duty <= 0.3


def test_v3_test_sessions_share_no_seed_with_the_scored_v2_test_set():
    v3 = {s.seed for s in session_specs(DatasetConfig()) if s.split == "test"}
    from magnull.eval.datasets import P8A_FAMILIES       # v2 had these four families only
    v2 = {s.seed for s in session_specs(replace(DatasetConfig(), test_seed_base=900_000))
          if s.split == "test" and s.family in P8A_FAMILIES}
    assert v3 and not v3 & v2
