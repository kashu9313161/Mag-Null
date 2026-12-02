"""P8 false alarms and the real-RF open-set check (tiny, no real recording)."""

import pickle
from dataclasses import replace

import numpy as np
import pytest

from magnull.eval import false_alarms as FA


def test_rule_of_three_when_nothing_is_seen():
    r = FA.rate(0, 10.0)
    assert r["per_hour"] is None and r["upper_95_per_hour"] == pytest.approx(0.3)
    assert FA.rate(5, 10.0)["per_hour"] == 0.5


def test_non_drone_scenes_contain_no_drone_family_emitter():
    for sc in FA.SCENARIOS:
        for cfg in FA.emitters(sc, 1):
            assert cfg.label in ("oven", "carrier", "chirp", "wideband")
    assert FA.emitters("noise_only", 1) == []


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    from magnull.eval.datasets import DatasetConfig, build, load
    from magnull.eval.openset import train_chosen
    d = tmp_path_factory.mktemp("fa")
    cfg = DatasetConfig(name="tiny_fa", single_per_family=3, multi_per_family=2, test_fraction=0.34,
                        duration_s=0.15, max_bursts_per_label=25)
    path, _ = build(cfg, d, quiet=True)
    m = d / "model.pkl"
    with open(m, "wb") as f:
        pickle.dump(train_chosen(load(path)), f)
    return m


def test_a_short_chunk_runs_end_to_end(tiny_model, monkeypatch):
    monkeypatch.setattr(FA, "CHUNK_S", 0.3)
    r = FA.run_chunk((0, "oven_plus_carrier", 3, str(tiny_model)))
    assert r["bursts"] > 0
    for rule in ("max_prob", "combined"):
        assert r["rules"][rule]["burst_false_alarms"] <= r["bursts"]
        assert sum(r["rules"][rule]["burst_assigned"].values()) == r["bursts"]
    s = FA.summarize([r])
    assert s["all"]["chunks"] == 1 and "combined" in s["all"]


@pytest.mark.parametrize("scenario", FA.NEVER_TRAINED)
def test_never_trained_scenes_run(tiny_model, monkeypatch, scenario):
    monkeypatch.setattr(FA, "CHUNK_S", 0.6)
    r = FA.run_chunk((0, scenario, 4, str(tiny_model)))
    assert r["bursts"] > 0, "the unseen emitter should at least be detected"


def test_open_set_on_a_stand_in_recording(tiny_model, tmp_path):
    from magnull.eval.openset_real import run
    from magnull.sources.recordings import TAMPERE_MAMBO_CONTROL, write_sigmf_meta
    from magnull.sources.replay import write_ci16
    from magnull.sources.simulator import hopping_signal
    rec = replace(TAMPERE_MAMBO_CONTROL, name="standin")
    rec.data_path(tmp_path).parent.mkdir(parents=True)
    iq, _ = hopping_signal(120e6, 0.03, 5e-3, tuple(np.linspace(-30e6, 30e6, 7)), snr_db=20, seed=2)
    write_ci16(rec.data_path(tmp_path), iq * (0.05 / np.std(iq)))
    write_sigmf_meta(rec, tmp_path)
    with open(tiny_model, "rb") as f:
        chosen = pickle.load(f)
    res = run(rec.meta_path(tmp_path), chosen)
    for rule in ("max_prob", "combined"):
        r = res["rules"][rule]
        assert r["bursts"]["n"] > 0 and 0.0 <= r["bursts"]["rejected_share"] <= 1.0
        assert r["contacts"]["n"] >= 1
