"""Smoke test for scripts/walkthrough_trace.py (the numbers quoted in docs/walkthrough/)."""

import inspect
import json

from scripts import walkthrough_trace as wt

STAGES = ["1_source", "2_spectrum", "3_spectrogram", "4_cfar", "5_bursts", "6_features",
          "7_contacts", "8_risk", "9_classify", "10_evaluation"]


def test_trace_runs_and_writes_every_stage_in_order(tmp_path):
    out = tmp_path / "trace.json"
    assert wt.main(["--seconds", "0.1", "--no-classify", "--out", str(out)]) == 0
    t = json.loads(out.read_text(encoding="utf-8"))
    assert [k for k in t if k[0].isdigit()] == STAGES
    assert t["1_source"]["dtype"] == "complex64"
    assert t["2_spectrum"]["bin_width_hz"] == round(20e6 / 1024, 1)
    assert t["4_cfar"]["n_training_cells"] == 160        # 5 rows x 2 x 16 bins
    assert t["5_bursts"]["total"] > 0
    assert t["9_classify"] == {"skipped": "--no-classify"}
    assert t["10_evaluation"]["label"].startswith("EVALUATION")
    a = t["arrays"]
    assert len(a["spectrum_db"]) == len(a["freq_mhz"]) == 256
    assert len(a["cfar_row"]["threshold_db"]) == len(a["cfar_row"]["power_db"]) == 256
    assert len(a["bursts"]) == t["5_bursts"]["total"]


def test_only_the_evaluation_step_reads_truth():
    src = inspect.getsource(wt)
    for name, fn in inspect.getmembers(wt, inspect.isfunction):
        body = inspect.getsource(fn)
        if "truth_bursts" in body or "truth_params" in body:
            assert name == "evaluation_step", name
    assert src.count("truth_tracks") == 0
