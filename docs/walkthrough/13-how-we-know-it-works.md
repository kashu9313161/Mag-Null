# 13 · How we know it works

## 1. The idea

A driving examiner doesn't ask the student how well they drive. They sit in the
car with a checklist. And the student never sees the examiner's notes in
advance. MAG_NULL's checks work the same way: **tests** compare the pipeline's
output with the simulator's answer key under stated tolerances, and a
**firewall** guarantees the pipeline never sees that key.

## 2. Why this stage exists

- A detection system that grades itself with its own outputs can look perfect
  while being useless.
- The legacy v1 prototype handed the classifier the true protocol. CLAUDE.md
  rule 1 exists so that never happens again.

## 3. Step by step: five kinds of evidence

### 3a. The ground-truth firewall

- Sources return IQ only (`SignalSource.read`). The simulator keeps its truth
  behind separate accessors (`truth_bursts`, `truth_params`, trajectories).
- `tests/test_truth_isolation.py` enforces it:
  - `test_pipeline_code_never_imports_the_simulator`: detection, features and
    tracking code may not import the simulator;
  - `test_only_eval_and_sources_touch_ground_truth_accessors`: only
    `magnull/eval/` (and the sources themselves) call truth accessors;
  - `test_simulator_source_returns_iq_only`.
- The walkthrough trace follows the same rule. `test_only_the_evaluation_step_reads_truth`
  (`tests/test_walkthrough_trace.py`) checks that only its `evaluation_step`
  touches truth, and that step's output is labelled
  "EVALUATION (simulator truth): not pipeline output".

### 3b. Tests against truth with tolerances (CLAUDE.md rule 2)

Every module ships with pytest tests. Examples:
- **Spectrum**: a tone lands in the right bin, a 12 MHz tone aliases to −8 MHz,
  and a full-scale tone reads between −2 and +0.5 dB (`tests/test_spectrum.py`).
- **Tracking**: association purity and completeness ≥ 0.95 at 10 dB, hop
  interval within 5 % of truth, 0 confirmed contacts in 60 s of noise
  (`tests/test_tracking.py`, as summarised in README "Key results").
- **CFAR**: `cfar_alpha_looks` with one look equals `cfar_alpha` (checked in the
  tests, per its docstring).

Result of the full run for this walkthrough: **234 passed** in 447 s
(`pytest -q`, Windows 11, Python 3.13; 31 warnings, all numeric-overflow
warnings from `magnull/ml/calibration.py` during ML tests). That is the
README's 227 tests plus the 7 walkthrough smoke tests.

### 3c. Grouped ML evaluation (CLAUDE.md rule 4)

- Splits are by session (`group_kfold`). `check_disjoint` raises `LeakError` if
  any session appears on both sides.
- A frozen test set of 20 sessions is scored separately
  (`p8_classification.json` `sessions`, `test`).
- Open-set checks raise `HeldOutLeak` if a held-out class reaches training
  (`magnull/ml/openset.py`).

### 3d. Measured curves and scenario runs

- **Detection vs SNR**: Pd 0.36 at 2 dB, 0.84 at 3 dB, 1.0 from 4 dB, with 0 false
  bursts in 13 s (`detection_pd_vs_snr.json`).
- **False-alarm runs**: 2.5 h per scenario (`p8_false_alarms.json`, part 12).
- **The trace**: 0.3 s through every stage, with purity 1.0 and completeness 1.0,
  and hop intervals 5.018 vs 5.0 ms and 3.021 vs 3.0 ms
  (trace: `10_evaluation`).

### 3e. Reproducibility

- Every results file records the **command** and **git commit** that produced
  it, and the trace does too (trace: `command`, `git_commit`).
- Scenes are seeded, so `python -m scripts.walkthrough_trace` gives the same
  numbers on every run.
- CI (`.github/workflows/ci.yml`) runs `pytest -q` on Python 3.13, plus the UI
  type check, UI tests and production build, on every push to `main` and on
  pull requests. Tests that need the Tampere recording, an RTL-SDR or torch skip
  themselves.

## 4. Where it lives in the code

- `tests/`: one test file per module, including `test_truth_isolation.py`
- `magnull/eval/`: `match.py` (`Evaluator`, `association_scores`, `truth_tracks`),
  `live.py` (`LiveEvaluation`), `run.py` (`run_scene`), `metrics.py`
- `magnull/ml/splits.py`: `group_kfold`, `check_disjoint`
- `scripts/walkthrough_trace.py`, `scripts/pd_vs_snr.py`
- `.github/workflows/ci.yml`

## 5. Screenshot

![Evaluation overlay on](img/eval_overlay.png)

*The one place truth appears on screen (**simulated**): behind an opt-in
overlay, labelled "SIMULATION TRUTH — NOT RF GEOLOCATION".*

## 6. What can go wrong / measured limits

- **Tests are only as real as the simulator.** Passing against simulated truth
  says nothing about real RF. Part 12 shows how large that gap can be.
- **Truth labels for ML come from overlap rules** (`label_detection`, with
  ambiguous bursts excluded). A different rule would give slightly different
  labels.
- **The real recording has no truth.** On the Tampere clip we can only check
  consistency (for example with Bluetooth LE timing), not correctness.

## 7. Check yourself

1. **Q: How is leakage of simulator truth prevented, not just discouraged?**
   A: Sources return IQ only, and `tests/test_truth_isolation.py` fails the
   build if pipeline code imports the simulator or calls truth accessors outside
   `magnull/eval/`.
2. **Q: What do purity and completeness measure?**
   A: Purity: each contact holds bursts from one emitter. Completeness: each
   emitter's bursts end up in one contact.
3. **Q: Why record the git commit in every results file?**
   A: So any number can be traced back to the exact code that produced it and
   re-run.
