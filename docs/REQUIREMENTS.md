# Requirements and acceptance criteria

Each criterion below was set **before** it was measured, in
[`PLAN.md`](PLAN.md) or `CLAUDE.md`. Each one is marked **met** or **not met**,
with the test or results file that is the evidence. Measured results that
never had a pre-set target are listed separately under
[Measured, no pre-set target](#measured-no-pre-set-target), so no threshold
was chosen after seeing the number.

Test evidence means the named test passes in `pytest` (run in CI on every push).

## Project rules (CLAUDE.md)

| ID | Criterion | Status | Evidence |
|---|---|---|---|
| G1 | Detection, features, tracking and classification never read simulator ground truth | **met** | `tests/test_truth_isolation.py` (pipeline code never imports the simulator; only `eval/` and `sources/` touch truth accessors; simulator source returns IQ only) |
| G2 | Every module ships with pytest tests | **met** | `tests/`: one test file per module area |
| G3 | ML evaluation grouped by session / recording, never random segment splits | **met** | `magnull/ml/splits.py`, `tests/test_ml_splits.py` (`check_disjoint` raises `LeakError`) |
| G4 | Unsourced protocol parameters labelled "illustrative" | **met** | Simulator and dataset docstrings (`magnull/sources/simulator.py`, `magnull/eval/datasets.py`); BLE numbers in the Tampere notes cite the Bluetooth Core Specification v5.4 |
| G5 | Awareness only: no transmit or jamming code, no targeting UI, no DroneID decoding | **met** | The RTL-SDR source only reads samples (`magnull/sources/rtlsdr_source.py`). No transmit API exists anywhere in the code. The UI uses "contact / risk / awareness" wording |
| G6 | Every displayed number comes from repo code | **met** | README results table and [`MODEL_CARD.md`](MODEL_CARD.md) cite a results file and a command for each number |

## P5: contacts from RF (simulated, 20 MS/s)

| ID | Criterion (PLAN.md §P5) | Status | Evidence |
|---|---|---|---|
| R5.1 | Two hoppers give two hopper contacts | **met** | `test_tracking.py::test_two_hoppers_give_two_hopper_contacts` |
| R5.2 | Association purity and completeness ≥ 0.95 at 10 dB in-band SNR | **met** | `test_tracking.py::test_association_purity_and_completeness_at_10db` (also ≥ 0.95 per emitter) |
| R5.3 | The oven becomes its own `swept_interferer` contact | **met** | `test_tracking.py::test_oven_is_its_own_swept_interferer_contact` |
| R5.4 | Receiver noise only: zero confirmed contacts in 60 s | **met** | `test_tracking.py::test_noise_only_gives_no_confirmed_contacts_in_60_s` |
| R5.5 | Transmitter stops: QUIET, then LOST, on time | **met** | `test_tracking.py::test_transmitter_stops_goes_quiet_then_lost_on_time` |
| R5.6 | Measured hop interval within 5 % of truth | **met** | `test_tracking.py::test_hop_interval_within_5_percent_of_truth` |
| R5.7 | A wide OFDM burst is detected as one burst | **met** | `test_wideband.py::test_wide_ofdm_burst_is_one_burst` |

## P5.5 / P5.6: real drone RF from a public recording

| ID | Criterion | Status | Evidence |
|---|---|---|---|
| R55.1 | A public drone recording runs through the same pipeline as live RF, streamed, never loaded whole | **met** | [`results/p5_5_tampere_mambo.md`](results/p5_5_tampere_mambo.md): 1 s at 120 MS/s, 88 MB peak traced memory against a 480 MB file |
| R55.2 | Detector widths in Hz and seconds, so one detector works at any sample rate | **met** | `magnull/dsp/detect.py` `DetectorParams`; `tests/test_recordings.py` |
| R55.3 | Download verified, citation recorded, recording never committed | **met** | `scripts/fetch_recording.py` (MD5 check), SigMF metadata with CC BY 4.0 citation; `data/` is gitignored |
| R55.4 | Results compared only against the dataset's own metadata, no protocol claims | **met** | `p5_5_tampere_mambo.md`: "Compared with the dataset's own metadata"; BLE comparison stated as consistency only |

## P6: operator console

| ID | Criterion (PLAN.md §P6) | Status | Evidence |
|---|---|---|---|
| R6.1 | TypeScript compiles, production build succeeds, component tests pass | **met** | CI job "UI type check, tests, production build" (`npm run typecheck`, `npm test`, `npm run build`) |
| R6.2 | Simulation truth is never shown as geolocation: hidden unless the evaluation overlay is on, then labelled | **met** | `ui/src/components/Globe.tsx` (the overlay is labelled "SIMULATION TRUTH — NOT RF GEOLOCATION"); API sends truth only for the simulator source (`tests/test_eval_and_contacts_api.py`) |
| R6.3 | Manual: an operator can select a contact, find its RF evidence and hop profile on one screen, and tell the interferer apart from measurements alone | **met (manual)** | Walk-through in [`DEMO.md`](DEMO.md) |

## P7: workflow, history, evidence

| ID | Criterion (PLAN.md §P7) | Status | Evidence |
|---|---|---|---|
| R7.1 | Risk score is a transparent weighted sum with every term shown | **met** | `test_ops.py::test_risk_is_a_transparent_weighted_sum` |
| R7.2 | Swarm alert (one grouped alert) and RF-silence alert (labelled heuristic) | **met** | `test_ops.py::test_swarm_raises_one_grouped_alert_and_again_only_when_it_grows`, `::test_rf_silence_after_rising_power_is_a_labelled_heuristic` |
| R7.3 | Allowlist by RF fingerprint (band + hop interval + bandwidth), not serial | **met** | `test_ops.py::test_fingerprint_matches_band_hop_and_bandwidth` |
| R7.4 | Workflow NEW → … → CLOSED with CISA tiers; every action logged | **met** | `test_ops.py::test_workflow_follows_the_cisa_tiers_and_logs_every_action` |
| R7.5 | SQLite history with CSV / JSON export | **met** | `test_ops.py::test_store_history_and_export` |
| R7.6 | Evidence saved as SigMF with a SHA-256 in the record | **met** | `test_ops.py::test_evidence_written_as_sigmf_with_a_verifiable_sha256` |

## P8: ML classification

| ID | Criterion (PLAN.md §P8) | Status | Evidence |
|---|---|---|---|
| R8.1 | Baseline + CNN compared | **met** | GBT vs rules vs CNN, in [`MODEL_CARD.md`](MODEL_CARD.md) |
| R8.2 | Recording / session-grouped evaluation, locked test set | **met** | [`results/p8_classification.json`](results/p8_classification.json): grouped 5-fold CV, `test_evaluations` log |
| R8.3 | Calibration measured | **met** | ECE and Brier before and after, CV and test (MODEL_CARD) |
| R8.4 | Contact-level class aggregates burst probabilities, so confidence grows with evidence | **met** | Contact accuracy after 1 / 5 / 20 bursts: 0.729 / 0.844 / 0.921 (CV) |
| R8.5 | Unknown / out-of-distribution result reported | **met (result is poor)** | [`results/p8_openset.json`](results/p8_openset.json): 9–36 % rejection of a held-out family; [`results/p8_openset_real.json`](results/p8_openset_real.json): real recording mostly accepted |
| R8.6 | Model card | **met** | [`MODEL_CARD.md`](MODEL_CARD.md) |
| R8.7 | Trained and evaluated on public real datasets | **not met** | Sim-trained only; planned for P8b (DroneDetect, grouped by recording) |
| R8.8 | ONNX inference | **not met** | Planned for P8b |
| R8.9 | Live use: classify replayed dataset IQ in the console | **not met** | The console shows no class on live or replayed RF until a real-data model exists |

## P9–P11

| ID | Criterion (PLAN.md) | Status | Evidence |
|---|---|---|---|
| R9 | Multi-sensor geolocation (TDoA/AoA, EKF) with uncertainty ellipses | **not met** | Not started; single receiver only |
| R10 | Terrain-aware coverage (SRTM, viewshed, diffraction) | **not met** | Not started; coverage is free-space only (`magnull/geo/propagation.py`) |
| R11.1 | README with real metrics and how each was produced; architecture diagram | **met** | [`README.md`](../README.md) |
| R11.2 | Requirements with acceptance criteria; model card | **met** | This file; [`MODEL_CARD.md`](MODEL_CARD.md) |
| R11.3 | Reproducible demo scene | **met** | `python -m scripts.demo` (seeded); `tests/test_api_startup.py::test_demo_command_seeds_the_simulator_backend` |
| R11.4 | 2-minute demo video | **not met** | Script ready in [`DEMO.md`](DEMO.md); recording to be made |

## Measured, no pre-set target

These are reported as measured. No pass mark was set in advance, so none is
claimed.

| Quantity | Value | Source |
|---|---|---|
| Probability of detection vs in-band SNR (one illustrative GFSK hopper, AWGN, 20 MS/s) | Pd ≥ 0.9 from 4 dB (0.36 at 2 dB, 0.84 at 3 dB, 1.00 from 4 dB); 0 false bursts in 13 s of simulated scenes | [`results/detection_pd_vs_snr.json`](results/detection_pd_vs_snr.json), `python -m scripts.pd_vs_snr` |
| Processing speed at 120 MS/s | 0.013x real time (1 s of signal in 75.7 s) | `p5_5_tampere_mambo.md`, `python -m scripts.analyse_recording` |
| False alarms on simulated non-drone scenes | 0 drone contacts from noise or oven (≤ 1.2/h each); 2,254 drone-family contacts/h from a pulsed carrier | [`results/p8_false_alarms.json`](results/p8_false_alarms.json) |
