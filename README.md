# MAG_NULL

[![CI](https://github.com/kashu9313161/Mag-Null/actions/workflows/ci.yml/badge.svg)](https://github.com/kashu9313161/Mag-Null/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)

**Passive, receive-only RF drone awareness.** MAG_NULL listens to the radio
spectrum and turns raw IQ samples into tracked *contacts*. Each contact
carries its measured RF evidence, hop pattern, a calibrated classification
(or "unknown"), a transparent risk score and an audited operator workflow, on
a 3D console. It never transmits. Every value on screen is computed by the
pipeline; simulator truth is shown only in a clearly labelled evaluation
overlay. It runs on a simulator, on a public real drone recording, or on an
RTL-SDR.

![Console with a contact selected](docs/images/console-contact.png)

| Hop views for the selected contact | Map: India border, illustrative zones |
|---|---|
| ![Hop pattern, channel occupancy, hop interval](docs/images/hop-views.png) | ![India map](docs/images/india-map.png) |

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Sources (receive only)"]
        SIM[Simulator<br/>seeded scenes]
        REP[File replay<br/>SigMF / ci16 / cu8]
        RTL[RTL-SDR]
    end
    SIM & REP & RTL -->|complex64 IQ| DSP[DSP<br/>spectrogram + noise floor]
    DSP --> DET[Detection<br/>CA-CFAR, wide pass,<br/>burst segmentation]
    DET -->|bursts + measured features| TRK[Contacts<br/>gating, Hungarian,<br/>M-of-N lifecycle, hop profile]
    TRK --> ML[ML<br/>GBT + calibration<br/>+ unknown rule]
    TRK --> OPS[Ops<br/>risk, alerts, workflow,<br/>SQLite, SigMF evidence]
    ML --> OPS
    OPS --> API[FastAPI<br/>REST + WebSocket]
    API --> UI[React + Cesium console<br/>contacts, hop views, map]
    SIM -. ground truth .-> EVAL[eval/<br/>simulator only]
    EVAL -. labelled overlay .-> API
```

Ground truth flows only into `magnull/eval/` and tests. A test fails if any
detection, feature, tracking or ML module imports the simulator
(`tests/test_truth_isolation.py`).

## Key results

Every number comes from a file written by code in this repo; the right-hand
column says which file and which command.

| Result | Value | How it was produced |
|---|---|---|
| **Detection** (simulated) | Pd ≥ 0.9 from **4 dB** in-band SNR (0.36 at 2 dB, 0.84 at 3 dB); 0 false bursts in 13 s of scenes | One illustrative GFSK hopper (16 channels, 5 ms hops), **AWGN only**, 20 MS/s, CA-CFAR Pfa 1e-6, 5 seeds × 0.1 s per SNR. [`detection_pd_vs_snr.json`](docs/results/detection_pd_vs_snr.json), `python -m scripts.pd_vs_snr` |
| **Contacts** (simulated) | Association purity and completeness **≥ 0.95** at 10 dB; hop interval within 5 % of truth; 0 confirmed contacts in 60 s of noise | Pass/fail tests against simulator truth, `tests/test_tracking.py` |
| **Real drone recording** (Tampere, Parrot Mambo, 120 MS/s, 1 s) | Spurious-contact clean-up (P5.6): bursts **884 → 538**, contacts **35 → 27** | Same pipeline as live RF, streamed from disk. [`p5_5_tampere_mambo.md`](docs/results/p5_5_tampere_mambo.md), `python -m scripts.analyse_recording` |
| | Strongest contact (C-0002 before the clean-up, C-0001 after): 7.47 ms hop interval, 35 channels on the 2402 + 2k MHz grid, 1055 kHz wide. **Consistent with** Bluetooth LE timing and channels; no protocol is claimed | Measured values compared with the Bluetooth Core Spec v5.4 sections cited in the same file |
| **ML** (sim-trained, 4 illustrative families) | Grouped 5-fold CV accuracy **0.859 ± 0.039**, macro-F1 0.864 ± 0.030 | Splits by session, never by segment; GBT with cross-fitted sigmoid calibration, chosen on CV only. [`p8_classification.json`](docs/results/p8_classification.json), `python -m magnull.eval.train_classifier` |
| | Calibration: ECE **0.072 → 0.020**, Brier 0.229 → 0.211 (CV) | Same file |
| | Contact accuracy after 1 / 5 / 20 bursts: **0.729 / 0.844 / 0.921** (CV) | Tracker contacts, summed calibrated log-probabilities. Same file |
| | Locked test set (20 sessions): accuracy **0.869** [0.802, 0.941], macro-F1 0.875 | 95 % bootstrap over sessions; every look at the test set is logged in `test_evaluations` |
| | Open set on real RF: only **3.4 %** of 538 Tampere bursts rejected as unknown; all 22 contacts with ≥ 5 bursts assigned to simulated families. **A failure, reported as one** | [`p8_openset_real.json`](docs/results/p8_openset_real.json), `python -m magnull.eval.openset_real` |
| **Tests** | **227 pytest tests** pass, plus 7 UI tests; UI type check and production build pass | `pytest -q`, `npm test`, `npm run typecheck`, `npm run build`; run by CI on every push |

More: per-class results, the calibration variants, leave-one-class-out and
false alarms in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md). Every requirement,
marked met or not met with evidence, in
[`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md).

## Honest limitations

- **The classifier is sim-trained.** Its classes are illustrative simulated families, not drone models. It is not trained on real RF and, as measured above, it does not reject real emitters as unknown. A pulsed non-drone beacon caused 2,254 drone-family contacts per hour in simulation ([`p8_false_alarms.json`](docs/results/p8_false_alarms.json)). The console shows no class on live RF. A fix (trained non-drone classes plus a feature-space distance score, dataset v3) is in the code; its results are not produced yet.
- **Idealised channel.** Simulated results use additive white Gaussian noise only: no fading, multipath or receiver impairments.
- **Not real time at high sample rates.** The pure-Python pipeline runs at **0.013x real time** at 120 MS/s (1 s of signal in 75.7 s, [`p5_5_tampere_mambo.md`](docs/results/p5_5_tampere_mambo.md)), so the console replays that recording in slow motion.
- **Single receiver, so no geolocation yet.** A contact's position is shown as unknown, with the reason. Multi-sensor TDoA/AoA is the next phase (P9). Coverage is a free-space estimate only.
- **Map zones are illustrative.** They use DGCA Digital Sky terms but are not official data, and the map says so.

## Quick start

Requirements: Python 3.11+ (developed on 3.13) and Node.js 22.

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -e .
cd ui; npm install; cd ..
python -m scripts.demo
```

`python -m scripts.demo` starts the backend on a seeded simulated scene and
the console, then opens http://localhost:5173. Ctrl+C stops both. A
2-minute walk-through is in [`docs/DEMO.md`](docs/DEMO.md).

Or start the two parts yourself:

```powershell
uvicorn magnull.api.app:app --port 8765     # backend
cd ui; npm run dev                           # console on http://localhost:5173
```

Real drone RF without hardware: `python -m scripts.fetch_recording` downloads
the Tampere clip (480 MB, MD5-verified) into `data/`. Then pick the REPLAY
preset in the console's **Live RF** tab. RTL-SDR setup, every API endpoint and
the phase-by-phase notes are in [`docs/DETAILS.md`](docs/DETAILS.md).

Tests:

```powershell
pytest -q
cd ui; npm test; npm run typecheck
```

## Repository map

```
magnull/   sources/ dsp/ tracking/ ml/ eval/ ops/ geo/ api/   Python package
ui/        React + TypeScript + CesiumJS console
scripts/   demo, recording fetch/analysis, detection curve, plots
tests/     pytest suite (truth isolation, detection vs ground truth, ML leakage guards)
docs/      MODEL_CARD, REQUIREMENTS, DEMO, DETAILS, PLAN, results/
```

## Data and attribution

- **Tampere drone recording** (fetched on demand, never committed): Miika Vuorenmaa, Jaakko Marin, Mikko Heino, Matias Turunen, Taneli Riihonen. "Radio-Frequency Control and Video Signal Recordings of Drones". Zenodo, 2020. <https://doi.org/10.5281/zenodo.4264467>. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **India border:** Natural Earth v5.1.2 (public domain), India point of view.
- **Map imagery:** OpenStreetMap contributors (shown in the console's attribution panel).

## Licence

[Apache License 2.0](LICENSE). See also [NOTICE](NOTICE).

## History

MAG_NULL is a ground-up rebuild started in November 2026. An earlier v1
prototype lives in a separate repository and is not part of this codebase.
