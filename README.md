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

![MAG_NULL console: contacts rail, map of India, and the inspector with a hopper contact's RF evidence, hop profile and risk terms](docs/images/console.png)

*The seeded demo scene (`python -m scripts.demo`): 8 contacts measured from simulated RF. The selected hopper shows a 3.02 ms hop interval on 12 channels, measured rather than labelled. Captured headless with Edge.*

**New to drones or radio?** The [walkthrough](docs/walkthrough/README.md) teaches the whole pipeline from zero, stage by stage, with console screenshots.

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
| **Tests** | **227 pytest tests** pass, plus 7 UI tests; UI type check and production build pass | `pytest -q`, `npm test`, `npm run typecheck`, `npm run build`; run by CI on every push |

### Classifier: a sim-trained model with measured limits

The P8a classifier was trained **only on simulated data**: 4 illustrative
waveform families (`fhss_fast`, `fhss_slow`, `ofdm_video`, `oven`), 96
sessions, split by session and never by segment. It works on the simulator.
These measurements show where it stops working, and that is the reason for
the next step.

| Measurement | Result | How it was produced |
|---|---|---|
| Grouped 5-fold CV accuracy (simulated) | **0.859 ± 0.039** (mean ± std over folds); macro-F1 0.864 ± 0.030 | GBT with cross-fitted sigmoid calibration, chosen on CV only. [`p8_classification.json`](docs/results/p8_classification.json), `python -m magnull.eval.train_classifier` |
| Calibration (simulated, CV) | ECE **0.072 → 0.020**, Brier 0.229 → 0.211 | Same file. The locked test set (20 sessions, every look logged) scores 0.869 [0.802, 0.941] |
| Open set: a family hidden from training | Only **9–36 %** of its bursts rejected as "unknown" (fhss_slow 9.4 %, fhss_fast 12.9 %, ofdm_video 28.0 %, oven 35.5 %), at 4–5 % false rejection of known bursts | Leave-one-class-out; the threshold is chosen without the hidden family. [`p8_openset.json`](docs/results/p8_openset.json), `python -m magnull.eval.openset` |
| **Real RF**: Tampere Parrot Mambo recording | Only **3.4 %** of 538 bursts rejected. The rest were labelled as simulated families: 442 bursts `fhss_fast`, 46 `ofdm_video`, 17 `oven`, 15 `fhss_slow`. Median burst confidence **0.91**. All 22 contacts with ≥ 5 bursts were accepted (20 as `fhss_fast`) at contact confidence ≥ 0.95. The correct answer was "unknown" | [`p8_openset_real.json`](docs/results/p8_openset_real.json), `python -m magnull.eval.openset_real` |
| False alarms: receiver noise only | **0** bursts and 0 contacts in **2.5 h** of stream (95 % upper bound 1.2 per hour, rule of three) | [`p8_false_alarms.json`](docs/results/p8_false_alarms.json), `python -m magnull.eval.false_alarms --hours 10` |
| False alarms: narrow pulsed carrier (non-drone) | **5,636 of 6,517** contacts (86 %) labelled as a drone family: **2,254 per hour** | Same file, 2.5 h of that scene |

**What it means:** on its own simulator the model is accurate and well
calibrated. It is overconfident on anything outside that simulator, so it
**cannot be trusted on real RF**, and the console does not run it on live
signals. **Next step: P8b, real data.** Train and evaluate on DroneDetect
recordings grouped by recording, add real non-drone classes, and improve the
unknown score. A first fix for the simulated side (trained non-drone classes
plus a feature-space distance score) is already in the code; its results are
not produced yet, so no number for it appears here.

Per-class results, calibration variants and per-contact accuracy are in
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md). Every requirement is in
[`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md), marked met or not met with
evidence.

## Honest limitations

- **The classifier is sim-trained** and fails on real RF, as measured above. Until P8b provides real labelled data, the console shows no class on live or replayed RF.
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
