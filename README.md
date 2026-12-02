# MAG_NULL

[![CI](https://github.com/kashu9313161/Mag-Null/actions/workflows/ci.yml/badge.svg)](https://github.com/kashu9313161/Mag-Null/actions/workflows/ci.yml)

**Passive, receive-only RF drone awareness:** it turns raw radio samples into tracked contacts with measured evidence, on a 3D operator console, and never transmits.

![MAG_NULL console: contacts rail, map of India, and the inspector with a hopper contact's RF evidence, hop profile and risk terms](docs/images/console.png)

*Seeded simulated demo scene (`python -m scripts.demo`). Every value is computed by the pipeline from simulated RF.*

## What it does

- Detects radio bursts in a spectrogram with a two-pass CA-CFAR detector and measures each one (bandwidth, duration, centre, SNR).
- Groups bursts into **contacts** (gating, Hungarian assignment, 3-of-4 confirmation) and measures each contact's hop profile.
- Gives the operator a transparent risk score, alert rules, a fingerprint allowlist, an audited workflow, SQLite history and SHA-256-hashed SigMF evidence.
- Runs on a simulator, on a public real drone recording, or on an RTL-SDR, all behind one receive-only source interface.
- Keeps simulator truth out of the pipeline: only `magnull/eval/` reads it, and tests enforce that.

## Architecture

```mermaid
flowchart LR
    SRC["Sources<br/>sim · replay · RTL-SDR"] -->|complex64 IQ| DSP[DSP<br/>spectrogram]
    DSP --> DET[Detection<br/>CA-CFAR, bursts]
    DET --> TRK[Contacts<br/>association, hop profile]
    TRK --> OPS[Ops<br/>risk, workflow, evidence]
    TRK -.-> ML[ML<br/>offline only]
    OPS --> API[FastAPI<br/>REST + WebSocket]
    API --> UI[React + Cesium console]
```

## Key results

| Result | Value | How it was produced |
|---|---|---|
| Detection (simulated, white noise only) | Pd 0.36 at 2 dB, 0.84 at 3 dB, 1.0 from 4 dB SNR; 0 false bursts in 13 s | `python -m scripts.pd_vs_snr` → [`detection_pd_vs_snr.json`](docs/results/detection_pd_vs_snr.json) |
| Contacts (simulated) | Purity and completeness ≥ 0.95 at 10 dB; hop interval within 5 % of truth | Pass/fail tests against simulator truth, `tests/test_tracking.py` |
| Real drone recording (Tampere, 1 s) | Clean-up of spurious contacts: bursts 884 → 538, contacts 35 → 27 | `python -m scripts.analyse_recording` → [`p5_5_tampere_mambo.md`](docs/results/p5_5_tampere_mambo.md) |
| Classifier on simulated data | Grouped 5-fold CV accuracy 0.859 ± 0.039; frozen test 0.869 | `python -m magnull.eval.train_classifier` → [`p8_classification.json`](docs/results/p8_classification.json) |
| **Limitation: sim-trained model on real RF** | Rejected only 3.4 % of 538 real bursts (right answer: all "unknown"); 2,254 false contacts per hour on a pulsed carrier. **Not run on live RF.** | [`p8_openset_real.json`](docs/results/p8_openset_real.json), [`p8_false_alarms.json`](docs/results/p8_false_alarms.json) |

More detail: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), [`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md), [`docs/DETAILS.md`](docs/DETAILS.md).

## Quick start

Python 3.11+ (developed on 3.13) and Node.js 22.

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -e .
cd ui; npm install; cd ..
pytest -q                                    # tests
python -m scripts.demo                       # backend + console on http://localhost:5173
```

Or run them separately: `uvicorn magnull.api.app:app --port 8765` and `cd ui; npm run dev`.

## Tech stack

Python (NumPy, SciPy, scikit-learn, FastAPI, SQLite) · React + TypeScript + CesiumJS · pytest + GitHub Actions CI.

## Status and roadmap

- **Done:** spectrum → detection → contacts → console → operator layer → sim-trained classifier with measured limits.
- **Next:** P8b real labelled data · P9 multi-sensor geolocation with uncertainty · P10 terrain-aware coverage.

## Presentation

[`docs/presentation/magnull.html`](docs/presentation/magnull.html): the whole project explained from zero. Download it and open it in a browser (N for speaker notes). A PDF is in the same folder.

## Licence and attribution

[Apache License 2.0](LICENSE) ([NOTICE](NOTICE)). Tampere drone recording (fetched on demand, never committed): Miika Vuorenmaa, Jaakko Marin, Mikko Heino, Matias Turunen, Taneli Riihonen. "Radio-Frequency Control and Video Signal Recordings of Drones". Zenodo, 2020. <https://doi.org/10.5281/zenodo.4264467>, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). India border: Natural Earth. Map imagery: OpenStreetMap contributors.
