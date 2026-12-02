# MAG_NULL walkthrough: from radio waves to an operator's screen

A guided tour of MAG_NULL for someone who has never worked with drones or radio.
It follows the real pipeline, stage by stage, and every stage is described from
the code as it is today, not from older plans.

MAG_NULL is a **receive-only** (passive) system. It listens to radio signals,
finds the bursts that look like drone control links, groups them into
*contacts*, and shows them on an operator console. It never transmits. It
cannot read serial numbers, decode messages or find a drone's exact GPS
position. It only measures the shape and timing of signals it hears.

## How to read it

| # | Part | You learn | Time |
|---|---|---|---|
| 01 | [The 60-second story](01-the-60-second-story.md) | The whole system in one page | 2 min |
| 02 | [Drones and radio from zero](02-drones-and-radio.md) | Waves, frequency, bands, dB | 10 min |
| 03 | [How drone links talk](03-how-drone-links-talk.md) | FHSS, GFSK, chirps, OFDM: what is simulated, what is background | 10 min |
| 04 | [SDR and IQ samples](04-sdr-and-iq.md) | What the computer actually receives | 10 min |
| 05 | [Spectrum and FFT](05-spectrum-and-fft.md) | Turning samples into "power per frequency" | 10 min |
| 06 | [Spectrogram and noise floor](06-spectrogram-and-noise-floor.md) | Frequency over time, and what "quiet" looks like | 8 min |
| 07 | [Detection](07-detection.md) | CA-CFAR, bursts, features | 15 min |
| 08 | [Signal sources](08-signal-sources.md) | Simulator, file replay, RTL-SDR, a real drone recording | 10 min |
| 09 | [From bursts to contacts](09-bursts-to-contacts.md) | Association, lifecycle, hop profile, alerts | 15 min |
| 10 | [The console, screen by screen](10-the-console.md) | Every panel the operator sees | 10 min |
| 11 | [The operator layer](11-operator-layer.md) | Risk score, rules, allowlist, workflow, evidence, history | 10 min |
| 12 | [Machine learning](12-machine-learning.md) | The sim-trained classifier and where it fails | 15 min |
| 13 | [How we know it works](13-how-we-know-it-works.md) | Tests, the truth firewall, grouped evaluation | 8 min |
| 14 | [Limits and roadmap](14-limits-and-roadmap.md) | What it cannot do, and what comes next | 5 min |
| | [GLOSSARY](GLOSSARY.md) | Every term in one sentence with an analogy | |
| | [TALK](TALK.md) | A 15-minute presentation script and 12 questions with answers | |

New to radio? Read 01 → 02 → 03 → 04 first. Know DSP already? Start at 07.
Short of time? 01, 10 and 14.

## The whole system

```mermaid
flowchart LR
    subgraph SRC["Signal sources (magnull/sources)"]
        SIM["Simulator<br/>illustrative emitters"]
        REP["File replay<br/>cu8 / ci16 / cf32, SigMF"]
        RTL["RTL-SDR<br/>receive only"]
        TAM["Tampere recording<br/>real Parrot Mambo, CC BY 4.0"]
    end
    SRC -->|"complex64 IQ blocks<br/>(no labels)"| SPEC["Spectrogram<br/>Hann FFT, dB"]
    SPEC --> CFAR["CA-CFAR detection<br/>fine + wide pass"]
    CFAR --> SEG["Burst segmentation<br/>99 % bandwidth, SNR, extent"]
    SEG --> TRK["Tracker<br/>gate, Hungarian, 3-of-4 looks"]
    TRK --> PROF["Hop profile + waveform rules"]
    PROF --> OPS["Operator layer<br/>risk, swarm, allowlist, workflow"]
    OPS --> DB[("SQLite<br/>history, actions, evidence")]
    OPS --> API["FastAPI + WebSocket"]
    API --> UI["React + Cesium console"]
    SEG -.->|"offline only"| ML["Sim-trained classifier (P8a)<br/>not run on live RF"]
    SIM -.->|"ground truth, separately"| EVAL["magnull/eval<br/>only reader of truth"]
    TRK -.-> EVAL
    EVAL -.->|"labelled SIMULATION TRUTH"| UI
```

Solid arrows are the live pipeline. Dotted arrows are offline or
simulator-only paths. Ground truth never enters a solid arrow (see
[part 13](13-how-we-know-it-works.md)).

## Where the numbers come from

Every number in this walkthrough has its source in parentheses. The short forms
are:

- **trace**: [`docs/results/walkthrough_trace.json`](../results/walkthrough_trace.json),
  produced by `python -m scripts.walkthrough_trace`. It runs 0.3 s of the seeded
  P5 demo scene (seed 0) through every stage, prints the numbers, and keeps
  ground truth in a final step labelled `EVALUATION`. The key after "trace:" is
  the JSON path, for example `(trace: 5_bursts.total)`.
- **code**: a constant or function in the repo, for example `(code: magnull/dsp/detect.py WIDEBAND_2G4)`.
- **results file**: one of the files in [`docs/results/`](../results/). Each one records
  the command and git commit that produced it.
- **test**: a pytest test that asserts the value.

Anything marked **illustrative** is an engineering choice for the simulator,
not a measured property of a real drone (CLAUDE.md rule 5). Anything marked
**background, not implemented in MAG_NULL** is general knowledge included so
the rest makes sense.

## Screenshots

The images in [`img/`](img/) were captured by `python -m scripts.capture_walkthrough`
(Playwright, headless Edge with software WebGL) on the seeded 5-drone simulated
scene, seed 0. [`img/manifest.json`](img/manifest.json) lists what was captured.
All 13 shots were captured; none had to be taken by hand. Every screenshot
except `tampere_replay.png` shows the **simulator**, and the captions say so.
The simulator's own positions are shown only under the console's
"SIMULATION TRUTH" label (CLAUDE.md rule 10).

To recapture: `pip install -e ".[shots]"`, then `python -m scripts.capture_walkthrough`.
