# MAG_NULL: full phase-by-phase notes

The README is the short version. This file keeps the detailed notes for every
phase: how to run each part, what was measured and how. Every number links to
the results file and command that produced it.

## Run the live demo (Phase 4)

The backend simulates RF (two illustrative frequency hoppers and an illustrative
microwave oven), runs the spectrogram -> CA-CFAR -> burst pipeline, and streams
frames at about 10 Hz over a WebSocket. The browser console shows a 3D globe,
the live spectrum, a waterfall and the detected bursts.

Backend (from the repo root, in the activated `.venv`):

```powershell
pip install -e .
uvicorn magnull.api.app:app --reload --port 8765
```

Frontend (second terminal; needs Node.js):

```powershell
cd ui; npm install; npm run dev
```

Then open http://localhost:5173. The Vite dev server proxies `/ws`, `/config`
and `/health` to the backend on port 8765 (not 8000, which other local
servers often use).

Notes:

- **Simulated drone.** The drone on the globe is `sim_truth_position`: simulator
  ground truth drawn for orientation. It is not detected or located by the RF
  pipeline.
- **Slow motion.** Python cannot process 20 MS/s live, so each 100 ms frame
  covers 2.5 ms of simulated signal (`signal_s_per_frame` in `/config`).
- **Sensor site.** Defaults to New Delhi (28.6139, 77.2090). Override it with
  `MAGNULL_SITE_LAT`, `MAGNULL_SITE_LON` and `MAGNULL_SITE_ALT`.
- **Map.** No Cesium ion account is needed: the default is OpenStreetMap imagery
  on a smooth ellipsoid. To add Cesium World Terrain and OSM 3D buildings, copy
  `ui/.env.example` to `ui/.env` and set `VITE_CESIUM_ION_TOKEN` (`ui/.env` is
  gitignored).

API: `GET /health`, `GET /config`, `GET|POST /source`, `POST /source/tune`,
`GET /coverage`, `WS /ws/live`. Interactive docs are at http://localhost:8765/docs.

## Live RF page (Phase 4.5)

The **Live RF** tab in the console shows real radio activity from an RTL-SDR
dongle (or a recorded IQ file) through the same spectrogram -> CA-CFAR -> burst
pipeline, plus a computed coverage estimate on the globe. Everything is
**receive only**: the controls set where to listen (centre frequency) and how
much gain to apply. There is no transmit code.

**What an RTL-SDR can and cannot see.** It tunes roughly 24-1766 MHz (R820T
tuner, approximate; osmocom rtl-sdr wiki) at up to ~2.4 MS/s without dropping
samples. Most drone control and video links use 2.4 GHz and 5.8 GHz, which are
**out of its reach**. It can watch sub-GHz bands such as 433 / 868 / 915 MHz,
used by some long-range RC and telemetry radios. Presets for those bands are in
`magnull/sources/rtlsdr_source.py`, with the band source cited; the centre
frequencies are illustrative.

**Coverage estimate, not an emitter map.** One receiver can measure frequency,
timing and power, but not where a transmitter is (that needs several sensors:
TDoA/AoA, Phase 7). The globe instead shows how far an *assumed* emitter could
be heard in free space, from a link budget (`magnull/geo/propagation.py`):

- FSPL = 20 log10(d) + 20 log10(f) - 147.55 (d in m, f in Hz)
- sensitivity = -174 dBm/Hz + 10 log10(bandwidth) + noise figure + required SNR
- range = largest d with EIRP + Rx gain - losses - FSPL >= sensitivity, capped
  by the smooth-Earth radio horizon (4/3 Earth radius).

All inputs (EIRP, bandwidth, noise figure, required SNR, heights, losses) are
illustrative and editable on the page. No terrain, buildings or foliage
(Phase 8), so real ranges are usually much shorter. A dashed 6 km reference
ring is always drawn for scale.

### Live RF with an RTL-SDR (Windows)

1. `pip install -e .` installs `pyrtlsdr[lib]`, which bundles the librtlsdr DLLs.
2. Plug the dongle in. Run [Zadig](https://zadig.akeo.ie/), Options -> List All
   Devices, choose **Bulk-In, Interface (Interface 0)** and install **WinUSB**.
   (Windows otherwise loads a DVB-T TV driver that librtlsdr cannot use.)
3. Close other SDR programs (SDR#, SDR++), which hold the device exclusively.
4. Start the API and UI as above, open the **Live RF** tab and press
   **RTL-SDR**. Try the *FM broadcast* preset first: it is always busy, so it
   confirms the dongle and antenna work.

Or start straight on the dongle:

```powershell
$env:MAGNULL_SOURCE = "rtlsdr"; $env:MAGNULL_RTL_FREQ = "868e6"; $env:MAGNULL_RTL_GAIN = "auto"
uvicorn magnull.api.app:app --port 8765
```

If the dongle is missing, has the wrong driver, or is unplugged while running,
the API reports why in `GET /source` (`last_error`, also shown on the page) and
falls back to the simulator instead of crashing.

`/config` and `/source` report `time_ratio`: signal seconds streamed per
wall-clock second, measured over the last 5 s. The simulator shows about 0.025
(40x slow motion, by design); a real-time source shows how close to 1.0 the
pipeline keeps up, and `dropped_blocks` counts blocks skipped when it cannot.

### Replay a recording (no hardware needed)

```powershell
python -m scripts.record_iq --freq 433.92e6 --seconds 10 data/capture_433.cu8   # from the dongle
python -m scripts.record_iq --simulate --seconds 5 data/sim_hops.cu8           # simulated, illustrative
```

Then pick **Replay file** on the Live RF page (path relative to `data/`, plus
the sample rate and centre frequency used, since raw `.cu8` / `.cfile` files
carry no metadata), or set `MAGNULL_SOURCE=replay`, `MAGNULL_REPLAY_PATH`,
`MAGNULL_REPLAY_RATE` and `MAGNULL_REPLAY_FREQ`. Replay files must live under
`data/` (gitignored).

**Your location.** Set the sensor site to where the antenna is with
`MAGNULL_SITE_LAT`, `MAGNULL_SITE_LON` and `MAGNULL_SITE_ALT` so the coverage
estimate and 6 km ring are drawn around you.

The Vite proxy target can be changed with `MAGNULL_API` (default
`127.0.0.1:8765`), e.g. to run a second copy of the backend on another port.

## Contacts from RF (Phase 5)

Detected bursts are grouped into **contacts** ("one emitter we keep hearing"),
from measurements only (`magnull/tracking/`):

- **Association:** each new burst is gated against existing contacts on
  bandwidth, duration, SNR and hop timing. Bursts that overlap in time are
  assigned jointly with the Hungarian method. Bursts that match nothing start a
  TENTATIVE contact.
- **Lifecycle:** TENTATIVE -> CONFIRMED (3 of the first 4 20-ms looks hold a
  burst) -> QUIET (silent for max(5 x hop interval, 0.1 s)) -> LOST (silent for
  2 s). IDs (`C-0001`, ...) are never reused. The chosen values and how they
  were tuned are recorded in `magnull/tracking/contacts.py`; the stray-burst
  comparison can be rerun with `python -m scripts.tune_confirmation`.
- **Hop profile and waveform type:** measured hop interval, jitter, dwell,
  duty cycle, channels and occupancy, with `insufficient_evidence` below 8
  bursts. Waveform type comes from rules on measured features:
  narrowband_hopper, wideband_ofdm, fixed_carrier, swept_interferer or unknown.
- **Alerts (state only):** new confirmed contact, contact quiet, contact lost,
  hop-profile change.
- **Wideband fix:** a second, coarse-resolution CFAR pass detects bursts too wide
  for the narrow-hop guard band. A wide burst now comes out as one burst.

Every value comes from the RF pipeline. For the simulator source only, frames
also carry `eval` (each contact matched to the true emitter, with measured vs
true hop interval, bandwidth and centre, plus association purity) and
`sim_truth_tracks`. Both are produced by `magnull/eval/`, the only code outside
the tests that reads ground truth, and are labelled as simulation truth.

API: `GET /contacts`, `GET /contacts/{id}` (last 30 s of bursts, channel and
hop-interval histograms, power series), `GET /alerts`.

**How many drones.** The header's *Simulated drones* picker (1 / 5 / many)
chooses the simulator scene: 1, 5 or 10 illustrative hoppers, always plus the
oven. Equivalent: `POST /source {"kind": "simulator", "scene": "many"}`, or
`MAGNULL_SCENE=1|5|many` at startup (default 5). Picking one while a real
receiver runs switches back to the simulator. `python -m scripts.scene_sizes`
measures each preset (1 s of stream, default SNRs, seed 0):

| preset | confirmed contacts | drones matched | purity | completeness |
|---|---|---|---|---|
| 1 | 2 | 1 / 1 | 1.000 | 1.000 |
| 5 | 7 | 5 / 5 | 0.947 | 0.917 |
| many (10) | 15 | 8 / 10 | 0.728 | 0.662 |

"Many" is a crowded band on purpose: hops collide and contacts get mixed or
split, which shows where single-sensor, measurement-only association breaks
down. It is capped at 10 drones because the simulator plus pipeline then needs
about 1.6 s of compute per 50 ms block, close to the 2 s the 10 Hz live stream
allows (same script).

To see it, `python -m scripts.plot_contacts --seconds 0.3 --snr 10` draws the
demo scene's spectrogram with bursts boxed and coloured by contact, and prints
the evaluation scores in the title.

## Real drone RF from a public recording (Phase 5.5)

No SDR is needed for this: a public recording of a real drone link is replayed
through the same pipeline (replay source -> spectrum -> CA-CFAR -> bursts ->
contacts) as live IQ.

**The recording.** `Parrot_mambo_control_2G.bin` from the Tampere University
dataset: a control-link recording of a Parrot Mambo drone in the 2.4 GHz band,
made in an anechoic chamber. Interleaved 16-bit I/Q, 120 MS/s centred on
2.44 GHz, 1 s, 480,000,000 bytes, MD5 `235009c8257190ab341715fa5bc28c8c`
(all as stated in the dataset record).

> Attribution (CC BY 4.0): Miika Vuorenmaa, Jaakko Marin, Mikko Heino, Matias
> Turunen, Taneli Riihonen. "Radio-Frequency Control and Video Signal Recordings
> of Drones". Zenodo, 2020. https://doi.org/10.5281/zenodo.4264467. Licensed
> under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

```powershell
python -m scripts.fetch_recording
```

This downloads only that file into `data/recordings/` (gitignored, never
committed), checks the byte count and MD5, and writes a SigMF sidecar
(`.sigmf-meta`) with the sample rate, centre frequency, source URL, licence and
citation. The samples are already in a SigMF type (`ci16_le`), so the bytes are
kept unchanged as `.sigmf-data`.

Then, in the console, open **Live RF** and press the **REPLAY** preset
"Public drone recording — Tampere, Parrot Mambo control link". The citation is
shown with it. The replay source streams 10 ms blocks from disk and converts
int16 to complex64 per block, so the file is never loaded whole.

**Results.** `python -m scripts.analyse_recording` runs the whole file and writes
[docs/results/p5_5_tampere_mambo.md](results/p5_5_tampere_mambo.md):
an FFT-size survey, contacts with measured hop interval, bandwidth and centre,
peak memory, and a comparison limited to what the dataset itself states.

**Detector settings are now in Hz and seconds** (`DetectorParams` in
`magnull/dsp/detect.py`), converted to bins for each source's sample rate. At
120 MS/s the 2.4 GHz profile picks an 8192-point FFT (14.6 kHz bins, 68 us
rows); the simulator and RTL-SDR keep exactly their previous settings.

## Emitter classification, sim-trained (Phase 8a, in progress)

> **Sim-trained.** The classifier has only ever seen **simulated** data:
> four ILLUSTRATIVE waveform families with deliberately overlapping parameter
> ranges (`fhss_fast`, `fhss_slow`, `ofdm_video`, `oven`). They are not drone
> models and not real protocols. No real RF recording was used for training,
> and real-RF performance is **unmeasured** until phase 8b (DroneDetect). The
> console does not run this model on live RF.

Every number below is from
[docs/results/p8_classification.json](results/p8_classification.json),
written by `python -m magnull.eval.train_classifier --cnn`. The CNN rows come
from that file as committed in `174702d`; later runs without `--cnn` replaced
the CNN block (`git show 174702d:docs/results/p8_classification.json`). Dataset hash
`595ab5293828…`, 76 CV sessions, 20 frozen test sessions. Splits are grouped
by session (5-fold `GroupKFold`); 1,202 ambiguous bursts are excluded; clutter
is not trained.

**Chosen model:** gradient-boosted trees, no class weights, sigmoid
calibration cross-fitted inside each training fold, picked on CV only (lowest
Brier among variants within 0.01 of the best macro-F1).

| Model (CV, per-fold mean ± std) | Accuracy | Macro-F1 | Brier | vs chosen (paired over folds) |
|---|---|---|---|---|
| **GBT, no weights + sigmoid** | **0.859 ± 0.039** | **0.864 ± 0.030** | **0.211 ± 0.054** | — |
| GBT, no weights + temperature | 0.857 ± 0.033 | 0.860 ± 0.027 | 0.216 ± 0.057 | all within noise |
| GBT, no weights + isotonic | 0.855 ± 0.035 | 0.861 ± 0.026 | 0.215 ± 0.054 | within noise (its ECE is better) |
| GBT, no weights, uncalibrated | 0.857 ± 0.033 | 0.860 ± 0.027 | 0.229 ± 0.058 | Brier worse, beyond noise |
| GBT, balanced + sigmoid | 0.856 ± 0.038 | 0.862 ± 0.030 | 0.213 ± 0.059 | all within noise |
| CNN on burst patches | 0.735 ± 0.076 | 0.743 ± 0.071 | 0.384 ± 0.072 | accuracy, F1, Brier worse, beyond noise |

"Within noise" means the mean per-fold difference from the chosen model is
under 2 standard errors over the 5 folds. In practice **all calibrated GBT
variants are indistinguishable**; calibration itself clearly helps (Brier);
the CNN is clearly worse. Per-fold ECE is ~0.05 for every variant (higher than
the pooled out-of-fold ECE of 0.020, because ECE is biased upward on the
smaller per-fold samples).

**Why the CNN underperforms:** it sees one burst's 32×64 spectrogram patch
only, so it has none of the inter-burst timing (hop interval, duty cycle,
channel count) that separates the overlapping hopper families, and about 12k
training patches is little data for learning from pixels; the GBT gets those
timing features directly.

**Chosen model, CV out-of-fold** (pooled; 95 % CI from 1,000 bootstrap
resamples of sessions): accuracy **0.859** [0.818, 0.897], macro-F1 **0.865**
[0.827, 0.898], ECE 0.072 → 0.020 and Brier 0.229 → 0.211 after calibration.

Confusion matrix (rows = true, columns = predicted):

| | fhss_fast | fhss_slow | ofdm_video | oven |
|---|---:|---:|---:|---:|
| **fhss_fast** | 3,258 | 403 | 16 | 83 |
| **fhss_slow** | 609 | 2,257 | 14 | 65 |
| **ofdm_video** | 44 | 28 | 2,613 | 43 |
| **oven** | 292 | 104 | 36 | 2,446 |

The main error is fast vs slow hoppers, whose parameter ranges overlap by design.

- **Fast vs slow hoppers (403 and 609 swaps):** a single burst of either
  family looks the same: GFSK, a similar bandwidth, a similar duration. What
  separates them is timing *between* bursts (hop interval, duty cycle, channel
  count), and that lives only in the context features built from neighbouring
  detections. Where those neighbours are missing, the hop interval falls in the
  overlap range (5–6 ms), or a co-channel emitter breaks the sequence, the two
  look identical.
- **Oven → fast hopper (292):** an oven on-period is one carrier sweeping. When
  the detector cuts it into shorter pieces, each piece is narrow and short and
  appears at a different frequency from the last: locally, that is what a hop
  sequence looks like. This is the likely explanation, not a verified one.
- **Fold 3 scores ~0.79 for every model.** It holds the most hopper bursts (66 %
  vs 50–54 % in the other folds) and has the lowest median true SNR (10.8 dB).
  Class mix alone predicts 0.844, explaining only 0.015 of its drop. The other
  0.052 is consistent with the lower SNR but not proven
  ([docs/results/p8_fold_analysis.json](results/p8_fold_analysis.json),
  `python -m magnull.eval.fold_analysis`).

- **Against the existing rules** (coarse task hopper / wideband / swept / other):
  GBT 0.941 vs rule-based `waveform_type` 0.749.
- **Single- vs multi-emitter sessions:** 0.920 vs 0.823.
- **Contact level** (live tracker contacts, summed calibrated log-probabilities):
  0.73 after 1 burst, 0.84 after 5, 0.92 after 20.
- **Clutter** (99 false detections, not trained): all assigned to a family,
  mean confidence 0.81. Rejecting them is the job of the open-set step, still to come.

### Final scoring and the honest limits (phase 8a)

**Frozen test set** (20 sessions, scored for the final time with the model
and threshold fixed on CV; every look is logged in `test_evaluations`):
accuracy **0.869** [0.802, 0.941], macro-F1 **0.875** [0.802, 0.937]
(95 % CI over sessions), ECE 0.082 → 0.029, Brier 0.207 → 0.187. Coarse task:
GBT 0.965 vs rules 0.751. Contacts after 1 / 5 / 20 bursts: 0.68 / 0.81 / 0.80.

**Open set, leave-one-class-out**
([p8_openset.json](results/p8_openset.json)). The threshold τ keeps 95 % of
known validation bursts (deployable τ = 0.507):

| Held-out family | Rejected as unknown | Known wrongly rejected | AUROC known vs unknown |
|---|---:|---:|---:|
| fhss_fast | 12.9 % | 4.2 % | 0.81 |
| fhss_slow | 9.4 % | 5.4 % | 0.79 |
| ofdm_video | 28.0 % | 5.4 % | 0.83 |
| oven | 35.5 % | 5.0 % | 0.84 |

**Weak.** Confidence separates known from unknown somewhat (AUROC 0.79–0.84),
but at this τ most unseen emitters are still accepted as a known family.

**Real RF: the Tampere drone recording**
([p8_openset_real.json](results/p8_openset_real.json)). The correct answer
is "unknown", because no simulated family is this emitter. **The model gets it
wrong:** only 3.4 % of 538 bursts and 1 of 107 contacts are rejected, and all 22
contacts with ≥ 5 bursts are assigned a simulated family, mostly `fhss_fast`
(20), typically at confidence ≈ 1.0. A sim-trained model is confidently wrong
on real RF, and a max-probability threshold does not catch it.

**False alarms on non-drone scenes** (10 h of stream, 2.5 h per scene;
[p8_false_alarms.json](results/p8_false_alarms.json)). A false alarm is a
drone-family decision above τ:

| Scene | Burst false alarms | Contact false alarms |
|---|---|---|
| noise only | 0 detections at all (≤ 1.2 / h, rule of three) | ≤ 1.2 / h |
| microwave oven | 10 in 2.5 h (4.0 / h); 99.99 % classified oven | 0 (≤ 1.2 / h) |
| pulsed fixed carrier | 37,526 / h | 2,254 / h |
| oven + carrier | 33,955 / h | 1,864 / h |

**Fails on a narrow pulsed carrier.** A fixed-frequency beacon was never in
training, and it is mostly called `fhss_slow`. The noise-only and oven results
are good.

**What this means.** The classifier separates the four simulated families
well, but it has no notion of "something else". Two fixes come next:
1. train non-drone classes such as fixed and pulsed carriers;
2. use a better unknown-score than the top probability (for example, distance
   from the training data in feature space).

Real-RF performance needs real labelled data (phase 8b, DroneDetect). Until
then the console shows no classification on live RF.

## Tests

```powershell
pytest -v
```

## History

MAG_NULL is a ground-up rebuild started in November 2026. An earlier v1
prototype lives in a separate repository and is not part of this codebase.
