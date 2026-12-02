# 12 · Machine learning (P8a): a sim-trained classifier and where it fails

## 1. The idea

Teach a child to recognise birds using only cartoons, and they'll ace a
cartoon quiz. Show them a real sparrow, and they may confidently call it a
"cartoon robin". That is exactly what happened here. The classifier learned
four **simulated** waveform families very well, then labelled a **real** drone
recording as one of those families with high confidence, when the right answer
was "I don't know".

The real terms: **supervised classification** with **gradient-boosted trees**,
**probability calibration**, and **open-set recognition** (the ability to
answer "unknown").

## 2. Why this stage exists

The tracker says *what shape* a contact has (hopper, wideband, swept). The aim
of ML is a finer label (which family of link) plus an honest confidence. P8a
built that pipeline and measured it, including where it breaks.

## 3. Step by step

### 3a. Data, grouped by session (`magnull/eval/datasets.py`)

- **Source:** the simulator only. The label is "sim-trained"
  (`docs/results/p8_classification.json`, `training_data`).
- **Classes:** `fhss_fast`, `fhss_slow`, `ofdm_video`, `oven`. They are
  illustrative families with overlapping parameter ranges, not drone models or
  real protocols (same file, `class_meaning`).
- **Sessions:** 96 in total; 76 are used for cross-validation and 20 are a
  **frozen test set** (same file, `sessions`). A dataset hash pins the exact data.
- **Labels** come from overlap with simulator truth, inside `magnull/eval/`, the
  only place allowed to read truth. Ambiguous bursts (1202) are excluded
  (same file, `excluded`).
- **Why sessions matter:** bursts from one session are near-copies of each
  other. If some went to training and some to testing, the score would be
  inflated. Every split is therefore **by session** (`magnull/ml/splits.py`:
  `group_kfold`, `check_disjoint` raising `LeakError`), as CLAUDE.md rule 4
  requires.

### 3b. Features (`magnull/ml/features.py`), all from measurements

- 6 **handcrafted**: log bandwidth, log duration, SNR, extent ratio, spectral
  flatness, spectral kurtosis.
- 6 **context** features from neighbouring detections of similar shape: log hop
  interval, hop jitter, duty cycle, channel count, log frequency span, and which
  window was used (±0.1 s, then ±1 s). They are NaN when fewer than 3 similar
  neighbours exist; boosted trees handle missing values natively.
- A 32 × 64 **spectrogram patch** for the CNN comparison (`PATCH_SHAPE`).

### 3c. Model and calibration

- **Gradient-boosted trees** (`HistGradientBoostingClassifier`, `make_gbt` in
  `magnull/ml/models.py`), compared with a **rule baseline** and a small
  **CNN** on patches (`magnull/ml/cnn.py`).
- **Calibration** makes "0.8 confidence" mean right about 80 % of the time.
  Eight variants were compared: no calibration, temperature, sigmoid or
  isotonic, each with and without balanced class weights
  (`p8_classification.json` `variants_cv`; `magnull/ml/calibration.py`).
  Unweighted trees with sigmoid calibration were chosen on cross-validation only.
- **Open set** (`magnull/ml/openset.py`): if the top probability is below τ, the
  answer is "unknown". τ keeps 95 % of known-class validation bursts. Deployed
  τ = **0.5073** (`docs/results/p8_openset.json`, `deployable`).

### 3d. Results on the simulator

| Measurement | Value | Source |
|---|---|---|
| Grouped 5-fold CV accuracy | **0.859 ± 0.039** (macro-F1 0.864 ± 0.030) | `p8_classification.json` `chosen.folds` |
| 95 % CI (bootstrap by session, 1000 resamples) | accuracy 0.818–0.897 | `cv.bootstrap` |
| Calibration | ECE **0.072 → 0.020**, Brier 0.229 → 0.211 | `cv.calibration` |
| Frozen test set (20 sessions) | accuracy **0.869** | `test.gbt.accuracy` |
| Coarse task (hopper / wideband / swept) | GBT 0.941 vs rule baseline 0.749 | `cv.coarse_task` |
| Per contact | 0.729 after 1 burst (613 contacts), 0.844 after 5 bursts (257) | `cv.contact_level` |

On its own simulator, the model is accurate and well calibrated.

### 3e. Where it fails: reported as the result files show

**Open set: a family hidden from training** (leave-one-class-out,
`p8_openset.json`). Only part of the hidden family's bursts were rejected as
"unknown":

| Hidden family | Rejected as unknown | Known bursts wrongly rejected |
|---|---|---|
| fhss_slow | 9.37 % | 5.44 % |
| fhss_fast | 12.85 % | 4.22 % |
| ofdm_video | 27.95 % | 5.35 % |
| oven | 35.51 % | 4.95 % |

(Means over folds: `mean_unknown_rejected`, `mean_known_false_rejection`.)

**Real RF: the Tampere Parrot Mambo recording** (`p8_openset_real.json`). The
correct behaviour is "reject as unknown: no simulated family is this real
emitter" (file, `correct_behaviour`). What happened:
- Only **3.35 %** of 538 bursts were rejected. The rest were labelled as
  simulated families: 442 `fhss_fast`, 46 `ofdm_video`, 17 `oven`, 15 `fhss_slow`.
- Median burst confidence was **0.91** (quartiles 0.81 / 0.91 / 0.97).
- All **22** contacts with ≥ 5 bursts were accepted (20 as `fhss_fast`).
- **The model does not generalise from the simulator to this real recording.**

**False alarms** (`p8_false_alarms.json`, 2.5 h of stream per scenario):
- Receiver noise only: **0** bursts, 0 contacts (95 % upper bound 1.2 per hour,
  rule of three).
- Oven only: 10 burst false alarms (4.0 per hour), 0 contact false alarms.
- **Narrow pulsed carrier** (a non-drone): **5,636 of 6,517 contacts** labelled
  as a drone family, **2,254 per hour**. **Pulsed carriers cause false contacts.**

**What was done about it:** the console does **not** run this model on live or
replayed RF. The inspector shows "not available — sim-trained model, offline
only". The fix is **P8b**: train and evaluate on real recordings (DroneDetect,
grouped by recording), add real non-drone classes, and improve the unknown
score. A first fix for the simulated side (trained non-drone classes and a
feature-space distance score, `DistanceScorer`) is in the code, but **its
results are not produced yet**, so this walkthrough gives no number for it.

### 3f. Worked example on the trace (offline, `9_classify`)

On the 0.3 s demo run, using the local model file (`data/ml/chosen_model.pkl`,
gitignored), the 175 bursts were decided as 81 `fhss_fast`, 65 `fhss_slow`,
16 `oven` and 13 `unknown`, with median confidence 0.689. Per contact:
C-0001 → `fhss_slow`, C-0003 → `fhss_fast`, C-0002 → `oven`. The family names
are relative to the classifier's illustrative training families, not to the
demo scene's emitter names.

## 4. Where it lives in the code

- `magnull/eval/datasets.py`: `SessionSpec`, `DatasetConfig`, `build`, `label_detection`
- `magnull/ml/features.py`: `feature_vector`, `handcrafted`, `context`, `spectrogram_patch`
- `magnull/ml/splits.py`: `group_kfold`, `group_holdout`, `check_disjoint`
- `magnull/ml/models.py`: `make_gbt`, `rule_baseline`; `magnull/ml/cnn.py`: `PatchCNN`
- `magnull/ml/calibration.py`: `ece`, `brier`, `SigmoidCalibrator`, …
- `magnull/ml/openset.py`: `select_tau`, `predict_open`, `aggregate`, `DistanceScorer`
- `magnull/eval/train_classifier.py`, `openset.py`, `openset_real.py`, `false_alarms.py`: the evaluations that wrote the result files

## 5. Screenshot

![Inspector showing confidence not available](img/inspector.png)

*Inspector (**simulated**): "Confidence: not available — sim-trained model,
offline only". The measured failures above are the reason.*

## 6. What can go wrong / measured limits

All of section 3e. In one line: accurate on its own simulator, overconfident
on everything else.

## 7. Check yourself

1. **Q: Why split by session rather than randomly?**
   A: Bursts from one session are near-duplicates. A random split leaks them
   across train and test and inflates the score.
2. **Q: The model had 0.869 test accuracy. Why isn't it used live?**
   A: That score is on simulated data. On a real drone recording it rejected
   only 3.4 % of bursts and labelled the rest as simulated families with
   median confidence 0.91, and on a pulsed carrier it produced 2,254 false
   contacts per hour.
3. **Q: What does calibration fix, and what doesn't it fix?**
   A: It makes confidence match accuracy *on data like the training data* (ECE
   0.072 → 0.020). It does nothing for data unlike the training data.
