# Model card: MAG_NULL burst classifier (P8a, sim-trained)

> **Sim-trained.** This model was trained and evaluated only on simulated RF.
> Its classes are illustrative simulated waveform families, not drone models
> or real protocols. Its accuracy on real RF is **unmeasured**, and a check on
> one real recording shows it does not recognise real emitters as unfamiliar
> (see [Limits](#limits)). The console does not run it on live RF.

Every number below is read from a results file in [`results/`](results/),
written by the command named next to it. Nothing is estimated or copied from
elsewhere.

## Model

| | |
|---|---|
| Task | Classify one detected RF burst into a waveform family, or "unknown" |
| Model | Gradient-boosted trees (`sklearn` `HistGradientBoostingClassifier`, 300 rounds, learning rate 0.1, early stopping on 10 % of training data), no class weights |
| Calibration | Sigmoid (one-vs-rest Platt), cross-fitted: fitted on grouped inner out-of-fold probabilities of the training fold, never on the data it is scored on |
| Unknown rule | Unknown if top calibrated probability < τ = 0.5073; τ keeps 95 % of known-class validation bursts |
| Contact level | A tracker contact's class = argmax of its bursts' summed calibrated log-probabilities |
| Code | `magnull/ml/` (features, splits, calibration, models, open set), `magnull/eval/` (dataset, training, evaluation) |
| Chosen how | Lowest CV Brier score among 8 variants (class weights none/balanced × calibrator none/temperature/sigmoid/isotonic) within 0.01 of the best CV macro-F1, using CV only |

## Inputs

12 features per burst, **measured by the pipeline from IQ** (spectrogram → CA-CFAR → bursts); the classifier never sees simulator state (`tests/test_truth_isolation.py`):

- Per burst: log bandwidth, log duration, SNR, extent ratio, spectral flatness, spectral kurtosis.
- Context, from similar neighbouring bursts within ±0.1 s, else ±1 s: log hop interval, hop jitter, duty cycle, channel count, log frequency span, which window was used. Context is missing (NaN) when there are fewer than 3 similar neighbours.

## Data

Simulated with `magnull.eval.datasets` (dataset version `p8-sim-2`, hash
`595ab5293828…`) and summarised in [`p8_dataset.json`](results/p8_dataset.json).

- **Classes (4), all ILLUSTRATIVE, with overlapping parameter ranges:** `fhss_fast`, `fhss_slow` (frequency hoppers), `ofdm_video` (wideband bursts), `oven` (microwave-oven-like swept interferer).
- **Sessions:** 96 (24 per family: single-emitter and multi-emitter scenes with co-channel emitters of other families). Each session is streamed through the real detector, and each detected burst is labelled from simulator truth by time–frequency overlap.
- **Rows:** 16,941 bursts. Excluded from training and metrics: 1,202 "ambiguous" bursts that overlap two families with no dominant one. Clutter (detections that match no true burst) is not trained.
- **Nuisance factors drawn per session:** SNR 0–25 dB, carrier offset, drift, co-channel emitters.
- **Channel:** additive white Gaussian noise only. No fading, multipath or real receiver impairments.

## Evaluation method

- **Grouped by session.** Sessions are never split: bursts from one session are all in training or all in test (`magnull/ml/splits.py`, checked by `check_disjoint`).
- **Frozen test set:** 20 sessions with their own seed range, locked before model selection. Every scoring is logged with its time, commit and reason in `test_evaluations`.
- **Cross-validation:** grouped 5-fold on the 76 CV sessions. All selection (variant, calibrator, τ) uses CV only.
- **Uncertainty:** mean ± standard deviation over the 5 folds; 95 % bootstrap intervals resampling **sessions** (1,000 resamples).
- **Open set:** leave-one-class-out. One family is removed from training; τ is chosen without it (`check_no_heldout`); then its bursts should be rejected.

## Results (P8a, dataset `595ab5293828…`)

From [`p8_classification.json`](results/p8_classification.json), command
`python -m magnull.eval.train_classifier --table data/ml/sim_v1.npz --score-test --reason "..."`:

| Metric | Grouped CV (76 sessions) | Frozen test (20 sessions) |
|---|---|---|
| Accuracy | **0.859 ± 0.039** (per fold 0.862, 0.890, 0.792, 0.880, 0.871) | **0.869**, 95 % CI [0.802, 0.941] |
| Macro-F1 | 0.864 ± 0.030 | 0.875, 95 % CI [0.802, 0.937] |
| ECE before → after calibration | 0.072 → 0.020 | 0.082 → 0.029 |
| Brier before → after calibration | 0.229 → 0.211 | 0.207 → 0.187 |
| Contact accuracy after 1 / 5 / 20 bursts | 0.729 / 0.844 / 0.921 (613 / 257 / 177 contacts) | 0.676 / 0.806 / 0.796 (142 / 72 / 49 contacts) |

- **Per-class F1 on test:** fhss_fast 0.813, fhss_slow 0.803, ofdm_video 0.990, oven 0.895. The main confusion is fhss_slow bursts predicted as fhss_fast, whose ranges overlap by design.
- **By scene (CV):** single-emitter accuracy 0.920 (4,559 bursts); multi-emitter 0.823 (7,752 bursts).
- **By true SNR (test):** 0.767 at 0–5 dB, 0.679 at 5–10 dB, 0.969 at 10–15 dB, 0.901 at 15–20 dB, 0.939 at 20–25 dB.
- **Baselines (CV):** the hand-written rules reach coarse macro-F1 0.587 (hopper / wideband / swept / other) against 0.702 for the GBT on the same coarse task. A small CNN on 32×64 spectrogram patches reached 0.735 ± 0.076 accuracy (committed results in `174702d`). It sees one burst only, so it lacks the inter-burst timing that separates the hoppers.
- **Test-set log:** 4 entries. (1) An early baseline scored before the lock, superseded. (2) Scored once after a labelling fix. (3) The final P8a scoring. (4) An accidental repeat with identical code, data and score.

## Limits

1. **Open set fails on unseen families.** Leave-one-class-out ([`p8_openset.json`](results/p8_openset.json), `python -m magnull.eval.openset`) rejects only 12.9 % (fhss_fast), 9.4 % (fhss_slow), 28.0 % (ofdm_video) and 35.5 % (oven) of the held-out family's bursts, at 4–5 % false rejection of known bursts. AUROC known vs unknown is 0.79–0.84.
2. **It does not reject real RF.** On the Tampere Parrot Mambo recording ([`p8_openset_real.json`](results/p8_openset_real.json), `python -m magnull.eval.openset_real`), only 3.4 % of 538 bursts and 1 of 107 contacts were rejected.
   - The accepted bursts were labelled `fhss_fast` (442), `ofdm_video` (46), `oven` (17) and `fhss_slow` (15).
   - Median burst confidence was 0.91 (quartiles 0.81 / 0.91 / 0.97).
   - All 22 contacts with ≥ 5 bursts were assigned to simulated families (20 to fhss_fast), at contact confidence ≥ 0.95.

   The correct answer was "unknown".
3. **False alarms on a non-drone beacon.** In 10 h of simulated non-drone scenes ([`p8_false_alarms.json`](results/p8_false_alarms.json), `python -m magnull.eval.false_alarms --hours 10`):
   - receiver noise only: 0 bursts and 0 contacts in 2.5 h (rule-of-three bound ≤ 1.2 per hour);
   - the oven: 0 drone contacts in 2.5 h (≤ 1.2 per hour);
   - a narrow pulsed carrier: 5,636 of 6,517 contacts (86 %) labelled as a drone family, **2,254 per hour**.

   **Next step: P8b**, real labelled data (DroneDetect, grouped by recording), real non-drone classes and a better unknown score.
4. **Simulated, idealised channel:** AWGN only, illustrative families, one sample rate (20 MS/s, 1024-point FFT). The real recording is 120 MS/s with an 8192-point FFT, which shifts the shape features.
5. **Fold variation:** one fold scores 0.792. It has the highest hopper share (66 %) and the lowest median SNR (10.8 dB). Class mix explains 0.015 of the drop; the remaining 0.052 is not proven to come from SNR ([`p8_fold_analysis.json`](results/p8_fold_analysis.json)).

**Work in progress (code committed in `d098799`, results not produced yet):**
dataset v3 adds trained non-drone families (`fixed_carrier`, `pulsed_carrier`)
and a feature-space distance score for "unknown". Its numbers will be added
here only after its runs write `docs/results/*_v3.json`.

## Intended use

- **For:** a demonstration of a passive RF awareness pipeline and of honest ML evaluation (grouped splits, calibration, locked test set, open-set testing) for a portfolio.
- **Awareness only.** Output is a label with a calibrated confidence, for a human operator to review. The project has no transmit, jamming or targeting function and never decodes drone ID payloads.
- **Not for:** any operational, safety or legal decision; identifying real drone models or protocols; use on real RF without real labelled data (phase 8b, DroneDetect, grouped by recording).
