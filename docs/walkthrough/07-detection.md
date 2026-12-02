# 07 · Detection: CA-CFAR, bursts and features

## 1. The idea

In a noisy restaurant, you notice a voice when it is louder *than the people
right around it*, not louder than some fixed number. A quiet corner and a busy
bar need different thresholds. **CFAR** (constant false-alarm rate) detection
works the same way. For every spectrogram cell it estimates the local noise
from the neighbours and flags the cell only if it stands clearly above them.
**CA-CFAR** (cell-averaging CFAR) estimates that noise as the average of the
neighbouring cells.

## 2. Why this stage exists

- A fixed threshold fails as soon as the noise level changes across the band
  or over time.
- CFAR gives a **predictable false-alarm rate**. MAG_NULL uses Pfa = 10⁻⁶: in
  pure noise, about one cell in a million crosses the threshold
  (trace: `4_cfar.pfa`).

## 3. Step by step

### 3a. The CFAR window

For the cell under test (CUT), look along its own row and 2 rows above and
below (`train_rows = 2`):

```
   [ training 16 ][ guard 24 ][ CUT ][ guard 24 ][ training 16 ]    x 5 rows
```

- **Guard cells** (24 bins = 468.75 kHz on each side) are skipped. A burst is
  wider than one cell, and without guards its own edges would land in the noise
  estimate and raise the threshold against itself.
- **Training cells** (16 bins = 312.5 kHz on each side, over 5 rows) are
  averaged to give the noise estimate. That makes 5 × 2 × 16 = **160** training
  cells (trace: `4_cfar.n_training_cells`; asserted in
  `tests/test_walkthrough_trace.py`).

The widths are set **in hertz and seconds**, not bins, so they mean the same at
any sample rate (`DetectorParams`, profile `WIDEBAND_2G4` in
`magnull/dsp/detect.py`). At 20 MS/s they convert to 24 / 16 bins and 2 rows.

### 3b. The threshold

A cell is "signal" if power > α × (mean of its training cells). For
exponentially distributed noise power:

α = N × (Pfa^(−1/N) − 1) = 160 × ((10⁻⁶)^(−1/160) − 1) = **14.43**, which is
**11.59 dB** (trace: `4_cfar.alpha`, `.alpha_db`; derivation in the
`cfar_alpha` docstring).

If the noise level were known exactly, α would be −ln(10⁻⁶) = 13.8. The extra
margin pays for estimating noise from only 160 cells.

CFAR runs on **linear** power, not dB. Averaging dB values gives a geometric
mean, which is biased about 2.5 dB low for this kind of noise, and the formula
would no longer hold (`ca_cfar` docstring).

### 3c. A second, wide pass

A 10 MHz OFDM burst is much wider than the 2 × 24 guard bins, so it would mask
itself. `wide_cfar` therefore sums 16 neighbouring bins (312.5 kHz cells)
and runs CFAR again with a 6.25 MHz guard. It keeps only regions wider than
the fine pass can handle, at least 49 fine bins. Summing Hann-windowed bins
changes the noise statistics, so its threshold uses the F distribution with
16 / 1.5 effective "looks" (`cfar_alpha_looks`, `HANN_ENBW_BINS = 1.5`). The
two masks are merged in `detect_cells`.

In the first block, **1.44 %** of all cells were detected
(trace: `4_cfar.detected_cell_share_first_block`).

### 3d. From cells to bursts: `segment_bursts`

1. **Bridge small gaps.** Near the threshold a burst breaks into fragments. The
   mask is dilated by 2 rows and 1 bin only to decide which cells belong
   together.
2. **Label** connected regions (`scipy.ndimage.label`) and keep the originally
   detected cells of each.
3. **Drop tiny regions** with fewer than 6 cells. Since one cell is 1 Hz·s, the
   rule is a minimum time-bandwidth area of 6 Hz·s (`min_area_hz_s`).
4. **Measure** each burst:
   - **99 % bandwidth**: the band holding 99 % of the excess power, measured in
     a padded box so weak tails count;
   - **centre** of that band, **start / end** time, **peak power**;
   - **in-band SNR**: signal power per row over noise in the same band;
   - **row extent**: the median width per row. It is about the bandwidth for a
     hop, but much smaller for a carrier that sweeps (used in part 09).

The live pipeline runs this block by block. `BlockDetector`
(`magnull/dsp/blocks.py`) holds back a burst that touches a block edge and
joins it to its continuation in the next block, so one burst isn't counted
twice.

### 3e. Worked example (trace: `5_bursts`)

0.3 s of the demo scene gave **175 bursts**. The first one:

| Measurement | Value |
|---|---|
| start / duration | 0.000 s / 3.994 ms |
| centre offset | −4.50 MHz |
| 99 % bandwidth | 546,875 Hz |
| row extent | 371,094 Hz |
| SNR | 14.6 dB |
| detected cells | 1084 |

Across all 175 bursts the median bandwidth was 195,312 Hz and the median
duration 1.843 ms (trace: `5_bursts.bandwidth_hz_quartiles`,
`.duration_s_quartiles`).

### 3f. Features

`magnull/dsp/features.py` turns bursts into features:
- **per burst** (`burst_features`): duration, bandwidth, centre, SNR;
- **per sequence** (`sequence_features`), meaning one emitter's bursts: median
  hop interval, median dwell, duty cycle, number of channels and frequency span.
  For the largest contact, C-0003, these are 100 bursts, a 3.021 ms hop
  interval, 1.792 ms dwell, duty 0.593, 11 channels and a 5.03 MHz span
  (trace: `6_features.sequence_of_largest_confirmed_contact`).

Medians are used rather than means, so one missed or split burst doesn't drag
the estimate.

## 4. Where it lives in the code

- `magnull/dsp/detect.py`: `DetectorParams`, `WIDEBAND_2G4`, `NARROWBAND`,
  `WIDEBAND_2G4_SDR`, `params_for_source`, `cfar_alpha`, `cfar_alpha_looks`,
  `ca_cfar`, `wide_cfar`, `detect_cells`, `segment_bursts`, `detect_bursts`, `Burst`
- `magnull/dsp/blocks.py`: `BlockDetector` (streaming, edge stitching)
- `magnull/dsp/features.py`: `burst_features`, `sequence_features`, `count_channels`

## 5. Screenshots

![Waterfall with burst marks](img/waterfall_marks.png)

*Every coloured mark on the waterfall is one detected burst (**simulated**):
the output of CFAR plus segmentation, drawn over the spectrogram it came from.*

## 6. What can go wrong / measured limits

- **Weak signals.** For one illustrative GFSK hopper in white noise only, the
  probability of detecting a hop is 0.36 at 2 dB SNR, 0.84 at 3 dB and 1.0
  from 4 dB up. There were 0 false bursts across 26 SNR points × 5 seeds ×
  0.1 s, which is 13 s of signal (`docs/results/detection_pd_vs_snr.json`,
  `python -m scripts.pd_vs_snr`). Real channels with fading will be worse.
- **Wide bursts splitting into fragments** on real RF. On the Tampere recording,
  35 of 74 short narrow bursts (47 %) shared rows with a ≥ 2 MHz burst. Fixed
  in part 08 (`p5_5_tampere_mambo.md`, H2).
- **Guard too narrow** for a burst wider than about twice the guard. The wide
  pass exists for exactly this case.

## 7. Check yourself

1. **Q: What do guard cells protect against?**
   A: The burst's own energy leaking into its noise estimate, which would raise
   the threshold and hide it.
2. **Q: Why is α = 14.43 and not 13.8?**
   A: The noise level is estimated from only 160 cells. The finite-N formula
   adds margin to keep the false-alarm rate at 10⁻⁶.
3. **Q: Why run CFAR on linear power rather than dB?**
   A: Averaging dB gives a biased geometric mean, and the Pfa formula assumes
   linear power.
