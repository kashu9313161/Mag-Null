# 06 · Spectrogram and noise floor

## 1. The idea

A spectrum is a photo. A **spectrogram** is a film strip: many spectra stacked
in time order, drawn as a colour image with frequency across and time
down. A hopping drone link then looks like a scatter of short dashes, each
dash one burst on one channel.

The **noise floor** is the "silence level" of each frequency: how loud the
room is when nobody is talking.

## 2. Why this stage exists

- Hops are short. You need the time axis to see where each burst starts and
  stops.
- To say a cell is "loud" you need to know what "quiet" is at that frequency.
  The noise floor can differ across the band.

## 3. Step by step

**`compute_spectrogram`** (`magnull/dsp/spectrogram.py`) runs exactly the part 05
computation (same Hann window, same 0 dB normalisation) on consecutive
1024-sample slices in one vectorised FFT. `sliding_window_view` cuts the slices
without copying data.

For the first 50 ms block (trace: `3_spectrogram`):
- 1,000,000 samples ÷ 1024 = **976 rows** (whole slices), each **51.2 µs** long
- **1024 bins** of 19,531.2 Hz
- Each spectrogram cell is therefore 19,531.25 Hz × 51.2 µs = **exactly 1 Hz·s**.
  The code relies on this in part 07 (`DetectorParams` docstring).

**`estimate_noise_floor`**: for each frequency bin, take the **20th
percentile** of its power over time.
- Why a low percentile? A hopper visits any one bin only briefly. Most of the
  time that bin holds just noise, so a low percentile ignores the bursts
  (docstring of `estimate_noise_floor`).
- Result for the first block: median noise floor **−34.8 dB**, median power of
  all cells −29.7 dB, loudest cell +2.3 dB (trace:
  `3_spectrogram.noise_floor_median_db`, `.power_median_db`, `.power_max_db`).
  The floor sits below the median by design, because it is the 20th percentile.

Where the noise floor is used:
- the grey line under the console spectrum;
- the ML features, where spectrogram patches are measured in dB above the
  per-bin floor (`magnull/ml/features.py`, `PATCH_CLIP_DB`).

Detection does **not** use this floor. CFAR (part 07) estimates its own noise
level around every single cell.

## 4. Where it lives in the code

- `magnull/dsp/spectrogram.py`: `compute_spectrogram(iq, sample_rate, fft_size, step)`
  returns `(times_s, freqs_hz, power_db)`; `estimate_noise_floor(power_db, percentile=20)`
- `magnull/api/live.py`: `Pipeline` builds the waterfall rows sent to the console

## 5. Screenshot

![Waterfall with burst marks](img/waterfall_marks.png)

*The waterfall: a scrolling spectrogram, newest at the top (**simulated**).
Coloured marks are bursts the detector found, coloured by the contact the
tracker gave them. The caption in the console notes that simulated RF is shown
in 40× slow motion so individual hops can be seen.*

## 6. What can go wrong / measured limits

- **A transmitter that never switches off** fills its bins most of the time,
  so the 20th percentile rises and the floor is overestimated there. That is
  acceptable for display. CFAR's local estimate handles it differently, with
  guard cells (part 07).
- **Time vs frequency resolution.** Rows are 51.2 µs and bins 19.5 kHz at
  20 MS/s. At 120 MS/s the detector picks an 8192-point FFT: 14.6 kHz bins and
  68.3 µs rows (`p5_5_tampere_mambo.md`).

## 7. Check yourself

1. **Q: Why the 20th percentile instead of the mean for the noise floor?**
   A: Hops occupy a bin only briefly. A low percentile ignores them, while the
   mean would be pulled up by every burst.
2. **Q: How many rows does a 50 ms block give at 20 MS/s with a 1024-point FFT?**
   A: 976 (1,000,000 / 1024, whole rows only).
3. **Q: Does the detector use this noise floor?**
   A: No. CFAR estimates noise locally for every cell. This floor is for display
   and ML features.
