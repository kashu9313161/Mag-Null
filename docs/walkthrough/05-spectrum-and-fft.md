# 05 · Spectrum and FFT

## 1. The idea

Play a chord on a piano and your ear hears the separate notes. A
**spectrum** does the same for radio: it takes a slice of samples and reports
how much power sits at each frequency. The maths that does it is the
**Fourier transform**. The fast way to compute it on a computer is the **FFT**
(fast Fourier transform).

## 2. Why this stage exists

In raw IQ samples (part 04), every signal in the band is mixed together. Only
in the frequency view do separate transmitters show up as separate peaks.
Every later stage builds on this view.

## 3. Step by step: `compute_spectrum`

From `magnull/dsp/spectrum.py`, with numbers from the trace (`2_spectrum`):

1. **Take 1024 samples.** At 20 MS/s that is 51.2 µs of signal.
2. **Multiply by a Hann window.** The window fades the slice in and out at
   its edges. Without it, the abrupt cut at the slice ends smears every strong
   signal across many bins (**spectral leakage**). Code comment: "taper the
   edge to stop leakage".
3. **FFT, then `fftshift`.** The FFT returns 1024 **bins**. `fftshift` reorders
   them so negative offsets sit on the left and 0 Hz in the middle.
4. **Bin width** = sample rate ÷ FFT size = 20e6 / 1024 = **19,531.2 Hz**
   (trace: `2_spectrum.bin_width_hz`). Two signals closer than about one bin
   blur together.
5. **Power in dB, normalised.** Power is |X|² divided by (sum of the window)²,
   so that a full-strength tone reads about **0 dB**. The test
   `test_full_strength_tone_is_near_zero_db` checks it lies between −2 and
   +0.5 dB.

In this first slice the strongest bin was **1.5 dB** at **−1,484,375 Hz**, and
the median bin was −29.7 dB (trace: `2_spectrum.peak_db`, `.peak_offset_hz`,
`.median_db`). The peak can exceed 0 dB because simulated levels are set by
SNR above the noise, not by an ADC's full-scale limit. The mean sample power is
2.66 (trace: `1_source.mean_power`). A real receiver would clip there instead.

**Scalloping loss (background, not implemented in MAG_NULL as a correction).**
A tone that falls exactly *between* two bins reads lower than one centred on a
bin. With a Hann window the worst case is about 1.42 dB (F. J. Harris, "On the
use of windows for harmonic analysis with the discrete Fourier transform",
Proc. IEEE, 1978). This is one reason the 0 dB test above allows readings down
to −2 dB: its 2 MHz tone sits 102.4 bins from centre, not on a bin. MAG_NULL
does not correct for it, because detection compares each cell with its
neighbours, not with an absolute level.

**dB vs dBm.** The spectrum's "dB" is **relative**: 0 dB means a full-scale
tone. It is not calibrated to absolute power, so it is **not dBm**. Absolute
dBm appears in MAG_NULL only in the free-space link budget
(`magnull/geo/propagation.py`, part 02), which works with assumed transmitter
powers.

## 4. Where it lives in the code

- `magnull/dsp/spectrum.py`: `compute_spectrum(iq, sample_rate, fft_size=1024)`
  returns `(freqs_hz, power_db)`
- `tests/test_spectrum.py`: tone position, aliasing, 0 dB normalisation
- `magnull/api/live.py`: `downsample_db` reduces the bins sent to the browser

## 5. Screenshot

![Spectrum panel](img/spectrum.png)

*Spectrum (**simulated**): power in dB against frequency offset in MHz. The
orange line is the current spectrum and the grey line is the percentile noise
floor (part 06). Each peak is a transmitter that was on during this slice.*

## 6. What can go wrong / measured limits

- **One slice is 51.2 µs.** A hop that isn't transmitting during that slice is
  invisible in it. That's why the next stage stacks many slices into a
  spectrogram.
- **Resolution trade-off.** A bigger FFT gives finer frequency bins but longer
  slices, so timing gets coarser. The Tampere FFT-size survey shows burst counts
  changing with the size, from 1149 bursts at 2048 points to 739 at 16384
  (`p5_5_tampere_mambo.md`, "FFT size survey").

## 7. Check yourself

1. **Q: What does the window do?**
   A: It fades the slice edges so a strong signal doesn't leak across all bins.
   The cost is slightly wider peaks.
2. **Q: What is the bin width at 20 MS/s with a 1024-point FFT?**
   A: 19,531.25 Hz (20e6 / 1024).
3. **Q: Is the spectrum calibrated in dBm?**
   A: No. It is dB relative to a full-scale tone. Detection is relative, so it
   doesn't need absolute power.
