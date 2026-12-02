# 04 · SDR and IQ samples

## 1. The idea

A film camera doesn't record motion. It records still frames fast enough that
motion can be rebuilt. A **software-defined radio (SDR)** does the same for a
radio wave: it measures the wave millions of times per second, and software
does everything else.

Each measurement is an **IQ sample**, a pair of numbers (I, Q) that you can read
as a complex number I + jQ. Think of the wave as a spinning clock hand: I is
how far the hand points right, and Q is how far it points up. With both you
know the hand's length (signal strength) and angle (phase), and also which way
it is spinning. That is why IQ can tell a signal *above* the tuned centre
frequency from one *below* it.

## 2. Why this stage exists

Everything downstream (spectrum, detection, tracking) works on IQ samples. The
radio hardware **tunes** to a centre frequency (for example 2.44 GHz) and
shifts that region down to 0 Hz. MAG_NULL then sees offsets such as "−4.5 MHz
from centre" rather than absolute frequencies.

## 3. Step by step

**Sample rate sets how much spectrum you see.** With complex IQ at *fs*
samples per second you see frequencies from −fs/2 to +fs/2. This is the
**Nyquist** range.
- Simulator: 20 MS/s, so −10 to +10 MHz (trace: `1_source.nyquist_range_hz`).
- Tampere recording: 120 MS/s, so ±60 MHz around 2.44 GHz
  (`docs/results/p5_5_tampere_mambo.md`).
- RTL-SDR: 2.4 MS/s by default, so only ±1.2 MHz (code: `DEFAULT_RATE_HZ`).

**Aliasing: what happens beyond Nyquist.** A tone outside the range doesn't
disappear. It folds back in and shows up at the wrong frequency. The test
`test_tone_above_nyquist_aliases` in `tests/test_spectrum.py` feeds a 12 MHz
tone into a 20 MS/s spectrum and asserts that it appears at **−8 MHz**
(12 − 20 = −8). This is why real receivers filter before they sample.

**Real numbers from the first block** (trace: `1_source`):
- dtype `complex64`: two 32-bit floats per sample, 8 bytes.
- 1,000,000 samples per 50 ms block, so 8 MB of IQ per block.
- The first three samples are (2.109 − 0.361j), (0.824 − 0.969j) and
  (−0.186 − 1.317j). Like any raw IQ, they look like noise to the eye.

**Different hardware stores samples differently**, so every source converts
to `complex64` on the way in (CLAUDE.md conventions):

| Format | Who writes it | Bytes per sample | Conversion |
|---|---|---|---|
| `cu8` | RTL-SDR | 2 | `(x − 127.5) / 127.5`. Without removing the 127.5 offset, a large spike appears at 0 Hz (`cu8_to_complex64` docstring) |
| `ci16` | Tampere recording, SigMF `ci16_le` | 4 | `x / 32768` (`ci16_to_complex64`) |
| `cf32` | GNU Radio file sink | 8 | none |

Check: 120 MS/s × 4 bytes × 1 s = 480,000,000 bytes, which is exactly the size
of the Tampere file (`p5_5_tampere_mambo.md`).

## 4. Where it lives in the code

- `magnull/sources/base.py`: `SignalSource` (`read`, `tune`, `close`, `limits`),
  `cu8_to_complex64`
- `magnull/sources/replay.py`: `FileReplaySource`, `ci16_to_complex64`, `FORMATS`,
  `BYTES_PER_SAMPLE`
- `magnull/sources/rtlsdr_source.py`: `RtlSdrSource`, `check_rate`, `check_freq`

## 5. Screenshot

![Spectrum panel](img/spectrum.png)

*The spectrum panel (**simulated**). The horizontal axis runs from −10 to
+10 MHz: the whole Nyquist range of 20 MS/s IQ, centred on the tuned frequency.*

## 6. What can go wrong / measured limits

- **DC spike.** Real receivers leak a little of their own local oscillator,
  which shows up as a spike at exactly 0 Hz offset. On the Tampere recording it
  created spurious contacts, and P5.6 added a fix (part 08).
- **Dropped samples.** Above about 2.4 MS/s many USB hosts drop RTL-SDR samples,
  so the default stays at 2.4 MS/s (source cited in `rtlsdr_source.py`).
- **Data rate.** 120 MS/s of `complex64` is about 1 GB per second.
  The pure-Python pipeline processes it at 0.013× real time
  (`p5_5_tampere_mambo.md`).

## 7. Check yourself

1. **Q: Why complex IQ instead of one real number per sample?**
   A: The second (quadrature) component tells positive frequency offsets from
   negative ones and carries the phase. That doubles the usable bandwidth to
   the full ±fs/2.
2. **Q: At 20 MS/s, where does a 12 MHz tone appear?**
   A: At −8 MHz, because it aliases. A test asserts it.
3. **Q: Why convert every format to `complex64`?**
   A: So the rest of the pipeline sees one data type whatever the source, at
   half the memory of `complex128`.
