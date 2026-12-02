# 02 · Drones and radio from zero

## 1. The idea

Throw a stone into a pond and ripples spread out. A radio transmitter does the
same with an electromagnetic field. The ripples travel at the speed of light,
and how many pass a point each second is the **frequency**, measured in hertz
(Hz). One hertz is one ripple per second; 2.4 GHz is 2.4 billion.

A radio link is like two people agreeing to talk on one pitch. Many conversations
can share the air as long as they use different pitches, which in radio means
different frequencies.

## 2. Why this matters for drones

A typical consumer drone has at least two radio links (background, not
implemented in MAG_NULL):

- **Control link**: controller → drone ("go left"), plus telemetry from drone
  → controller. It is low data rate but must be reliable, so it often **hops**
  between frequencies (part 03).
- **Video link**: drone → controller (the camera feed). It is high data rate,
  so the signal is **wide**.

These links commonly use the licence-free 2.4 GHz and 5.8 GHz bands, the same
bands as Wi-Fi and Bluetooth. Some long-range radio-control links use sub-GHz
bands. The RTL-SDR presets name 433, 868 and 915 MHz, each with its regulatory
source (code: `magnull/sources/rtlsdr_source.py` `PRESETS`). MAG_NULL looks for
these links by their shape and rhythm.

## 3. Step by step: the few numbers you need

**Wavelength.** Wavelength = speed of light ÷ frequency. At 2.44 GHz it is
299,792,458 / 2.44e9 = 0.123 m, about 12 cm (`C_M_S` in
`magnull/geo/propagation.py`). Antenna sizes scale with the wavelength, which is
why 2.4 GHz antennas are small.

**Decibels (dB).** Radio power spans enormous ranges, so it is measured on a
log scale: dB = 10 × log10(ratio).
- +3 dB ≈ twice the power, +10 dB = 10×, +20 dB = 100×.
- **dBm** is an absolute power: dB relative to 1 milliwatt.
- **SNR** (signal-to-noise ratio) is how far a signal sits above the noise, in dB.

**Signals get weaker with distance.** In free space the loss is
FSPL = 20 log10(d) + 20 log10(f) − 147.55 dB (d in metres, f in hertz). At
6 km and 2.44 GHz that is **115.76 dB**: the signal arrives about 10^11.6 times
weaker than it left (computed with `fspl_db(6000, 2.44e9)`,
`magnull/geo/propagation.py`).

**Noise sets the floor.** Even a perfect receiver hears thermal noise of
−174 dBm per hertz of bandwidth. In 1 MHz that is −174 + 60 = **−114 dBm**
(`thermal_noise_dbm(1e6)`, same file). A signal must come in above this,
plus the receiver's own noise figure and the SNR the detector needs.

Together these give the **free-space coverage estimate** on the Live RF tab:
the largest distance at which an *assumed* emitter would still arrive above the
receiver's sensitivity. It is an estimate for orientation, not a measured map.

## 4. Where it lives in the code

- `magnull/geo/propagation.py`: `fspl_db`, `thermal_noise_dbm`, `sensitivity_dbm`,
  `radio_horizon_m`, `LinkBudget`, `coverage_estimate`
- `magnull/sources/rtlsdr_source.py`: tuning range and band presets with sources

## 5. Screenshot

![Live RF tab with the coverage estimate](img/live_rf_tab.png)

*Live RF tab (**simulated** source). The solid white ring is a fixed 6 km
watch area, labelled "not a detection range". The dashed cyan circle is the
free-space ESTIMATE for an assumed emitter. Its inputs are illustrative, and it
ignores terrain and buildings.*

## 6. What can go wrong / measured limits

- Free space is optimistic. Terrain, buildings, foliage and multipath all
  reduce range, and none of them is modelled yet (terrain is P10).
- The RTL-SDR tunes roughly 24–1766 MHz, so 2.4 and 5.8 GHz links are **out of
  its range** (code: `MIN_FREQ_HZ`, `MAX_FREQ_HZ`, from the osmocom rtl-sdr wiki
  cited there). The 2.4 GHz work therefore uses the simulator and a public
  recording (part 08).

## 7. Check yourself

1. **Q: Why are decibels used instead of watts?**
   A: Power spans many orders of magnitude, and in dB multiplications become
   additions, so a whole link budget is a sum.
2. **Q: What does +3 dB mean?**
   A: About double the power.
3. **Q: Is the cyan coverage circle where drones are detected?**
   A: No. It is a free-space estimate for an assumed emitter. No terrain is
   included, and it is not a measurement.
