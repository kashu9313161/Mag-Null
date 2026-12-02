# 08 · Signal sources: simulator, replay, RTL-SDR, a real drone recording

## 1. The idea

A music app can play from a microphone, a file, or a test tone, and it doesn't
care which. MAG_NULL's sources work the same way. Every source plugs into one
interface (`SignalSource`), and the pipeline only ever asks it for "the next N
samples".

## 2. Why this stage exists

- **Simulator**: a known answer, so detection and tracking can be *measured*.
- **File replay**: repeatable real-world data, and evidence that can be played
  back later.
- **RTL-SDR**: a cheap live receiver, for real signals now.
- **Public recording**: a real drone signal in the 2.4 GHz band, which the
  RTL-SDR cannot reach (part 02).

## 3. Step by step

### The interface (`magnull/sources/base.py`)

`SignalSource.read(n)` returns `complex64` IQ only. Other methods are `tune`,
`set_gain`, `limits`, `describe` and `close`. There is no transmit method on any
source: every source is receive-only.

### Simulator (`magnull/sources/simulated.py`, `simulator.py`, `demo.py`)

`SimulatorSource.read` returns only IQ. The simulator does keep what it really
transmitted (truth bursts, emitter parameters, map trajectories), but that is
reachable only through separate accessors. Tests enforce that only
`magnull/eval/` and tests call them (`tests/test_truth_isolation.py`,
`test_simulator_source_returns_iq_only`). The console offers 1, 5 or "many"
(10) drones (code: `SCENES` in `demo.py`), all illustrative.

### File replay (`magnull/sources/replay.py`)

`FileReplaySource` reads `cu8`, `ci16` or `cf32` files, or a **SigMF** pair (a
`.sigmf-data` file plus a JSON `.sigmf-meta` file holding sample rate, centre
frequency and datatype). It seeks and reads one block at a time, so a
recording larger than RAM replays fine.

### RTL-SDR (`magnull/sources/rtlsdr_source.py`)

A USB TV-tuner stick, receive only: there is no transmit path in the hardware
or the code. It tunes about 24–1766 MHz, and its default rate is 2.4 MS/s
(sources cited in the file). It is switchable and tunable from the console
over REST (`POST /source`, `POST /source/tune` in `magnull/api/app.py`).

### The Tampere recording: a real drone

- **What:** the control link of a **Parrot Mambo** drone, 2.4 GHz band, recorded
  in an anechoic chamber at Tampere University. SigMF `ci16_le`, 120 MS/s,
  centre 2.44 GHz, 1 s, 480,000,000 bytes. The MD5 is verified on download
  (`docs/results/p5_5_tampere_mambo.md`).
- **Attribution (CC BY 4.0):** Miika Vuorenmaa, Jaakko Marin, Mikko Heino,
  Matias Turunen, Taneli Riihonen. "Radio-Frequency Control and Video Signal
  Recordings of Drones". Zenodo, 2020. <https://doi.org/10.5281/zenodo.4264467>.
  Licensed under CC BY 4.0.
- **How:** `python -m scripts.fetch_recording` downloads it into `data/`
  (gitignored), and `python -m scripts.analyse_recording` runs the same pipeline
  as live RF over it.

### Two fixes found on real RF (P5.6)

The first run on the recording produced **884 bursts and 35 contacts**, which
was too many for one drone. Four hypotheses were tested
(`p5_5_tampere_mambo.md`, "P5.6 diagnosis"):

| | Hypothesis | Verdict | Fix |
|---|---|---|---|
| H1 | **DC artefact**: the receiver's own leakage at exactly 0 Hz | **Supported.** 277 bursts sat at 0 Hz offset; 90 % reached at most 43.9 kHz from it | Drop bursts confined to ±50 kHz (`dc_exclude_hz`, `drop_dc_bursts`) |
| H2 | **Wideband fragmentation**: one wide burst split into narrow pieces | **Partly supported.** 35 of 74 short narrow bursts (47 %) lay inside a ≥ 2 MHz burst | Absorb pieces overlapping a ≥ 2 MHz burst in time and within 250 kHz of its band (`absorb_fragments`) |
| H3 | Weak bursts are missed hops of the strongest contact | **Not supported.** They were about 31 dB weaker and off its hop grid | None; association unchanged |
| H4 | The strongest contact is Bluetooth LE | **Consistent with**, no claim. 7.47 ms hop interval, 35 channels on the 2402 + 2k MHz grid, 1055 kHz wide, compared with Bluetooth Core Spec v5.4 | None |

Both fixes apply only to real receivers (profile `WIDEBAND_2G4_SDR`, chosen
by `params_for_source`), because the simulator has no DC artefact. Result:
bursts **884 → 538**, contacts **35 → 27**, confirmed at the end **29 → 22**
(`p5_5_tampere_mambo.md`, "Before / after").

## 4. Where it lives in the code

- `magnull/sources/base.py`: `SignalSource`, `TuningLimits`, `SourceError`
- `magnull/sources/simulated.py`: `SimulatorSource`
- `magnull/sources/replay.py`: `FileReplaySource`, `write_cu8`, `write_ci16`
- `magnull/sources/rtlsdr_source.py`: `RtlSdrSource`, `PRESETS`
- `magnull/sources/recordings.py`: `Recording`, `read_sigmf_meta`, `write_sigmf_meta`
- `magnull/dsp/detect.py`: `drop_dc_bursts`, `absorb_fragments`, `WIDEBAND_2G4_SDR`
- `scripts/fetch_recording.py`, `scripts/analyse_recording.py`

## 5. Screenshots

![Live RF tab replaying the Tampere recording](img/tampere_replay.png)

*Live RF tab replaying the **real** Tampere Parrot Mambo recording (REPLAY
badge, citation and CC BY 4.0 link shown in the panel). The spectrum axis runs
from 2400 to 2480 MHz. The status reads "0.012× real time": the console's own
measured ratio, so the recording plays in slow motion.*

![Live RF tab with the simulated source](img/live_rf_tab.png)

*The same tab with the **simulated** source: buttons for Simulator / RTL-SDR /
Replay file, and the single-sensor watch area.*

## 6. What can go wrong / measured limits

- **Real time.** At 120 MS/s the pure-Python pipeline runs at 0.013× real time:
  1 s of signal took 75.7 s (`p5_5_tampere_mambo.md`). The console screenshot
  shows 0.012× for its own run.
- **One recording, one drone, in a chamber.** It shows the pipeline runs on real
  RF. It is not a performance claim for a crowded, outdoor band.
- **DC fix is a trade-off.** A wider exclusion would clip real signals that
  cross 0 Hz, so after the fix one contact near the centre remains. "Reduced,
  not removed" (`p5_5_tampere_mambo.md`, H1).

## 7. Check yourself

1. **Q: Why do all sources share one interface?**
   A: The pipeline then never knows or cares where samples came from. That keeps
   the simulator's truth out, and lets the same code run on recordings and live
   RF.
2. **Q: What was the DC artefact and how was it fixed?**
   A: The receiver's own leakage made weak "bursts" at exactly 0 Hz. Bursts
   confined to ±50 kHz are dropped, for real receivers only.
3. **Q: Does matching Bluetooth LE timing prove the drone uses Bluetooth?**
   A: No. It is only consistent with it. Other links could share these numbers,
   and the dataset doesn't state a protocol.
