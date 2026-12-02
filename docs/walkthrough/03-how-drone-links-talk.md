# 03 · How drone links talk

## 1. The idea

Imagine two people in a crowded hall who don't want to be drowned out. They
agree on a secret list of meeting points and move to the next one every few
seconds. Anyone stuck at one spot hears only fragments. That is
**frequency hopping**. To an outside listener the giveaway is the
*pattern*: short bursts of the same width, landing on a fixed set of
frequencies, at a steady rhythm.

## 2. Why the stage exists

MAG_NULL never decodes signals, so all it has is their *shape*. To recognise
drone-like links it must know what shapes they make. The simulator produces
those shapes, so the detector and tracker can be tested against a known answer.

## 3. Step by step: four ways to put data on a carrier

The **implemented** column says whether MAG_NULL's simulator generates this
waveform. Every simulated parameter is **illustrative**: no real product or
protocol is modelled (CLAUDE.md rule 5).

| Technique | Plain idea | Implemented in MAG_NULL? |
|---|---|---|
| **FHSS** (frequency-hopping spread spectrum) | Jump between channels on a schedule | **Yes.** `FHSSConfig`, `hopping_signal`, `scene` in `magnull/sources/simulator.py` |
| **GFSK** (Gaussian frequency-shift keying) | Send 0 and 1 as slightly lower and higher frequencies, with smoothed transitions | **Yes**, as the modulation inside each hop. `gfsk()`, same file |
| **Chirp** | A tone that sweeps steadily across a band | **Partly.** `ChirpConfig` is an illustrative *linear FM chirp* (a swept beacon), used only as a never-trained non-drone emitter for open-set tests. It is **not** LoRa |
| **LoRa CSS** (chirp spread spectrum) | Data coded in where each chirp starts its sweep | **Background, not implemented in MAG_NULL** |
| **OFDM** (orthogonal frequency-division multiplexing) | Many slow sub-carriers side by side make one wide, flat-topped signal; used for video | **Simplified.** `OFDMConfig` puts random QPSK on the sub-carriers, with **no cyclic prefix and no pilots**. It exists to test that a ~10 MHz burst is detected as one burst |

There is also a **non-drone** interferer, because real bands are noisy:

- **Microwave oven**: `OvenConfig`, illustrative. The magnetron switches on for
  one half of each 50 Hz mains cycle, and its carrier wanders while on
  (docstring in `simulator.py`). To the detector it looks like a carrier
  sweeping about 3 MHz, every 20 ms.

**Worked example: the two simulated hoppers of the demo scene**
(code: `magnull/sources/demo.py` `_hopper`, all illustrative):

| | hopper-A | hopper-B |
|---|---|---|
| Channels | 6, from −9.5 to −4.5 MHz | 11, from +4.5 to +9.5 MHz |
| Hop interval | 5 ms | 3 ms |
| Transmitter on (duty) | 80 % of each hop → 4.0 ms dwell | 60 % → 1.8 ms dwell |
| GFSK symbol rate / deviation | 500 kHz / 125 kHz | 125 kHz / 31.25 kHz |
| In-band SNR | 15 dB | 12 dB |

The modulation index is h = 2 × deviation / symbol rate = 0.5 for both (code
comment on `FHSSConfig.deviation_hz`). The hoppers were made deliberately
different in what the tracker can measure (bandwidth, dwell and hop interval),
so they can be told apart (`demo.py` docstring).

## 4. Where it lives in the code

- `magnull/sources/simulator.py`: `gfsk`, `ofdm`, `FHSSConfig`, `OvenConfig`,
  `OFDMConfig`, `ChirpConfig`, `scene`, `occupied_bandwidth`, `carson_bandwidth`
- `magnull/sources/demo.py`: the seeded demo scene (1, 5 or "many" drones)

## 5. Screenshot

![Per-contact RF views: hop pattern, occupancy, intervals, SNR, fingerprint](img/contact_hop_view.png)

*Per-contact RF views for one contact (**simulated**). Top left: frequency
against time, so each dot is one burst and the hopping is visible. Top right:
how often each channel was used. The bottom panel plots every contact by
bandwidth and duration; each contact forms its own cluster, which is the
"shape" the tracker relies on.*

## 6. What can go wrong / measured limits

- The simulated families are illustrative. A real link can differ in every
  parameter, and part 12 shows how much that matters: a classifier trained on
  these shapes accepted a real drone's bursts as simulated families.
- The OFDM model has no cyclic prefix or pilots, so it cannot test anything that
  depends on those structures. MAG_NULL does not use them.
- Wi-Fi and Bluetooth share the 2.4 GHz band and can also hop or be wide. Shape
  alone cannot prove that a signal is a drone (part 08, Bluetooth LE comparison).

## 7. Check yourself

1. **Q: Why does a hopping link stand out to a passive listener?**
   A: Its bursts repeat the same width and duration on a fixed channel set at a
   regular rhythm. The tracker measures exactly those properties.
2. **Q: Is LoRa simulated?**
   A: No. LoRa chirp spread spectrum is background only. `ChirpConfig` is a plain
   linear FM chirp used as a non-drone test emitter.
3. **Q: Why simulate a microwave oven?**
   A: It is a common 2.4 GHz interferer. The system must not mistake it for a
   drone, and the tracker labels it `swept_interferer`.
