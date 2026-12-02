# 14 · Limits and roadmap

## 1. The idea

A good weather forecast tells you its own error bars. This part lists what
MAG_NULL **cannot** do today, each limit with its evidence, and what comes
next.

## 2. Why this part exists

Overclaiming in counter-drone work is dangerous. An operator who trusts a
number the system never earned makes worse decisions than one with no number
at all. CLAUDE.md rule 3 (no invented numbers) exists for this reason.

## 3. Step by step: the limits

| Limit | Evidence | Planned fix |
|---|---|---|
| **The classifier is sim-trained and fails on real RF.** On the Tampere recording only 3.35 % of bursts were rejected as unknown, and the rest were confidently labelled as simulated families | `docs/results/p8_openset_real.json` (part 12) | **P8b**: real data (DroneDetect, grouped by recording), non-drone classes, better unknown score, ONNX inference |
| **Pulsed carriers cause false contacts**: 2,254 per hour labelled as a drone family | `docs/results/p8_false_alarms.json` | P8b non-drone classes; the distance-score fix in the code is not yet measured |
| **Idealised channel**: simulated results use white Gaussian noise only, with no fading, multipath or receiver impairments | `detection_pd_vs_snr.json` `channel` field | Real recordings (P8b) |
| **Not real time at high sample rates**: 0.013× real time at 120 MS/s | `p5_5_tampere_mambo.md` | Faster spectrogram (batched or GPU FFT), decimation, or compiled DSP (same file) |
| **One receiver, so no location**: the console shows "position unknown" with the reason | Inspector "Not available" list | **P9**: multi-sensor geolocation on a simulated network (TDoA / AoA, EKF, uncertainty ellipses, zones) |
| **Coverage is free-space only**: no terrain, buildings or foliage | `magnull/geo/propagation.py` docstring | **P10**: SRTM terrain, viewshed, Fresnel zones, ITU diffraction |
| **Extra contacts on real RF**: 27 contacts on a 1 s single-drone recording after the P5.6 fixes | `p5_5_tampere_mambo.md` | More real data and tracker tuning (not yet scheduled) |
| **RTL-SDR can't reach 2.4 / 5.8 GHz** | `rtlsdr_source.py` docstring | A wider-band SDR (not yet scheduled) |
| **Map zones are illustrative**, not official Digital Sky data | Map legend | None planned; the label stays |

What it **never** will do, by design (CLAUDE.md rule 9): transmit, jam, use
targeting language or reticles, or decode DJI DroneID payloads. Passive
geolocation (P9) is allowed only with its uncertainty always displayed.

## 3b. Roadmap (from CLAUDE.md "Status and roadmap")

- [x] P1–P7: spectrum → detection → sources → contacts → console → operator layer
- [x] P8a: sim-trained classifier with measured limits
- [ ] **P8b**: real data, non-drone classes, better unknown score, ONNX
- [ ] **P9**: multi-sensor geolocation (simulated network) with uncertainty ellipses
- [ ] **P10**: terrain-aware coverage
- [x] P11 (done early): README, model card, requirements, CI, seeded demo,
      Apache-2.0, and this walkthrough. Still open: a 2-minute video.

## 4. Where it lives in the code

- `README.md` "Honest limitations"; `docs/MODEL_CARD.md`; `docs/REQUIREMENTS.md`
- `docs/PLAN.md`: plan from P5 onward

## 5. Screenshot

![Evaluation overlay and the Not available list](img/eval_overlay.png)

*The inspector's "Not available" list (**simulated**): classification
(offline only), location (needs multi-sensor geolocation, P9) and serial
number (not available from passive signal analysis). The limits are shown to
the operator, not just written in docs.*

## 6. What can go wrong / measured limits

This whole part is that section.

## 7. Check yourself

1. **Q: What is the single most important next step, and why?**
   A: P8b, real labelled data. The classifier's failure is a data problem: it
   has only ever seen simulated families.
2. **Q: Why can't MAG_NULL show where the drone is?**
   A: One receiver measures only frequency, timing and power. Locating an
   emitter needs several receivers (time or angle differences), which is P9.
3. **Q: Name two things MAG_NULL will never do.**
   A: Transmit or jam, and decode DJI DroneID payloads. It is awareness only.
