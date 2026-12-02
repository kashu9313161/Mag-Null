# 09 · From bursts to contacts

## 1. The idea

Picture a radio phone-in show with no caller names. You can still sort the
voices: one is deep and speaks in short sentences, another is high and talks
in long ones. You give each voice a number, "caller 1, caller 2", and keep
adding what each one says to the right pile. The **tracker** does the same with
bursts. Each pile is a **contact**, with an ID such as `C-0003` that is never
reused.

## 2. Why this stage exists

The detector produces hundreds of separate bursts (175 in 0.3 s, trace:
`5_bursts.total`). An operator needs a handful of "things out there". A hop
interval or a channel set exists only for a *sequence* of bursts from one
transmitter, so features such as hop rhythm need this grouping first.

## 3. Step by step (`magnull/tracking/contacts.py`, `Tracker`)

The live API steps the tracker every 2.5 ms of stream time, and the trace does
the same (code: `TRACKER_STEP_S` in `scripts/walkthrough_trace.py`).

### 3a. Gate: could this burst belong to this contact?

For each (contact, burst) pair, compute a normalised distance:

d² = (ln(bw / bw_c) / 0.25)² + (ln(dur / dur_c) / 0.30)² + ((snr − snr_c) / 4 dB)² + (phase / 0.15)²

- `bw_c`, `dur_c` and `snr_c` are the contact's medians over its last 20 bursts.
- **Logs** make size scale-free: a burst twice as wide costs the same at
  100 kHz or 10 MHz.
- The **phase** term, used once a hop interval is known, asks whether the burst
  starts on the contact's hop rhythm.
- A **band term** (P7) penalises a burst far outside the contact's own channel
  band. Without it, a contact on +2…+10 MHz accepted same-shaped bursts at
  −8 MHz from another emitter (module docstring).
- A burst that would overlap the contact's previous burst fails outright: one
  transmitter sends one burst at a time.
- The pair passes if d² ≤ **16**, about 4 sigma overall
  (code: `TrackerParams`).

Frequency is **not** a per-hop gate term, because a hopper changes frequency on
every hop.

### 3b. Assign: who gets which burst?

Bursts that overlap in time must go to different contacts. Each overlapping
group is solved as an **assignment problem** with the **Hungarian method**
(`scipy.optimize.linear_sum_assignment`), minimising total d². Leftover bursts
start new **TENTATIVE** contacts. Two contacts that turn out to be one emitter
taking alternate hops are **coalesced** into the older ID.

### 3c. Lifecycle

```
TENTATIVE --(3 of first 4 looks)--> CONFIRMED --(silence)--> QUIET --(2 s)--> LOST
                                        ^                       |
                                        +----(new bursts)-------+
```

- **Confirm with M-of-N looks.** Time after the first burst is cut into 20 ms
  looks, one 50 Hz mains cycle. A contact is confirmed once 3 of its first 4
  looks held a burst; otherwise it is dropped silently. 3-of-4 was chosen over
  2-of-3 because, with 5 random stray bursts per second for 60 s, 2-of-3
  confirmed 5 spurious contacts and 3-of-4 none (module docstring;
  `scripts/tune_confirmation.py`).
- **QUIET** after no bursts for max(5 × hop interval, 0.1 s).
- **LOST** after 2 s of silence (illustrative). LOST is final, and the ID is
  never reused (`IdAllocator`).

### 3d. Hop profile and waveform type (`magnull/tracking/profile.py`)

With fewer than **8 bursts** the profile says **"insufficient evidence"**
instead of guessing (`MIN_BURSTS_FOR_PROFILE`). Otherwise:

- hop interval = median start-to-start gap; jitter = RMS distance from the
  nearest whole multiple of it;
- stability = share of gaps within 10 % of a whole multiple;
- channels = centres clustered at half the median bandwidth.

Waveform rules, applied in order (thresholds illustrative):
1. too few bursts → `unknown`
2. width per row < 15 % of total bandwidth → `swept_interferer` (a carrier sweeping)
3. median bandwidth ≥ 2 MHz → `wideband_ofdm` (an assumption from width alone; nothing is demodulated)
4. ≥ 3 channels → `narrowband_hopper`
5. 1 channel → `fixed_carrier`; 2 channels → `unknown`

### 3e. Worked example (trace: `7_contacts`)

| Contact | Bursts | Waveform (measured) | Hop interval | Jitter | Dwell | Duty | Channels | Median bandwidth |
|---|---|---|---|---|---|---|---|---|
| C-0003 | 100 | narrowband_hopper | 3.021 ms | 32 µs | 1.792 ms | 0.593 | 11 | 156,250 Hz |
| C-0001 | 60 | narrowband_hopper | 5.018 ms | 29 µs | 4.045 ms | 0.806 | 6 | 527,344 Hz |
| C-0002 | 15 | swept_interferer ("instantaneous width is 3 % of the 3.03 MHz occupied band") | 19.997 ms | 20 µs | 10.035 ms | 0.502 | 1 | 3,027,344 Hz |

**Alerts:** three `new_confirmed` alerts, at 0.0442 s (C-0003), 0.049 s
(C-0001) and 0.07 s (C-0002), each with the reason "3 of the first 4 looks
(20 ms each) held a burst" (trace: `7_contacts.alerts`). Other alert types are
`contact_quiet`, `contact_lost` and `hop_profile_change` (code: `Alert`).

**Evaluation (simulator truth, not pipeline output).** Only
`magnull/eval/match.py` compares these contacts with the simulator's answer
(trace: `10_evaluation`):

| Contact | True emitter | Measured vs true hop interval | Measured vs true bandwidth |
|---|---|---|---|
| C-0001 | hopper-A | 5.018 vs 5.0 ms | 527,344 vs 512,695 Hz |
| C-0003 | hopper-B | 3.021 vs 3.0 ms | 156,250 vs 131,836 Hz |
| C-0002 | oven | 19.997 vs 20 ms | (no true value) |

Association purity is 1.0 and completeness 1.0: no contact mixed two emitters,
and no emitter was split.

## 4. Where it lives in the code

- `magnull/tracking/contacts.py`: `TrackerParams`, `Tracker`, `Contact`, `Alert`, `IdAllocator`
- `magnull/tracking/profile.py`: `TrackedBurst`, `rf_evidence`, `hop_profile`, `waveform_type`
- `magnull/eval/match.py`: `Evaluator`, `association_scores` (truth side only)
- `tests/test_tracking.py`: purity / completeness ≥ 0.95 at 10 dB, hop interval within 5 % of truth

## 5. Screenshots

![Contacts rail](img/contacts_rail.png)

*Contacts rail (**simulated** 5-drone scene): one row per contact with state,
measured waveform, band and last-heard time. The caption reads "From RF
measurements only".*

![Inspector for a narrowband hopper](img/inspector.png)

*Inspector for C-0001 (**simulated**): RF evidence, then the hop profile with
its method stated ("median start-to-start gap; channels clustered at 0.5 x
median bandwidth"). Confidence is shown as "not available — sim-trained model,
offline only".*

![Alerts strip](img/alerts_strip.png)

*Alerts strip (**simulated**): newest alerts first, each naming its contact and
reason.*

## 6. What can go wrong / measured limits

- **Overlapping bands.** On the "many" scene (10 drones) sub-bands overlap, hops
  collide, and the tracker visibly struggles (comment on `SCENES` in `demo.py`).
- **Fragmented or extra contacts on real RF.** Even after the P5.6 fixes, the
  Tampere recording produced 27 contacts for one drone in a chamber
  (`p5_5_tampere_mambo.md`).
- **The 5-drone console shows more than 5 contacts.** The screenshots show 7
  and 8 contact rows on a scene with 5 hoppers and one oven. The evaluation
  overlay (part 10) is how such splits are inspected on the simulator.

## 7. Check yourself

1. **Q: Why isn't frequency in the gate?**
   A: A hopper changes frequency every hop. Shape (bandwidth, duration), SNR and
   hop phase stay steady, and the band term keeps a contact within its own
   channel band.
2. **Q: Why 3-of-4 looks rather than confirming on the first burst?**
   A: To ignore stray bursts. In the tuning run, 3-of-4 confirmed no spurious
   contacts where 2-of-3 confirmed 5, at the cost of about 0.02 s more delay.
3. **Q: What does "insufficient evidence" mean on a hop profile?**
   A: Fewer than 8 bursts, so the system refuses to state a hop interval rather
   than guess.
