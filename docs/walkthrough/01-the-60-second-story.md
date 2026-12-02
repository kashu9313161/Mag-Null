# 01 · The 60-second story

## 1. The idea

Imagine standing in a dark room full of people whispering. You can't see
anyone and you can't understand the words. Still, you can tell how many voices
there are, roughly where in pitch each one sits, and whether one of them keeps
a steady rhythm. If a voice you've never heard starts up, you can point it out.

MAG_NULL does this with radio. A drone and its remote controller keep talking
over a radio link. MAG_NULL **listens** to that radio traffic. It never
transmits and never decodes the messages. It measures *shape* (how wide each
burst of signal is, how long it lasts) and *rhythm* (how often it hops
frequency). Bursts with the same shape and rhythm are grouped into a
**contact**: "one transmitter we keep hearing". The operator console shows
each contact.

The technical name is **passive RF detection and classification** for
counter-UAS (C-UAS) awareness.

## 2. Why the system exists

- Drones are cheap and common. A site such as an airport, a prison or a power
  station wants to know when one is nearby.
- Cameras need line of sight and radar is expensive. A drone's own radio link,
  though, can be heard around corners and works at night.
- A receive-only system is legal to run in more places, cannot interfere with
  anyone, and is the safe first step: **awareness**, not response.

## 3. Step by step: one run of the pipeline

These are real numbers from one 0.3 s run of the seeded demo scene (trace):

1. **Source.** The simulator produces raw radio samples: 1,000,000 complex
   numbers every 50 ms at 20 million samples per second
   (trace: `1_source.samples_per_block`, `1_source.sample_rate_hz`).
2. **Spectrogram.** Each block becomes a picture of frequency against time, with
   976 rows by 1024 frequency bins (trace: `3_spectrogram.rows`, `.bins`).
3. **Detection.** A CFAR detector marks the cells that stand out from local
   noise. In the first block that was 1.44 % of all cells
   (trace: `4_cfar.detected_cell_share_first_block`).
4. **Bursts.** Touching marked cells are grouped into 175 bursts, each measured
   for start time, duration, bandwidth, centre and SNR (trace: `5_bursts.total`).
5. **Contacts.** The tracker groups bursts that belong together. Three contacts
   were confirmed: two narrowband hoppers and one swept interferer
   (trace: `7_contacts.confirmed`).
6. **Operator layer.** Each contact gets a transparent risk score made of named
   terms, for example 51.2 out of 100 for C-0001 (trace: `8_risk.contacts`).
7. **Console.** The API streams all of this to the browser about 10 times per
   second.
8. **Evaluation (simulator only).** A separate step compares contacts with what
   the simulator really transmitted: every contact held bursts from exactly one
   emitter, and every emitter ended up in exactly one contact (purity 1.0,
   completeness 1.0, trace: `10_evaluation.association`). The pipeline never
   sees this step.

## 4. Where it lives in the code

| Stage | Folder |
|---|---|
| Sources | `magnull/sources/` |
| Spectrum, spectrogram, detection, features | `magnull/dsp/` |
| Contacts, hop profile, alerts | `magnull/tracking/` |
| Risk, rules, workflow, storage, evidence | `magnull/ops/` |
| Classifier (offline) | `magnull/ml/`, `magnull/eval/train_classifier.py` |
| Evaluation against truth | `magnull/eval/` |
| API | `magnull/api/` |
| Console | `ui/` |

## 5. Screenshot

![The whole console on the simulated 5-drone scene](img/console_overview.png)

*The console after about 30 s on the seeded 5-drone **simulated** scene: the
contacts list on the left, the map in the middle with spectrum and waterfall
below it, and the selected contact's details on the right.*

## 6. What can go wrong / measured limits

- The classifier was trained only on simulated signals and **fails on a real
  drone recording** (part 12). The console does not show a class for live RF.
- One receiver cannot locate a drone. The console says "position unknown"
  instead of guessing (part 14).
- Simulated results use an idealised channel: white Gaussian noise only, with no
  fading or multipath (README "Honest limitations").

## 7. Check yourself

1. **Q: Does MAG_NULL decode what the drone is saying?**
   A: No. It measures only signal shape and timing. It never demodulates or
   decodes a payload, and never decodes DJI DroneID.
2. **Q: What is a "contact"?**
   A: A group of bursts the tracker believes come from one transmitter, built
   only from measurements.
3. **Q: Why can't the pipeline peek at the simulator's answers?**
   A: That would be ground-truth leakage. Results would look perfect and mean
   nothing on real RF. Only `magnull/eval/` and tests may read truth.
