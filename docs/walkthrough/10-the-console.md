# 10 · The console, screen by screen

## 1. The idea

An air-traffic controller's screen doesn't show radar waveforms. It shows
labelled aircraft, their state, and alerts. The waveforms are there if
someone needs to dig in. MAG_NULL's console works the same way: contacts first,
evidence one click away, and every limitation written on the screen.

## 2. Why this stage exists

A pipeline is useless if the operator can't trust or understand it. The
console is built on three rules from CLAUDE.md:
- **Compute first, display second** (rule 10): it shows only what the pipeline
  computed, and simulator truth only under a "SIMULATION TRUTH" label.
- **Awareness only** (rule 9): no reticles, no targeting language. Any position
  estimate must show its uncertainty.
- **Say what is missing**: classification, location and serial number are listed
  as "Not available", each with the reason.

## 3. Step by step: one tour of the screen

**Data path.** The backend (`magnull/api/app.py`) pushes frames over a WebSocket
(`/ws/live`). The overview screenshot's header reads 10.5 frames/s. Each frame
carries the spectrum, waterfall rows, contact snapshots and alerts. REST
endpoints serve details, actions, history and exports (`/contacts/{id}`,
`/contacts/{id}/action`, `/history/at`, `/export/{table}.{fmt}`, …).

### Header and alerts strip
- **Console / Live RF** tabs; the live indicator, frames/s and sequence number.
- **Simulated drones 1 · 5 · many**: switches the simulated scene.
- **source:** shows which source is running (simulator / replay / rtlsdr).
- **History** button and **Export** links (CSV / JSON for contacts, bursts,
  alerts, actions, evidence).
- **Alerts strip**: the latest alerts, scrolling.

### Left: contacts rail
One row per contact: ID, state ("Tracking" when confirmed, "Acquiring" when
tentative), measured waveform, band offset, last heard. Its caption reads
"From RF measurements only".

### Centre: map, spectrum, waterfall
- **Map** (CesiumJS globe): the sensor site, the India border (Natural Earth,
  India point of view) and **illustrative** zones that use DGCA Digital Sky
  terms (red no-fly, yellow permission needed, green open). The legend says
  "ILLUSTRATIVE — not official Digital Sky data".
- **SIMULATOR** badge: "Truth tracks are hidden. Turn on the evaluation overlay
  in the inspector to compare measurements with simulation truth."
- **Spectrum** (part 05) and **waterfall** with burst marks (parts 06–07).

### Right: inspector for the selected contact
- **State and waveform**, with the reason (e.g. "8 channels, hop interval 5.02 ms").
- **Confidence: "not available — sim-trained model, offline only"** (part 12).
- **RF evidence**: centre, span, 99 % bandwidth, SNR (now / median / peak).
- **Hop profile**: interval ± jitter, dwell, duty cycle, channels, stability,
  and the method in words.
- **Risk** (part 11), **Workflow** (part 11), and **Not available**: classification
  (offline only), location (needs multi-sensor geolocation, P9), serial number
  (not available from passive signal analysis).

### Below the map: selected contact RF views
Hop pattern (frequency vs time), channel occupancy, hop-interval histogram, SNR
timeline, and a bandwidth-vs-duration **fingerprint** of all contacts with the
selected one ringed (`ui/src/contactViews.ts`).

### Evaluation overlay (simulator only)
A checkbox in the inspector. When ticked, amber markers appear where the
simulator placed each emitter, labelled **"SIMULATION TRUTH — NOT RF
GEOLOCATION"**. The truth comes from `magnull/eval/` (`truth_tracks`,
`LiveEvaluation`), never from the pipeline. The backend creates the evaluation
only when `source.kind == "simulator"` (`magnull/api/live.py`, `Pipeline`), so
with a real source the checkbox does not appear. It is also hidden in
History mode.

### History
**History** swaps the header for a stream-time slider fed from SQLite. The
screenshot reads "stream t = 1.12 s of 0.0–1.1 s (session 1, SQLite)", with the
note that spectrum and waterfall stay live because IQ is not stored, only
evidence clips.

### Live RF tab
Source buttons (Simulator / RTL-SDR / Replay file), tuning, the recording
preset with its citation, the single-sensor 6 km watch area, and the free-space
coverage ESTIMATE (part 02).

## 4. Where it lives in the code

- `magnull/api/app.py`: `create_app`, `Broadcaster`, all REST routes and `/ws/live`
- `magnull/api/live.py`: `Pipeline`, `LiveSession`, `summarize`, `downsample_db`
- `magnull/api/schemas.py`: `Frame`, `ContactSnapshot`, `HopProfile`, `EvalMatch`, `Location`, `Uncertainty`
- `ui/src/components/`: `Inspector.tsx` and the other panels; `ui/src/contactViews.ts`

## 5. Screenshots

![Console overview](img/console_overview.png)
*Whole console, seeded 5-drone **simulated** scene, about 30 s in.*

![Map layers legend](img/globe_layers.png)
*Map with the layers legend open (**simulated** source). Zones are marked
illustrative, and the SIMULATOR badge explains why no truth is drawn.*

![Evaluation overlay on](img/eval_overlay.png)
*Evaluation overlay switched on (**simulated**): the amber "SIMULATION TRUTH —
NOT RF GEOLOCATION" label, with the workflow panel and "Not available" list in
the inspector.*

![History mode](img/history_slider.png)
*History mode (**simulated**): the slider replays contact snapshots stored in
SQLite. Tentative contacts show as "Acquiring … unknown".*

![Workflow after Acknowledge](img/workflow_log.png)
*Workflow panel after pressing Acknowledge (**simulated**): the state moved to
ACKNOWLEDGED and the action log line was recorded.*

## 6. What can go wrong / measured limits

- **Slow motion, stated on screen.** Simulated RF is shown 40× slowed (waterfall
  caption). The Tampere replay runs at a measured 0.012× real time (Live RF
  status line).
- **Software WebGL.** The screenshots were captured with software rendering
  (SwiftShader), so map tiles can look softer than in a normal browser.
- **The map shows no drone positions for real RF.** That is correct, not a bug:
  one receiver cannot locate an emitter.

## 7. Check yourself

1. **Q: Where do the amber markers on the map come from?**
   A: From simulator truth via `magnull/eval/`, shown only when the evaluation
   overlay is on, and labelled "SIMULATION TRUTH — NOT RF GEOLOCATION".
2. **Q: Why does the inspector say confidence is "not available"?**
   A: The only classifier is sim-trained and fails on real RF, so it is not run
   live.
3. **Q: What can History replay, and what can't it?**
   A: It replays contact snapshots, alerts and actions from SQLite. It cannot
   replay spectrum or waterfall, because raw IQ isn't stored except as evidence
   clips.
