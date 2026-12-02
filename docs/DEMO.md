# Demo: start it, and a 2-minute recording script

## Start the seeded demo (one command)

From the repo root, in the activated `.venv` (once: `pip install -e .` and
`cd ui; npm install`):

```powershell
python -m scripts.demo
```

This starts the backend on a **seeded** simulated scene (seed 0, five
illustrative drones plus a microwave-oven interferer) and the console, then
opens http://localhost:5173. The same seed gives the same scene every run.

- `--seed 3` gives a different, still repeatable scene.
- `--scene 1` gives one drone; `--scene many` gives ten.
- `--no-browser` skips opening the browser.

Ctrl+C stops both servers.

Backend on 8765 and console on 5173. If either port is busy, the script says
which one.

## Before recording

- Let it run for about 30 s, so contacts confirm and the hop views fill.
- Browser window 1920×1080, zoom 100 %. Close other tabs and notifications.
- Record with the Windows Game Bar (Win+Alt+R) or OBS. Aim for under 2:00.

## Recording script (≈ 2 minutes)

| Time | Do | Say |
|---|---|---|
| 0:00–0:15 | Show the whole console, without clicking. | "MAG_NULL is a passive, receive-only RF awareness system. It never transmits. It turns raw radio samples into tracked contacts that an operator can review. This is a seeded simulated scene, so the run is repeatable." |
| 0:15–0:35 | Point at the **Spectrum** and **Waterfall**, then at the boxes on the waterfall. | "Each frame runs a spectrogram, CA-CFAR detection and burst segmentation. Every box is a detected burst. Nothing on screen is read from the simulator: it is all computed from the IQ samples." |
| 0:35–0:55 | In the **Contacts** rail, click a `narrowband hopper` contact. | "Bursts are associated into contacts with gating and Hungarian assignment, then confirmed M-of-N. Selecting a contact drives every panel." |
| 0:55–1:15 | Scroll to **Selected contact — RF views**: hop pattern, channel occupancy, hop interval. | "These are the hop views: frequency against time, bursts per channel, and the gaps between bursts. The hop interval and channel count are measured here, not taken from a label." |
| 1:15–1:30 | Click the swept-interferer contact (the oven), then back to a hopper. | "The microwave oven is told apart from measurements alone: one wandering channel instead of a hopping grid." |
| 1:30–1:45 | In the **Inspector**, show **Risk** and **Not available**, then click **Acknowledge** under **Workflow**. | "Risk is a transparent weighted sum, with every term shown. Fields a passive single sensor cannot know, like position, are shown as not available, with the reason. Every operator action is logged." |
| 1:45–2:00 | Turn on **Evaluation overlay (simulator only)**; show the map with the India border and the illustrative zones. | "For evaluation only, simulator truth can be overlaid, clearly labelled as not geolocation. The classifier is sim-trained and honestly fails on real RF, which is documented in the model card. Next: real labelled data, then multi-sensor geolocation." |

## Screenshot for the README

`docs/images/console.png` was captured from the seeded demo with headless Edge,
while `python -m scripts.demo` was running:

```powershell
& "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --headless=new --user-data-dir="$env:TEMP\edge-shot" --use-angle=swiftshader --enable-unsafe-swiftshader --hide-scrollbars --window-size=1600,900 --virtual-time-budget=20000 --screenshot="$PWD\docs\images\console.png" http://localhost:5173/
```

Headless mode does not paint the spectrum and waterfall canvases. A manual
screenshot after about 30 s of running shows them. Keep it under about 500 KB.
