"""Automated console screenshots for docs/presentation/ (P11).

    pip install -e ".[shots]"                       # Playwright (optional extra)
    python -m scripts.capture_walkthrough           # -> docs/presentation/img/*.png + manifest.json
    python -m scripts.capture_walkthrough --list    # print the shot list and exit

What it does:
  1. Starts the backend (uvicorn) on a SEEDED simulated scene and the Vite console,
     on spare ports, with a temporary MAGNULL_DATA_DIR so your data/magnull.db is
     never written. If data/recordings/ holds the Tampere clip, it is hard-linked
     into the temporary folder so the REPLAY preset can be shown too.
  2. Opens the console in headless Chromium-based Edge (or Playwright's Chromium)
     with software WebGL (SwiftShader), because Cesium needs WebGL.
  3. Walks the console and saves one PNG per shot. A shot that fails is NOT faked:
     it is listed in img/manifest.json under "missing" with the error, so it can be
     taken by hand.

Every simulator shot shows the console's own SIMULATOR / SIMULATION TRUTH labels;
the slide captions say "simulated" as well (CLAUDE.md rule 10).
Receive-only: the script only reads from the API and clicks console controls.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "presentation" / "img"
RECORDING = "tampere_parrot_mambo_control_2G"
GL_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist",
           "--hide-scrollbars"]


@dataclass(frozen=True)
class Shot:
    name: str           # file name without .png
    what: str           # what the reader should look at (also the manual-capture step)


SHOTS = [
    Shot("console_overview", "Whole console on the seeded 5-drone simulated scene after ~30 s"),
    Shot("globe_layers", "Globe with the Map layers legend opened (India border, illustrative zones)"),
    Shot("spectrum", "Spectrum panel: power vs frequency offset over the grey noise floor"),
    Shot("waterfall_marks", "Waterfall panel with burst marks coloured per contact"),
    Shot("contacts_rail", "Contacts rail: one row per contact, state, waveform, band, risk"),
    Shot("inspector", "Inspector for a narrowband hopper: RF evidence, hop profile, risk terms"),
    Shot("contact_hop_view", "Selected contact RF views: hop pattern, occupancy, intervals, SNR"),
    Shot("alerts_strip", "Alerts strip with the latest alerts"),
    Shot("workflow_log", "Workflow panel after Acknowledge, with the action log line"),
    Shot("eval_overlay", "Evaluation overlay (simulator only) switched on in the inspector"),
    Shot("history_slider", "History mode: the stream-time slider fed from SQLite"),
    Shot("live_rf_tab", "Live RF tab: source buttons, coverage estimate, watch area"),
    Shot("tampere_replay", "Live RF tab replaying the public Tampere recording (needs the file)"),
]


def wait_http(url: str, timeout_s: float, proc: subprocess.Popen | None = None) -> bool:
    """Poll url until it answers, the process dies, or time runs out."""
    t_end = time.time() + timeout_s
    while time.time() < t_end:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except urllib.error.HTTPError:
            return True
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    return False


def server_env(data_dir: Path, seed: int, scene: str, api_port: int, base: dict | None = None) -> dict:
    """Environment for both servers (pure, so it can be tested)."""
    env = dict(os.environ if base is None else base)
    env.update(MAGNULL_SOURCE="simulator", MAGNULL_SCENE=scene, MAGNULL_SEED=str(seed),
               MAGNULL_DATA_DIR=str(data_dir), MAGNULL_API=f"127.0.0.1:{api_port}")
    return env


def link_recording(data_dir: Path) -> bool:
    """Hard-link the Tampere SigMF pair into data_dir/recordings (no 480 MB copy)."""
    src = ROOT / "data" / "recordings"
    dst = data_dir / "recordings"
    files = [src / f"{RECORDING}.sigmf-data", src / f"{RECORDING}.sigmf-meta"]
    if not all(f.is_file() for f in files):
        return False
    dst.mkdir(parents=True, exist_ok=True)
    try:
        for f in files:
            os.link(f, dst / f.name)
    except OSError:
        return False
    return True


def start_servers(env: dict, api_port: int, ui_port: int) -> list[subprocess.Popen]:
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "magnull.api.app:app", "--port", str(api_port)],
                           cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not wait_http(f"http://127.0.0.1:{api_port}/health", 60, api):
        api.kill()
        raise RuntimeError(f"backend did not start on port {api_port}")
    npm = shutil.which("npm") or shutil.which("npm.cmd")
    if npm is None:
        api.kill()
        raise RuntimeError("npm not found: install Node.js and run `npm install` in ui/")
    ui = subprocess.Popen([npm, "--prefix", "ui", "run", "dev", "--", "--port", str(ui_port), "--strictPort"],
                          cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not wait_http(f"http://localhost:{ui_port}/", 90, ui):
        for p in (api, ui):
            p.kill()
        raise RuntimeError(f"console did not start on port {ui_port}")
    return [api, ui]


def stop(procs: list[subprocess.Popen]) -> None:
    for p in procs:
        if p.poll() is None:
            if os.name == "nt":      # npm spawns node children: kill the whole tree
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
            else:
                p.terminate()


def section(page, heading: str):
    """The <section> whose <h2> is `heading`."""
    # The innermost element that directly holds the heading (a filter on "section" can match an
    # outer section that also contains other panels).
    return page.get_by_role("heading", name=heading, exact=True).first.locator("xpath=..")


def capture(page, out: Path, warmup_s: float, have_recording: bool) -> tuple[list[str], dict]:
    """Walk the console; returns (captured names, {missing name: error})."""
    done, missing = [], {}

    def shot(name: str, target=None, full: bool = False):
        path = out / f"{name}.png"
        try:
            if target is None:
                page.screenshot(path=str(path), full_page=full)
            else:
                # Scroll inside the console's own scroll container, then clip the page to the
                # element's on-screen box (element screenshots can land on a neighbouring panel).
                vw, vh = page.viewport_size["width"], page.viewport_size["height"]
                if target.bounding_box(timeout=5000)["height"] > vh * 0.9:   # taller than the window
                    target.scroll_into_view_if_needed(timeout=5000)
                    target.screenshot(path=str(path), timeout=10000)
                    done.append(name)
                    return
                target.evaluate("e => e.scrollIntoView({block: 'center'})")
                page.wait_for_timeout(1200)
                box = target.bounding_box(timeout=5000)
                x, y = max(0, box["x"]), max(0, box["y"])
                clip = dict(x=x, y=y, width=min(box["width"], vw - x), height=min(box["height"], vh - y))
                page.screenshot(path=str(path), clip=clip, timeout=10000)
            done.append(name)
        except Exception as e:                       # one honest attempt, then report
            missing[name] = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"

    page.wait_for_timeout(int(warmup_s * 1000))
    shot("console_overview")
    try:
        page.get_by_text("Map layers").first.click(timeout=5000)
        page.wait_for_timeout(800)
    except Exception as e:
        missing["globe_layers"] = f"could not open the legend: {e}"
    if "globe_layers" not in missing:
        shot("globe_layers", page.locator(".area-globe").first)
    shot("spectrum", section(page, "Spectrum"))
    shot("waterfall_marks", section(page, "Waterfall"))
    shot("alerts_strip", page.locator(".alerts").first)
    try:
        page.locator(".rail-table tbody tr").filter(has_text="narrowband").first.click(timeout=5000)
        page.wait_for_timeout(2500)
    except Exception as e:
        missing["inspector"] = f"no narrowband hopper row to select: {e}"
    shot("contacts_rail", page.locator(".rail").first)
    if "inspector" not in missing:
        shot("inspector", page.locator(".inspector").first)
    shot("contact_hop_view", section(page, "Selected contact — RF views"))
    try:
        page.get_by_role("button", name="Acknowledge", exact=True).click(timeout=5000)
        page.wait_for_timeout(1500)
        shot("workflow_log", page.locator(".workflow").first)
    except Exception as e:
        missing["workflow_log"] = f"Acknowledge not clickable: {e}"
    try:
        page.get_by_label("Evaluation overlay (simulator only)").check(timeout=5000)
        page.wait_for_timeout(2500)
        shot("eval_overlay")
    except Exception as e:
        missing["eval_overlay"] = f"overlay checkbox not found: {e}"
    try:
        page.get_by_role("button", name="History").click(timeout=5000)
        page.wait_for_timeout(2500)
        shot("history_slider")
        page.get_by_role("button", name="Back to live").click(timeout=5000)
    except Exception as e:
        missing["history_slider"] = f"History button: {e}"
    try:
        page.get_by_role("button", name="Live RF", exact=True).click(timeout=5000)
        page.wait_for_timeout(4000)
        shot("live_rf_tab")
    except Exception as e:
        missing["live_rf_tab"] = f"Live RF tab: {e}"
    if not have_recording:
        missing["tampere_replay"] = "recording not in data/recordings/: run python -m scripts.fetch_recording"
    else:
        try:
            page.locator(".recordings button").first.click(timeout=5000)
            page.wait_for_timeout(15000)
            shot("tampere_replay")
        except Exception as e:
            missing["tampere_replay"] = f"REPLAY preset: {e}"
    return done, missing


def shrink_png(path: Path, over_kb: int = 150) -> bool:
    """Re-save a large screenshot as a 256-colour palette PNG so the repo stays small.

    Pillow comes with matplotlib (a core dependency). Returns True if the file was rewritten.
    """
    if path.stat().st_size <= over_kb * 1024:
        return False
    from PIL import Image
    with Image.open(path) as im:
        small = im.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    small.save(path, optimize=True)
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", action="store_true", help="print the shot list and exit")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scene", default="5")
    ap.add_argument("--api-port", type=int, default=8777)
    ap.add_argument("--ui-port", type=int, default=5177)
    ap.add_argument("--warmup", type=float, default=30.0, help="seconds to let contacts confirm")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1000)
    a = ap.parse_args(argv)
    if a.list:
        for s in SHOTS:
            print(f"{s.name}.png  {s.what}")
        return 0
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print('Playwright is not installed: pip install -e ".[shots]"', file=sys.stderr)
        return 2

    a.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="magnull-shots-") as tmp:
        data_dir = Path(tmp)
        have_recording = link_recording(data_dir)
        procs = start_servers(server_env(data_dir, a.seed, a.scene, a.api_port), a.api_port, a.ui_port)
        try:
            with sync_playwright() as p:
                try:
                    browser = p.chromium.launch(channel="msedge", headless=True, args=GL_ARGS)
                except Exception:
                    browser = p.chromium.launch(headless=True, args=GL_ARGS)
                page = browser.new_page(viewport={"width": a.width, "height": a.height},
                                        color_scheme="dark")
                page.goto(f"http://localhost:{a.ui_port}/", wait_until="domcontentloaded")
                done, missing = capture(page, a.out, a.warmup, have_recording)
                browser.close()
        finally:
            stop(procs)
    for name in done:
        shrink_png(a.out / f"{name}.png")
    manifest = dict(
        command="python -m scripts.capture_walkthrough", seed=a.seed, scene=a.scene,
        viewport=[a.width, a.height], source="simulator (seeded) unless the name says replay",
        captured=sorted(done),
        missing={n: dict(error=e, manual_step=next(s.what for s in SHOTS if s.name == n))
                 for n, e in missing.items()})
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"captured {len(done)}: {', '.join(sorted(done))}")
    for n, e in missing.items():
        print(f"MISSING {n}.png: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
