"""One command for the demo: backend on a seeded simulated scene + the console.

    python -m scripts.demo                 # seed 0, 5-drone scene, opens the browser
    python -m scripts.demo --seed 3 --scene 1 --no-browser

Starts `uvicorn magnull.api.app:app` on port 8765 with MAGNULL_SOURCE=simulator,
MAGNULL_SCENE and MAGNULL_SEED set, waits for /health, then starts the Vite dev
server in ui/ (port 5173) and waits for it. The same seed gives the same scene
(emitter parameters, hop patterns, noise) every run. Ctrl+C stops both.
Needs `pip install -e .` and, once, `npm install` in ui/. See docs/DEMO.md.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API_PORT, UI_PORT = 8765, 5173


def backend_env(seed: int, scene: str, base: dict | None = None) -> dict:
    """Environment for a seeded simulator backend (pure, so it can be tested)."""
    env = dict(os.environ if base is None else base)
    env.update(MAGNULL_SOURCE="simulator", MAGNULL_SCENE=scene, MAGNULL_SEED=str(seed))
    return env


def wait_for(url: str, timeout_s: float, proc: subprocess.Popen) -> bool:
    """Poll url until it answers (any HTTP status) or the process dies / time runs out."""
    t_end = time.time() + timeout_s
    while time.time() < t_end:
        if proc.poll() is not None:
            return False
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except urllib.error.HTTPError:
            return True
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    return False


def stop(p: subprocess.Popen) -> None:
    """Stop a process and its children (npm.cmd starts node as a child on Windows)."""
    if p.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else:
        p.terminate()
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        p.kill()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scene", choices=("1", "5", "many"), default="5", help="number of simulated drones")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)

    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm") or shutil.which("npm")
    if npm is None:
        ap.error("npm not found: install Node.js")
    if not (ROOT / "ui" / "node_modules").is_dir():
        ap.error("ui/node_modules missing: run `cd ui; npm install` once")

    procs = []
    try:
        print(f"backend: simulator, scene {args.scene}, seed {args.seed} -> http://localhost:{API_PORT}", flush=True)
        api = subprocess.Popen([sys.executable, "-m", "uvicorn", "magnull.api.app:app", "--port", str(API_PORT)],
                               cwd=ROOT, env=backend_env(args.seed, args.scene))
        procs.append(api)
        if not wait_for(f"http://127.0.0.1:{API_PORT}/health", 60, api):
            print(f"backend did not start (is port {API_PORT} already in use?)", file=sys.stderr, flush=True)
            return 1
        print(f"console: http://localhost:{UI_PORT}", flush=True)
        ui = subprocess.Popen([npm, "run", "dev", "--", "--port", str(UI_PORT), "--strictPort"],
                              cwd=ROOT / "ui")
        procs.append(ui)
        if not wait_for(f"http://localhost:{UI_PORT}/", 90, ui):   # Vite may bind IPv6 only
            print(f"UI dev server did not start (is port {UI_PORT} already in use?)", file=sys.stderr, flush=True)
            return 1
        if not args.no_browser:
            webbrowser.open(f"http://localhost:{UI_PORT}")
        print("running; Ctrl+C stops both", flush=True)
        while all(p.poll() is None for p in procs):
            time.sleep(1)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        for p in reversed(procs):
            stop(p)


if __name__ == "__main__":
    raise SystemExit(main())
