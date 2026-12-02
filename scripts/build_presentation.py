"""Assemble docs/presentation/magnull.html: one self-contained file (stdlib only).

    python -m scripts.build_presentation            # -> docs/presentation/magnull.html
    python -m scripts.build_presentation --pdf      # also magnull.pdf via Playwright, if installed

Inputs (docs/presentation/):
  src/slides.html        slide markup + speaker notes (the readable source of truth)
  src/deck.css, src/deck.js, src/interactives.js
  img/*.png              console screenshots (scripts/capture_walkthrough.py)
  data/trace.json        measured values (scripts/walkthrough_trace.py)

What it does:
  * {{t:PATH|FMT}} placeholders -> values from trace.json (a missing path is an error).
  * <img src="img/X.png"> -> base64 data URI. A slide whose image file is missing is DROPPED
    and reported: a shot that could not be captured is never faked.
  * CSS and JS are inlined; the trace is embedded as JSON for the interactives.
"""

import argparse
import base64
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRES = ROOT / "docs" / "presentation"
OUT = PRES / "magnull.html"

# The only external links allowed in the output: attribution.
ALLOWED_LINKS = ("https://doi.org/10.5281/zenodo.4264467", "https://creativecommons.org/licenses/by/4.0/")

SLIDE_RE = re.compile(r'<section class="slide".*?</section>', re.S)
IMG_RE = re.compile(r'src="(img/[^"]+)"')
PH_RE = re.compile(r"\{\{t:([^}|]+)(?:\|(\w+))?\}\}")


def lookup(data, path: str):
    """'a.b.0.c' -> data['a']['b'][0]['c']."""
    cur = data
    for part in path.split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def fmt(value, how: str | None) -> str:
    if how in (None, "raw"):
        return str(value)
    v = float(value)
    return {
        "int": f"{v:,.0f}",
        "mhz": f"{v / 1e6:.2f}",
        "khz": f"{v / 1e3:,.0f}",
        "ms": f"{v * 1e3:.3g}" if v * 1e3 < 10 else f"{v * 1e3:.2f}",
        "us": f"{v * 1e6:.1f}",
        "pct": f"{v * 100:.2f}",
        "db1": f"{v:.1f}",
    }[how]


def fill(text: str, trace: dict) -> str:
    return PH_RE.sub(lambda m: fmt(lookup(trace, m.group(1)), m.group(2)), text)


def build(pres: Path = PRES) -> tuple[str, list[str], int]:
    """Return (html, dropped slide titles, number of slides kept)."""
    src = re.sub(r"<!--.*?-->", "", (pres / "src" / "slides.html").read_text(encoding="utf-8"), flags=re.S)
    trace = json.loads((pres / "data" / "trace.json").read_text(encoding="utf-8"))
    kept, dropped = [], []
    for sec in SLIDE_RE.findall(src):
        imgs = IMG_RE.findall(sec)
        missing = [p for p in imgs if not (pres / p).is_file()]
        if missing:
            dropped.append(f"{re.search(r'data-title=\"([^\"]*)\"', sec).group(1)} (missing {', '.join(missing)})")
            continue
        for p in imgs:
            b64 = base64.b64encode((pres / p).read_bytes()).decode("ascii")
            sec = sec.replace(f'src="{p}"', f'src="data:image/png;base64,{b64}"')
        kept.append(fill(sec, trace))
    css = (pres / "src" / "deck.css").read_text(encoding="utf-8")
    js = (pres / "src" / "deck.js").read_text(encoding="utf-8")
    ix = (pres / "src" / "interactives.js").read_text(encoding="utf-8")
    trace_json = json.dumps(trace, separators=(",", ":")).replace("</", "<\\/")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MAG_NULL: passive RF drone awareness</title>
<style>{css}</style></head>
<body>
<div id="stage"><div id="deck">
{chr(10).join(kept)}
</div></div>
<div id="progress"></div><div id="num"></div>
<div id="help">← → space · N notes · O overview · F fullscreen</div>
<div id="notes"></div>
<script id="trace-data" type="application/json">{trace_json}</script>
<script>{js}</script>
<script>{ix}</script>
</body></html>
"""
    return html, dropped, len(kept)


def external_links(html: str) -> list[str]:
    """http(s) references other than the allowed attribution links."""
    found = re.findall(r"https?://[^\s\"'<>)]+", html)
    return [u for u in found if u not in ALLOWED_LINKS]


def print_pdf(html_path: Path, pdf_path: Path) -> bool:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Playwright not installed: skipping PDF", file=sys.stderr)
        return False
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="msedge", headless=True)
        except Exception:
            browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1600, "height": 900})
        page.goto(html_path.as_uri())
        page.wait_for_timeout(1500)
        page.emulate_media(media="print")
        page.pdf(path=str(pdf_path), width="1600px", height="900px", print_background=True,
                 margin=dict(top="0", right="0", bottom="0", left="0"))
        browser.close()
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--pdf", action="store_true", help="also print magnull.pdf (needs Playwright)")
    a = ap.parse_args(argv)
    html, dropped, n = build()
    bad = external_links(html)
    if bad:
        print(f"external references not allowed: {bad}", file=sys.stderr)
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(html, encoding="utf-8")
    print(f"built {a.out} ({n} slides, {len(html) / 1e6:.1f} MB)")
    for d in dropped:
        print(f"DROPPED slide: {d}")
    if a.pdf and print_pdf(a.out, a.out.with_suffix(".pdf")):
        print(f"printed {a.out.with_suffix('.pdf')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
