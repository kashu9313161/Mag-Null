"""Probability of detection vs in-band SNR for one illustrative GFSK hopper.

For each SNR, several seeds of a 0.1 s scene are simulated (AWGN only, no
fading or multipath); a true hop counts as detected if some detected burst
overlaps it in time and has its centre inside the hop's true band. False bursts
are detections that match no true hop.

Run:  python -m scripts.pd_vs_snr          -> docs/results/detection_pd_vs_snr.json
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from magnull.dsp.detect import detect_bursts
from magnull.sources.simulator import FHSSConfig, scene

FS = 20e6
CHANNELS = tuple(np.linspace(-8e6, 8e6, 16))
SEEDS = range(5)
DURATION_S = 0.1


def overlaps(b, t) -> bool:
    return (b.start_s < t.end_s and b.end_s > t.start_s
            and abs(b.freq_hz - t.freq_hz) < t.bandwidth_hz / 2)


def point(snr_db: float, seeds=SEEDS) -> dict:
    """Detection counts at one in-band SNR, pooled over seeds."""
    hops = hit = false = 0
    for seed in seeds:
        iq, truths = scene(FS, DURATION_S, [FHSSConfig(channels_hz=CHANNELS, snr_db=snr_db)], seed=seed)
        truth = truths[0].bursts                 # ground truth: evaluation only
        bursts = detect_bursts(iq, FS)
        hops += len(truth)
        hit += sum(any(overlaps(b, t) for b in bursts) for t in truth)
        false += sum(not any(overlaps(b, t) for t in truth) for b in bursts)
    return dict(snr_db=snr_db, hops=hops, detected=hit, pd=round(hit / hops, 4) if hops else None,
                false_bursts=false, false_bursts_per_s=round(false / (DURATION_S * len(seeds)), 2))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="docs/results/detection_pd_vs_snr.json", type=Path)
    args = ap.parse_args(argv)
    rows = []
    print(f"{'SNR (dB)':>8} | {'hops':>5} | {'Pd':>6} | {'false bursts/s':>14}")
    print("-" * 44)
    for snr in range(-5, 21):
        r = point(float(snr))
        rows.append(r)
        print(f"{snr:>8} | {r['hops']:>5} | {r['pd']:>6.2f} | {r['false_bursts_per_s']:>14.1f}")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
    except Exception:                                            # noqa: BLE001
        commit = "unknown"
    first_09 = next((r["snr_db"] for r in rows if r["pd"] is not None and r["pd"] >= 0.9), None)
    res = dict(
        what="probability of detection vs in-band SNR, one illustrative GFSK hopper (simulated)",
        channel="AWGN only: no fading, multipath, or adjacent-channel interference",
        detector="magnull.dsp.detect.detect_bursts defaults (CA-CFAR, Pfa 1e-6), 20 MS/s",
        emitter=dict(channels=len(CHANNELS), span_hz=16e6, hop_interval_s=5e-3, duty=0.8,
                     symbol_rate=500e3, illustrative=True),
        scene=dict(duration_s=DURATION_S, seeds=len(SEEDS)),
        match_rule="a true hop is detected if a burst overlaps it in time with its centre inside the hop's band",
        lowest_snr_with_pd_at_least_0_9_db=first_09, points=rows,
        command="python -m scripts.pd_vs_snr", git_commit=commit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Pd >= 0.9 from {first_09} dB; wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
