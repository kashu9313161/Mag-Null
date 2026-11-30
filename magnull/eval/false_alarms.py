"""P8 false alarms: non-drone scenes through the full pipeline + the sim-trained model.

    python -m magnull.eval.false_alarms --hours 10 --workers 11
        -> docs/results/p8_false_alarms.json
           data/ml/false_alarms/chunks.jsonl   (checkpoint; re-running resumes)

Scenes contain NO drone-like emitter (ILLUSTRATIVE non-drone scenarios):
  noise_only         receiver noise only
  oven               a microwave-oven interferer (random parameters per chunk)
  pulsed_carrier     a narrow fixed-frequency beacon: one channel, long period,
                     low duty, low symbol rate (a telemetry/sensor-like link)
  oven_plus_carrier  both

Each chunk is 60 s of stream with its own seed, streamed block by block through
the same detector (20 MS/s, 2.4 GHz profile, as in training) and tracker. Every
detected burst gets features and a calibrated prediction from the deployable
model (data/ml/chosen_model.pkl, from `python -m magnull.eval.openset`).

A FALSE ALARM is a drone-family decision (fhss_fast, fhss_slow, ofdm_video)
accepted by the open-set threshold tau:
  * burst level:   each such burst counts;
  * contact level: each tracker contact (>= 3 bursts) whose aggregated posterior
                   is a drone family with confidence >= tau counts once.
"oven" is a trained non-drone family, so an oven classified as oven is correct.
Rates are per hour of STREAM time. When a count is 0, the rule-of-three 95 %
upper bound 3 / T (per hour) is reported instead of "0".
"""

import argparse
import json
import pickle
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from magnull.dsp.blocks import BlockDetector
from magnull.dsp.detect import WIDEBAND_2G4
from magnull.dsp.spectrogram import estimate_noise_floor
from magnull.eval.openset import MODEL_PATH
from magnull.eval.train_classifier import _git, proba
from magnull.ml.features import FEATURE_NAMES, SpectrogramBlock, context, handcrafted, spectrogram_patch
from magnull.sources.simulator import FHSSConfig, OvenConfig, scene
from magnull.tracking.contacts import Tracker
from magnull.tracking.profile import TrackedBurst

FS, BLOCK_S = 20e6, 0.05
CHUNK_S = 60.0
SCENARIOS = ("noise_only", "oven", "pulsed_carrier", "oven_plus_carrier")
DRONE_FAMILIES = ("fhss_fast", "fhss_slow", "ofdm_video")
MIN_CONTACT_BURSTS = 3
OUT_DIR = Path("data/ml/false_alarms")


def emitters(scenario: str, seed: int) -> list:
    rng = np.random.default_rng(seed)
    out = []
    if scenario in ("oven", "oven_plus_carrier"):
        out.append(OvenConfig(centre_hz=rng.uniform(-6e6, 6e6), sweep_hz=rng.uniform(1e6, 4e6),
                              wander_hz=rng.uniform(0.2e6, 1.5e6), jitter_hz=rng.uniform(20e3, 100e3),
                              snr_db=rng.uniform(0, 25), label="oven"))
    if scenario in ("pulsed_carrier", "oven_plus_carrier"):
        period = rng.uniform(0.02, 0.2)
        rs = rng.uniform(20e3, 100e3)
        out.append(FHSSConfig(channels_hz=(rng.uniform(-8e6, 8e6),), hop_interval_s=period,
                              duty=rng.uniform(0.02, 0.3), symbol_rate=rs, deviation_hz=0.5 * rs / 2,
                              snr_db=rng.uniform(0, 25), start_offset_s=rng.uniform(0, period),
                              label="carrier"))
    return out


def run_chunk(job: tuple) -> dict:
    """(chunk_id, scenario, seed, model_path) -> counts for one 60 s chunk."""
    chunk_id, scenario, seed, model_path = job
    with open(model_path, "rb") as f:
        chosen = pickle.load(f)
    cfgs = emitters(scenario, seed)
    det = BlockDetector(FS, params=WIDEBAND_2G4)
    tracker = Tracker()
    bursts, patches, owners = [], [], []
    n_blocks = int(round(CHUNK_S / BLOCK_S))
    for k in range(n_blocks):
        t0 = k * BLOCK_S
        iq, _truth = scene(FS, BLOCK_S, cfgs, seed=seed * 10_000 + k, t0_s=t0, pattern_seed=seed)
        res = det.process(iq, t0)                        # truth discarded: no labels needed
        found = res.bursts + (det.flush() if k == n_blocks - 1 else [])
        if not found:
            continue
        block = SpectrogramBlock(res.times_s, res.freqs_hz, res.power_db, estimate_noise_floor(res.power_db))
        tracked = [TrackedBurst.from_burst(b) for b in found]
        pairs, _ = tracker.update(tracked, now_s=t0 + BLOCK_S)
        own = {id(tb): cid for tb, cid in pairs}
        for b, tb in zip(found, tracked):
            bursts.append(b)
            patches.append(spectrogram_patch(block, b))
            owners.append(tracker.resolve(own[id(tb)]) if id(tb) in own else "")
    out = dict(chunk=chunk_id, scenario=scenario, seed=seed, seconds=CHUNK_S, bursts=len(bursts),
               burst_false_alarms=0, contact_false_alarms=0, contacts=0, burst_assigned={})
    if not bursts:
        return out
    X = np.stack([np.array([{**handcrafted(b, pt), **context(b, bursts)}[n] for n in FEATURE_NAMES],
                           dtype=np.float32) for b, pt in zip(bursts, patches)])
    classes, tau = chosen["classes"], chosen["tau"]
    p = chosen["calibrator"].transform(proba(chosen["model"], X, classes))
    top, conf = np.array(classes)[p.argmax(1)], p.max(1)
    accepted = conf >= tau
    out["burst_false_alarms"] = int(np.sum(accepted & np.isin(top, DRONE_FAMILIES)))
    out["burst_assigned"] = dict(Counter(np.where(accepted, top, "unknown").tolist()))
    owners = np.array(owners)
    for cid in set(owners) - {""}:
        idx = np.flatnonzero(owners == cid)
        if len(idx) < MIN_CONTACT_BURSTS:
            continue
        out["contacts"] += 1
        logp = np.log(np.clip(p[idx], 1e-9, 1.0)).sum(0)
        post = np.exp(logp - logp.max())
        post /= post.sum()
        if post.max() >= tau and classes[int(post.argmax())] in DRONE_FAMILIES:
            out["contact_false_alarms"] += 1
    return out


def rate(count: int, hours: float) -> dict:
    """Per-hour rate; rule-of-three 95 % upper bound when nothing was seen."""
    if hours <= 0:
        return dict(count=count, hours=0.0, per_hour=None)
    if count == 0:
        return dict(count=0, hours=round(hours, 3), per_hour=None,
                    upper_95_per_hour=round(3.0 / hours, 4), note="0 observed: rule-of-three bound 3/T")
    return dict(count=count, hours=round(hours, 3), per_hour=round(count / hours, 4))


def summarize(chunks: list[dict]) -> dict:
    out = {}
    for sc in SCENARIOS + ("all",):
        mine = [c for c in chunks if sc == "all" or c["scenario"] == sc]
        hours = sum(c["seconds"] for c in mine) / 3600
        assigned = Counter()
        for c in mine:
            assigned.update(c["burst_assigned"])
        out[sc] = dict(chunks=len(mine), hours=round(hours, 3), bursts=sum(c["bursts"] for c in mine),
                       contacts=sum(c["contacts"] for c in mine),
                       burst_false_alarms=rate(sum(c["burst_false_alarms"] for c in mine), hours),
                       contact_false_alarms=rate(sum(c["contact_false_alarms"] for c in mine), hours),
                       burst_decisions=dict(assigned))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hours", type=float, default=10.0, help="total stream hours over all scenarios")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default=MODEL_PATH, type=Path)
    ap.add_argument("--out", default="docs/results/p8_false_alarms.json", type=Path)
    ap.add_argument("--checkpoint-dir", default=OUT_DIR, type=Path)
    args = ap.parse_args(argv)
    if not args.model.is_file():
        ap.error(f"{args.model} missing: run `python -m magnull.eval.openset` first")
    n_chunks = int(np.ceil(args.hours * 3600 / CHUNK_S))
    jobs = [(i, SCENARIOS[i % len(SCENARIOS)], 500_000 + i, str(args.model)) for i in range(n_chunks)]
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ck = args.checkpoint_dir / "chunks.jsonl"
    done = {}
    if ck.exists():
        for line in ck.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["chunk"]] = r
    todo = [j for j in jobs if j[0] not in done]
    print(f"{len(done)} chunks already done, {len(todo)} to run ({len(todo) * CHUNK_S / 3600:.2f} h of stream) "
          f"on {args.workers} workers", flush=True)
    t0 = time.time()
    with open(ck, "a", encoding="utf-8") as f, Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_chunk, todo), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            done[r["chunk"]] = r
            el = time.time() - t0
            print(f"  [{i}/{len(todo)}] chunk {r['chunk']} {r['scenario']}: {r['bursts']} bursts, "
                  f"{r['burst_false_alarms']} burst FA, {r['contact_false_alarms']} contact FA "
                  f"({el / 60:.0f} min, ~{el / i * (len(todo) - i) / 60:.0f} min left)", flush=True)
    chunks = [done[j[0]] for j in jobs if j[0] in done]
    with open(args.model, "rb") as fm:
        chosen = pickle.load(fm)
    res = dict(label="sim-trained model, non-drone simulated scenes", tau=round(chosen["tau"], 4),
               definition="false alarm = drone-family decision (fhss_fast/fhss_slow/ofdm_video) "
                          "with confidence >= tau; contacts need >= 3 bursts",
               scenarios=summarize(chunks), model_dataset_hash=chosen["dataset_hash"],
               command=f"python -m magnull.eval.false_alarms --hours {args.hours} --workers {args.workers}",
               git_commit=_git())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    a = res["scenarios"]["all"]
    print(f"total {a['hours']} h: burst FA {a['burst_false_alarms']}, contact FA {a['contact_false_alarms']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
