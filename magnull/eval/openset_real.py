"""Open-set check on REAL RF: the sim-trained model on the Tampere recording.

    python -m magnull.eval.openset_real      -> docs/results/p8_openset_real.json
    (needs data/ml/chosen_model.pkl from `python -m magnull.eval.openset` and the
     recording from `python -m scripts.fetch_recording`)

The model has only seen simulated families. A real drone control link
(Tampere: Parrot Mambo, 2.4 GHz, anechoic chamber) is an emitter it has never
seen, so the CORRECT behaviour is to reject it as "unknown". This script
streams the whole recording through the same pipeline as the console
(real-receiver detector profile, tracker), classifies every detected burst,
aggregates per contact (summed calibrated log-probabilities; contact confidence
= the aggregated posterior's top probability), and reports what fraction is
rejected vs assigned to a simulated class, with confidences. Reported honestly
either way. No labels are used (there are none for this recording).

Domain note: features are in physical units, but the recording is 120 MS/s with
an 8192-point FFT while training used 20 MS/s / 1024 points; the patch-shape
features (flatness, kurtosis) can shift with that. This is part of what an
open-set check on real data is meant to expose.
"""

import argparse
import json
import pickle
import time
from collections import Counter
from pathlib import Path

import numpy as np

from magnull.dsp.blocks import BlockDetector
from magnull.dsp.detect import WIDEBAND_2G4_SDR
from magnull.dsp.spectrogram import estimate_noise_floor
from magnull.eval.openset import MODEL_PATH
from magnull.eval.train_classifier import _git, proba
from magnull.ml.features import SpectrogramBlock, feature_vector
from magnull.ml.openset import UNKNOWN, predict_open
from magnull.sources.recordings import TAMPERE_MAMBO_CONTROL
from magnull.sources.replay import FileReplaySource
from magnull.tracking.contacts import Tracker
from magnull.tracking.profile import TrackedBurst

BLOCK = 1_200_000                    # 10 ms at 120 MS/s, as in the console / analysis


def run(meta: Path, chosen: dict) -> dict:
    src = FileReplaySource.from_sigmf(meta, loop=False)
    det = BlockDetector(src.sample_rate_hz, params=WIDEBAND_2G4_SDR)
    tracker = Tracker()
    rows, t, left = [], 0.0, src.n_samples
    step = BLOCK / src.sample_rate_hz
    try:
        while left >= BLOCK:
            res = det.process(src.read(BLOCK), t)
            bursts = res.bursts + (det.flush() if left - BLOCK < BLOCK else [])
            block = SpectrogramBlock(res.times_s, res.freqs_hz, res.power_db,
                                     estimate_noise_floor(res.power_db))
            tracked = [TrackedBurst.from_burst(b, src.centre_freq_hz) for b in bursts]
            pairs, _ = tracker.update(tracked, now_s=t + step)
            owner = {id(tb): cid for tb, cid in pairs}
            for b, tb in zip(bursts, tracked):
                rows.append((b, block, tracker.resolve(owner[id(tb)]) if id(tb) in owner else ""))
            t += step
            left -= BLOCK
    finally:
        src.close()
    detections = [b for b, _, _ in rows]
    X = np.stack([feature_vector(b, blk, detections)[0] for b, blk, _ in rows])
    classes, tau = chosen["classes"], chosen["tau"]
    p = chosen["calibrator"].transform(proba(chosen["model"], X, classes))
    burst_pred = predict_open(p, classes, tau)
    contact = np.array([c for _, _, c in rows])

    per_contact = []
    for cid in sorted(set(contact) - {""}):
        idx = np.flatnonzero(contact == cid)
        logp = np.log(np.clip(p[idx], 1e-9, 1.0)).sum(0)
        post = np.exp(logp - logp.max())
        post /= post.sum()
        conf = float(post.max())
        per_contact.append(dict(contact=cid, bursts=int(len(idx)), confidence=round(conf, 4),
                                assigned=classes[int(post.argmax())] if conf >= tau else UNKNOWN,
                                burst_rejected_share=round(float(np.mean(burst_pred[idx] == UNKNOWN)), 4)))
    multi = [c for c in per_contact if c["bursts"] >= 5]

    def summary(items, key):
        n = len(items)
        return dict(n=n, rejected_share=round(sum(i[key] == UNKNOWN for i in items) / n, 4) if n else None,
                    assigned=dict(Counter(i[key] for i in items if i[key] != UNKNOWN)))
    return dict(
        bursts=dict(n=int(len(rows)), rejected_share=round(float(np.mean(burst_pred == UNKNOWN)), 4),
                    assigned=dict(Counter(burst_pred[burst_pred != UNKNOWN].tolist())),
                    confidence_mean=round(float(p.max(1).mean()), 4),
                    confidence_quartiles=[round(float(q), 4) for q in np.percentile(p.max(1), [25, 50, 75])]),
        contacts=summary(per_contact, "assigned"),
        contacts_with_5_plus_bursts=summary(multi, "assigned"),
        per_contact=sorted(per_contact, key=lambda c: -c["bursts"])[:40],
        seconds_of_signal=round(t, 3))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=MODEL_PATH, type=Path)
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--out", default="docs/results/p8_openset_real.json", type=Path)
    args = ap.parse_args(argv)
    if not args.model.is_file():
        ap.error(f"{args.model} missing: run `python -m magnull.eval.openset` first")
    rec = TAMPERE_MAMBO_CONTROL
    if not rec.data_path(args.data_dir).is_file():
        ap.error("recording missing: run `python -m scripts.fetch_recording`")
    with open(args.model, "rb") as f:
        chosen = pickle.load(f)
    t0 = time.time()
    res = run(rec.meta_path(args.data_dir), chosen)
    res = dict(res, label="sim-trained model on real RF (open-set check)", tau=round(chosen["tau"], 4),
               correct_behaviour="reject as unknown: no simulated family is this real emitter",
               recording=rec.description, recording_citation=rec.citation,
               model_dataset_hash=chosen["dataset_hash"], command="python -m magnull.eval.openset_real",
               git_commit=_git(), seconds=round(time.time() - t0, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"bursts rejected {res['bursts']['rejected_share']}, contacts rejected "
          f"{res['contacts']['rejected_share']} (5+ bursts: {res['contacts_with_5_plus_bursts']['rejected_share']}); "
          f"assigned {res['contacts']['assigned']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
