"""Trace one short simulated scene through every pipeline stage, printing real numbers.

    python -m scripts.walkthrough_trace                 # 0.3 s, seed 0 -> docs/presentation/data/trace.json
    python -m scripts.walkthrough_trace --seconds 0.1 --no-classify --out other.json

The numbers quoted in docs/presentation/ come from this script's JSON output, and its
`arrays` section (downsampled, measured values) feeds the presentation's interactives.

Stages, in pipeline order, each fed ONLY by the previous stage's output:
  1 source        SimulatorSource.read -> complex64 IQ (labels are not returned)
  2 spectrum      dsp.spectrum.compute_spectrum on the first 1024 samples
  3 spectrogram   dsp.spectrogram + percentile noise floor, first block
  4 cfar          the detector profile in Hz/s converted to cells, alpha, detected share
  5 bursts        dsp.blocks.BlockDetector over the whole run (block-edge stitching)
  6 features      dsp.features: one burst's measurements; one contact's sequence features
  7 contacts      tracking.contacts.Tracker stepped every 2.5 ms, as the live API does
  8 risk          ops.risk.risk_score on each confirmed contact's snapshot
  9 classify      OPTIONAL: the sim-trained P8 model in data/ml/chosen_model.pkl (local,
                  gitignored), offline only, like the console never runs it on live RF
 10 evaluation    the ONLY step that reads simulator truth, through magnull.eval
                  (CLAUDE.md rules 1 and 10). Clearly labelled in the output.

The scene is the classic P5 demo scene (sources/demo.py): two ILLUSTRATIVE hoppers
plus an ILLUSTRATIVE microwave oven, seeded, so every run gives the same numbers.
"""

import argparse
import hashlib
import json
import pickle
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from magnull.dsp.blocks import BlockDetector
from magnull.dsp.detect import cfar_alpha, detect_cells
from magnull.dsp.features import burst_features, sequence_features
from magnull.dsp.spectrogram import estimate_noise_floor
from magnull.dsp.spectrum import compute_spectrum
from magnull.ops.risk import risk_score
from magnull.sources.demo import demo_scene
from magnull.sources.simulated import SimulatorSource
from magnull.tracking.contacts import CONFIRMED, Tracker
from magnull.tracking.profile import TrackedBurst

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "docs" / "presentation" / "data" / "trace.json"
MODEL_PATH = ROOT / "data" / "ml" / "chosen_model.pkl"
BLOCK_S = 0.05            # same block length as eval.run.run_scene
TRACKER_STEP_S = 0.0025   # one 100 ms display frame of the simulator (api/live.py)
FS = 20e6


def r(x, n=4):
    """Round floats for readable JSON (None passes through)."""
    return None if x is None else round(float(x), n)


def stage_source(iq: np.ndarray, fs: float) -> dict:
    return dict(
        what="complex64 IQ samples from the simulator source (labels are not returned)",
        dtype=str(iq.dtype), samples_per_block=int(iq.size), sample_rate_hz=fs,
        block_s=BLOCK_S, nyquist_range_hz=[-fs / 2, fs / 2],
        first_samples=[[r(z.real, 3), r(z.imag, 3)] for z in iq[:3]],
        mean_power=r(np.mean(np.abs(iq) ** 2), 4),
    )


def stage_spectrum(iq: np.ndarray, fs: float) -> dict:
    freqs, p = compute_spectrum(iq, fs, fft_size=1024)
    k = int(np.argmax(p))
    return dict(
        what="one 1024-point Hann-windowed FFT of the first 1024 samples (51.2 us)",
        fft_size=1024, bin_width_hz=r(fs / 1024, 1), window="hann",
        peak_db=r(p[k], 1), peak_offset_hz=r(freqs[k], 0), median_db=r(np.median(p), 1),
    )


def stage_spectrogram(det: BlockDetector, iq: np.ndarray) -> tuple[dict, object]:
    res = det.process(iq, 0.0)
    floor = estimate_noise_floor(res.power_db)
    out = dict(
        what="short-time FFT of the first block: one row per FFT, stacked over time",
        rows=int(res.power_db.shape[0]), bins=int(res.power_db.shape[1]),
        row_duration_s=r(det.row_dt, 7), bin_width_hz=r(det.fs / det.fft_size, 1),
        noise_floor_percentile=20, noise_floor_median_db=r(np.median(floor), 1),
        power_median_db=r(np.median(res.power_db), 1), power_max_db=r(res.power_db.max(), 1),
    )
    return out, res


def stage_cfar(det: BlockDetector, block) -> dict:
    b = det.bins
    rows = 2 * b.train_rows + 1
    n_train = rows * 2 * b.train_bins
    alpha = cfar_alpha(n_train, det.pfa)
    mask, _ = detect_cells(block.power_lin, b.guard_bins, b.train_bins, b.train_rows, det.pfa,
                           b.wide_factor, b.wide_guard_bins, b.wide_train_bins)
    return dict(
        what="CA-CFAR: a cell is 'signal' if its power > alpha x mean of its training cells",
        profile=det.params.name, pfa=det.pfa,
        guard_bins=b.guard_bins, train_bins=b.train_bins, train_rows=b.train_rows,
        n_training_cells=n_train, alpha=r(alpha, 3), alpha_db=r(10 * np.log10(alpha), 2),
        min_burst_cells=b.min_cells, wide_pass_factor=b.wide_factor,
        detected_cell_share_first_block=r(mask.mean(), 5),
    )


def pool(x: np.ndarray, n: int, how=np.max) -> list[float]:
    """Downsample a 1-D array to n points (max-pooling keeps narrow peaks visible)."""
    x = np.asarray(x, dtype=float)
    return [r(v, 2) for v in how(x[: len(x) // n * n].reshape(n, -1), axis=1)]


def stage_arrays(iq: np.ndarray, fs: float, det: BlockDetector, block, bursts) -> dict:
    """Small measured arrays for the presentation's interactives (pipeline output only)."""
    freqs, p = compute_spectrum(iq, fs, fft_size=1024)
    b = det.bins
    mask, noise = detect_cells(block.power_lin, b.guard_bins, b.train_bins, b.train_rows, det.pfa,
                               b.wide_factor, b.wide_guard_bins, b.wide_train_bins)
    row = int(np.argmax(mask.sum(axis=1)))          # the row with the most detected cells
    alpha = cfar_alpha((2 * b.train_rows + 1) * 2 * b.train_bins, det.pfa)
    floor = estimate_noise_floor(block.power_db)
    return dict(
        what="downsampled MEASURED arrays (256 points, max-pooled) for the slides' interactives",
        freq_mhz=[r(f / 1e6, 3) for f in freqs[::4]],
        spectrum_db=pool(p, 256),
        cfar_row=dict(row=row, t_s=r(block.times_s[row], 6), power_db=pool(block.power_db[row], 256),
                      noise_floor_db=pool(floor, 256, np.mean),
                      threshold_db=pool(10 * np.log10(alpha * noise[row]), 256, np.mean),
                      detected=[int(v) for v in mask[row][: 1024].reshape(256, -1).any(axis=1)]),
        bursts=[[r(x.start_s, 5), r(x.freq_hz / 1e6, 3), r(x.bandwidth_hz / 1e6, 3), r(x.duration_s * 1e3, 3)]
                for x in bursts],
        bursts_columns=["start_s", "centre_mhz", "bandwidth_mhz", "duration_ms"],
    )


def stage_bursts(bursts) -> dict:
    ex = bursts[0]
    return dict(
        what="connected groups of detected cells, each measured from the spectrogram",
        total=len(bursts),
        example=dict(start_s=r(ex.start_s, 6), duration_s=r(ex.duration_s, 6),
                     centre_offset_hz=r(ex.freq_hz, 0), bandwidth_hz=r(ex.bandwidth_hz, 0),
                     snr_db=r(ex.snr_db, 1), n_cells=ex.n_cells,
                     row_extent_hz=r(ex.row_extent_hz, 0)),
        bandwidth_hz_quartiles=[r(q, 0) for q in np.percentile([b.bandwidth_hz for b in bursts], [25, 50, 75])],
        duration_s_quartiles=[r(q, 6) for q in np.percentile([b.duration_s for b in bursts], [25, 50, 75])],
    )


def run_tracker(det: BlockDetector, source: SimulatorSource, first, seconds: float):
    """Detection + tracking over the whole run. Returns blocks, all bursts, pairs, alerts, tracker."""
    tracker = Tracker()
    n = int(round(BLOCK_S * source.sample_rate_hz))
    blocks, bursts, pairs, alerts = [], [], [], []
    t, res = 0.0, first
    while t < seconds - 1e-9:
        if res is None:
            res = det.process(source.read(n), t)
        blocks.append(res)
        bursts += res.bursts
        steps = max(1, int(round(BLOCK_S / TRACKER_STEP_S)))
        for k in range(steps):
            lo, hi = t + k * BLOCK_S / steps, t + (k + 1) * BLOCK_S / steps
            batch = [TrackedBurst.from_burst(b) for b in res.bursts
                     if lo <= b.start_s < hi or (k == 0 and b.start_s < lo)]
            p, a = tracker.update(batch, now_s=hi)
            pairs += p
            alerts += a
        t += BLOCK_S
        res = None
    return blocks, bursts, pairs, alerts, tracker, t


def stage_features(bursts, tracker: Tracker) -> dict:
    bf = burst_features(bursts[0])
    biggest = max((c for c in tracker.active if c.state == CONFIRMED),
                  key=lambda c: c.n_bursts, default=None)
    seq = None
    if biggest is not None and len(biggest.bursts) >= 2:
        s = sequence_features(list(biggest.bursts))
        seq = dict(contact=biggest.id, n_bursts=s.n_bursts, hop_interval_s=r(s.hop_interval_s, 6),
                   dwell_s=r(s.dwell_s, 6), duty_cycle=r(s.duty_cycle, 3),
                   n_channels=s.n_channels, freq_span_hz=r(s.freq_span_hz, 0))
    return dict(
        what="measurements: per burst (duration, bandwidth, centre, SNR) and per contact sequence",
        burst=dict(duration_s=r(bf.duration_s, 6), bandwidth_hz=r(bf.bandwidth_hz, 0),
                   freq_offset_hz=r(bf.freq_hz, 0), snr_db=r(bf.snr_db, 1)),
        sequence_of_largest_confirmed_contact=seq,
    )


def stage_contacts(tracker: Tracker, alerts, now_s: float) -> tuple[dict, list[dict]]:
    snaps = tracker.snapshots(now_s, include_tentative=True)
    states = Counter(s["state"] for s in snaps)
    confirmed = [s for s in snaps if s["state"] == CONFIRMED]
    rows = []
    for s in sorted(confirmed, key=lambda s: -s["n_bursts"]):
        hp, rf = s["hop_profile"], s["rf"]
        rows.append(dict(
            id=s["id"], n_bursts=s["n_bursts"], waveform_type=s["waveform_type"],
            waveform_reason=s["waveform_reason"],
            first_heard_s=r(s["first_heard_s"], 4),
            median_bandwidth_hz=r(rf["median_bandwidth_hz"], 0), centre_offset_hz=r(rf["centre_hz"], 0),
            span_hz=r(rf["span_hz"], 0), snr_median_db=r(rf["snr_median_db"], 1),
            insufficient_evidence=hp["insufficient_evidence"],
            hop_interval_s=r(hp["hop_interval_s"], 6), jitter_s=r(hp["jitter_s"], 6),
            dwell_s=r(hp["dwell_s"], 6), duty_cycle=r(hp["duty_cycle"], 3),
            active_channels=hp["active_channels"], stability=r(hp["stability"], 3),
            confidence=r(hp["confidence"], 3)))
    out = dict(
        what="contacts built by the tracker from bursts only (no labels)",
        states=dict(states), confirmed=rows,
        alerts=[dict(t_s=r(a.t_s, 4), contact=a.contact_id, type=a.type, reason=a.reason)
                for a in alerts][:12],
        alerts_total=len(alerts), alert_types=dict(Counter(a.type for a in alerts)),
    )
    return out, confirmed


def stage_risk(confirmed: list[dict]) -> dict:
    out = []
    for s in sorted(confirmed, key=lambda s: -s["n_bursts"]):
        rk = risk_score(s)
        out.append(dict(id=s["id"], score=rk["score"],
                        terms={t["name"]: [t["value"], t["weight"], t["contribution"]] for t in rk["terms"]}))
    return dict(what="ops.risk.risk_score: weighted sum of named terms, [value, weight, points]",
                note="weights are ILLUSTRATIVE (ops/risk.py); swarm context needs the ops service, so it is 0 here",
                contacts=out)


def stage_classify(blocks, bursts, pairs, tracker: Tracker) -> dict:
    """Sim-trained classifier, offline. Skipped (with the reason) if the local model is absent."""
    if not MODEL_PATH.is_file():
        return dict(skipped=f"{MODEL_PATH.relative_to(ROOT)} not found: run python -m magnull.eval.openset")
    from magnull.eval.train_classifier import proba
    from magnull.ml.features import SpectrogramBlock, feature_vector
    from magnull.ml.openset import aggregate, predict_open

    raw = MODEL_PATH.read_bytes()
    chosen = pickle.loads(raw)       # local file written by this repo's own magnull.eval.openset
    rows = []
    for res in blocks:
        sb = SpectrogramBlock(res.times_s, res.freqs_hz, res.power_db, estimate_noise_floor(res.power_db))
        rows += [(b, sb) for b in res.bursts]
    X = np.stack([feature_vector(b, sb, bursts)[0] for b, sb in rows])
    # P8a rule (the one docs/results/p8_*.json report): top calibrated probability < tau -> unknown.
    p = chosen["calibrator"].transform(proba(chosen["model"], X, chosen["classes"]))
    labels = predict_open(p, chosen["classes"], chosen["tau"])
    owner = {(round(tb.start_s, 9), round(tb.freq_hz, 1)): tracker.resolve(cid) for tb, cid in pairs}
    contact = np.array([owner.get((round(b.start_s, 9), round(b.freq_hz, 1)), "") for b, _ in rows])
    per_contact = []
    for cid in sorted(set(contact) - {""}):
        c = tracker.find(cid)
        if c is None or c.state != CONFIRMED:
            continue
        idx = np.flatnonzero(contact == cid)
        post = aggregate(p[idx])
        per_contact.append(dict(id=cid, bursts=int(idx.size), top_class=chosen["classes"][int(post.argmax())],
                                aggregated_confidence=r(post.max(), 4)))
    return dict(
        what="sim-trained P8 model (offline evaluation only; the console never runs it on live RF)",
        model_file=str(MODEL_PATH.relative_to(ROOT)), model_sha256=hashlib.sha256(raw).hexdigest()[:16],
        classes=list(chosen["classes"]), rule="max_prob", tau=r(chosen["tau"], 4),
        bursts=int(len(labels)), burst_decisions=dict(Counter(labels.tolist())),
        burst_confidence_median=r(np.median(p.max(1)), 4), contacts=per_contact,
    )


def evaluation_step(source: SimulatorSource, tracker: Tracker, pairs, now_s: float) -> dict:
    """EVALUATION ONLY. The single place this script reads simulator truth (rule 1)."""
    from magnull.eval.match import Evaluator, association_scores
    ev = Evaluator(slack_hz=source.sample_rate_hz / 1024)
    ev.update(pairs, source.truth_bursts(0.0, now_s + BLOCK_S))
    ev.apply_merges(tracker.merged)
    snaps = [s for s in tracker.snapshots(now_s) if s["state"] == CONFIRMED]
    scores = association_scores(ev, [s["id"] for s in snaps])
    params = source.truth_params()
    matches = ev.matches(snaps, params)
    return dict(
        label="EVALUATION (simulator truth): not pipeline output",
        association=dict(purity=r(scores.get("purity"), 3), completeness=r(scores.get("completeness"), 3)),
        matches=[dict(contact=m["contact_id"], truth_emitter=m["truth_emitter_id"],
                      purity=r(m["purity"], 3), measured_hop_interval_s=r(m["measured_hop_interval_s"], 6),
                      true_hop_interval_s=r(m["true_hop_interval_s"], 6),
                      hop_interval_error=r(m["hop_interval_error"], 4),
                      measured_bandwidth_hz=r(m["measured_bandwidth_hz"], 0),
                      true_bandwidth_hz=r(m["true_bandwidth_hz"], 0)) for m in matches],
        true_emitters={k: dict(kind=v.get("kind"), hop_interval_s=r(v.get("hop_interval_s"), 6),
                               channels=len(v["channels_hz"]) if v.get("channels_hz") else None,
                               occupied_bandwidth_hz=r(v.get("occupied_bandwidth_hz"), 0))
                       for k, v in params.items()},
    )


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def trace(seconds: float = 0.3, seed: int = 0, classify: bool = True) -> dict:
    """Run the whole trace and return the result dict (stages in pipeline order)."""
    source = SimulatorSource(sample_rate_hz=FS, demo=demo_scene(seed=seed, sample_rate_hz=FS))
    det = BlockDetector(FS)
    iq0 = source.read(int(round(BLOCK_S * FS)))
    out = dict(scene=f"P5 demo scene, seed {seed} ({source.describe()}); ILLUSTRATIVE emitters",
               seconds=seconds)
    out["1_source"] = stage_source(iq0, FS)
    out["2_spectrum"] = stage_spectrum(iq0, FS)
    out["3_spectrogram"], first = stage_spectrogram(det, iq0)
    out["4_cfar"] = stage_cfar(det, first)
    blocks, bursts, pairs, alerts, tracker, now = run_tracker(det, source, first, seconds)
    out["5_bursts"] = stage_bursts(bursts)
    out["6_features"] = stage_features(bursts, tracker)
    out["7_contacts"], confirmed = stage_contacts(tracker, alerts, now)
    out["8_risk"] = stage_risk(confirmed)
    out["9_classify"] = (stage_classify(blocks, bursts, pairs, tracker) if classify
                         else dict(skipped="--no-classify"))
    out["10_evaluation"] = evaluation_step(source, tracker, pairs, now)
    out["arrays"] = stage_arrays(iq0, FS, det, first, bursts)
    out["command"] = "python -m scripts.walkthrough_trace"
    out["git_commit"] = git_commit()
    return out


def summary_lines(t: dict) -> list[str]:
    """A short human-readable printout of the trace."""
    c, b = t["4_cfar"], t["5_bursts"]
    lines = [t["scene"],
             f"1 source: {t['1_source']['samples_per_block']} {t['1_source']['dtype']} samples per "
             f"{BLOCK_S * 1e3:g} ms block at {FS / 1e6:g} MS/s",
             f"2 spectrum: bin {t['2_spectrum']['bin_width_hz']} Hz, peak {t['2_spectrum']['peak_db']} dB "
             f"at {t['2_spectrum']['peak_offset_hz']} Hz",
             f"3 spectrogram: {t['3_spectrogram']['rows']} rows x {t['3_spectrogram']['bins']} bins, "
             f"noise floor median {t['3_spectrogram']['noise_floor_median_db']} dB",
             f"4 cfar: {c['n_training_cells']} training cells, alpha {c['alpha']} ({c['alpha_db']} dB), "
             f"{c['detected_cell_share_first_block']:.2%} of cells detected",
             f"5 bursts: {b['total']} (median bandwidth {b['bandwidth_hz_quartiles'][1]} Hz)",
             f"7 contacts: {t['7_contacts']['states']}"]
    for row in t["7_contacts"]["confirmed"]:
        lines.append(f"    {row['id']} {row['waveform_type']}: {row['n_bursts']} bursts, "
                     f"hop {row['hop_interval_s']} s, {row['active_channels']} channels")
    lines.append("8 risk: " + ", ".join(f"{x['id']} {x['score']}" for x in t["8_risk"]["contacts"]))
    cl = t["9_classify"]
    lines.append("9 classify: " + (cl.get("skipped") or str(cl["burst_decisions"])))
    ev = t["10_evaluation"]
    lines.append(f"10 EVALUATION (truth): purity {ev['association']['purity']}, "
                 f"completeness {ev['association']['completeness']}")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seconds", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-classify", action="store_true", help="skip the optional sim-trained model step")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    t = trace(a.seconds, a.seed, classify=not a.no_classify)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(t, indent=2) + "\n", encoding="utf-8")
    print("\n".join(summary_lines(t)))
    print(f"saved {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
