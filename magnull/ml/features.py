"""Per-burst features for classification, from MEASURED data only.

Inputs are what the detector produced: a `Burst` (dsp.detect), the block's
spectrogram (power in dB, row times, bin frequencies, per-bin noise floor) and
the other detected bursts nearby. No labels, no simulator state.

Three groups:
  * handcrafted: the burst's own measurements (log bandwidth, log duration,
    SNR, instantaneous-extent ratio) plus two shape statistics of its
    spectrogram patch (spectral flatness and kurtosis of the mean spectrum).
  * context: hop statistics from NEIGHBOURING DETECTIONS of similar shape
    (median start-to-start gap, its relative jitter, duty cycle, number of
    distinct channels, frequency span). Two windows: +/- 0.1 s first; if that
    holds fewer than 3 similar detections, +/- 1.0 s, so slow emitters (hop
    intervals of hundreds of ms) also get statistics. `context_window_s` records
    which window was used (0.1, 1.0, or NaN). Only when BOTH windows hold fewer
    than 3 similar detections are the context features NaN (gradient-boosted
    trees handle missing values natively). The long window needs the caller to
    pass detections spanning about +/- 1 s, i.e. across block boundaries.
  * patch: a fixed-size spectrogram patch around the CFAR box, in dB above the
    per-bin noise floor, for the CNN.

Units are Hz and seconds internally; logs are natural logs of those units.
"""

from dataclasses import dataclass

import numpy as np

from magnull.dsp.detect import Burst
from magnull.dsp.features import count_channels

PATCH_SHAPE = (32, 64)          # (time rows, frequency bins) after resampling
PATCH_PAD = 0.5                 # box padded by this fraction of its size on each side
PATCH_CLIP_DB = (-10.0, 40.0)   # dB above noise, clipped so one strong burst cannot dominate
CONTEXT_WINDOWS_S = (0.1, 1.0)  # tried in order: neighbours within +/- this of the burst start
SHAPE_TOL = 0.3                 # "similar shape": bandwidth and duration within 30 %
MIN_NEIGHBOURS = 3              # fewer similar neighbours than this -> context is NaN

HANDCRAFTED = ("log_bandwidth", "log_duration", "snr_db", "extent_ratio",
               "spectral_flatness", "spectral_kurtosis")
CONTEXT = ("log_hop_interval", "hop_jitter", "duty_cycle", "n_channels", "log_freq_span",
           "context_window_s")
FEATURE_NAMES = HANDCRAFTED + CONTEXT


@dataclass(frozen=True)
class SpectrogramBlock:
    """One block's spectrogram as the detector saw it (measured, no truth)."""
    times_s: np.ndarray        # row centre times (stream time)
    freqs_hz: np.ndarray       # bin centre frequencies (offset from tuning)
    power_db: np.ndarray       # (rows, bins)
    noise_db: np.ndarray       # (bins,) per-bin noise floor, dB


def _axis_resample(x: np.ndarray, lo: float, hi: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample positions and fractional indices for n points spanning [lo, hi] on axis x."""
    pos = np.linspace(lo, hi, n)
    return pos, np.interp(pos, x, np.arange(len(x)))


def spectrogram_patch(block: SpectrogramBlock, burst: Burst,
                      shape: tuple[int, int] = PATCH_SHAPE, pad: float = PATCH_PAD) -> np.ndarray:
    """Fixed-size patch around the burst's CFAR box, dB above the noise floor.

    The box is [start, end] x [low, high] padded by `pad` of its size on each
    side, then bilinearly resampled to `shape`. Outside the block it is clamped
    to the block edge. Values are clipped to PATCH_CLIP_DB.
    """
    rows, cols = shape
    dt = max(burst.end_s - burst.start_s, 1e-9)
    lo_f = min(burst.low_hz, burst.freq_hz - burst.bandwidth_hz / 2)
    hi_f = max(burst.high_hz, burst.freq_hz + burst.bandwidth_hz / 2)
    df = max(hi_f - lo_f, abs(block.freqs_hz[1] - block.freqs_hz[0]))
    _, ri = _axis_resample(block.times_s, burst.start_s - pad * dt, burst.end_s + pad * dt, rows)
    _, ci = _axis_resample(block.freqs_hz, lo_f - pad * df, hi_f + pad * df, cols)
    rel = block.power_db - block.noise_db[None, :]
    r0 = np.clip(np.floor(ri).astype(int), 0, rel.shape[0] - 1)
    c0 = np.clip(np.floor(ci).astype(int), 0, rel.shape[1] - 1)
    r1, c1 = np.minimum(r0 + 1, rel.shape[0] - 1), np.minimum(c0 + 1, rel.shape[1] - 1)
    wr, wc = (ri - r0)[:, None], (ci - c0)[None, :]
    patch = ((1 - wr) * (1 - wc) * rel[np.ix_(r0, c0)] + (1 - wr) * wc * rel[np.ix_(r0, c1)]
             + wr * (1 - wc) * rel[np.ix_(r1, c0)] + wr * wc * rel[np.ix_(r1, c1)])
    patch = np.nan_to_num(patch, nan=0.0, posinf=PATCH_CLIP_DB[1], neginf=PATCH_CLIP_DB[0])
    return np.clip(patch, *PATCH_CLIP_DB).astype(np.float32)


def spectral_shape(patch_db: np.ndarray) -> tuple[float, float]:
    """(flatness, kurtosis) of the patch's mean spectrum in linear power.

    Flatness = geometric / arithmetic mean: near 1 for noise-like or flat-topped
    spectra, near 0 for a few strong lines. Kurtosis (excess, of the spectrum
    treated as a distribution over frequency) is high for peaky spectra.
    """
    spec = np.mean(10 ** (patch_db / 10), axis=0)
    spec = np.maximum(spec, 1e-12)
    flatness = float(np.exp(np.mean(np.log(spec))) / np.mean(spec))
    w = spec / spec.sum()
    x = np.arange(len(spec), dtype=float)
    mu = np.sum(w * x)
    var = np.sum(w * (x - mu) ** 2)
    kurt = float(np.sum(w * (x - mu) ** 4) / max(var, 1e-12) ** 2 - 3.0)
    return flatness, kurt


def handcrafted(burst: Burst, patch_db: np.ndarray) -> dict[str, float]:
    flat, kurt = spectral_shape(patch_db)
    return dict(
        log_bandwidth=float(np.log(max(burst.bandwidth_hz, 1.0))),
        log_duration=float(np.log(max(burst.duration_s, 1e-7))),
        snr_db=float(burst.snr_db),
        extent_ratio=float(burst.row_extent_hz / max(burst.bandwidth_hz, 1.0)),
        spectral_flatness=flat,
        spectral_kurtosis=kurt,
    )


def similar(a: Burst, b: Burst, tol: float = SHAPE_TOL) -> bool:
    """Same shape within `tol` in both bandwidth and duration (relative)."""
    return (abs(np.log(max(b.bandwidth_hz, 1.0) / max(a.bandwidth_hz, 1.0))) <= np.log1p(tol)
            and abs(np.log(max(b.duration_s, 1e-7) / max(a.duration_s, 1e-7))) <= np.log1p(tol))


def context(burst: Burst, detections: list[Burst],
            windows_s: tuple[float, ...] = CONTEXT_WINDOWS_S,
            min_neighbours: int = MIN_NEIGHBOURS) -> dict[str, float]:
    """Hop statistics from detected bursts of similar shape near this one in time,
    using the first window in `windows_s` that holds enough of them.

    Uses only detections (the burst itself included). All context features are
    NaN when no window holds `min_neighbours` similar bursts.
    """
    for w in windows_s:
        out = _context_at(burst, detections, w, min_neighbours)
        if not np.isnan(out["log_hop_interval"]):
            return {**out, "context_window_s": float(w)}
    return dict.fromkeys(CONTEXT, float("nan"))


def _context_at(burst: Burst, detections: list[Burst], window_s: float,
                min_neighbours: int) -> dict[str, float]:
    near = [b for b in detections if abs(b.start_s - burst.start_s) <= window_s and similar(burst, b)]
    if burst not in near:
        near.append(burst)
    nan = dict.fromkeys(CONTEXT[:-1], float("nan"))
    if len(near) < min_neighbours:
        return nan
    near.sort(key=lambda b: b.start_s)
    starts = np.array([b.start_s for b in near])
    gaps = np.diff(starts)
    gaps = gaps[gaps > 0]
    if gaps.size == 0:
        return nan
    hop = float(np.median(gaps))
    span_t = starts[-1] - starts[0] + near[-1].duration_s
    freqs = np.array([b.freq_hz for b in near])
    tol = 0.5 * float(np.median([b.bandwidth_hz for b in near]))
    return dict(
        log_hop_interval=float(np.log(max(hop, 1e-7))),
        hop_jitter=float(np.std(gaps) / max(hop, 1e-12)),
        duty_cycle=float(min(1.0, sum(b.duration_s for b in near) / max(span_t, 1e-12))),
        n_channels=float(count_channels(freqs, tol)),
        log_freq_span=float(np.log1p(max(freqs.max() - freqs.min(), 0.0))),
    )


def feature_vector(burst: Burst, block: SpectrogramBlock,
                   detections: list[Burst]) -> tuple[np.ndarray, np.ndarray]:
    """(features in FEATURE_NAMES order as float32, spectrogram patch)."""
    patch = spectrogram_patch(block, burst)
    f = {**handcrafted(burst, patch), **context(burst, detections)}
    return np.array([f[k] for k in FEATURE_NAMES], dtype=np.float32), patch
