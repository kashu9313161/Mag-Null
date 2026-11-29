"""P8 feature extraction: built from detections and the spectrogram only."""

import numpy as np
import pytest

from magnull.dsp.blocks import BlockDetector
from magnull.dsp.detect import Burst
from magnull.dsp.spectrogram import estimate_noise_floor
from magnull.ml.features import (CONTEXT, FEATURE_NAMES, PATCH_SHAPE, SpectrogramBlock, context,
                                 feature_vector, handcrafted, spectral_shape, spectrogram_patch)
from magnull.sources.simulator import hopping_signal


def burst(t, f=0.0, bw=500e3, dur=4e-3, snr=15.0, extent=None):
    return Burst(t, t + dur, f, bw, f - bw / 2, f + bw / 2, -40.0, snr, 100,
                 extent if extent is not None else bw)


def synthetic_block(rows=200, bins=256, box=(80, 120, 100, 140), level_db=20.0):
    times = np.arange(rows) * 1e-4
    freqs = (np.arange(bins) - bins / 2) * 1e4
    p = np.zeros((rows, bins))
    r0, r1, c0, c1 = box
    p[r0:r1, c0:c1] = level_db
    return SpectrogramBlock(times, freqs, p, np.zeros(bins)), times, freqs


def test_patch_has_fixed_shape_and_is_centred_on_the_burst():
    block, t, f = synthetic_block()
    b = Burst(t[80], t[119], (f[100] + f[139]) / 2, f[139] - f[100], f[100], f[139], -10, 20, 1600, 4e5)
    patch = spectrogram_patch(block, b)
    assert patch.shape == PATCH_SHAPE and patch.dtype == np.float32
    rows, cols = PATCH_SHAPE
    assert patch[rows // 2, cols // 2] == pytest.approx(20.0, abs=1e-3)   # burst in the middle
    assert patch[0, 0] == pytest.approx(0.0, abs=1e-3)                    # padding = background


def test_patch_is_relative_to_the_noise_floor_and_clipped():
    block, t, f = synthetic_block(level_db=80.0)
    shifted = SpectrogramBlock(block.times_s, block.freqs_hz, block.power_db + 30, block.noise_db + 30)
    b = Burst(t[80], t[119], f[120], 4e5, f[100], f[139], 0, 20, 10, 4e5)
    a, c = spectrogram_patch(block, b), spectrogram_patch(shifted, b)
    np.testing.assert_allclose(a, c)              # same burst on a higher floor: same patch
    assert a.max() == 40.0                        # clipped


def test_spectral_shape_separates_flat_from_peaky():
    flat_f, flat_k = spectral_shape(np.zeros((8, 64)))
    tone = np.full((8, 64), -10.0)
    tone[:, 32] = 30.0
    tone_f, tone_k = spectral_shape(tone)
    assert flat_f == pytest.approx(1.0) and tone_f < 0.2
    assert tone_k > flat_k


def test_handcrafted_uses_the_burst_measurements():
    b = burst(0.0, bw=500e3, dur=4e-3, snr=12.0, extent=50e3)
    h = handcrafted(b, np.zeros(PATCH_SHAPE, np.float32))
    assert h["log_bandwidth"] == pytest.approx(np.log(500e3))
    assert h["log_duration"] == pytest.approx(np.log(4e-3))
    assert h["snr_db"] == 12.0 and h["extent_ratio"] == pytest.approx(0.1)   # swept-like


def test_context_measures_hop_interval_duty_and_channels_from_detections():
    dets = [burst(k * 5e-3, f=[-2e6, 0.0, 3e6][k % 3]) for k in range(12)]
    c = context(dets[6], dets)
    assert np.exp(c["log_hop_interval"]) == pytest.approx(5e-3, rel=1e-6)
    assert c["hop_jitter"] == pytest.approx(0.0, abs=1e-9)
    assert c["duty_cycle"] == pytest.approx(0.8, rel=0.05)      # 4 ms on per 5 ms
    assert c["n_channels"] == 3
    assert c["context_window_s"] == 0.1


def test_slow_emitter_gets_context_from_the_long_window():
    dets = [burst(k * 0.3, f=[-2e6, 3e6][k % 2], dur=10e-3) for k in range(6)]   # 300 ms hops
    c = context(dets[2], dets)
    assert c["context_window_s"] == 1.0
    assert np.exp(c["log_hop_interval"]) == pytest.approx(0.3, rel=1e-6)


def test_context_ignores_dissimilar_bursts_and_reports_nan_when_alone():
    me = burst(0.0)
    others = [burst(k * 5e-3, bw=5e6, dur=0.2e-3) for k in range(1, 10)]   # different shape
    c = context(me, [me] + others)
    assert all(np.isnan(c[k]) for k in CONTEXT)


def test_end_to_end_features_from_a_detected_hopper_are_finite():
    fs = 20e6
    iq, _truth = hopping_signal(fs, 0.06, 5e-3, np.linspace(-8e6, 8e6, 8), snr_db=20, seed=1)
    det = BlockDetector(fs)
    res = det.process(iq, 0.0)
    block = SpectrogramBlock(res.times_s, res.freqs_hz, res.power_db,
                             estimate_noise_floor(res.power_db))
    assert len(res.bursts) >= 5
    for b in res.bursts:
        x, patch = feature_vector(b, block, res.bursts)
        assert x.shape == (len(FEATURE_NAMES),) and patch.shape == PATCH_SHAPE
        assert np.all(np.isfinite(x[:6]))                       # handcrafted always defined
    assert len(FEATURE_NAMES) == 12
    x, _ = feature_vector(res.bursts[4], block, res.bursts)
    assert np.exp(x[FEATURE_NAMES.index("log_hop_interval")]) == pytest.approx(5e-3, rel=0.05)
