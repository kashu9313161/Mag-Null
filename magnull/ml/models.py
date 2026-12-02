"""Classifiers for P8 (no truth here: they only ever see feature arrays).

* Gradient-boosted trees (scikit-learn HistGradientBoostingClassifier) on the
  handcrafted + context features. Missing context (NaN) is handled natively.
  Classes are weighted inversely to their frequency ("balanced") so the rare
  clutter class is not ignored.
* Rule baseline: the console's existing rule-based `waveform_type`
  (tracking/profile.py), applied per burst to the same measured features with
  the same thresholds, so ML is always compared against "what we already had".
  The rules cannot tell fast from slow hoppers, so they are scored on the
  coarse task (hopper / wideband OFDM / swept interferer).
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from magnull.ml.features import FEATURE_NAMES
from magnull.tracking.profile import MIN_HOP_CHANNELS, SWEPT_EXTENT_RATIO, WIDEBAND_HZ

# Coarse groups the rule baseline can produce, and the fine classes behind them.
COARSE = {"fhss_fast": "hopper", "fhss_slow": "hopper", "ofdm_video": "wideband",
          "oven": "swept", "fixed_carrier": "other", "pulsed_carrier": "other", "clutter": "other"}


def make_gbt(seed: int = 0, balanced: bool = False) -> HistGradientBoostingClassifier:
    """The baseline. Hyper-parameters are fixed (not tuned on any test data):
    300 boosting rounds, learning rate 0.1, early stopping on an internal 10 %
    validation slice of the training data. `balanced` weights classes inversely
    to their frequency (compared against unweighted on CV; weighting skews the
    raw probabilities, which calibration then has to undo)."""
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                          class_weight="balanced" if balanced else None,
                                          early_stopping=True, validation_fraction=0.1,
                                          random_state=seed)


def rule_baseline(X: np.ndarray) -> np.ndarray:
    """Per-burst coarse class from the existing waveform_type rules:
    swept (extent ratio < 0.15) -> wideband (bandwidth >= 2 MHz) -> hopper
    (>= 3 channels among similar neighbours) -> other."""
    col = {n: i for i, n in enumerate(FEATURE_NAMES)}
    bw = np.exp(X[:, col["log_bandwidth"]])
    ratio = X[:, col["extent_ratio"]]
    ch = X[:, col["n_channels"]]
    out = np.full(len(X), "other", dtype=object)
    hopper = np.nan_to_num(ch, nan=0) >= MIN_HOP_CHANNELS
    out[hopper] = "hopper"
    out[bw >= WIDEBAND_HZ] = "wideband"
    out[ratio < SWEPT_EXTENT_RATIO] = "swept"           # first rule wins, so applied last
    return out.astype(str)
