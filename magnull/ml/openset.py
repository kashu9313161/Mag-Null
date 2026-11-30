"""Open-set output: "unknown emitter" when the classifier is not confident enough.

A closed-set classifier always picks one of the classes it was trained on, even
for an emitter it has never seen. Here a burst (or contact) is accepted only if
its top calibrated probability reaches a threshold tau; otherwise it is
"unknown".

tau is chosen on VALIDATION data only, as the confidence level that keeps a
target share (default 95 %) of known-class validation bursts. When evaluating
leave-one-class-out, the validation data used to choose tau must not contain
the held-out class: `check_no_heldout` enforces that.
"""

import numpy as np

UNKNOWN = "unknown"


class HeldOutLeak(AssertionError):
    """The held-out ('unknown') class appeared in the data used to choose tau."""


def check_no_heldout(labels: np.ndarray, heldout: str) -> None:
    if np.any(np.asarray(labels) == heldout):
        raise HeldOutLeak(f"held-out class {heldout!r} is in the tau-selection data")


def select_tau(conf_known: np.ndarray, keep: float = 0.95) -> float:
    """Confidence threshold that accepts `keep` of known-class validation bursts."""
    conf_known = np.asarray(conf_known, dtype=float)
    if conf_known.size == 0:
        raise ValueError("no known-class validation confidences to choose tau from")
    return float(np.quantile(conf_known, 1.0 - keep))


def predict_open(probs: np.ndarray, classes: list[str], tau: float) -> np.ndarray:
    """Class name per row, or UNKNOWN where the top probability is below tau."""
    out = np.array(classes, dtype=object)[probs.argmax(1)]
    out[probs.max(1) < tau] = UNKNOWN
    return out.astype(str)


def auroc(score_pos: np.ndarray, score_neg: np.ndarray) -> float:
    """P(a random positive scores higher than a random negative), ties count 1/2
    (Mann-Whitney U / (n_pos * n_neg)). Used with known = positive, unknown =
    negative, score = top probability."""
    pos, neg = np.asarray(score_pos, float), np.asarray(score_neg, float)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):                        # average ranks over ties
        m = allv == v
        ranks[m] = ranks[m].mean()
    u = ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2
    return float(u / (len(pos) * len(neg)))
