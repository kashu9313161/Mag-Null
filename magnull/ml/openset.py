"""Open-set output: "unknown emitter" when a burst does not look like any known class.

A closed-set classifier always picks one of the classes it was trained on, even
for an emitter it has never seen. Two scores decide "unknown":

1. Confidence (the P8a baseline): the top calibrated probability. Weak on its
   own: a classifier can be very confident far away from all its training
   data, because it only learned where the class BOUNDARIES are.
2. Feature-space distance (`DistanceScorer`): how far the burst's measured
   features are from the nearest known class, as a Mahalanobis distance under a
   Gaussian model of each class. This asks "have I seen anything like this?"
   rather than "which side of the boundary is it on?".

Combined rule: unknown if confidence < tau_p OR surprise > tau_d. Both
thresholds are chosen on VALIDATION data only (`select_combined`) so that a
target share (default 95 %) of known-class validation bursts is accepted. When
evaluating leave-one-class-out, the validation data must not contain the
held-out class: `check_no_heldout` enforces that.
"""

import numpy as np
from scipy.stats import chi2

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


# ---------------------------------------------------------------- feature-space distance

class DistanceScorer:
    """Nearest-class Mahalanobis distance, reported as a "surprise" score.

    Features are standardised (training mean / std). For each class a mean and
    a shrunk covariance are fitted (shrinkage towards a scaled identity keeps
    the covariance invertible for small or degenerate classes). Context
    features are NaN when a burst has too few neighbours, so there are two
    regimes: "full" (handcrafted + context, when all context is present) and
    "hand" (handcrafted only).

    The squared distance d^2 to a class with `dim` features would follow a
    chi-square(dim) law if the class were Gaussian, so it is put on a common
    scale: surprise = -log10 P(chi2(dim) >= d^2). Surprise 3 reads "a known
    burst this far out would happen about 1 time in 1000". Real classes are not
    Gaussian, so the threshold is still chosen empirically on validation data;
    the conversion only puts both regimes on one scale. The score is the
    MINIMUM over classes: the distance to the nearest known class.
    """

    def __init__(self, hand_idx: list[int], context_idx: list[int], shrink: float = 0.1):
        self.hand_idx, self.context_idx, self.shrink = list(hand_idx), list(context_idx), shrink

    def _cols(self, regime: str) -> list[int]:
        return self.hand_idx + self.context_idx if regime == "full" else self.hand_idx

    def _standardise(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mu_) / self.sd_

    def fit(self, X: np.ndarray, y: np.ndarray, classes: list[str]) -> "DistanceScorer":
        X = np.asarray(X, dtype=float)
        with np.errstate(all="ignore"):
            self.mu_, self.sd_ = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
        self.mu_[~np.isfinite(self.mu_)] = 0.0
        self.sd_[~np.isfinite(self.sd_) | (self.sd_ < 1e-9)] = 1.0
        Z = self._standardise(X)
        self.models_: dict[str, list] = {"full": [], "hand": []}
        for regime in ("full", "hand"):
            cols = self._cols(regime)
            for c in classes:
                rows = Z[np.asarray(y) == c][:, cols]
                rows = rows[np.all(np.isfinite(rows), axis=1)]
                if len(rows) < 2:
                    continue
                d = len(cols)
                cov = np.atleast_2d(np.cov(rows, rowvar=False))
                cov = (1 - self.shrink) * cov + self.shrink * (np.trace(cov) / d) * np.eye(d)
                self.models_[regime].append((c, rows.mean(0), np.linalg.inv(cov + 1e-6 * np.eye(d))))
        if not self.models_["hand"]:
            raise ValueError("no class has enough rows to fit a distance model")
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Surprise of each row's distance to the nearest known class (higher = stranger)."""
        Z = self._standardise(X)
        hand = Z[:, self.hand_idx]
        Z[:, self.hand_idx] = np.where(np.isfinite(hand), hand, 0.0)   # impute the training mean
        full_ok = np.all(np.isfinite(Z[:, self.context_idx]), axis=1) & bool(self.models_["full"])
        out = np.empty(len(Z))
        for regime, mask in (("full", full_ok), ("hand", ~full_ok)):
            rows = np.flatnonzero(mask)
            if rows.size == 0:
                continue
            cols = self._cols(regime)
            z = Z[np.ix_(rows, cols)]
            d2 = np.min([np.einsum("ij,jk,ik->i", z - mu, inv, z - mu)
                         for _, mu, inv in self.models_[regime]], axis=0)
            out[rows] = -chi2.logsf(d2, len(cols)) / np.log(10)
        return out


def make_scorer() -> DistanceScorer:
    """The scorer on the P8 feature vector. `context_window_s` is left out: it
    records WHICH window was used (0.1 s or 1 s), not a property of the signal."""
    from magnull.ml.features import CONTEXT, FEATURE_NAMES, HANDCRAFTED
    return DistanceScorer([FEATURE_NAMES.index(n) for n in HANDCRAFTED],
                          [FEATURE_NAMES.index(n) for n in CONTEXT if n != "context_window_s"])


def select_combined(conf: np.ndarray, surprise: np.ndarray, keep: float = 0.95,
                    p_share: float = 0.5) -> tuple[float, float]:
    """(tau_p, tau_d) so that `keep` of known validation bursts pass BOTH tests.

    The rejection budget (1 - keep) is split by a fixed rule: the confidence
    threshold takes `p_share` of it, then the surprise threshold is set so the
    total acceptance on these validation bursts is `keep`. No unknown data
    exists at validation time, so the split is not tuned."""
    conf, surprise = np.asarray(conf, float), np.asarray(surprise, float)
    if conf.size == 0:
        raise ValueError("no known-class validation scores to choose thresholds from")
    tau_p = float(np.quantile(conf, (1.0 - keep) * p_share))
    passed = surprise[conf >= tau_p]
    if passed.size == 0:
        return tau_p, float("inf")
    want = min(1.0, keep * conf.size / passed.size)
    return tau_p, float(np.quantile(passed, want))


def predict_open_combined(probs: np.ndarray, classes: list[str], surprise: np.ndarray,
                          tau_p: float, tau_d: float) -> np.ndarray:
    """Class name per row, or UNKNOWN if confidence < tau_p or surprise > tau_d."""
    out = np.array(classes, dtype=object)[probs.argmax(1)]
    out[(probs.max(1) < tau_p) | (np.asarray(surprise) > tau_d)] = UNKNOWN
    return out.astype(str)


def aggregate(probs: np.ndarray) -> np.ndarray:
    """A contact's posterior from its bursts: summed log-probabilities, renormalised."""
    logp = np.log(np.clip(probs, 1e-9, 1.0)).sum(0)
    post = np.exp(logp - logp.max())
    return post / post.sum()


def contact_decision(probs: np.ndarray, classes: list[str], tau_p: float,
                     surprise: np.ndarray | None = None, tau_d: float = float("inf")
                     ) -> tuple[str, float, float]:
    """(assigned class or UNKNOWN, aggregated confidence, median surprise) for one contact.

    Without `surprise` this is the P8a baseline (aggregated confidence only).
    With many bursts the aggregated posterior is close to 1 for SOME class even
    for a stranger, so confidence alone rarely rejects a contact; the median
    surprise of its bursts is the test that matters at contact level."""
    post = aggregate(probs)
    conf = float(post.max())
    med = float(np.median(surprise)) if surprise is not None else float("nan")
    ok = conf >= tau_p and (surprise is None or med <= tau_d)
    return (classes[int(post.argmax())] if ok else UNKNOWN), conf, med
