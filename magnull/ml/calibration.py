"""Probability calibration and its metrics.

A model is calibrated when, among predictions made with confidence p, a
fraction p is correct. Tree ensembles and CNNs are usually over- or
under-confident, so their scores are corrected on held-out VALIDATION sessions
(never the test fold; see ml.splits.group_holdout) and the effect is reported.

Metrics:
  * ECE (expected calibration error, top-label): bin predictions by their
    top-class confidence (15 equal-width bins), and average |accuracy -
    confidence| over bins weighted by bin size. 0 = perfectly calibrated.
  * Brier score (multiclass): mean over samples of sum_k (p_k - y_k)^2 with y
    one-hot. Rewards both calibration and sharpness; 0 = perfect, lower is better.

Calibrators:
  * Temperature scaling (Guo et al. 2017): divide logits by one scalar T > 0
    fitted by minimising validation negative log-likelihood. Keeps the ranking
    of classes, so accuracy is unchanged. For models that output logits (CNN).
  * Isotonic regression, one-vs-rest: for each class a monotone non-decreasing
    map from score to probability, fitted with pool-adjacent-violators, then
    rows renormalised to sum to 1. For models that output probabilities (trees).
"""

import numpy as np
from scipy.optimize import minimize_scalar


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Top-label expected calibration error."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    """Multiclass Brier score: mean_i sum_k (p_ik - 1[y_i = k])^2."""
    onehot = np.eye(probs.shape[1])[y]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


# ---------------------------------------------------------------- temperature scaling

def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """T minimising the negative log-likelihood of softmax(logits / T) on (logits, y)."""
    def nll(log_t: float) -> float:
        p = softmax(logits / np.exp(log_t))
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))
    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def apply_temperature(logits: np.ndarray, t: float) -> np.ndarray:
    return softmax(logits / t)


# ---------------------------------------------------------------- isotonic (one-vs-rest)

def _pav(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool-adjacent-violators: monotone non-decreasing fit of y on sorted x.
    Returns (knot x, knot value) for np.interp."""
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order].astype(float)
    vals, wts, lo = [], [], []
    for i, v in enumerate(ys):
        vals.append(v); wts.append(1.0); lo.append(i)
        while len(vals) > 1 and vals[-2] > vals[-1]:          # violation: pool the two blocks
            w = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            vals[-2:], wts[-2:], lo[-2:] = [v], [w], [lo[-2]]
    knots_x, knots_y = [], []
    for k, start in enumerate(lo):
        end = lo[k + 1] - 1 if k + 1 < len(lo) else len(xs) - 1
        knots_x += [xs[start], xs[end]]
        knots_y += [vals[k], vals[k]]
    return np.array(knots_x), np.array(knots_y)


class IsotonicCalibrator:
    """One-vs-rest isotonic maps fitted on validation probabilities."""

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        self.maps = [_pav(probs[:, k], (y == k).astype(float)) for k in range(probs.shape[1])]
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        out = np.column_stack([np.interp(probs[:, k], kx, ky) for k, (kx, ky) in enumerate(self.maps)])
        out = np.maximum(out, 1e-6)                    # a class never seen at a score keeps a sliver
        return out / out.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- sigmoid (Platt, one-vs-rest)

class SigmoidCalibrator:
    """Platt scaling per class on the logit of the model's probability:
    p_k' = sigmoid(a_k * logit(p_k) + b_k), fitted by log-loss, rows renormalised."""

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "SigmoidCalibrator":
        from scipy.optimize import minimize
        z = np.log(np.clip(probs, 1e-6, 1 - 1e-6) / np.clip(1 - probs, 1e-6, 1))
        self.ab = []
        for k in range(probs.shape[1]):
            t = (y == k).astype(float)

            def loss(ab, zk=z[:, k], t=t):
                q = 1 / (1 + np.exp(-(ab[0] * zk + ab[1])))
                q = np.clip(q, 1e-9, 1 - 1e-9)
                return -np.mean(t * np.log(q) + (1 - t) * np.log(1 - q))
            self.ab.append(minimize(loss, x0=[1.0, 0.0], method="L-BFGS-B").x)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        z = np.log(np.clip(probs, 1e-6, 1 - 1e-6) / np.clip(1 - probs, 1e-6, 1))
        out = np.column_stack([1 / (1 + np.exp(-(a * z[:, k] + b))) for k, (a, b) in enumerate(self.ab)])
        return out / out.sum(axis=1, keepdims=True)


class TemperatureCalibrator:
    """Temperature scaling applied to log-probabilities (for models that output
    probabilities): softmax(log p / T), T fitted by validation NLL."""

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "TemperatureCalibrator":
        self.t = fit_temperature(np.log(np.clip(probs, 1e-9, 1.0)), y)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        return apply_temperature(np.log(np.clip(probs, 1e-9, 1.0)), self.t)


class IdentityCalibrator:
    def fit(self, probs, y):
        return self

    def transform(self, probs):
        return probs


CALIBRATORS = {"none": IdentityCalibrator, "temperature": TemperatureCalibrator,
               "sigmoid": SigmoidCalibrator, "isotonic": IsotonicCalibrator}
