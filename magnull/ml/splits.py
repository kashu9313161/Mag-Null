"""Grouped train/test splits (CLAUDE.md rule 4).

Bursts cut from the same session (simulator scene / recording file) share the
session's emitter parameters, channel, noise and interference. Splitting them
at random would put near-copies of a test burst into training and inflate the
scores. So every split here is by GROUP: a session is wholly in train or wholly
in test, never both. `check_disjoint` enforces that and is called on every
split this module returns.

Implemented directly (a few lines, no scikit-learn needed): groups are shuffled
with a fixed seed, then assigned largest-first to the fold that currently holds
the fewest samples, which keeps fold sizes balanced like sklearn's GroupKFold.
"""

import numpy as np


class LeakError(AssertionError):
    """A group (session) appears on both sides of a split."""


def check_disjoint(groups: np.ndarray, a_idx: np.ndarray, b_idx: np.ndarray) -> None:
    """Raise LeakError if any group has samples in both index sets."""
    shared = set(np.asarray(groups)[a_idx]) & set(np.asarray(groups)[b_idx])
    if shared:
        raise LeakError(f"sessions in both splits: {sorted(shared)[:5]}")


def group_kfold(groups: np.ndarray, n_splits: int = 5,
                seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """[(train_idx, test_idx), ...], one per fold, grouped by `groups`."""
    groups = np.asarray(groups)
    uniq, counts = np.unique(groups, return_counts=True)
    if len(uniq) < n_splits:
        raise ValueError(f"need at least {n_splits} groups, got {len(uniq)}")
    order = np.random.default_rng(seed).permutation(len(uniq))
    order = order[np.argsort(-counts[order], kind="stable")]       # largest first, ties shuffled
    fold_of, load = {}, np.zeros(n_splits)
    for g in order:
        k = int(np.argmin(load))
        fold_of[uniq[g]] = k
        load[k] += counts[g]
    fold = np.array([fold_of[g] for g in groups])
    out = []
    for k in range(n_splits):
        test = np.flatnonzero(fold == k)
        train = np.flatnonzero(fold != k)
        check_disjoint(groups, train, test)
        out.append((train, test))
    return out


def group_holdout(groups: np.ndarray, idx: np.ndarray, frac: float = 0.25,
                  seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Split `idx` (e.g. a training fold) into (fit, validation) by group.

    Used for anything tuned on data the test fold must not see: calibration and
    the open-set threshold are fitted on the validation part only.
    """
    groups = np.asarray(groups)
    uniq = np.unique(groups[idx])
    if len(uniq) < 2:
        raise ValueError("need at least 2 groups to hold some out")
    n_val = max(1, int(round(frac * len(uniq))))
    val_groups = set(np.random.default_rng(seed).permutation(uniq)[:n_val])
    is_val = np.array([g in val_groups for g in groups[idx]])
    fit, val = idx[~is_val], idx[is_val]
    check_disjoint(groups, fit, val)
    return fit, val
