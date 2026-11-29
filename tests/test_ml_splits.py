"""P8 grouped splits: no session ever appears in both train and test."""

import numpy as np
import pytest

from magnull.ml.splits import LeakError, check_disjoint, group_holdout, group_kfold


@pytest.fixture
def groups():
    rng = np.random.default_rng(0)
    return np.repeat([f"S{i:02d}" for i in range(23)], rng.integers(5, 60, 23))


def test_no_session_in_both_train_and_test(groups):
    for train, test in group_kfold(groups, n_splits=5):
        assert not set(groups[train]) & set(groups[test])
        assert len(train) + len(test) == len(groups)


def test_every_sample_is_tested_exactly_once(groups):
    tested = np.concatenate([test for _, test in group_kfold(groups, 5)])
    assert sorted(tested) == list(range(len(groups)))


def test_folds_are_balanced_and_deterministic(groups):
    sizes = [len(t) for _, t in group_kfold(groups, 5, seed=3)]
    assert max(sizes) < 1.5 * min(sizes)
    a = group_kfold(groups, 5, seed=3)
    b = group_kfold(groups, 5, seed=3)
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))


def test_holdout_inside_a_training_fold_is_also_grouped(groups):
    train, test = group_kfold(groups, 5)[0]
    fit, val = group_holdout(groups, train, frac=0.25)
    assert not set(groups[fit]) & set(groups[val])
    assert not set(groups[val]) & set(groups[test])       # validation never touches test
    assert sorted(np.concatenate([fit, val])) == sorted(train)


def test_check_disjoint_catches_a_random_frame_split(groups):
    idx = np.random.default_rng(1).permutation(len(groups))
    with pytest.raises(LeakError):
        check_disjoint(groups, idx[: len(idx) // 2], idx[len(idx) // 2:])


def test_too_few_sessions_is_an_error():
    with pytest.raises(ValueError):
        group_kfold(np.array(["a", "a", "b"]), n_splits=5)
