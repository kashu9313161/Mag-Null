"""P8 CNN: skipped when torch (the [cnn] extra) is not installed."""

import numpy as np
import pytest

from magnull.ml import cnn

torch = pytest.importorskip("torch")


def stripes(n, seed):
    """Class 0: a horizontal band (long, narrow burst); class 1: a vertical band."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 2, (n, 32, 64)).astype(np.float32)
    y = rng.integers(0, 2, n)
    for i in range(n):
        if y[i] == 0:
            r = rng.integers(8, 24)
            x[i, r - 2:r + 2, :] += 20
        else:
            c = rng.integers(16, 48)
            x[i, :, c - 3:c + 3] += 20
    return x, y


def test_network_shape_and_size():
    net = cnn.build_net(4)
    out = net(torch.zeros(5, 1, 32, 64))
    assert tuple(out.shape) == (5, 4)
    assert sum(p.numel() for p in net.parameters()) < 50_000


def test_learns_a_separable_toy_problem_and_is_repeatable():
    x, y = stripes(400, 0)
    xv, yv = stripes(100, 1)
    xt, yt = stripes(200, 2)
    m = cnn.PatchCNN(2, seed=0, max_epochs=8).fit(x, y, xv, yv)
    acc = np.mean(m.predict_logits(xt).argmax(1) == yt)
    assert acc > 0.95 and 1 <= m.epochs_run <= 8
    m2 = cnn.PatchCNN(2, seed=0, max_epochs=8).fit(x, y, xv, yv)
    np.testing.assert_allclose(m.predict_logits(xt[:10]), m2.predict_logits(xt[:10]), atol=1e-5)


def test_available_reports_torch():
    assert cnn.available()


def test_cnn_runs_on_the_same_grouped_folds(tmp_path):
    from magnull.eval.datasets import DatasetConfig, build
    from magnull.eval.train_classifier import evaluate
    cfg = DatasetConfig(name="tiny_cnn", single_per_family=3, multi_per_family=2,
                        test_fraction=0.34, duration_s=0.15, max_bursts_per_label=25)
    path, _ = build(cfg, tmp_path, quiet=True)
    res = evaluate(path, n_folds=3, with_cnn=True)
    assert "test" not in res                                   # CV only
    c = res["cnn"]["cv"]
    assert c["n"] == res["cv"]["gbt"]["n"]                     # same rows as the GBT
    assert set(res["gbt_vs_cnn_cv"]) == {"gbt", "cnn"}
    assert len(res["cnn"]["epochs_per_fold"]) == 3


def test_a_nan_patch_does_not_poison_training():
    x, y = stripes(200, 3)
    xv, yv = stripes(60, 4)
    x[0] = np.nan                                         # one fully NaN patch, as seen once
    xv[0] = np.nan
    m = cnn.PatchCNN(2, seed=0, max_epochs=3).fit(x, y, xv, yv)
    assert np.all(np.isfinite(m.predict_logits(xv)))
