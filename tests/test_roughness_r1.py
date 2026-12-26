import numpy as np
from evaluation.roughness import erode, evaluate, solar_observable


def sample(pred=None):
    mid = np.repeat([[1, 2, 3, 4]], 5, axis=1).repeat(5, axis=0)
    gt = np.where(mid % 2, 0.1, 0.9)
    fg = np.ones_like(mid, bool)
    return evaluate(
        gt if pred is None else np.broadcast_to(pred, gt.shape),
        gt,
        fg,
        fg,
        mid,
        {"first": (1, 2), "second": (3, 4)},
    )["all"]


def test_perfect():
    scores = sample()
    assert scores["model"]["S"] == 1
    assert scores["model"]["glossy"]["pixels"] == 18
    assert np.isclose(scores["model"]["spearman"], 1)
    assert all(row["S"] == 0 for k, row in scores.items() if k != "model")
    assert np.isclose(scores["constant_opt"]["constant"], 0.5)


def test_constant():
    assert sample(0.75)["model"]["S"] == 0


def test_smooth():
    row = sample(0.1)["model"]
    for t in (0.2, 0.35):
        assert row[f"recall@{t}"] == row[f"fp@{t}"] == 1


def test_pairs():
    row = sample(np.repeat([0.1, 0.9, 0.5, 0.5], 5))["model"]
    assert row["pairs"]["first"]["S"] == 1 and row["pairs"]["second"]["S"] == 0
    assert np.isclose(row["S"], 0.5)


def test_erosion():
    mask = np.ones((2, 5, 5), bool)
    mask[1, 2, 2] = False
    want = np.zeros_like(mask)
    want[0, 1:-1, 1:-1] = True
    np.testing.assert_array_equal(erode(mask), want)


def test_threshold_coverage_and_sun():
    gt = np.repeat([[0.2, 0.7]], 4, axis=1).repeat(4, axis=0)
    fg = np.ones_like(gt, bool)
    cov = fg.copy()
    cov[1, 1] = False
    solar = solar_observable([0, 0, 1], [0, 0, 1], [0, 0, 1], np.stack([fg, ~fg]))
    row = evaluate(gt, gt, fg, cov, gt, observable=solar, relights={"light": (gt, gt + 0.1)})
    assert row["solar"]["model"]["glossy"]["coverage"] == 0.75
    assert row["all"]["model"]["recall@0.2"] == 0
    assert np.isclose(row["relight_glossy_psnr"]["light"], 20)


def test_reversed_and_empty():
    assert np.isclose(sample(np.repeat([0.9, 0.1, 0.9, 0.1], 5))["model"]["S"], -1)
    gt = np.full((4, 4), 0.1)
    row = evaluate(gt, gt, gt > 0, gt > 1, gt)["all"]["model"]
    assert row["S"] is None and row["coverage"] == 0


def test_optimal_constant_and_ties():
    gt = np.repeat([[0.1, 0.5, 0.9]], 5, axis=1).repeat(6, 0)
    fg = gt > 0
    rows = evaluate(gt, gt, fg, fg, gt)["all"]
    assert rows["constant_opt"]["S"] == 0
    assert np.isclose(rows["constant_opt"]["constant"], 0.5)
    assert rows["constant_opt"]["mse"] < rows["constant_0.75"]["mse"]


def load_tests(loader, tests, pattern):
    import unittest

    suite = unittest.TestSuite(
        unittest.FunctionTestCase(fn)
        for name, fn in globals().copy().items()
        if name.startswith("test_")
    )
    return suite


if __name__ == "__main__":
    import unittest

    unittest.main(verbosity=2)
