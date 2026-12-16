"""Model hai tầng và chỉ số mới (eval.metrics: prob_scores, paired_delta). Dữ liệu giả, không cần data/."""
import unittest

import numpy as np
import pandas as pd

from eval.metrics import DIR, HV, paired_delta, prob_scores
from eval.splits import Split
from features.regime_labels import CLASSES
from models.regime.two_stage import combine, prior_corrected, two_stage_nested, vol_rule


def fake(n: int = 600, seed: int = 0):
    """vol_gap20 > 0 thì phần lớn là high_vol; hướng giá ngẫu nhiên."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2021-01-04", periods=n)
    gap = rng.normal(0, 1, n)
    hv = rng.random(n) < np.where(gap > 0.5, 0.8, 0.05)
    label = np.where(hv, "high_vol", rng.choice(["bull", "bear", "sideways"], n))
    feats = pd.DataFrame({"vol_gap5": gap + rng.normal(0, 0.3, n), "vol_gap20": gap, "x": rng.normal(0, 1, n)}, index=d)
    lab = pd.DataFrame({"date": d, "label": label})
    cuts = [200, 300, 400, 500, 600]
    folds = [Split(f"f{i}", lab.iloc[:a].reset_index(drop=True), lab.iloc[a:b].reset_index(drop=True), d[a] if a < n else d[-1], 0)
             for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:]))]
    return feats, lab, folds


class TwoStageTest(unittest.TestCase):
    def test_combine_is_distribution(self):
        p = combine(np.array([0.0, 0.3, 1.0]), np.array([[0.2, 0.3, 0.5]] * 3))
        np.testing.assert_allclose(p.sum(axis=1), 1)
        np.testing.assert_allclose(p[:, HV], [0.0, 0.3, 1.0])
        np.testing.assert_allclose(p[1, DIR], [0.14, 0.21, 0.35])

    def test_nested_learns_volatility(self):
        feats, _, folds = fake()
        p, chosen = two_stage_nested(feats, folds, ["vol_gap5", "vol_gap20"], ["x"])
        y = np.concatenate([s.evaluation["label"].to_numpy(dtype=object) for s in folds[1:]])
        self.assertEqual(p.shape, (len(y), 4))
        self.assertEqual(len(chosen), len(folds) - 1)
        np.testing.assert_allclose(p.sum(axis=1), 1)
        self.assertGreater(prob_scores(y, p)["auc_high_vol"], 0.8)

    def test_prior_corrected_decision(self):
        p = np.array([[0.5, 0.1, 0.3, 0.1], [0.4, 0.3, 0.2, 0.1]])
        clim = np.array([[0.5, 0.1, 0.3, 0.1]] * 2)
        q = prior_corrected(p, clim)
        np.testing.assert_allclose(q.sum(axis=1), 1)
        np.testing.assert_allclose(q[0], 0.25)               # p đúng bằng tỷ lệ lớp -> không lớp nào trội
        self.assertEqual(q[1].argmax(), 1)                    # 0,3 / 0,1 lớn nhất -> bear dù p(bull) lớn nhất

    def test_vol_rule(self):
        feats, _, folds = fake()
        p = vol_rule(folds[1], feats, 20)
        np.testing.assert_allclose(p.sum(axis=1), 1)
        above = (feats.loc[folds[1].evaluation["date"], "vol_gap20"] > 0).to_numpy()
        self.assertGreater(p[above, HV].min(), p[~above, HV].max())


class MetricsV2Test(unittest.TestCase):
    def test_prob_scores_perfect_and_uniform(self):
        y = np.array(["bull", "bear", "sideways", "high_vol"] * 5, dtype=object)
        perfect = (y[:, None] == np.array(CLASSES, dtype=object)).astype(float)
        s = prob_scores(y, perfect)
        self.assertAlmostEqual(s["brier"], 0)
        self.assertLess(s["log_loss"], 1e-5)
        self.assertAlmostEqual(s["auc_high_vol"], 1)
        u = prob_scores(y, np.full((len(y), 4), 0.25))
        self.assertAlmostEqual(u["brier"], 0.75)
        self.assertAlmostEqual(u["log_loss"], np.log(4))
        self.assertAlmostEqual(u["dir_log_loss"], np.log(3))

    def test_paired_delta_zero_for_same_model(self):
        rng = np.random.default_rng(1)
        y = rng.choice(CLASSES, 200).astype(object)
        p = rng.dirichlet(np.ones(4), 200)
        d = paired_delta(y, p, p, block=10, n_boot=50)
        for k, v in d.items():
            self.assertAlmostEqual(v, 0, msg=k)


if __name__ == "__main__":
    unittest.main()
