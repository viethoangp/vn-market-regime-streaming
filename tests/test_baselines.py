import unittest

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from eval.metrics import evaluate
from eval.splits import Split
from features.regime_labels import CLASSES
from models.regime.baselines import align, filtered_states, last_label


class BaselineTest(unittest.TestCase):
    def test_hmm_filter_uses_past_only(self):
        rng = np.random.default_rng(0)
        x = np.vstack([rng.normal(0, 1, (150, 2)), rng.normal(3, 2, (150, 2))])
        m = GaussianHMM(3, covariance_type="full", random_state=0, n_iter=50).fit(x)
        full = filtered_states(m, x)
        for t in (1, 80, 200):
            np.testing.assert_allclose(filtered_states(m, x[:t + 1])[-1], full[t], atol=1e-10)
            # Ở điểm cuối chuỗi, xác suất lọc xuôi phải bằng xác suất của hmmlearn.
            np.testing.assert_allclose(m.predict_proba(x[:t + 1])[-1], full[t], atol=1e-6)

    def test_last_label_is_already_known(self):
        d = pd.bdate_range("2024-01-01", periods=60)
        lab = pd.DataFrame({"date": d[:55], "label_end_date": d[5:], "label": np.resize(CLASSES, 55)})
        s = Split("x", lab[:30], lab[40:].reset_index(drop=True), d[40], 0)
        got = last_label(s, None, lab, 5).argmax(axis=1)
        self.assertEqual([CLASSES[i] for i in got], lab["label"].iloc[35:50].tolist())

    def test_align_and_perfect_score(self):
        np.testing.assert_allclose(align(np.array([[0.3, 0.7]]), np.array([0, 2])), [[0.3, 0, 0.7, 0]])
        y = np.resize(CLASSES, 80)
        r = evaluate(y, np.eye(4)[np.resize(range(4), 80)], 5)
        self.assertEqual((r["macro_f1"], r["brier"]), (1.0, 0.0))


if __name__ == "__main__":
    unittest.main()
