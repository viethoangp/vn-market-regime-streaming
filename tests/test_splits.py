"""Chạy: .venv/bin/python -m unittest discover -s tests -t ."""
import dataclasses
import unittest

import numpy as np
import pandas as pd

from eval import splits


def fake_labels(h: int) -> pd.DataFrame:
    """Lịch giả: ngày thường, bỏ 22/01–07/02/2025 để mô phỏng nghỉ Tết sát ranh giới test."""
    d = pd.bdate_range("2021-01-04", "2026-12-31")
    d = d[(d < "2025-01-22") | (d > "2025-02-07")]
    end = pd.Series(d).shift(-h)
    lab = pd.DataFrame({"date": d, "label_end_date": end, "label": np.resize(["bull", "bear", "sideways", "high_vol"], len(d))})
    return lab.dropna().reset_index(drop=True)


class SplitTest(unittest.TestCase):
    def test_no_label_window_crosses_boundary(self):
        for h in (5, 20):
            lab = fake_labels(h)
            for s in splits.walk_forward(lab) + [splits.final_split(lab)]:
                self.assertLess(s.train.label_end_date.max(), s.eval_start)
                self.assertFalse(set(s.train.date) & set(s.evaluation.date))

    def test_purge_drops_exactly_h_sessions(self):
        # Nhãn của t dùng t+1..t+H; phiên đầu của val là t+H khi t là phiên thứ H trước val -> bỏ đúng H mẫu.
        for h in (5, 20):
            for s in splits.walk_forward(fake_labels(h)):
                self.assertEqual(s.n_purged, h)

    def test_long_holiday_before_test(self):
        # Nghỉ dài sát TEST_START: 20 phiên kéo dài hơn một tháng lịch, vẫn không được chạm test.
        s = splits.final_split(fake_labels(20))
        self.assertGreater(s.n_purged, 0)
        self.assertLess(s.train.label_end_date.max(), splits.TEST_START)

    def test_val_does_not_touch_test_and_lock(self):
        lab = fake_labels(20)
        self.assertLess(splits.walk_forward(lab)[-1].evaluation.label_end_date.max(), splits.TEST_START)
        self.assertLessEqual(splits.final_split(lab).evaluation.label_end_date.max(), splits.DATA_LOCK)

    def test_check_catches_leak(self):
        lab = fake_labels(20)
        s = splits.walk_forward(lab)[0]
        leaky = dataclasses.replace(s, train=lab[lab.date < s.eval_start])
        with self.assertRaises(AssertionError):
            splits.check_split(leaky, None)


if __name__ == "__main__":
    unittest.main()
