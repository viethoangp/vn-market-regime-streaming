import unittest

import numpy as np
import pandas as pd

from features.events import (FEATURES, NEWS_WINDOW, assign_session, event_features, load_weights, session_aggregates)

CAL = pd.DatetimeIndex(["2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15"])   # 12–13/12 là cuối tuần


def art(published_at, date, precision="minute", group="A", mkt=0.5, ticks=()):
    return {"url_hash": f"{date}{published_at}{group}", "published_at": published_at, "published_date": date,
            "time_precision": precision, "group": group, "mkt_sent": mkt,
            "ticker_sents": [{"ticker": t, "sent": s} for t, s in ticks]}


class AssignSessionTest(unittest.TestCase):
    def test_cutoff_weekend_and_day_precision(self):
        df = pd.DataFrame([
            art("2026-12-11T14:45:00+07:00", "2026-12-11"),    # đúng 14:45 -> cùng phiên
            art("2026-12-11T14:46:00+07:00", "2026-12-11"),    # sau 14:45 -> phiên kế tiếp (thứ Hai)
            art("2026-12-13T09:00:00+07:00", "2026-12-13"),    # Chủ nhật -> thứ Hai
            art(None, "2026-12-14", precision="day"),           # chỉ có ngày -> coi như sau 14:45
            art("2026-12-15T10:00:00+07:00", "2026-12-15"),
            art("2026-12-15T15:00:00+07:00", "2026-12-15"),    # sau phiên cuối của lịch -> NaT
        ])
        got = assign_session(df, CAL)
        exp = ["2026-12-11", "2026-12-14", "2026-12-14", "2026-12-15", "2026-12-15", None]
        self.assertEqual([None if pd.isna(x) else str(x.date()) for x in got], exp)


class EventFeaturesTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.cal = pd.bdate_range("2025-01-01", periods=150)
        rows = []
        for d in self.cal:
            for _ in range(rng.integers(0, 6)):
                rows.append(art(f"{d.date()}T{rng.integers(7, 18):02d}:00:00+07:00", str(d.date()),
                                group=rng.choice(["A", "B", "C", "none"]), mkt=float(rng.uniform(-1, 1)),
                                ticks=[("VIC", float(rng.uniform(-1, 1))), ("FPT", 0.5)][: rng.integers(0, 3)]))
        self.articles = pd.DataFrame(rows)
        self.weights = {"VIC": 0.1, "FPT": 0.05}

    def test_window_parity(self):
        """Job streaming chỉ có NEWS_WINDOW phiên cuối vẫn ra đúng dòng cuối như offline."""
        agg = session_aggregates(self.articles, self.cal, self.weights)
        full = event_features(agg)
        tail = event_features(agg.iloc[-NEWS_WINDOW:])
        pd.testing.assert_series_equal(full.iloc[-1], tail.iloc[-1], check_exact=False, rtol=1e-12)
        self.assertEqual(list(full.columns), FEATURES)

    def test_no_future_leak(self):
        """Thêm tin sau phiên t không đổi feature của phiên t."""
        t = self.cal[100]
        before = event_features(session_aggregates(self.articles, self.cal, self.weights)).loc[:t]
        extra = pd.DataFrame([art(f"{t.date()}T15:30:00+07:00", str(t.date()), group="B", mkt=-1.0),
                              art(f"{self.cal[101].date()}T09:00:00+07:00", str(self.cal[101].date()), mkt=-1.0)])
        after = event_features(session_aggregates(pd.concat([self.articles, extra], ignore_index=True),
                                                  self.cal, self.weights)).loc[:t]
        pd.testing.assert_frame_equal(before, after)

    def test_values(self):
        cal = pd.DatetimeIndex(["2026-12-14", "2026-12-15"])
        df = pd.DataFrame([art("2026-12-14T09:00:00+07:00", "2026-12-14", group="B", mkt=-1.0,
                               ticks=[("VIC", -1.0), ("FPT", 1.0)]),
                           art("2026-12-14T10:00:00+07:00", "2026-12-14", group="none", mkt=0.5)])
        f = event_features(session_aggregates(df, cal, {"VIC": 0.3, "FPT": 0.1}))
        r = f.loc["2026-12-14"]
        self.assertAlmostEqual(r["mkt_sent_h5"], -0.25)
        self.assertAlmostEqual(r["grpB_share_h5"], 0.5)
        self.assertAlmostEqual(r["grpB_sent_h5"], -1.0)
        self.assertAlmostEqual(r["grpA_sent_h5"], 0.0)          # không có tin nhóm A -> 0
        self.assertAlmostEqual(r["tick_sent_eq_h5"], 0.0)
        self.assertAlmostEqual(r["tick_sent_cap_h5"], (-0.3 + 0.1) / 0.4)
        self.assertAlmostEqual(r["news_cnt_h5"], np.log1p(2.0))
        # phiên sau không có tin: tỷ lệ giữ nguyên (cùng decay ở tử và mẫu), số tin trung bình giảm
        r2 = f.loc["2026-12-15"]
        self.assertAlmostEqual(r2["mkt_sent_h5"], -0.25)
        self.assertLess(r2["news_cnt_h5"], r["news_cnt_h5"])

    def test_weight_cap(self):
        w = load_weights()
        self.assertAlmostEqual(sum(w.values()), 1.0)
        self.assertLessEqual(max(w.values()), 0.10 + 1e-9)


if __name__ == "__main__":
    unittest.main()


class MarketRelTest(unittest.TestCase):
    def test_market_flag_and_feature(self):
        from features.events import market_flag
        self.assertTrue(market_flag("VN-Index giảm mạnh", ""))
        self.assertTrue(market_flag("", "Khối ngoại bán ròng phiên thứ 5"))
        self.assertFalse(market_flag("FPT lãi kỷ lục", "Doanh thu tăng 20%"))
        cal = pd.DatetimeIndex(["2026-12-14"])
        df = pd.DataFrame([art("2026-12-14T09:00:00+07:00", "2026-12-14", mkt=0.8),
                           art("2026-12-14T10:00:00+07:00", "2026-12-14", mkt=-0.4)])
        df["is_market"] = [False, True]
        f = event_features(session_aggregates(df, cal, {}))
        self.assertAlmostEqual(f["mkt_rel_sent_h5"].iloc[0], -0.4)   # chỉ bài nói về thị trường
        self.assertAlmostEqual(f["mkt_sent_h5"].iloc[0], 0.2)        # mọi bài
        no_col = event_features(session_aggregates(df.drop(columns="is_market"), cal, {}))
        self.assertEqual(no_col["mkt_rel_sent_h5"].iloc[0], 0.0)    # thiếu cột: không có bài thị trường
