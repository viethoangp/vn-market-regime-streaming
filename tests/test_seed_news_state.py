import unittest

import pandas as pd

from features.events import NEWS_WINDOW, news_features
from scripts.seed_news_state import KEEP, build_state


class SeedNewsStateTest(unittest.TestCase):
    def setUp(self):
        self.sessions = pd.bdate_range("2026-06-01", periods=100)
        rows = []
        for i, d in enumerate(self.sessions):
            for k in range(2):
                rows.append({"url_hash": f"{i}-{k}", "source": "cafef", "published_at": f"{d.date()}T09:0{k}:00+07:00",
                             "published_date": d.date().isoformat(), "time_precision": "minute", "event": "earnings",
                             "group": "A", "event_conf": 0.9, "mkt_sent": 0.1 * (k - 0.5),
                             "ticker_sents": [{"ticker": "FPT", "sent": 0.5}], "is_market": bool(k), "model_id": "news-v1"})
        self.enriched = pd.DataFrame(rows)

    def test_state_window_and_features(self):
        until = self.sessions[89].date().isoformat()
        arts, meta = build_state(self.enriched, self.sessions, until)
        self.assertEqual(len(meta["calendar"]), KEEP)
        self.assertEqual(meta["calendar"][-1], until)
        self.assertEqual(meta["done"], meta["calendar"][-NEWS_WINDOW:])
        self.assertEqual(arts["published_date"].min(), meta["calendar"][0])
        self.assertTrue((arts["published_date"] <= until).all())
        # feature của một phiên sau --until tính từ trạng thái nạp sẵn = tính offline trên toàn bộ tin
        d = self.sessions[90]
        new = self.enriched[self.enriched["published_date"] == d.date().isoformat()]
        both = pd.concat([arts, new.reindex(columns=arts.columns)], ignore_index=True)
        cal = pd.DatetimeIndex(meta["calendar"] + [d.date().isoformat()])
        got = news_features(both, cal).loc[d]
        ref = news_features(self.enriched, self.sessions[self.sessions <= d]).loc[d]
        pd.testing.assert_series_equal(got, ref, check_names=False, atol=1e-12)

    def test_until_must_be_session(self):
        with self.assertRaises(ValueError):
            build_state(self.enriched, self.sessions, "2026-06-06")   # thứ bảy




class TrimStateTest(unittest.TestCase):
    def test_keeps_history_of_earliest_pending(self):
        from streaming.common import NEWS_KEEP, trim_state
        cal = [d.date().isoformat() for d in pd.bdate_range("2026-01-01", periods=120)]
        arts = pd.DataFrame({"published_date": cal})
        pending = {cal[100]: 0.0, cal[110]: 0.0}             # 20 phiên cuối: 2 phiên còn chờ, phiên 100 chờ sớm nhất
        keep, a = trim_state(cal, pending, arts)
        self.assertEqual(keep[0], cal[100 - NEWS_KEEP + 1])   # đủ lịch sử cho phiên 100, không phải cho phiên cuối
        self.assertEqual(keep[-1], cal[-1])
        self.assertEqual(a["published_date"].min(), keep[0])
        keep, _ = trim_state(cal, {}, arts)                   # không còn phiên chờ: giữ theo phiên cuối
        self.assertEqual(len(keep), NEWS_KEEP)


if __name__ == "__main__":
    unittest.main()
