import unittest

import pandas as pd

from ingest.config import MARKET_TZ
from ingest.replay import bucket_news, close_time


class ReplayTest(unittest.TestCase):
    def test_news_goes_to_next_close(self):
        sessions = [pd.Timestamp(d) for d in ("2026-11-27", "2026-11-30", "2026-12-01")]
        t = lambda s: pd.Timestamp(s).tz_localize(MARKET_TZ)  # noqa: E731
        news = pd.DataFrame({"url_hash": list("abcdef"), "event_time": [
            t("2026-11-27 09:00"),   # trước 15:00 phiên đầu
            t("2026-11-27 15:00"),   # đúng giờ đóng cửa: vẫn thuộc phiên đó
            t("2026-11-27 15:01"),   # sau đóng cửa thứ Sáu -> phiên thứ Hai
            t("2026-11-29 20:00"),   # Chủ nhật -> phiên thứ Hai
            t("2026-12-01 14:59"),
            t("2026-12-01 16:00"),   # sau phiên cuối: không phát
        ]})
        got = {d.strftime("%d/%m"): v["url_hash"].tolist() for d, v in bucket_news(news, sessions).items()}
        self.assertEqual(got, {"27/11": ["a", "b"], "30/11": ["c", "d"], "01/12": ["e"]})
        self.assertEqual(close_time(sessions[0]).isoformat(), "2026-11-27T15:00:00+07:00")


if __name__ == "__main__":
    unittest.main()


class WatermarkTest(unittest.TestCase):
    """Mốc watermark phải vào TỪNG partition của topic tin (Kafka không giữ thứ tự giữa các partition)."""

    def test_watermark_goes_to_every_partition(self):
        from types import SimpleNamespace

        from ingest.replay import WATERMARK_KEY, Sender

        sent = []

        class FakeProducer:
            def produce(self, topic, key, value, on_delivery, **kw):
                sent.append((topic, key, kw.get("partition"), value))

            def poll(self, _):
                return 0

            def list_topics(self, topic, timeout):
                return SimpleNamespace(topics={topic: SimpleNamespace(partitions={0: None, 1: None, 2: None})})

        tx = Sender.__new__(Sender)
        tx.p, tx.errors, tx.n = FakeProducer(), [], 0
        tx.send("t.news.raw", "h1", {"type": "news"})
        tx.watermark("t.news.raw", "2026-10-01T15:00:00+07:00")
        marks = [s for s in sent if s[1] == WATERMARK_KEY]
        self.assertEqual(sorted(m[2] for m in marks), [0, 1, 2])
        self.assertTrue(all('"watermark"' in m[3] and "2026-10-01T15:00:00+07:00" in m[3] for m in marks))
        self.assertEqual(sent[0][1], "h1")          # tin gửi trước mốc
