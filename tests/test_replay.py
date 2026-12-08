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
