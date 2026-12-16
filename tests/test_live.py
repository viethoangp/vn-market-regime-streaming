import json
import multiprocessing as mp
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest import mock

from ingest import crawl_news
from ingest.live_bars import TZ, bar_msg, board_to_bars, phase
from ingest.live_news import WATERMARK_LAG, parse_rss, server_time, watermark_time

RSS = """<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel><title>x</title>
<item><title><![CDATA[VNM chia cổ tức]]></title>
<link>https://cafef.vn/vnm-chia-co-tuc-1882612140001.chn?utm=rss</link>
<description><![CDATA[<a href="https://cafef.vn/x.chn"><img src="a.jpg"></a> Sapo của bài.]]></description>
<pubDate>Mon, 14 Dec 26 09:05:00 +0700</pubDate></item>
<item><title>Thiếu giờ đăng</title><link>https://cafef.vn/y.chn</link></item>
</channel></rss>"""


def _rec(h: str) -> dict:
    return {"url_hash": h, "title": h}


def _writer(path: str, prefix: str) -> None:
    with mock.patch.object(crawl_news, "NEWS_DIR", Path(path)):
        s = crawl_news.Store("src")
        for i in range(50):
            s.add([_rec(f"{prefix}{i}"), _rec(f"shared{i}")])


class LiveNewsTest(unittest.TestCase):
    def test_parse_rss(self):
        recs = parse_rss(RSS, "cafef", "chung-khoan", "https://cafef.vn/thi-truong-chung-khoan.rss")
        self.assertEqual(len(recs), 1)  # bài thiếu pubDate bị bỏ
        r = recs[0]
        self.assertEqual(r["url"], "https://cafef.vn/vnm-chia-co-tuc-1882612140001.chn")  # bỏ query string
        self.assertEqual(r["published_at"], "2026-12-14T09:05:00+07:00")  # năm 2 chữ số -> 2026
        self.assertEqual(r["sapo"], "Sapo của bài.")
        self.assertEqual((r["time_precision"], r["via"]), ("minute", "rss"))

    def test_watermark_from_server_time(self):
        class Resp:
            def __init__(self, date):
                self.headers = {"Date": date} if date else {}
        t1 = server_time(Resp("Wed, 16 Dec 2026 08:12:00 GMT"))
        t2 = server_time(Resp("Wed, 16 Dec 2026 08:13:30 GMT"))
        self.assertEqual(t1.isoformat(), "2026-12-16T15:12:00+07:00")
        self.assertEqual(watermark_time([t2, t1]), t1 - WATERMARK_LAG)
        self.assertIsNone(watermark_time([t1, None]))           # một feed lỗi hoặc thiếu header: không gửi mốc
        self.assertIsNone(watermark_time([]))
        self.assertIsNone(server_time(Resp(None)))

    def test_store_two_processes_no_duplicates(self):
        with tempfile.TemporaryDirectory() as d:
            ps = [mp.Process(target=_writer, args=(d, p)) for p in ("a", "b")]
            for p in ps:
                p.start()
            for p in ps:
                p.join()
            lines = (Path(d) / "listing" / "src.jsonl").read_text().splitlines()
            hashes = [json.loads(x)["url_hash"] for x in lines]
            self.assertEqual(len(hashes), 150)
            self.assertEqual(len(set(hashes)), 150)

    def test_store_add_new_and_broken_last_line(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(crawl_news, "NEWS_DIR", Path(d)):
            p = Path(d) / "listing" / "src.jsonl"
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps(_rec("a")) + "\n" + '{"url_hash": "br')  # dòng cuối ghi dở
            s = crawl_news.Store("src")
            self.assertEqual([r["url_hash"] for r in s.add_new([_rec("a"), _rec("b"), _rec("b")])], ["b"])
            lines = p.read_text().splitlines()
            self.assertEqual(json.loads(lines[-1])["url_hash"], "b")
            self.assertEqual(crawl_news.Store("src").seen, {"a", "b"})


class LiveBarsTest(unittest.TestCase):
    def test_board_to_bars(self):
        board = [
            {"symbol": "FPT", "matchPrice": 48000, "openPrice": 47700, "highest": 48100, "lowest": 47500,
             "accumulatedVolume": 1000, "referencePrice": 47600, "time": "2026-12-14T03:20:00.000Z"},
            {"symbol": "VCB", "matchPrice": 48150, "openPrice": None, "highest": 0, "lowest": 0,  # chưa khớp (ATO)
             "accumulatedVolume": 0, "referencePrice": 48000, "time": "2026-12-14T03:21:00.000Z"},
            {"symbol": "XYZ", "matchPrice": 1, "accumulatedVolume": 5},  # không thuộc rổ
            {"symbol": "HPG", "matchPrice": 25000, "openPrice": 24000, "highest": 25000, "lowest": 24000,
             "accumulatedVolume": 10, "referencePrice": 20000, "time": None},
        ]
        index = {"date": date(2026, 12, 14), "open": 1660.0, "high": 1670.0, "low": 1655.0, "close": 1665.0,
                 "volume": 1000, "value_api": 5000.0}
        bars, as_of = board_to_bars(board, index, date(2026, 12, 14), {"HPG": 20000.0}, {"FPT", "VCB", "HPG"})
        by = {b["ticker"]: b for b in bars}
        self.assertEqual(sorted(by), ["FPT", "HPG", "VCB", "VNINDEX"])
        self.assertEqual(as_of, "2026-12-14T10:21:00+07:00")  # giờ nguồn muộn nhất, đổi sang giờ VN
        self.assertEqual((by["FPT"]["close"], by["FPT"]["value"], by["FPT"]["no_trade"]), (48000.0, 48e6, False))
        self.assertEqual((by["VCB"]["close"], by["VCB"]["high"], by["VCB"]["no_trade"]), (48000.0, 48000.0, True))
        self.assertTrue(by["HPG"]["suspect_jump"])  # log(25000/20000) > 0,16
        self.assertEqual(by["VNINDEX"]["value"], 5000.0 * 1e6)  # triệu đồng -> đồng
        msg = bar_msg(by["FPT"], as_of, provisional=True)
        self.assertEqual((msg["type"], msg["date"], msg["event_time"], msg["provisional"]),
                         ("bar", "2026-12-14", as_of, True))
        self.assertEqual(bar_msg(by["FPT"], as_of, provisional=False)["event_time"], "2026-12-14T15:00:00+07:00")

    def test_phase(self):
        at = lambda h, m, d=14: datetime(2026, 12, d, h, m, tzinfo=TZ)  # noqa: E731  (14/12/2026 là thứ Hai)
        self.assertEqual([phase(at(8, 59)), phase(at(9, 0)), phase(at(11, 30)), phase(at(11, 31)),
                          phase(at(13, 0)), phase(at(14, 45)), phase(at(14, 50)), phase(at(15, 0)),
                          phase(at(15, 30)), phase(at(10, 0, d=13))],
                         ["pre", "open", "open", "lunch", "open", "open", "wait_final", "wait_final", "final",
                          "closed"])

    def test_final_waits_for_stable_index(self):
        from ingest import live_bars
        lb = live_bars.LiveBars.__new__(live_bars.LiveBars)
        lb.st, lb.final_probe, lb.last_as_of, lb.tickers, lb.prev = {}, None, None, {"FPT"}, {}
        lb.topics, lb.tx = mock.Mock(), mock.Mock(errors=[])
        day = date(2026, 12, 16)
        reads = iter([(100, 5.0), (120, 6.0), (120, 6.0)])
        index = lambda: dict(zip(("volume", "value_api"), next(reads)), date=day, open=1.0, high=1.0, low=1.0,  # noqa: E731
                             close=1.0)
        board = [{"symbol": "FPT", "matchPrice": 1.0, "accumulatedVolume": 1, "referencePrice": 1.0,
                  "time": "2026-12-16T07:45:00Z"}]
        with mock.patch.object(live_bars, "fetch_index_day", side_effect=index), \
                mock.patch.object(live_bars, "fetch_board", return_value=board), \
                mock.patch.object(lb, "_save_raw"), mock.patch.object(live_bars, "save_state"):
            got = [lb.tick(day, final=True) for _ in range(3)]
        self.assertEqual(got, ["settling", "settling", "closed"])
        closes = [c for c in lb.tx.send.call_args_list if c.args[2].get("type") == "session_close"]
        self.assertEqual(len(closes), 1)


class LiveVsEodTest(unittest.TestCase):
    def test_compare_bars(self):
        import pandas as pd

        from eval.live_vs_eod import compare_bars
        cols = ["ticker", "open", "high", "low", "close", "volume", "value", "no_trade", "suspect_jump"]
        eod = pd.DataFrame([["FPT", 1.0, 2.0, 0.5, 1.5, 100, 150.0, False, False],
                            ["VNINDEX", 10.0, 11.0, 9.0, 10.5, 1000, 5000.0, False, False]], columns=cols).set_index("ticker")
        ok, _ = compare_bars(eod.copy(), eod, date(2026, 12, 16))
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["vnindex"]["close"], {"live": 10.5, "eod": 10.5})
        live = eod.copy()
        live.loc["FPT", "close"] = 1.55                  # giá lệch
        live.loc["VNINDEX", "value"] = 5000.0 * 1.0005   # value lệch 0,05 %: trong dung sai
        bad, df = compare_bars(live, eod, date(2026, 12, 16))
        self.assertEqual((bad["price_mismatch"], bad["flow_mismatch"], bad["ok"]), (["FPT"], [], False))
        self.assertEqual(len(df), 2)


if __name__ == "__main__":
    unittest.main()
