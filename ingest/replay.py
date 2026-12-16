"""Phát lại dữ liệu lịch sử vào Kafka theo event time (chế độ replay), dùng chung topic/định dạng với live.

Mỗi phiên giao dịch d được phát theo thứ tự:
  1. tin (news.raw) đăng sau lúc đóng cửa phiên trước và trước 15:00 phiên d, theo giờ đăng
  2. nến EOD của mọi mã trong phiên d (market.bars, key = mã)
  3. một bản ghi đóng phiên (market.bars, key = "__close__", type = session_close, n_bars = số nến của phiên)
  Sau tin của mỗi phiên còn có một mốc watermark (type = watermark, event_time = 15:00 phiên d) gửi vào TỪNG partition
  của news.raw (thêm 16/12): Kafka không giữ thứ tự giữa các partition, nên job feature tin chỉ tính phiên d khi mốc
  của mọi partition đã qua 15:00 phiên d (streaming/news_enrich_job.py, streaming/news_features_job.py).
Job Spark chỉ tính feature cho phiên d khi đã nhận đủ n_bars nến, nên thứ tự giữa các partition không quan trọng.

- Giai đoạn khởi động (--warmup-sessions phiên trước --start) phát nhanh nhất có thể, không gồm tin,
  để job có đủ lịch sử tính feature (features.market.WINDOW).
- Từ --start tới --end: mỗi phiên cách nhau --session-seconds giây (0 = nhanh nhất có thể); tin trong phiên rải đều.
- Nến lấy từ data/processed/eod/eod.parquet (đã làm sạch); tin lấy từ lớp 1. Tin chỉ có ngày (VnExpress lớp 1) được gán
  23:59 ngày đó, tức coi như đăng sau giờ đóng cửa (quy tắc không dùng dữ liệu tương lai).
- Topic có tiền tố (--prefix, mặc định "replay.") để tách khỏi dữ liệu live.

Chạy: .venv/bin/python -m ingest.replay --start 2026-10-01 --end 2026-11-30 [--session-seconds 2] [--no-news]
"""
import argparse
import json
import time
from dataclasses import dataclass

import pandas as pd
from confluent_kafka import Producer
from confluent_kafka.admin import AdminClient, NewTopic

from features.market import WINDOW
from ingest.config import MARKET_TZ, PROCESSED_DIR, RAW_DIR

BOOTSTRAP = "localhost:9094"
BAR_COLS = ["ticker", "date", "open", "high", "low", "close", "volume", "value", "no_trade", "suspect_jump"]
NEWS_COLS = ["source", "category", "url_hash", "url", "title", "sapo", "published_at", "time_precision"]
CLOSE_KEY = "__close__"
WATERMARK_KEY = "__watermark__"
CLOSE_TIME = "15:00"


@dataclass(frozen=True)
class Topics:
    bars: str
    news: str
    features: str
    forecast: str
    news_enriched: str
    news_features: str

    @classmethod
    def with_prefix(cls, prefix: str) -> "Topics":
        return cls(f"{prefix}market.bars", f"{prefix}news.raw", f"{prefix}market.features", f"{prefix}regime.forecast",
                   f"{prefix}news.enriched", f"{prefix}news.features")


def ensure_topics(topics: Topics, partitions: int = 3) -> None:
    admin = AdminClient({"bootstrap.servers": BOOTSTRAP})
    existing = admin.list_topics(timeout=10).topics
    new = [NewTopic(t, partitions, 1) for t in (topics.bars, topics.news, topics.features, topics.forecast,
                                                  topics.news_enriched, topics.news_features)
           if t not in existing]
    for f in admin.create_topics(new).values() if new else []:
        f.result(30)


def load_bars() -> pd.DataFrame:
    eod = pd.read_parquet(PROCESSED_DIR / "eod" / "eod.parquet", columns=BAR_COLS)
    return eod[eod["ticker"] != "VN30"].sort_values(["date", "ticker"]).reset_index(drop=True)


def load_news(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    frames = []
    for src in ("cafef", "vnexpress"):
        df = pd.read_json(RAW_DIR / "news" / "listing" / f"{src}.jsonl", lines=True, dtype=False)
        frames.append(df[NEWS_COLS + ["published_date"]])
    df = pd.concat(frames, ignore_index=True).drop_duplicates("url_hash", keep="first")
    known = pd.to_datetime(df["published_at"], utc=True, format="ISO8601").dt.tz_convert(MARKET_TZ)
    day_only = pd.to_datetime(df["published_date"]).dt.tz_localize(MARKET_TZ) + pd.Timedelta(hours=23, minutes=59)
    df["event_time"] = known.fillna(day_only)
    lo = start.tz_localize(MARKET_TZ) - pd.Timedelta(days=7)
    df = df[(df["event_time"] >= lo) & (df["event_time"] <= end.tz_localize(MARKET_TZ) + pd.Timedelta(days=1))]
    return df.sort_values(["event_time", "url_hash"]).reset_index(drop=True)


def close_time(d: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(f"{d.date()} {CLOSE_TIME}").tz_localize(MARKET_TZ)


def bucket_news(news: pd.DataFrame, sessions: list[pd.Timestamp]) -> dict[pd.Timestamp, pd.DataFrame]:
    """Tin thuộc phiên d nếu đăng sau giờ đóng cửa phiên trước và không muộn hơn 15:00 phiên d."""
    closes = pd.DatetimeIndex([close_time(d) for d in sessions])
    pos = closes.searchsorted(news["event_time"], side="left")
    out = {}
    for i, d in enumerate(sessions):
        part = news[pos == i]
        if i == 0:
            part = part[part["event_time"] > close_time(d) - pd.Timedelta(days=1)]
        out[d] = part
    return out


def _bar_msg(r: dict) -> dict:
    return {"type": "bar", **r, "date": r["date"].strftime("%Y-%m-%d"), "event_time": close_time(r["date"]).isoformat(),
            "volume": int(r["volume"]), "no_trade": bool(r["no_trade"]), "suspect_jump": bool(r["suspect_jump"])}


def _news_msg(r: dict) -> dict:
    msg = {k: (None if pd.isna(r[k]) else r[k]) for k in NEWS_COLS}
    return {"type": "news", **msg, "event_time": r["event_time"].isoformat()}


class Sender:
    def __init__(self):
        self.p = Producer({"bootstrap.servers": BOOTSTRAP, "enable.idempotence": True, "linger.ms": 20,
                           "compression.type": "lz4"})
        self.errors: list = []
        self.n = 0

    def send(self, topic: str, key: str, value: dict, partition: int | None = None) -> None:
        kw = {} if partition is None else {"partition": partition}
        while True:
            try:
                self.p.produce(topic, key=key, value=json.dumps(value, ensure_ascii=False),
                               on_delivery=lambda err, _: self.errors.append(err) if err else None, **kw)
                break
            except BufferError:
                self.p.poll(0.5)
        self.n += 1
        self.p.poll(0)

    def flush(self) -> None:
        if self.p.flush(60) or self.errors:
            raise RuntimeError(f"gửi Kafka lỗi: {self.errors[:3] or 'hết thời gian chờ'}")

    def n_partitions(self, topic: str) -> int:
        return len(self.p.list_topics(topic, timeout=10).topics[topic].partitions)

    def watermark(self, topic: str, event_time: str) -> None:
        """Mốc "mọi tin có event_time <= mốc đã được gửi", gửi vào từng partition (cùng producer nên đứng sau các tin
        đã gửi trước đó trong partition đó)."""
        for p in range(self.n_partitions(topic)):
            self.send(topic, WATERMARK_KEY, {"type": "watermark", "event_time": event_time}, partition=p)


def replay(start: str, end: str, warmup: int, session_seconds: float, prefix: str, with_news: bool) -> dict:
    topics = Topics.with_prefix(prefix)
    ensure_topics(topics)
    bars = load_bars()
    sessions = sorted(bars.loc[bars["ticker"] == "VNINDEX", "date"].unique())
    s0, s1 = pd.Timestamp(start), pd.Timestamp(end)
    live = [pd.Timestamp(d) for d in sessions if s0 <= d <= s1]
    if not live:
        raise SystemExit(f"không có phiên nào trong {start} → {end}")
    first = sessions.index(live[0])
    warm = [pd.Timestamp(d) for d in sessions[max(0, first - warmup):first]]
    news = bucket_news(load_news(live[0], live[-1]), live) if with_news else {}
    by_date = dict(tuple(bars.groupby("date")))
    tx = Sender()
    n_news = 0
    t_start = time.time()
    for i, d in enumerate(warm + live):
        paced = i >= len(warm) and session_seconds > 0
        t0 = time.time()
        part = news.get(d, pd.DataFrame())
        gap = session_seconds / (len(part) + 1) if paced else 0
        for r in part.to_dict("records"):
            tx.send(topics.news, r["url_hash"], _news_msg(r))
            n_news += 1
            if gap:
                tx.p.poll(0)
                time.sleep(gap)
        if with_news:
            tx.watermark(topics.news, close_time(d).isoformat())
        day = by_date[d].to_dict("records")
        for r in day:
            tx.send(topics.bars, r["ticker"], _bar_msg(r))
        tx.send(topics.bars, CLOSE_KEY, {"type": "session_close", "date": d.strftime("%Y-%m-%d"), "n_bars": len(day),
                                         "event_time": close_time(d).isoformat(), "warmup": i < len(warm)})
        if paced:
            tx.p.flush(10)
            time.sleep(max(0.0, session_seconds - (time.time() - t0)))
            print(f"{d.date()}: {len(day)} nến, {len(part)} tin")
    tx.flush()
    stats = {"topics": [topics.bars, topics.news], "warmup_sessions": len(warm), "sessions": len(live),
             "first": str(live[0].date()), "last": str(live[-1].date()), "messages": tx.n, "news": n_news,
             "seconds": round(time.time() - t_start, 1)}
    print(json.dumps(stats, ensure_ascii=False))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--warmup-sessions", type=int, default=WINDOW)
    ap.add_argument("--session-seconds", type=float, default=0.0, help="khoảng cách giữa các phiên khi phát (0 = nhanh nhất)")
    ap.add_argument("--prefix", default="replay.")
    ap.add_argument("--no-news", action="store_true")
    args = ap.parse_args()
    replay(args.start, args.end, args.warmup_sessions, args.session_seconds, args.prefix, not args.no_news)


if __name__ == "__main__":
    main()
