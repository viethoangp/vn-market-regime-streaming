"""Job Spark Structured Streaming: tin đã gán nhãn + lịch phiên -> feature tin mức phiên (features.events).

Đọc cùng lúc hai topic:
- <prefix>news.enriched (streaming/news_enrich_job.py): tin đã gán nhãn và mốc watermark của từng partition nguồn
- <prefix>market.features (streaming/market_features_job.py): mỗi message là một phiên đã đóng cửa, dùng làm lịch phiên
Mỗi micro-batch (foreachBatch, xử lý trên driver bằng pandas vì cần lịch sử 60 phiên):
  1. gộp tin mới vào trạng thái (khử trùng url_hash), ghi tin vào TimescaleDB (news_enriched)
  2. phiên d "sẵn sàng" khi đã có feature giá của d VÀ watermark tin (min theo các partition nguồn) >= 15:00 phiên d,
     tức mọi tin có thể được tính cho phiên d đã gán nhãn xong. Không thì chờ (--max-wait-seconds > 0: hết thời gian
     chờ thì vẫn tính, chỉ dùng cho live khi không có tin mới; ghi cờ forced).
  3. với mỗi phiên sẵn sàng theo thứ tự: gọi đúng features.events.news_features trên tin của các phiên tới d (cùng hàm với
     offline, có parity test), ghi <prefix>news.features và TimescaleDB (news_features)
Trạng thái (tin, lịch, phiên chờ, watermark) lưu ở /spark-data/state/news-<name>/ nên dừng rồi chạy lại vẫn tiếp tục đúng.
Chỉ giữ tin của NEWS_WINDOW + 10 phiên gần nhất (feature chỉ nhìn 60 phiên).

Chạy trong container (scripts/run_news_features.sh):
  spark-submit ... /app/streaming/news_features_job.py --prefix rp2. --name rp2 [--once]
"""
import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import psycopg
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from streaming.common import await_query

from features.events import FEATURES, NEWS_WINDOW, load_weights, news_features

ART_COLS = ["url_hash", "source", "category", "title", "published_at", "published_date", "time_precision", "event_time",
            "event", "group", "event_conf", "mkt_sent", "ticker_sents", "is_market", "model_id", "kafka_ts", "enriched_at",
            "enrich_ms", "worker"]
FEATURE_VERSION = "news-v1"
CLOSE = "15:00:00+07:00"
DDL = """
CREATE TABLE IF NOT EXISTS news_enriched (
    ts timestamptz NOT NULL, run text NOT NULL, url_hash text NOT NULL, source text, title text,
    event text, grp text, event_conf double precision, mkt_sent double precision, ticker_sents jsonb, is_market boolean,
    model_id text, kafka_ts timestamptz, enriched_at timestamptz, enrich_ms double precision, worker text,
    created_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (run, url_hash, ts));
SELECT create_hypertable('news_enriched', 'ts', if_not_exists => TRUE);
CREATE TABLE IF NOT EXISTS news_features (
    ts timestamptz NOT NULL, session_date date NOT NULL, run text NOT NULL, feature_version text NOT NULL,
    model_id text, features jsonb NOT NULL, n_articles int, forced boolean, watermark timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (run, session_date, feature_version, ts));
SELECT create_hypertable('news_features', 'ts', if_not_exists => TRUE);
"""


def db_connect() -> psycopg.Connection:
    return psycopg.connect(host=os.environ["TSDB_HOST"], port=os.environ.get("TSDB_PORT", "5432"), user=os.environ["TSDB_USER"],
                           password=os.environ["TSDB_PASSWORD"], dbname=os.environ["TSDB_DB"], autocommit=False)


class State:
    def __init__(self, root: Path, n_partitions: int):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        p = root / "articles.parquet"
        self.articles = pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=ART_COLS)
        meta = json.loads((root / "meta.json").read_text()) if (root / "meta.json").exists() else {}
        self.calendar: list[str] = meta.get("calendar", [])           # phiên đã đóng cửa (có feature giá), tăng dần
        self.pending: dict[str, float] = meta.get("pending", {})       # phiên chờ -> lúc bắt đầu chờ (giờ máy, chỉ để timeout)
        self.done: list[str] = meta.get("done", [])
        self.marks: dict[str, str] = meta.get("marks", {})             # partition nguồn -> watermark (ISO)
        self.n_partitions = n_partitions

    def save(self) -> None:
        tmp = self.root / "articles.parquet.tmp"
        self.articles.to_parquet(tmp, index=False)
        os.replace(tmp, self.root / "articles.parquet")
        tmp = self.root / "meta.json.tmp"
        tmp.write_text(json.dumps({"calendar": self.calendar, "pending": self.pending, "done": self.done[-NEWS_WINDOW:],
                                   "marks": self.marks}))
        os.replace(tmp, self.root / "meta.json")

    def watermark(self) -> pd.Timestamp | None:
        if len(self.marks) < self.n_partitions:
            return None
        return min(pd.Timestamp(v) for v in self.marks.values())

    def trim(self) -> None:
        keep = self.calendar[-(NEWS_WINDOW + 10):]
        if keep and len(self.articles):
            self.articles = self.articles[self.articles["published_date"] >= keep[0]].reset_index(drop=True)
        self.calendar = keep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="replay.")
    ap.add_argument("--name", default="replay", help="tên lần chạy: checkpoint, trạng thái và cột run trong database")
    ap.add_argument("--source-partitions", type=int, default=3, help="số partition của news.raw (số mốc watermark cần có)")
    ap.add_argument("--max-wait-seconds", type=float, default=0, help="> 0: quá thời gian chờ watermark thì vẫn tính (live)")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--bootstrap", default="kafka:9092")
    ap.add_argument("--stop-when-idle", type=float, default=0, help="> 0: tự dừng sau N giây không có dữ liệu mới (load test)")
    args = ap.parse_args()

    spark = SparkSession.builder.appName(f"news-features-{args.name}").config("spark.sql.shuffle.partitions", "2").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    kafka = {"kafka.bootstrap.servers": args.bootstrap}
    t_news, t_mkt, t_out = f"{args.prefix}news.enriched", f"{args.prefix}market.features", f"{args.prefix}news.features"
    state = State(Path("/spark-data/state") / f"news-{args.name}", args.source_partitions)
    weights = load_weights()
    with db_connect() as conn:
        conn.execute(DDL)

    def handle(batch, batch_id: int) -> None:
        t0 = time.time()
        rows = batch.select("topic", F.col("value").cast("string").alias("v")).toPandas()
        recs = [(t, json.loads(v)) for t, v in zip(rows["topic"], rows["v"])]
        arts = [r for t, r in recs if t == t_news and r.get("type") == "news"]
        for t, r in recs:
            if t == t_news and r.get("type") == "watermark":
                k = str(r["source_partition"])
                if k not in state.marks or r["event_time"] > state.marks[k]:
                    state.marks[k] = r["event_time"]
            elif t == t_mkt and r["date"] not in state.calendar and r["date"] not in state.done:
                state.calendar = sorted(set(state.calendar) | {r["date"]})
                state.pending.setdefault(r["date"], time.time())
        db_news = []
        if arts:
            new = pd.DataFrame(arts).reindex(columns=ART_COLS)
            both = new if state.articles.empty else pd.concat([state.articles, new], ignore_index=True)
            state.articles = both.drop_duplicates("url_hash", keep="first").reset_index(drop=True)
            db_news = [(r["event_time"], args.name, r["url_hash"], r["source"], r["title"], r["event"], r["group"],
                        r["event_conf"], r["mkt_sent"], json.dumps(r["ticker_sents"]), r["is_market"], r["model_id"],
                        r["kafka_ts"], r["enriched_at"], r["enrich_ms"], r["worker"]) for r in arts]
        wm = state.watermark()
        out, db_feat = [], []
        for d in sorted(state.pending):
            ready = wm is not None and wm >= pd.Timestamp(f"{d}T{CLOSE}")
            forced = (not ready and args.max_wait_seconds > 0 and time.time() - state.pending[d] > args.max_wait_seconds)
            if not (ready or forced):
                break                                   # giữ thứ tự phiên: phiên sau chờ phiên trước
            cal = pd.DatetimeIndex([x for x in state.calendar if x <= d])
            arts_d = state.articles
            f = news_features(arts_d, cal, weights).loc[pd.Timestamp(d)]
            feats = {k: (None if pd.isna(f[k]) else float(f[k])) for k in FEATURES}
            model_id = arts_d["model_id"].dropna().iloc[-1] if len(arts_d) else None
            msg = {"date": d, "feature_version": FEATURE_VERSION, "model_id": model_id, "features": feats,
                   "n_articles": int(len(arts_d)), "forced": bool(forced), "watermark": None if wm is None else wm.isoformat(),
                   "computed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            out.append((d, json.dumps(msg)))
            db_feat.append((f"{d} {CLOSE}", d, args.name, FEATURE_VERSION, model_id, json.dumps(feats), len(arts_d),
                            bool(forced), msg["watermark"]))
            del state.pending[d]
            state.done.append(d)
        with db_connect() as conn, conn.cursor() as cur:
            if db_news:
                cur.executemany("INSERT INTO news_enriched (ts, run, url_hash, source, title, event, grp, event_conf, mkt_sent, "
                                "ticker_sents, is_market, model_id, kafka_ts, enriched_at, enrich_ms, worker) VALUES "
                                "(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING", db_news)
            if db_feat:
                cur.executemany("INSERT INTO news_features (ts, session_date, run, feature_version, model_id, features, "
                                "n_articles, forced, watermark) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING", db_feat)
        if out:
            spark.createDataFrame(out, "key string, value string").write.format("kafka").options(**kafka) \
                .option("topic", t_out).save()
        state.trim()
        state.save()
        print(f"batch {batch_id}: {len(arts)} tin, {len(out)} phiên có feature, chờ {len(state.pending)}, "
              f"watermark {wm}, {time.time() - t0:.2f}s", flush=True)

    stream = (spark.readStream.format("kafka").options(**kafka).option("subscribe", f"{t_news},{t_mkt}")
              .option("startingOffsets", "earliest").load())
    w = stream.writeStream.foreachBatch(handle).option("checkpointLocation", f"/spark-data/checkpoints/news-features-{args.name}")
    q = (w.trigger(availableNow=True) if args.once else w.trigger(processingTime="2 seconds")).start()
    await_query(q, args.stop_when_idle)
    spark.stop()


if __name__ == "__main__":
    main()
