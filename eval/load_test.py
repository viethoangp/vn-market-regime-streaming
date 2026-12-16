"""Tổng hợp số đo một lượt load test (scripts/load_test.sh) và ghi thêm một dòng vào eval/load_test.csv.

Nguồn số đo (không lấy giờ máy của script này, chỉ dùng timestamp do pipeline ghi):
- Kafka: timestamp lúc mỗi bản ghi đóng phiên vào <prefix>market.bars (mốc bắt đầu của phiên).
- news.enriched (Kafka): kafka_ts (tin vào news.raw), enriched_at (gán nhãn xong trên executor), enrich_ms, worker.
- TimescaleDB: regime_forecast.created_at, latency_ms, server_ms, via; news_features.created_at (theo run = tên lượt chạy).

Chỉ số:
- news: tốc độ vào (tin/s, theo kafka_ts), throughput (tin/s, theo enriched_at), độ trễ gán nhãn p50/p95/max
  (enriched_at - kafka_ts), lag lớn nhất = max_t [số tin đã vào tới t - số tin đã gán xong tới t].
- market: độ trễ đầu-cuối mỗi phiên = lúc dự báo vào database - lúc bản ghi đóng phiên vào Kafka (p50/p95/max);
  thời gian gọi model mỗi batch (latency_ms) và phần xử lý riêng của model (server_ms), theo chế độ api / embedded.
- news_features: độ trễ = lúc feature tin của phiên vào database - lúc bản ghi đóng phiên vào Kafka.

Chạy: .venv/bin/python -m eval.load_test --prefix lt-10x. --name lt-10x --label 10x --session-seconds 6 \
          --partitions 2 --onnx-threads 2 --mode api
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from confluent_kafka import Consumer, TopicPartition

from ingest import config  # noqa: F401  (nạp .env)
from ingest.replay import WATERMARK_KEY

BOOTSTRAP = "localhost:9094"
OUT = Path(__file__).resolve().parent / "load_test.csv"
COLUMNS = ["run_at", "label", "name", "session_seconds", "partitions", "onnx_threads", "forecast_mode", "n_sessions",
           "complete", "n_news_sent", "n_news", "news_rate_in", "news_throughput", "enrich_lat_p50_s", "enrich_lat_p95_s", "enrich_lat_max_s",
           "enrich_ms_per_article_median", "n_workers", "news_lag_max", "market_e2e_p50_s", "market_e2e_p95_s",
           "market_e2e_max_s", "forecast_call_ms_p50", "forecast_call_ms_p95", "model_ms_p50", "forecast_via",
           "news_feat_e2e_p50_s", "news_feat_e2e_p95_s", "news_feat_e2e_max_s", "n_news_feature_sessions"]


def read_with_ts(topic: str, key_filter: str | None = None) -> pd.DataFrame:
    c = Consumer({"bootstrap.servers": BOOTSTRAP, "group.id": f"lt-{time.time_ns()}", "enable.auto.commit": False})
    parts = c.list_topics(topic, timeout=10).topics[topic].partitions
    ends = {p: c.get_watermark_offsets(TopicPartition(topic, p), timeout=10)[1] for p in parts}
    c.assign([TopicPartition(topic, p, 0) for p in parts])
    rows, done = [], {p for p, e in ends.items() if e == 0}
    deadline = time.time() + 120
    while len(done) < len(parts) and time.time() < deadline:
        m = c.poll(1.0)
        if m is None or m.error():
            continue
        key = m.key().decode() if m.key() else None
        if key_filter is None or key == key_filter:
            rows.append({"key": key, "ts": pd.Timestamp(m.timestamp()[1], unit="ms", tz="UTC"), "value": json.loads(m.value())})
        if m.offset() + 1 >= ends[m.partition()]:
            done.add(m.partition())
    c.close()
    return pd.DataFrame(rows)


def q(conn, sql: str, args) -> pd.DataFrame:
    cur = conn.execute(sql, args)
    return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def pct(s: pd.Series, p: float) -> float:
    return float(s.quantile(p)) if len(s) else float("nan")


def max_lag(t_in: pd.Series, t_out: pd.Series) -> int:
    ev = pd.concat([pd.DataFrame({"t": t_in, "d": 1}), pd.DataFrame({"t": t_out, "d": -1})]).sort_values(["t", "d"])
    return int(ev["d"].cumsum().max()) if len(ev) else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--session-seconds", type=float, required=True)
    ap.add_argument("--partitions", type=int, required=True)
    ap.add_argument("--onnx-threads", type=int, required=True)
    ap.add_argument("--mode", required=True)
    args = ap.parse_args()

    closes = read_with_ts(f"{args.prefix}market.bars", "__close__")
    closes["date"] = closes["value"].map(lambda v: v["date"])
    closes = closes[~closes["value"].map(lambda v: v.get("warmup", False))].drop_duplicates("date").set_index("date")["ts"]
    raw = read_with_ts(f"{args.prefix}news.raw")
    raw = raw[raw["key"] != WATERMARK_KEY] if len(raw) else raw
    enr = read_with_ts(f"{args.prefix}news.enriched")
    enr = pd.DataFrame([r for r in enr["value"] if r.get("type") == "news"]) if len(enr) else pd.DataFrame()
    with psycopg.connect(host=os.getenv("TSDB_HOST", "localhost"), port=os.getenv("TSDB_PORT", "5433"), user=os.environ.get("TSDB_USER", "se363"),
                         password=os.environ["TSDB_PASSWORD"], dbname=os.environ.get("TSDB_DB", "se363")) as conn:
        fc = q(conn, "SELECT session_date, horizon, via, latency_ms, server_ms, created_at FROM regime_forecast WHERE run = %s",
               (args.name,))
        nf = q(conn, "SELECT session_date, created_at FROM news_features WHERE run = %s", (args.name,))

    row = {"run_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "label": args.label, "name": args.name,
           "session_seconds": args.session_seconds, "partitions": args.partitions, "onnx_threads": args.onnx_threads,
           "forecast_mode": args.mode, "n_sessions": len(closes), "n_news_sent": len(raw)}
    if len(enr):
        t_in = pd.to_datetime(enr["kafka_ts"], utc=True)
        t_out = pd.to_datetime(enr["enriched_at"], utc=True)
        lat = (t_out - t_in).dt.total_seconds()
        t_sent = raw["ts"]                                               # nhịp phát (kể cả tin chưa kịp gán nhãn)
        span_in = (t_sent.max() - t_sent.min()).total_seconds()
        span_out = (t_out.max() - t_in.min()).total_seconds()
        row.update({"n_news": len(enr), "news_rate_in": len(raw) / span_in if span_in > 0 else float("nan"),
                    "news_throughput": len(enr) / span_out if span_out > 0 else float("nan"),
                    "enrich_lat_p50_s": pct(lat, 0.5), "enrich_lat_p95_s": pct(lat, 0.95), "enrich_lat_max_s": float(lat.max()),
                    "enrich_ms_per_article_median": float(enr["enrich_ms"].median()), "n_workers": int(enr["worker"].nunique()),
                    "news_lag_max": max_lag(t_in, t_out)})
    if len(fc):
        fc["session_date"] = fc["session_date"].astype(str)
        first = fc.groupby("session_date")["created_at"].max()          # phiên xong khi mọi horizon đã vào database
        e2e = (pd.to_datetime(first, utc=True) - closes.reindex(first.index)).dt.total_seconds().dropna()
        b = fc.drop_duplicates(["session_date", "horizon"])
        row.update({"market_e2e_p50_s": pct(e2e, 0.5), "market_e2e_p95_s": pct(e2e, 0.95), "market_e2e_max_s": float(e2e.max()),
                    "forecast_call_ms_p50": pct(b["latency_ms"], 0.5), "forecast_call_ms_p95": pct(b["latency_ms"], 0.95),
                    "model_ms_p50": pct(b["server_ms"], 0.5), "forecast_via": ",".join(sorted(fc["via"].unique()))})
    if len(nf):
        nf["session_date"] = nf["session_date"].astype(str)
        t = nf.groupby("session_date")["created_at"].min()
        e2e_n = (pd.to_datetime(t, utc=True) - closes.reindex(t.index)).dt.total_seconds().dropna()
        row.update({"news_feat_e2e_p50_s": pct(e2e_n, 0.5), "news_feat_e2e_p95_s": pct(e2e_n, 0.95),
                    "news_feat_e2e_max_s": float(e2e_n.max()), "n_news_feature_sessions": len(t)})
    # Lượt hợp lệ khi job xử lý hết: mọi tin đã phát đều được gán nhãn, mọi phiên đều có dự báo và feature tin.
    row["complete"] = bool(row.get("n_news", 0) == len(raw) and len(fc) and fc["session_date"].nunique() == len(closes)
                           and row.get("n_news_feature_sessions", 0) == len(closes))
    if not row["complete"]:
        print("CẢNH BÁO: lượt này chưa xử lý hết dữ liệu (job dừng sớm?), số đo không dùng được", flush=True)
    df = pd.DataFrame([row]).reindex(columns=COLUMNS)
    df.round(4).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    print(json.dumps(row, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
