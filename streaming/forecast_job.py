"""Job Spark Structured Streaming: feature giá từ Kafka -> gọi FastAPI (served AI) -> TimescaleDB + Kafka.

Đọc <prefix>market.features (do streaming/market_features_job.py ghi), mỗi micro-batch (foreachBatch):
  1. lấy dòng feature mới nhất của mỗi phiên trong batch
  2. với mỗi horizon: một request POST /predict cho cả batch (FastAPI regime-api), đo thời gian round-trip và
     thời gian xử lý phía server (header X-Process-Time-Ms)
  3. ghi feature và dự báo vào TimescaleDB (bảng chỉ ghi thêm, trùng khóa thì bỏ qua) và ra <prefix>regime.forecast
API lỗi thì thử lại 3 lần rồi dừng job; chạy lại sẽ tiếp tục từ checkpoint, không mất hay trùng dự báo.

Chạy trong container (scripts/run_forecast.sh):
  spark-submit --master spark://spark-master:7077 /app/streaming/forecast_job.py --prefix replay. --name replay [--once]
"""
import argparse
import json
import os
import time

import pandas as pd
import psycopg
import requests
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

MSG_SCHEMA = "date string, feature_version string, computed_at string, features map<string,double>"
CLASSES = ["bull", "bear", "sideways", "high_vol"]
SESSION_CLOSE = "15:00:00+07:00"


def post_predict(url: str, horizon: int, rows: list[dict], retries: int = 3) -> tuple[dict, float, float]:
    body = {"horizon": horizon, "rows": rows}
    for attempt in range(retries):
        try:
            t0 = time.perf_counter()
            r = requests.post(f"{url}/predict", json=body, timeout=30)
            latency = (time.perf_counter() - t0) * 1000
            r.raise_for_status()
            return r.json(), latency, float(r.headers.get("X-Process-Time-Ms", "nan"))
        except requests.RequestException as e:
            if attempt == retries - 1 or (isinstance(e, requests.HTTPError) and e.response.status_code < 500):
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def db_connect() -> psycopg.Connection:
    return psycopg.connect(host=os.environ["TSDB_HOST"], port=os.environ.get("TSDB_PORT", "5432"), user=os.environ["TSDB_USER"],
                           password=os.environ["TSDB_PASSWORD"], dbname=os.environ["TSDB_DB"], autocommit=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="replay.")
    ap.add_argument("--name", default="replay", help="tên lần chạy: checkpoint và cột run trong database")
    ap.add_argument("--horizons", type=int, nargs="+", default=[20, 5])
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--bootstrap", default="kafka:9092")
    args = ap.parse_args()
    api = os.environ.get("REGIME_API_URL", "http://regime-api:8000")

    spark = SparkSession.builder.appName(f"forecast-{args.name}").config("spark.sql.shuffle.partitions", "2").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    kafka = {"kafka.bootstrap.servers": args.bootstrap}
    in_topic, out_topic = f"{args.prefix}market.features", f"{args.prefix}regime.forecast"

    def handle(batch, batch_id: int) -> None:
        t_batch = time.time()
        pdf = batch.select(F.from_json(F.col("value").cast("string"), MSG_SCHEMA).alias("m")).select("m.*").toPandas()
        if pdf.empty:
            return
        pdf = pdf.drop_duplicates("date", keep="last").sort_values("date")
        rows = [{"date": r.date, "features": dict(r.features)} for r in pdf.itertuples()]
        feat_rows = [(f"{r.date} {SESSION_CLOSE}", r.date, args.name, r.feature_version, json.dumps(dict(r.features)))
                     for r in pdf.itertuples()]
        fc_rows, out_msgs, lat = [], [], []
        computed = dict(zip(pdf["date"], pdf["computed_at"]))
        for h in args.horizons:
            res, latency, server = post_predict(api, h, rows)
            lat.append(latency)
            for p in res["predictions"]:
                pr = p["proba"]
                fc_rows.append((f"{p['date']} {SESSION_CLOSE}", p["date"], args.name, h, res["model_id"], res["label_version"],
                                p["label"], pr["bull"], pr["bear"], pr["sideways"], pr["high_vol"], "api", len(rows),
                                latency, server, computed.get(p["date"])))
                out_msgs.append((p["date"], json.dumps({"date": p["date"], "horizon": h, "model_id": res["model_id"],
                                                        "label": p["label"], "proba": pr, "run": args.name, "via": "api"})))
        with db_connect() as conn, conn.cursor() as cur:
            cur.executemany("INSERT INTO market_features (ts, session_date, run, feature_version, features) "
                            "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING", feat_rows)
            cur.executemany("INSERT INTO regime_forecast (ts, session_date, run, horizon, model_id, label_version, label, "
                            "p_bull, p_bear, p_sideways, p_high_vol, via, batch_rows, latency_ms, server_ms, feature_at) "
                            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING", fc_rows)
        spark.createDataFrame(out_msgs, "key string, value string").write.format("kafka").options(**kafka) \
            .option("topic", out_topic).save()
        print(f"batch {batch_id}: {len(rows)} phiên, {len(fc_rows)} dự báo, API "
              + ", ".join(f"H={h} {x:.1f}ms" for h, x in zip(args.horizons, lat)) + f", tổng {time.time() - t_batch:.2f}s", flush=True)

    stream = (spark.readStream.format("kafka").options(**kafka).option("subscribe", in_topic)
              .option("startingOffsets", "earliest").load())
    w = stream.writeStream.foreachBatch(handle).option("checkpointLocation", f"/spark-data/checkpoints/forecast-{args.name}")
    q = (w.trigger(availableNow=True) if args.once else w.trigger(processingTime="2 seconds")).start()
    q.awaitTermination()
    spark.stop()


if __name__ == "__main__":
    main()
