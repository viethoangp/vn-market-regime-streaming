"""Job Spark Structured Streaming: feature giá từ Kafka -> gọi FastAPI (served AI) -> TimescaleDB + Kafka.

Đọc <prefix>market.features (do streaming/market_features_job.py ghi), mỗi micro-batch (foreachBatch):
  1. lấy dòng feature mới nhất của mỗi phiên trong batch
  2. với mỗi horizon: một request POST /predict cho cả batch (FastAPI regime-api), đo thời gian round-trip và
     thời gian xử lý phía server (header X-Process-Time-Ms)
  3. ghi feature và dự báo vào TimescaleDB (bảng chỉ ghi thêm, trùng khóa thì bỏ qua) và ra <prefix>regime.forecast
API lỗi thì thử lại 3 lần rồi dừng job; chạy lại sẽ tiếp tục từ checkpoint, không mất hay trùng dự báo.

Hai chế độ (--mode), cùng model và cùng quy tắc chọn model (mới nhất theo horizon), để so sánh embedded với served:
- api (mặc định): driver gửi POST /predict tới FastAPI regime-api (served AI), via = "api"
- embedded (thêm 16/12): model LightGBM nạp thẳng trong Python worker của executor (mapInPandas, models.regime.artifact,
  nạp một lần mỗi worker), via = "embedded". latency_ms = thời gian cả bước dự báo trên Spark (gửi xuống executor, dự báo,
  thu về); server_ms = thời gian riêng phần dự báo trong executor.

Hai nhánh (--tracks, thêm 16/12), mỗi nhánh dùng model mới nhất của track đó (models.regime.artifact.latest_for):
- price (mặc định): model chính, chỉ feature giá; dự báo ngay khi có feature giá của phiên.
- full: model "đủ 4 nguồn" (giá + sự kiện + sentiment + entity, models/regime/train_full.py), chạy song song để minh họa.
  Đọc thêm <prefix>news.features (streaming/news_features_job.py, cùng --name). Phiên d được dự báo khi đã có CẢ feature
  giá lẫn feature tin của d; ghép bằng TimescaleDB (market_features do job này ghi, news_features do job tin ghi, cùng
  run), nên thứ tự hai topic tới không quan trọng và dừng rồi chạy lại không mất trạng thái. feature_at = lúc feature
  tin vào database (thường là phần tới sau).

Chạy trong container (scripts/run_forecast.sh):
  spark-submit --master spark://spark-master:7077 /app/streaming/forecast_job.py --prefix replay. --name replay [--once]
      [--mode embedded] [--tracks price full]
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

from streaming.common import api_features, await_query, joined_features

CLASSES = ["bull", "bear", "sideways", "high_vol"]
SESSION_CLOSE = "15:00:00+07:00"


def post_predict(url: str, horizon: int, rows: list[dict], retries: int = 3, track: str = "price") -> tuple[dict, float, float]:
    body = {"horizon": horizon, "track": track, "rows": rows}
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


EMB_SCHEMA = ("date string, horizon int, model_id string, label_version string, label string, p_bull double, p_bear double, "
              "p_sideways double, p_high_vol double, server_ms double")
MODEL_DIR = os.environ.get("REGIME_MODEL_DIR_SPARK", "/app/data/models/regime")


def make_predictor(model_dir: str, horizons: list[int], track: str = "price"):
    def run(it):
        from models.regime.artifact import cached_models, latest_for
        models = cached_models(model_dir)
        for pdf in it:
            if pdf.empty:
                continue
            feats = pd.DataFrame([json.loads(x) for x in pdf["features"]]).astype(float)
            out = []
            for h in horizons:
                m = latest_for(models, h, track)
                t0 = time.perf_counter()
                proba = m.predict_proba(feats)
                labels = m.decide(proba)
                ms = (time.perf_counter() - t0) * 1000
                for d, lab, p in zip(pdf["date"], labels, proba):
                    out.append((d, h, m.model_id, m.meta["label_version"], lab, *map(float, p), ms))
            yield pd.DataFrame(out, columns=[c.split(" ")[0] for c in EMB_SCHEMA.split(", ")])
    return run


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
    ap.add_argument("--stop-when-idle", type=float, default=0, help="> 0: tự dừng sau N giây không có dữ liệu mới (load test)")
    ap.add_argument("--mode", choices=["api", "embedded"], default="api")
    ap.add_argument("--tracks", nargs="+", choices=["price", "full"], default=["price"],
                    help="nhánh dự báo: price (model chính) và/hoặc full (thêm feature tin, cần news_features_job cùng --name)")
    args = ap.parse_args()
    api = os.environ.get("REGIME_API_URL", "http://regime-api:8000")
    predictors = {t: make_predictor(MODEL_DIR, args.horizons, t) for t in args.tracks}
    feats_of = {t: api_features(api, args.horizons, t) for t in args.tracks} if args.mode == "api" else {}

    spark = SparkSession.builder.appName(f"forecast-{args.name}").config("spark.sql.shuffle.partitions", "2").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    kafka = {"kafka.bootstrap.servers": args.bootstrap}
    in_topic, news_topic, out_topic = (f"{args.prefix}market.features", f"{args.prefix}news.features",
                                       f"{args.prefix}regime.forecast")

    def predict(track: str, rows: list[dict], feature_at: dict) -> tuple[list, list, list]:
        """rows: [{date, features}] -> (dòng regime_forecast, message Kafka, độ trễ mỗi horizon)."""
        fc_rows, out_msgs, lat = [], [], []

        def add(d, h, model_id, label_version, label, pr, via, latency, server):
            fc_rows.append((f"{d} {SESSION_CLOSE}", d, args.name, h, model_id, label_version, label, pr["bull"], pr["bear"],
                            pr["sideways"], pr["high_vol"], via, len(rows), latency, server, feature_at.get(d)))
            out_msgs.append((d, json.dumps({"date": d, "horizon": h, "model_id": model_id, "label": label, "proba": pr,
                                            "run": args.name, "via": via, "track": track})))

        if args.mode == "embedded":
            t0 = time.perf_counter()
            inp = spark.createDataFrame([(r["date"], json.dumps(r["features"])) for r in rows], "date string, features string")
            res = inp.repartition(1).mapInPandas(predictors[track], EMB_SCHEMA).toPandas()
            latency = (time.perf_counter() - t0) * 1000
            lat = [latency] * len(args.horizons)
            for p in res.itertuples():
                pr = {"bull": p.p_bull, "bear": p.p_bear, "sideways": p.p_sideways, "high_vol": p.p_high_vol}
                add(p.date, int(p.horizon), p.model_id, p.label_version, p.label, pr, "embedded", latency, p.server_ms)
            return fc_rows, out_msgs, lat
        for h in args.horizons:
            cols = feats_of[track][h]
            body = [{"date": r["date"], "features": {k: r["features"].get(k) for k in cols}} for r in rows]
            res, latency, server = post_predict(api, h, body, track=track)
            lat.append(latency)
            for p in res["predictions"]:
                add(p["date"], h, res["model_id"], res["label_version"], p["label"], p["proba"], "api", latency, server)
        return fc_rows, out_msgs, lat

    def handle(batch, batch_id: int) -> None:
        t_batch = time.time()
        raw = batch.select("topic", F.col("value").cast("string").alias("v")).toPandas()
        if raw.empty:
            return
        mkt = [json.loads(v) for t, v in zip(raw["topic"], raw["v"]) if t == in_topic]
        news_dates = {json.loads(v)["date"] for t, v in zip(raw["topic"], raw["v"]) if t == news_topic}
        pdf = pd.DataFrame(mkt, columns=["date", "feature_version", "computed_at", "features"])
        pdf = pdf.drop_duplicates("date", keep="last").sort_values("date")
        rows = [{"date": r.date, "features": dict(r.features)} for r in pdf.itertuples()]
        feat_rows = [(f"{r.date} {SESSION_CLOSE}", r.date, args.name, r.feature_version, json.dumps(dict(r.features)))
                     for r in pdf.itertuples()]
        fc_rows, out_msgs, log = [], [], []
        if rows and "price" in args.tracks:
            f, m, lat = predict("price", rows, dict(zip(pdf["date"], pdf["computed_at"])))
            fc_rows += f
            out_msgs += m
            log.append("price " + ", ".join(f"H={h} {x:.1f}ms" for h, x in zip(args.horizons, lat)))
        with db_connect() as conn, conn.cursor() as cur:
            cur.executemany("INSERT INTO market_features (ts, session_date, run, feature_version, features) "
                            "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING", feat_rows)
            conn.commit()
            full = joined_features(conn, args.name, sorted(set(pdf["date"]) | news_dates)) if "full" in args.tracks else []
            if full:
                f, m, lat = predict("full", [{"date": r["date"], "features": r["features"]} for r in full],
                                    {r["date"]: r["feature_at"] for r in full})
                fc_rows += f
                out_msgs += m
                log.append(f"full {len(full)} phiên " + ", ".join(f"H={h} {x:.1f}ms" for h, x in zip(args.horizons, lat)))
            cur.executemany("INSERT INTO regime_forecast (ts, session_date, run, horizon, model_id, label_version, label, "
                            "p_bull, p_bear, p_sideways, p_high_vol, via, batch_rows, latency_ms, server_ms, feature_at) "
                            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING", fc_rows)
        if out_msgs:
            spark.createDataFrame(out_msgs, "key string, value string").write.format("kafka").options(**kafka) \
                .option("topic", out_topic).save()
        print(f"batch {batch_id}: {len(rows)} phiên giá, {len(news_dates)} phiên tin, {len(fc_rows)} dự báo"
              + (", " + "; ".join(log) if log else "") + f", tổng {time.time() - t_batch:.2f}s", flush=True)

    if args.mode == "embedded":    # nạp model trên executor trước (API cũng nạp model lúc khởi động), so sánh công bằng
        def warm(it):
            from models.regime.artifact import cached_models
            cached_models(MODEL_DIR)
            yield from it
        spark.range(1).repartition(1).mapInPandas(warm, "id long").collect()

    topics = in_topic + (f",{news_topic}" if "full" in args.tracks else "")
    stream = (spark.readStream.format("kafka").options(**kafka).option("subscribe", topics)
              .option("startingOffsets", "earliest").load())
    w = stream.writeStream.foreachBatch(handle).option("checkpointLocation", f"/spark-data/checkpoints/forecast-{args.name}")
    q = (w.trigger(availableNow=True) if args.once else w.trigger(processingTime="2 seconds")).start()
    await_query(q, args.stop_when_idle)
    spark.stop()


if __name__ == "__main__":
    main()
