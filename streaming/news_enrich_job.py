"""Job Spark Structured Streaming: tin thô -> PhoBERT ONNX (embedded AI, chạy trên executor) -> tin đã gán nhãn.

Đọc <prefix>news.raw (do ingest/replay.py hoặc ingest/live_news.py gửi), mỗi micro-batch (foreachBatch):
  1. tách tin và mốc watermark (type = watermark, gửi vào từng partition sau tin của mỗi phiên)
  2. tin: repartition(--partitions) rồi mapInPandas gọi đúng models.news.enrich.enrich (cùng hàm với bản offline):
     tách từ (pyvi) -> ONNX fp32 trên CPU: loại sự kiện 16 lớp, sentiment thị trường, sentiment từng mã (mã do linker
     từ điển tìm thấy). Model nạp một lần mỗi Python worker (models.news.enrich.cached_scorer).
  3. ghi tin đã gán nhãn ra <prefix>news.enriched (key = url_hash), XONG rồi mới ghi mốc watermark của từng partition
     nguồn (max event_time của mốc thấy trong batch). Hai lần ghi tuần tự, nên job đọc news.enriched thấy mốc của
     partition p thì mọi tin đứng trước mốc đó trong partition p đã có mặt.
Không đặt maxOffsetsPerTrigger: mỗi batch đọc tới offset mới nhất của mọi partition, mốc mới không bị vượt trước tin.

Đo hiệu năng: mỗi tin mang kafka_ts (lúc tin vào news.raw), enriched_at (lúc gán xong trên executor), enrich_ms (thời
gian gán trung bình mỗi bài trong lô đó), worker (host:pid của Python worker), để tính độ trễ và throughput.

Chạy trong container (scripts/run_news_enrich.sh):
  spark-submit ... /app/streaming/news_enrich_job.py --prefix rp2. --name rp2 [--once] [--partitions 2] [--onnx-threads 2]
"""
import argparse
import json
import os
import socket
import time

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from streaming.common import await_query

MSG_SCHEMA = ("type string, source string, category string, url_hash string, url string, title string, sapo string, "
              "published_at string, time_precision string, event_time string")
OUT_SCHEMA = ("url_hash string, source string, category string, title string, sapo string, published_at string, "
              "published_date string, time_precision string, event_time string, event string, `group` string, "
              "event_conf double, mkt_sent double, ticker_sents array<struct<ticker:string,sent:double>>, "
              "is_market boolean, model_id string, kafka_ts string, enriched_at string, enrich_ms double, worker string")
OUT_COLS = [c.split(" ")[0].strip("`") for c in OUT_SCHEMA.split(", ")]
MODEL_DIR = os.environ.get("NEWS_MODEL_DIR", "/app/data/models/news")


def make_enricher(model_dir: str, threads: int):
    def run(it):
        from models.news.enrich import cached_scorer, enrich
        scorer, linker = cached_scorer(model_dir, threads)
        worker = f"{socket.gethostname()}:{os.getpid()}"
        for pdf in it:
            if pdf.empty:
                continue
            t0 = time.time()
            # published_date = ngày (giờ VN) của event_time: tin có giờ -> giờ đăng; tin chỉ có ngày -> 23:59 ngày đó
            pdf = pdf.assign(published_date=pdf["event_time"].str[:10])
            out = enrich(pdf, scorer, linker)
            out["enrich_ms"] = (time.time() - t0) * 1000 / len(pdf)
            out["enriched_at"] = pd.Timestamp.now(tz="UTC").isoformat()
            out["worker"] = worker
            out["ticker_sents"] = [[{"ticker": x["ticker"], "sent": float(x["sent"])} for x in ts] for ts in out["ticker_sents"]]
            yield out[OUT_COLS]
    return run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="replay.")
    ap.add_argument("--name", default="replay", help="tên lần chạy: thư mục checkpoint")
    ap.add_argument("--model-id", default="news-v1")
    ap.add_argument("--partitions", type=int, default=2, help="số task gán nhãn song song mỗi batch")
    ap.add_argument("--onnx-threads", type=int, default=2, help="số luồng onnxruntime mỗi Python worker")
    ap.add_argument("--trigger-seconds", type=float, default=2.0)
    ap.add_argument("--once", action="store_true", help="xử lý hết dữ liệu đang có rồi dừng (availableNow)")
    ap.add_argument("--bootstrap", default="kafka:9092")
    ap.add_argument("--stop-when-idle", type=float, default=0, help="> 0: tự dừng sau N giây không có dữ liệu mới (load test)")
    args = ap.parse_args()

    spark = SparkSession.builder.appName(f"news-enrich-{args.name}").config("spark.sql.shuffle.partitions", "2").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    kafka = {"kafka.bootstrap.servers": args.bootstrap}
    in_topic, out_topic = f"{args.prefix}news.raw", f"{args.prefix}news.enriched"
    enricher = make_enricher(f"{MODEL_DIR}/{args.model_id}", args.onnx_threads)

    def handle(batch, batch_id: int) -> None:
        t0 = time.time()
        msgs = batch.select(F.col("partition"), F.date_format(F.col("timestamp"), "yyyy-MM-dd'T'HH:mm:ss.SSSXXX").alias("kafka_ts"),
                            F.from_json(F.col("value").cast("string"), MSG_SCHEMA).alias("m")).select("partition", "kafka_ts", "m.*")
        msgs = msgs.persist()
        marks = msgs.filter(F.col("type") == "watermark").groupBy("partition").agg(F.max("event_time").alias("event_time")).collect()
        news = msgs.filter(F.col("type") == "news").drop("type", "partition").dropDuplicates(["url_hash"])
        n = news.count()
        if n:
            enriched = news.repartition(args.partitions).mapInPandas(enricher, OUT_SCHEMA)
            (enriched.select(F.col("url_hash").alias("key"), F.to_json(F.struct(F.lit("news").alias("type"), "*")).alias("value"))
             .write.format("kafka").options(**kafka).option("topic", out_topic).save())
        if marks:
            wm = [(f"__watermark__{r['partition']}", json.dumps({"type": "watermark", "source_partition": int(r["partition"]),
                                                                  "event_time": r["event_time"]})) for r in marks]
            spark.createDataFrame(wm, "key string, value string").write.format("kafka").options(**kafka) \
                .option("topic", out_topic).save()
        msgs.unpersist()
        el = time.time() - t0
        print(f"batch {batch_id}: {n} tin, {len(marks)} mốc, {el:.2f}s" + (f" ({n / el:.1f} tin/s)" if n else ""), flush=True)

    # Nạp sẵn model trên các Python worker trước khi đọc stream (khoảng 12–25 s mỗi worker), để thời gian nạp không lẫn
    # vào độ trễ của các tin đầu tiên khi đo hiệu năng.
    t_warm = time.time()

    def warm(it):
        from models.news.enrich import cached_scorer
        cached_scorer(f"{MODEL_DIR}/{args.model_id}", args.onnx_threads)
        for pdf in it:
            yield pdf.assign(worker=f"{socket.gethostname()}:{os.getpid()}")

    ws = spark.range(args.partitions).repartition(args.partitions).mapInPandas(warm, "id long, worker string").collect()
    print(f"nạp model trên {len({r['worker'] for r in ws})} Python worker: {time.time() - t_warm:.1f}s", flush=True)

    stream = (spark.readStream.format("kafka").options(**kafka).option("subscribe", in_topic)
              .option("startingOffsets", "earliest").load())
    w = stream.writeStream.foreachBatch(handle).option("checkpointLocation", f"/spark-data/checkpoints/news-enrich-{args.name}")
    q = (w.trigger(availableNow=True) if args.once else w.trigger(processingTime=f"{args.trigger_seconds} seconds")).start()
    await_query(q, args.stop_when_idle)
    spark.stop()


if __name__ == "__main__":
    main()
