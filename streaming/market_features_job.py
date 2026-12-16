"""Job Spark Structured Streaming: nến EOD từ Kafka -> feature giá (features.market) -> Kafka.

Đọc <prefix>market.bars (nến + bản ghi session_close do ingest/replay.py hoặc live gửi), mỗi micro-batch (foreachBatch):
  1. tách nến và bản ghi đóng phiên, gộp vào trạng thái (lịch sử nến WINDOW phiên gần nhất + các phiên đang chờ)
  2. phiên d "đủ" khi đã có bản ghi đóng phiên và đủ n_bars nến; xử lý các phiên đủ theo thứ tự ngày
  3. với mỗi phiên đủ: gọi đúng features.market.market_features trên WINDOW phiên cuối (giống offline, có parity test),
     ghi một dòng feature ra <prefix>market.features (key = ngày)
Trạng thái lưu ở /spark-data/state/<name>/ (parquet + json) cạnh checkpoint, nên dừng rồi chạy lại vẫn tiếp tục đúng.

Feature của một phiên cần nến của mọi mã trong phiên đó (độ rộng thị trường), nên bước 3 chạy trên driver bằng pandas;
Spark lo phần đọc Kafka, parse JSON và chia batch. Khối lượng mỗi phiên nhỏ (khoảng 100 nến).

Chạy trong container (scripts/run_market_features.sh gọi sẵn):
  spark-submit --master spark://spark-master:7077 /app/streaming/market_features_job.py --prefix replay. --name replay [--once]
"""
import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from streaming.common import await_query

from features.market import FEATURES, WINDOW, market_features

MSG_SCHEMA = ("type string, ticker string, date string, open double, high double, low double, close double, volume long, "
              "value double, no_trade boolean, suspect_jump boolean, n_bars long, warmup boolean, event_time string")
BAR_COLS = ["ticker", "date", "open", "high", "low", "close", "volume", "value", "no_trade", "suspect_jump"]
FEATURE_VERSION = "market-v1"


class State:
    """Lịch sử nến (đủ WINDOW phiên) + các phiên đang chờ đủ nến. Ghi xuống đĩa sau mỗi batch (ghi file tạm rồi đổi tên)."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        p = root / "bars.parquet"
        self.bars = pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=BAR_COLS)
        meta = json.loads((root / "meta.json").read_text()) if (root / "meta.json").exists() else {}
        self.closes: dict[str, dict] = meta.get("closes", {})      # ngày -> {n_bars, warmup}
        self.last_done: str | None = meta.get("last_done")

    def save(self) -> None:
        tmp = self.root / "bars.parquet.tmp"
        self.bars.to_parquet(tmp, index=False)
        os.replace(tmp, self.root / "bars.parquet")
        tmp = self.root / "meta.json.tmp"
        tmp.write_text(json.dumps({"closes": self.closes, "last_done": self.last_done}))
        os.replace(tmp, self.root / "meta.json")

    def add(self, bars: pd.DataFrame, closes: pd.DataFrame) -> None:
        if not bars.empty:
            bars = bars.assign(date=pd.to_datetime(bars["date"]))
            both = bars if self.bars.empty else pd.concat([self.bars, bars], ignore_index=True)
            self.bars = both.drop_duplicates(["ticker", "date"], keep="last").reset_index(drop=True)
        for r in closes.itertuples():
            if self.last_done is None or r.date > self.last_done:
                self.closes[r.date] = {"n_bars": int(r.n_bars), "warmup": bool(r.warmup)}

    def ready(self) -> list[str]:
        """Các phiên đủ nến, theo thứ tự; dừng ở phiên đầu tiên chưa đủ để không xử lý vượt."""
        out = []
        counts = self.bars.groupby(self.bars["date"].dt.strftime("%Y-%m-%d")).size() if len(self.bars) else pd.Series(dtype=int)
        for d in sorted(self.closes):
            if counts.get(d, 0) < self.closes[d]["n_bars"]:
                break
            out.append(d)
        return out

    def features_for(self, d: str) -> pd.Series:
        day = pd.Timestamp(d)
        hist = self.bars[self.bars["date"] <= day]
        index = hist[hist["ticker"] == "VNINDEX"]
        days = index["date"].sort_values().iloc[-WINDOW:]
        hist = hist[hist["date"].isin(days)]
        f = market_features(hist[hist["ticker"] == "VNINDEX"], hist[hist["ticker"] != "VNINDEX"])
        return f.loc[day]

    def trim(self) -> None:
        """Chỉ giữ WINDOW phiên gần nhất của VNINDEX (và nến của các mã trong các phiên đó)."""
        if not len(self.bars):
            return
        days = self.bars.loc[self.bars["ticker"] == "VNINDEX", "date"].sort_values().iloc[-WINDOW:]
        if len(days):
            self.bars = self.bars[self.bars["date"] >= days.iloc[0]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="replay.")
    ap.add_argument("--name", default="replay", help="tên lần chạy: thư mục checkpoint và trạng thái")
    ap.add_argument("--once", action="store_true", help="xử lý hết dữ liệu đang có rồi dừng (availableNow)")
    ap.add_argument("--bootstrap", default="kafka:9092")
    ap.add_argument("--stop-when-idle", type=float, default=0, help="> 0: tự dừng sau N giây không có dữ liệu mới (load test)")
    args = ap.parse_args()

    spark = SparkSession.builder.appName(f"market-features-{args.name}").config("spark.sql.shuffle.partitions", "4").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    kafka = {"kafka.bootstrap.servers": args.bootstrap}
    in_topic, out_topic = f"{args.prefix}market.bars", f"{args.prefix}market.features"
    state = State(Path("/spark-data/state") / args.name)

    def handle(batch, batch_id: int) -> None:
        t0 = time.time()
        msgs = batch.select(F.from_json(F.col("value").cast("string"), MSG_SCHEMA).alias("m")).select("m.*")
        pdf = msgs.toPandas()
        state.add(pdf.loc[pdf["type"] == "bar", BAR_COLS], pdf.loc[pdf["type"] == "session_close", ["date", "n_bars", "warmup"]])
        rows = []
        for d in state.ready():
            if not state.closes[d]["warmup"]:
                f = state.features_for(d)
                rows.append({"date": d, "feature_version": FEATURE_VERSION, "batch_id": batch_id,
                             "computed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                             "features": {k: (None if pd.isna(f[k]) else float(f[k])) for k in FEATURES}})
            state.last_done = d
            del state.closes[d]
        state.trim()
        if rows:
            out = spark.createDataFrame([(r["date"], json.dumps(r)) for r in rows], "key string, value string")
            out.write.format("kafka").options(**kafka).option("topic", out_topic).save()
        state.save()
        print(f"batch {batch_id}: {len(pdf)} bản ghi, {len(rows)} phiên có feature, chờ {len(state.closes)} phiên, "
              f"{time.time() - t0:.2f}s", flush=True)

    stream = (spark.readStream.format("kafka").options(**kafka).option("subscribe", in_topic)
              .option("startingOffsets", "earliest").option("maxOffsetsPerTrigger", 20000).load())
    w = stream.writeStream.foreachBatch(handle).option("checkpointLocation", f"/spark-data/checkpoints/{args.name}")
    q = (w.trigger(availableNow=True) if args.once else w.trigger(processingTime="2 seconds")).start()
    await_query(q, args.stop_when_idle)
    spark.stop()


if __name__ == "__main__":
    main()
