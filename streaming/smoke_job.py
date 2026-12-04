"""Job thử: đọc nến từ Kafka, gom theo mã bằng pandas trên executor, ghi kết quả về Kafka.

Đi đúng đường mà job thật sẽ dùng: Kafka -> readStream -> foreachBatch -> applyInPandas gọi hàm trong features/ -> Kafka.
Không chạy trực tiếp; scripts/smoke_kafka_spark.py gọi qua spark-submit.
"""
import sys

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

BAR_SCHEMA = "ticker string, date string, open double, high double, low double, close double, volume long, value_api double"
OUT_SCHEMA = "ticker string, n long, volume long, value double, python string, pandas string"


def summarize(pdf: pd.DataFrame) -> pd.DataFrame:
    import platform

    from features.clean_eod import clean_one

    pdf = pdf.assign(date=pd.to_datetime(pdf["date"])).sort_values("date").reset_index(drop=True)
    c = clean_one(pdf, is_index=False)
    return pd.DataFrame([{"ticker": pdf["ticker"].iat[0], "n": len(c), "volume": int(c["volume"].sum()),
                          "value": float(c["value"].sum()), "python": platform.python_version(), "pandas": pd.__version__}])


def main(in_topic: str, out_topic: str) -> None:
    spark = SparkSession.builder.appName("smoke").config("spark.sql.shuffle.partitions", "4").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    kafka = {"kafka.bootstrap.servers": "kafka:9092"}

    def handle(batch, batch_id: int) -> None:
        bars = batch.select(F.from_json(F.col("value").cast("string"), BAR_SCHEMA).alias("b")).select("b.*")
        out = bars.groupBy("ticker").applyInPandas(summarize, OUT_SCHEMA)
        (out.select(F.col("ticker").alias("key"), F.to_json(F.struct("*")).alias("value"))
            .write.format("kafka").options(**kafka).option("topic", out_topic).save())

    stream = (spark.readStream.format("kafka").options(**kafka).option("subscribe", in_topic)
              .option("startingOffsets", "earliest").load())
    q = (stream.writeStream.foreachBatch(handle).option("checkpointLocation", f"/spark-data/checkpoints/{in_topic}")
         .trigger(availableNow=True).start())
    q.awaitTermination()
    spark.stop()


if __name__ == "__main__":
    main(*sys.argv[1:3])
