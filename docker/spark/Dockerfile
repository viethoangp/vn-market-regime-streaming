# Spark master, worker và driver dùng chung image này.
FROM python:3.11-slim-bookworm
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps curl \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
ENV SPARK_HOME=/usr/local/lib/python3.11/site-packages/pyspark \
    PYSPARK_PYTHON=python3 PYTHONPATH=/app PYTHONDONTWRITEBYTECODE=1
# Tải sẵn connector Kafka vào image để chạy được khi không có mạng (lz4, snappy, hadoop đã có trong Spark).
RUN set -eu; echo 'print("ok")' > /tmp/noop.py; \
    v=$(python -c "import pyspark; print(pyspark.__version__)"); \
    spark-submit --master 'local[1]' --conf spark.jars.ivy=/tmp/ivy \
        --packages "org.apache.spark:spark-sql-kafka-0-10_2.13:$v" /tmp/noop.py; \
    for a in spark-sql-kafka-0-10 spark-token-provider-kafka-0-10 kafka-clients commons-pool2; do \
        cp /tmp/ivy/jars/*"$a"*.jar "$SPARK_HOME/jars/"; done; \
    rm -rf /tmp/ivy /tmp/noop.py
WORKDIR /app
COPY requirements-extra.txt /tmp/requirements-extra.txt
RUN pip install --no-cache-dir -r /tmp/requirements-extra.txt
# LightGBM (forecast_job --mode embedded) cần OpenMP runtime. Lớp riêng ở cuối để không phải build lại các lớp trên.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
