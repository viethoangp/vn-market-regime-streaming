#!/usr/bin/env bash
# Chạy job Spark gán nhãn tin bằng PhoBERT ONNX trên executor (embedded AI), driver ở spark-master.
#   bash scripts/run_news_enrich.sh --prefix rp2. --name rp2 --once [--partitions 1] [--onnx-threads 2]
# Mỗi task gán nhãn chạy song song cần khoảng 2 GB RAM (Python worker nạp model); tắt Ollama trước khi chạy nhiều partition.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec docker compose exec -T spark-master spark-submit --master spark://spark-master:7077 \
    --conf spark.executor.memory=1g --conf spark.driver.memory=768m --conf spark.cores.max="${NEWS_CORES:-2}" \
    --conf spark.python.worker.reuse=true \
    /app/streaming/news_enrich_job.py "$@"
