#!/usr/bin/env bash
# Chạy job Spark tính feature tin mức phiên (features.events) từ news.enriched + market.features, ghi TimescaleDB.
#   bash scripts/run_news_features.sh --prefix rp2. --name rp2 --once
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec docker compose exec -T spark-master spark-submit --master spark://spark-master:7077 \
    --conf spark.executor.memory=512m --conf spark.driver.memory=1g --conf spark.cores.max=1 \
    /app/streaming/news_features_job.py "$@"
