#!/usr/bin/env bash
# Chạy job Spark tính feature giá trong container spark-master (driver ở đó, executor ở spark-worker).
#   bash scripts/run_market_features.sh --prefix replay. --name replay --once
# Cần chạy trước: docker compose up -d
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec docker compose exec -T spark-master spark-submit --master spark://spark-master:7077 \
    --conf spark.executor.memory=512m --conf spark.driver.memory=1g --conf spark.cores.max=1 \
    /app/streaming/market_features_job.py "$@"
