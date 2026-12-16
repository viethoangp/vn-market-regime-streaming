#!/usr/bin/env bash
# Chạy job Spark gọi FastAPI dự báo regime, ghi TimescaleDB (driver ở spark-master, executor ở spark-worker).
#   bash scripts/run_forecast.sh --prefix replay. --name replay --once
# Cần chạy trước: docker compose up -d (gồm timescaledb, regime-api)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec docker compose exec -T spark-master spark-submit --master spark://spark-master:7077 \
    --conf spark.executor.memory=512m --conf spark.driver.memory=768m --conf spark.cores.max=1 \
    /app/streaming/forecast_job.py "$@"
