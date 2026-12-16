#!/usr/bin/env bash
# Một lượt load test: bật 4 job Spark (feature giá, dự báo, gán nhãn tin, feature tin) cho một bộ topic riêng, phát lại
# dữ liệu theo nhịp, chờ các job tự dừng khi hết dữ liệu, rồi tổng hợp số đo vào eval/load_test.csv.
#   bash scripts/load_test.sh <nhãn> <giây/phiên> <từ ngày> <tới ngày> [partitions=2] [onnx_threads=2] [api|embedded]
# LT_TAG=r2: hậu tố tên lượt (topic, checkpoint riêng) khi chạy lại cùng cấu hình.
# IDLE_NEWS (mặc định 600 giây): job feature tin chờ job gán nhãn, mà một batch gán nhãn khi quá tải có thể chạy nhiều phút.
# Ví dụ (1x = 60 giây mỗi phiên, tin của phiên rải đều trong 60 giây):
#   bash scripts/load_test.sh 1x 60 2026-10-01 2026-10-14
# Cần: docker compose up -d (kafka, spark, timescaledb, regime-api); tắt Ollama (RAM).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
label=$1; ss=$2; start=$3; end=$4; parts=${5:-2}; thr=${6:-2}; mode=${7:-api}
name="lt-${label}-p${parts}t${thr}-${mode}${LT_TAG:+-$LT_TAG}"; prefix="${name}."; idle=${IDLE:-90}
logdir="logs/load_test/${name}"; mkdir -p "$logdir"
echo "[$(date -u +%T)] $name: tạo topic, bật job"
.venv/bin/python -c "from ingest.replay import Topics, ensure_topics; ensure_topics(Topics.with_prefix('$prefix'))"
bash scripts/run_market_features.sh --prefix "$prefix" --name "$name" --stop-when-idle "$idle" > "$logdir/market.log" 2>&1 &
bash scripts/run_forecast.sh --prefix "$prefix" --name "$name" --mode "$mode" --stop-when-idle "$idle" > "$logdir/forecast.log" 2>&1 &
NEWS_CORES="$parts" bash scripts/run_news_enrich.sh --prefix "$prefix" --name "$name" --partitions "$parts" \
    --onnx-threads "$thr" --stop-when-idle "$idle" > "$logdir/enrich.log" 2>&1 &
bash scripts/run_news_features.sh --prefix "$prefix" --name "$name" --stop-when-idle "${IDLE_NEWS:-600}" > "$logdir/news_features.log" 2>&1 &
for _ in $(seq 120); do grep -q "nạp model" "$logdir/enrich.log" 2>/dev/null && break; sleep 3; done
sleep 20                                    # các job khác khởi động xong
echo "[$(date -u +%T)] $name: phát lại $start → $end, $ss giây/phiên"
.venv/bin/python -m ingest.replay --start "$start" --end "$end" --prefix "$prefix" --session-seconds "$ss" > "$logdir/replay.log" 2>&1
echo "[$(date -u +%T)] $name: chờ các job xử lý hết rồi tự dừng (không có dữ liệu mới ${idle}s)"
wait
.venv/bin/python -m eval.load_test --prefix "$prefix" --name "$name" --label "$label" --session-seconds "$ss" \
    --partitions "$parts" --onnx-threads "$thr" --mode "$mode" | tee "$logdir/result.json"
