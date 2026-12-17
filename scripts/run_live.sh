#!/usr/bin/env bash
# Bật pipeline Spark cho chế độ live (topic live.*, do ingest/live_bars.py và ingest/live_news.py gửi vào), chạy liên tục:
#   feature giá -> dự báo (model chính + model đủ 4 nguồn) ; gán nhãn tin (ONNX) -> feature tin.
#   bash scripts/run_live.sh [tên lần chạy=live] [phiên cuối nạp sẵn lịch sử tin=ngày tin mới nhất đã gán nhãn offline]
# Lần đầu với một tên: nạp sẵn lịch sử tin (scripts/seed_news_state.py). Chạy lại cùng tên thì tiếp tục từ checkpoint.
# live_news gửi mốc watermark sau mỗi lượt đọc RSS, nên feature tin của phiên d được tính khi mốc qua 15:00; nếu mốc không
# tới (feed lỗi), tính ép sau khi có feature giá của d MAX_WAIT giây (mặc định 1200; ghi cờ forced). Dừng: docker compose exec spark-master pkill -f "name $NAME"
# hoặc docker compose restart spark-master spark-worker (dừng mọi job). Log: logs/live/<tên>/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
NAME=${1:-live}; PREFIX=live.; MAX_WAIT=${MAX_WAIT:-1200}
LOG=logs/live/$NAME; mkdir -p "$LOG"
if ! docker compose exec -T spark-master test -e "/spark-data/state/news-$NAME"; then
    # mặc định: phiên cuối không sau ngày tin mới nhất trong bảng tin đã gán nhãn offline
    UNTIL=${2:-$(.venv/bin/python -c "
import pandas as pd
from features.market import load_market_features
from ingest.config import PROCESSED_DIR
last = pd.read_parquet(PROCESSED_DIR / 'news' / 'enriched__news-v1.parquet', columns=['published_date'])['published_date'].max()
idx = load_market_features().index
print(idx[idx <= pd.Timestamp(last)][-1].date())")}
    .venv/bin/python scripts/seed_news_state.py --name "$NAME" --until "$UNTIL"
fi
.venv/bin/python -c "from ingest.replay import Topics, ensure_topics; ensure_topics(Topics.with_prefix('$PREFIX'))"
start_job() { local log=$1; shift; setsid nohup env "$@" < /dev/null >> "$LOG/$log.log" 2>&1 & }
start_job market bash scripts/run_market_features.sh --prefix "$PREFIX" --name "$NAME"
start_job forecast bash scripts/run_forecast.sh --prefix "$PREFIX" --name "$NAME" --tracks price full
start_job enrich NEWS_CORES=1 bash scripts/run_news_enrich.sh --prefix "$PREFIX" --name "$NAME" --partitions 1 --onnx-threads 2
start_job news_features bash scripts/run_news_features.sh --prefix "$PREFIX" --name "$NAME" --max-wait-seconds "$MAX_WAIT"
echo "Đã bật 4 job ($NAME), log ở $LOG/"
