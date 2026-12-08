#!/usr/bin/env bash
# Cập nhật dữ liệu và ghi dự báo regime mỗi ngày giao dịch. Chạy sau 15:00 (giờ VN), tay hoặc bằng Windows Task Scheduler:
#   bash ~/projects/se363/scripts/daily_update.sh
#
# Thứ tự:
#   1. giá: crawl_eod → crawl_intraday → clean_eod → regime_labels → daily_forecast --local
#   2. tin: crawl_news (lớp 1) → crawl_articles (lớp 2, hai nguồn song song)
# Bước giá lỗi thì bỏ các bước giá phía sau (không dự báo trên dữ liệu cũ) nhưng vẫn chạy phần tin, và ngược lại.
# Dự báo bù mọi phiên trong 14 ngày gần nhất còn thiếu; phiên không phải hôm nay ghi mode=backfill.
# Log: logs/daily_update.log. Mã thoát khác 0 nếu có bước lỗi.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PY:-$ROOT/.venv/bin/python}"
mkdir -p logs
LOG="${LOG:-$ROOT/logs/daily_update.log}"
exec >>"$LOG" 2>&1

# Không cho hai lần chạy chồng nhau (ví dụ Task Scheduler chạy bù trong lúc đang chạy tay).
exec 9>"$ROOT/logs/.daily_update.lock"
if ! flock -n 9; then
    echo "$(date -Is) đang có một lần chạy khác, bỏ qua"
    exit 0
fi

FAILED=()
step() {  # step <tên> <lệnh...>
    local name="$1"; shift
    echo "$(date -Is) ▶ $name"
    "$@"
    local rc=$?
    if ((rc == 0)); then
        echo "$(date -Is) ✓ $name"
    else
        echo "$(date -Is) ✗ $name (mã $rc)"
        FAILED+=("$name")
        return 1
    fi
}

echo "===== $(date -Is) bắt đầu (giờ VN: $(TZ=Asia/Ho_Chi_Minh date '+%a %d/%m %H:%M')) ====="

prices() {
    step crawl_eod "$PY" -m ingest.crawl_eod &&
    step crawl_intraday "$PY" -m ingest.crawl_intraday &&
    step clean_eod "$PY" -m features.clean_eod &&
    step regime_labels "$PY" -m features.regime_labels &&
    step daily_forecast "$PY" -m serving.daily_forecast --local --since "$(TZ=Asia/Ho_Chi_Minh date -d '-14 days' +%F)"
}

news() {
    step crawl_news "$PY" -m ingest.crawl_news --source all || return 1
    if pgrep -f '^\S*python\S* -m ingest[.]crawl_articles' >/dev/null; then
        echo "$(date -Is) crawl_articles đang chạy ở nơi khác, bỏ qua lớp 2 lần này"
        return 0
    fi
    "$PY" -m ingest.crawl_articles --source vnexpress > logs/update_vnexpress.out 2>&1 &
    local vne=$!
    step crawl_articles_cafef bash -c '"$0" -m ingest.crawl_articles --source cafef > logs/update_cafef.out 2>&1' "$PY"
    if wait "$vne"; then echo "$(date -Is) ✓ crawl_articles_vnexpress"; else FAILED+=(crawl_articles_vnexpress); fi
}

prices
news

if ((${#FAILED[@]})); then
    echo "===== $(date -Is) xong, LỖI: ${FAILED[*]} ====="
    exit 1
fi
echo "===== $(date -Is) xong, không lỗi ====="
