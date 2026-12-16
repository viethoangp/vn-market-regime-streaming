"""Tiện ích dùng chung cho các job Spark Structured Streaming (không import pyspark, để test được ngoài Spark)."""
import time

import requests

# Trạng thái của streaming/news_features_job.py (cũng dùng ở scripts/seed_news_state.py)
NEWS_ART_COLS = ["url_hash", "source", "category", "title", "published_at", "published_date", "time_precision", "event_time",
                 "event", "group", "event_conf", "mkt_sent", "ticker_sents", "is_market", "model_id", "kafka_ts", "enriched_at",
                 "enrich_ms", "worker"]
NEWS_FEATURE_VERSION = "news-v1"
NEWS_CLOSE = "15:00:00+07:00"
NEWS_KEEP = 70                     # số phiên lịch sử giữ lại (feature tin nhìn 60 phiên)


def trim_state(calendar: list[str], pending: dict, articles):
    """Bỏ lịch sử cũ của news_features_job: giữ NEWS_KEEP phiên tính tới phiên CHỜ SỚM NHẤT (chưa có chờ: phiên cuối) và
    mọi phiên sau đó, cùng tin từ phiên đầu được giữ. Lịch gồm cả phiên đang chờ, nên không được giữ theo phiên cuối của
    lịch: khi nhiều phiên cùng chờ (replay, job chạy lại sau thời gian dừng) sẽ mất lịch sử của các phiên chờ đầu tiên."""
    if not calendar:
        return calendar, articles
    anchor = min(pending) if pending else calendar[-1]
    i = calendar.index(anchor) if anchor in calendar else len(calendar) - 1
    keep = calendar[max(0, i - NEWS_KEEP + 1):]
    if len(articles):
        articles = articles[articles["published_date"] >= keep[0]].reset_index(drop=True)
    return keep, articles


def await_query(q, idle_seconds: float = 0, poll: float = 2.0) -> None:
    """Chờ query. idle_seconds > 0: tự dừng khi đã xử lý ít nhất một batch có dữ liệu và sau đó idle_seconds giây liên tục
    không có dữ liệu mới (dùng cho load test: phát có nhịp rồi tự dừng khi xử lý hết)."""
    if idle_seconds <= 0:
        q.awaitTermination()
        return
    seen, last_data, last_batch = False, time.time(), None
    while q.isActive:
        q.awaitTermination(poll)
        p = q.lastProgress          # khi không có dữ liệu Spark không chạy batch mới: lastProgress giữ batch cũ
        if p and p.get("batchId") != last_batch:
            last_batch = p.get("batchId")
            if p.get("numInputRows", 0) > 0:
                seen, last_data = True, time.time()
        # Một batch lớn (tin dồn khi quá tải) có thể chạy nhiều phút mà lastProgress chưa đổi: đang xử lý dữ liệu thì
        # chưa tính là rảnh. Chỉ isTriggerActive thì không đủ: khi không có dữ liệu, trigger vẫn chạy mỗi lần kiểm tra
        # offset, và nếu lần nào cũng trùng lúc kiểm tra thì job không bao giờ dừng.
        st = q.status
        if st.get("isTriggerActive") and st.get("isDataAvailable"):
            last_data = time.time()
        if seen and time.time() - last_data > idle_seconds:
            q.stop()
            break


def api_features(url: str, horizons: list[int], track: str) -> dict[int, list[str]]:
    """Danh sách feature của model mà API sẽ chọn (mới nhất theo horizon trong track), để chỉ gửi đúng các cột đó."""
    metas = requests.get(f"{url}/models", timeout=30).json()
    out = {}
    for h in horizons:
        cands = [m for m in metas if int(m["horizon"]) == h and m.get("track", "price") == track]
        if not cands:
            raise RuntimeError(f"API không có model H={h}, track={track}")
        out[h] = max(cands, key=lambda m: m["trained_at"])["features"]
    return out


def joined_features(conn, run: str, dates: list[str]) -> list[dict]:
    """Phiên trong dates đã có cả feature giá lẫn feature tin (bản mới nhất của mỗi bảng) -> [{date, features, feature_at}]."""
    if not dates:
        return []
    q = ("SELECT DISTINCT ON (session_date) session_date::text, features, created_at FROM {t} "
         "WHERE run = %s AND session_date = ANY(%s::date[]) ORDER BY session_date, created_at DESC")
    mk = {d: f for d, f, _ in conn.execute(q.format(t="market_features"), (run, dates)).fetchall()}
    nw = {d: (f, t) for d, f, t in conn.execute(q.format(t="news_features"), (run, dates)).fetchall()}
    return [{"date": d, "features": {**mk[d], **nw[d][0]}, "feature_at": nw[d][1]} for d in sorted(mk) if d in nw]
