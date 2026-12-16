"""Tiện ích dùng chung cho các job Spark Structured Streaming."""
import time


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
