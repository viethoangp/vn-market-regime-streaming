"""Client API công khai của Vietcap (VCI). Không có tài liệu chính thức, nên có thể thay đổi bất cứ lúc nào.

Copy từ VN_Stock_Portfolio/src/vci.py (không dùng vnstock vì gói này đã bị PyPI cách ly).
"""
import logging
import time

import requests

from ingest.config import MAX_RETRIES, SLEEP_SECONDS

BASE = "https://trading.vietcap.com.vn/api"
HEADERS = {
    "Referer": "https://trading.vietcap.com.vn/",
    "Origin": "https://trading.vietcap.com.vn",
    "User-Agent": "Mozilla/5.0",
}
log = logging.getLogger(__name__)


def call(method: str, path: str, **kwargs):
    """Gọi API, thử lại tối đa MAX_RETRIES lần (backoff mũ), nghỉ SLEEP_SECONDS sau mỗi lần gọi thành công."""
    url = path if path.startswith("http") else BASE + path
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.request(method, url, headers=HEADERS, timeout=30, **kwargs)
            r.raise_for_status()
            time.sleep(SLEEP_SECONDS)
            return r.json()
        except (requests.RequestException, ValueError) as e:
            log.warning("Lỗi %s %s (lần %d/%d): %s", method, path, attempt, MAX_RETRIES, e)
            time.sleep(SLEEP_SECONDS * 2 ** attempt)
    raise RuntimeError(f"Gọi {path} thất bại sau {MAX_RETRIES} lần")


def group_symbols(group: str) -> list[str]:
    """Danh sách mã trong rổ hiện tại (VN30, VN100...)."""
    return [x["symbol"] for x in call("GET", "/price/symbols/getByGroup", params={"group": group})]


def ohlcv(symbol: str, time_frame: str, to_ts: int, count_back: int):
    """Nến OHLCV (giá điều chỉnh, đơn vị đồng; chỉ số tính bằng điểm), count_back nến tính lùi từ to_ts.

    time_frame: "ONE_DAY", "ONE_HOUR", "ONE_MINUTE".
    """
    body = {"timeFrame": time_frame, "symbols": [symbol], "to": to_ts, "countBack": count_back}
    data = call("POST", "/chart/OHLCChart/gap-chart", json=body)
    return data[0] if data else None


def daily_ohlcv(symbol: str, to_ts: int, count_back: int):
    return ohlcv(symbol, "ONE_DAY", to_ts, count_back)
