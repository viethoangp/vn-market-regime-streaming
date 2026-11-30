"""Cấu hình chung cho ingest. Đường dẫn và tham số đọc từ biến môi trường (.env), không viết cứng."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _path(name: str, default: str) -> Path:
    p = Path(os.getenv(name, default)).expanduser()
    return p if p.is_absolute() else (ROOT / p).resolve()


DATA_DIR = _path("DATA_DIR", "data")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"  # dữ liệu đã làm sạch, nhãn: tính lại được từ raw
REFERENCE_DIR = DATA_DIR / "reference"
LOG_DIR = _path("LOG_DIR", "logs")

SLEEP_SECONDS = float(os.getenv("VCI_SLEEP_SECONDS", "1.0"))
MAX_RETRIES = int(os.getenv("VCI_MAX_RETRIES", "3"))

NEWS_SLEEP_SECONDS = float(os.getenv("NEWS_SLEEP_SECONDS", "1.5"))
NEWS_MAX_RETRIES = int(os.getenv("NEWS_MAX_RETRIES", "4"))
NEWS_USER_AGENT = os.getenv("NEWS_USER_AGENT", "Mozilla/5.0 (X11; Linux x86_64) research-crawler")

START_DATE = "2021-01-01"
# Chỉ số lấy sớm hơn để có đủ quá khứ (252 + 20 phiên) tính ngưỡng nhãn regime cho phiên đầu 2021.
INDEX_START_DATE = "2019-10-01"
INDEX_CODES = ["VNINDEX", "VN30"]
MARKET_TZ = "Asia/Ho_Chi_Minh"
SESSION_CLOSE = "15:00"  # sau giờ này mới coi nến ngày hôm nay là đã chốt
