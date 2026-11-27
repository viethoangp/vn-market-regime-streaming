"""Lưu nến 1 phút (VN100 theo stock_list.csv + VNINDEX, VN30) từ API Vietcap.

API hiện giữ nến 1 phút từ 11/09/2023 (kiểm tra 27/11/2026). Chưa biết đây là mốc cố định hay một cửa sổ trượt,
nên script lưu lại toàn bộ và chạy hằng ngày sau giờ đóng cửa để không mất dữ liệu.

Cách chạy:
- Lần đầu (chưa có file của mã): lấy hết lịch sử API còn giữ, phân trang ngược bằng tham số `to`.
- Các lần sau: lấy từ ngày cuối đã lưu lùi lại OVERLAP_DAYS phiên, rồi gộp vào file.
- Giá là giá *điều chỉnh* (đã kiểm tra: close nến cuối ngày khớp EOD mới, lệch EOD cũ khi mã chia cổ tức).
  Nếu đoạn trùng giữa bản đã lưu và bản mới lệch > ADJ_TOL, coi như mã vừa bị điều chỉnh giá:
  lấy lại toàn bộ lịch sử của mã. Những nến cũ mà API không còn trả về thì nhân theo hệ số điều chỉnh
  (giá × r_price, volume × r_volume, tính trên ngày trùng sớm nhất) và ghi sự kiện vào logs/intraday_adjustments.csv.
- Phiên hôm nay chỉ lưu khi đã qua giờ đóng cửa (giờ VN). Dữ liệu trong phiên do producer live đẩy vào Kafka.

Đầu ra: data/raw/intraday_1m/<MÃ>.parquet, cột ts (UTC, lấy từ nguồn), open, high, low, close, volume, crawled_at.
Ghi nguyên tử (file tạm rồi đổi tên), chạy lại an toàn.

Chạy: .venv/bin/python -m ingest.crawl_intraday [--symbols FPT VNINDEX] [--full]
"""
import argparse
import logging
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from ingest import vci
from ingest.config import INDEX_CODES, LOG_DIR, MARKET_TZ, RAW_DIR, SESSION_CLOSE

OUT_DIR = RAW_DIR / "intraday_1m"
PAGE = 50_000          # số nến mỗi lần gọi (~220 phiên)
OVERLAP_DAYS = 5       # số phiên lấy chồng lên dữ liệu đã lưu để phát hiện điều chỉnh giá
ADJ_TOL = 1e-3         # lệch tương đối > 0,1% trên đoạn trùng = đã điều chỉnh giá
PRICE_COLS = ["open", "high", "low", "close"]
COLS = ["ts", *PRICE_COLS, "volume", "crawled_at"]
log = logging.getLogger("crawl_intraday")
TZ = ZoneInfo(MARKET_TZ)


def cutoff() -> datetime:
    """Mốc cuối (UTC, không gồm): hết hôm nay nếu đã qua giờ đóng cửa, ngược lại là hết hôm qua (giờ VN)."""
    now = datetime.now(TZ)
    day = now.date() if now.time() >= time.fromisoformat(SESSION_CLOSE) else now.date() - timedelta(days=1)
    return datetime.combine(day + timedelta(days=1), time.min, TZ).astimezone(timezone.utc)


def fetch(symbol: str, since: datetime | None, until: datetime) -> pd.DataFrame:
    """Nến 1 phút trong [since, until). since=None: lấy hết những gì API còn giữ."""
    pages, to = [], until
    while True:
        r = vci.ohlcv(symbol, "ONE_MINUTE", int(to.timestamp()), PAGE)
        if not r or not r.get("t"):
            break
        assert len({len(r[k]) for k in ("t", "o", "h", "l", "c", "v")}) == 1, f"{symbol}: các mảng lệch độ dài"
        df = pd.DataFrame({
            "ts": pd.to_datetime(pd.Series(r["t"]).astype("int64"), unit="s", utc=True),
            "open": r["o"], "high": r["h"], "low": r["l"], "close": r["c"], "volume": r["v"],
        })
        pages.append(df)
        earliest = df.ts.min()
        if len(df) < PAGE or (since is not None and earliest <= since) or earliest >= to:
            break
        to = earliest.to_pydatetime()  # trang tiếp theo: các nến trước nến sớm nhất vừa nhận
    if not pages:
        return pd.DataFrame(columns=COLS)
    out = pd.concat(pages).drop_duplicates("ts").sort_values("ts")
    out = out[out.ts < until]
    if since is not None:
        out = out[out.ts >= since]
    out["crawled_at"] = pd.Timestamp.now(tz="UTC").floor("s")
    return out[COLS].reset_index(drop=True)


def load(symbol: str) -> pd.DataFrame | None:
    path = OUT_DIR / f"{symbol}.parquet"
    return pd.read_parquet(path) if path.exists() else None


def save(df: pd.DataFrame, symbol: str) -> None:
    path = OUT_DIR / f"{symbol}.parquet"
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def overlap_diff(old: pd.DataFrame, new: pd.DataFrame) -> tuple[float, int]:
    m = old[["ts", "close"]].merge(new[["ts", "close"]], on="ts", suffixes=("_old", "_new"))
    if m.empty:
        return 0.0, 0
    return float(((m.close_new - m.close_old).abs() / m.close_old).max()), len(m)


def rescale_unreturned(old: pd.DataFrame, full: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Nến cũ API không còn trả về: nhân theo hệ số điều chỉnh tính trên ngày trùng sớm nhất."""
    lost = old[old.ts < full.ts.min()]
    if lost.empty:
        return full
    m = old.merge(full, on="ts", suffixes=("_old", "_new"))
    first_day = m.ts.dt.tz_convert(TZ).dt.date.min()
    d = m[m.ts.dt.tz_convert(TZ).dt.date == first_day]
    r_price = float((d.close_new / d.close_old).median())
    vol_ok = d.volume_old > 0
    r_vol = float((d.volume_new[vol_ok] / d.volume_old[vol_ok]).median()) if vol_ok.any() else 1.0
    lost = lost.copy()
    lost[PRICE_COLS] = lost[PRICE_COLS] * r_price
    lost["volume"] = (lost.volume * r_vol).round()
    log.warning("%s: nhân %d nến cũ (API không còn giữ) theo r_price=%.6f, r_volume=%.6f",
                symbol, len(lost), r_price, r_vol)
    return pd.concat([lost, full]).sort_values("ts").reset_index(drop=True)


def log_adjustment(symbol: str, max_diff: float, n_overlap: int) -> None:
    path = LOG_DIR / "intraday_adjustments.csv"
    row = pd.DataFrame([{"detected_at": pd.Timestamp.now(tz="UTC").floor("s"), "ticker": symbol,
                         "max_rel_diff": max_diff, "n_overlap": n_overlap}])
    row.to_csv(path, mode="a", header=not path.exists(), index=False)


def crawl_symbol(symbol: str, until: datetime, full: bool) -> str:
    old = None if full else load(symbol)
    if old is None or old.empty:
        df = fetch(symbol, None, until)
        if df.empty:
            return "trống"
        if full and (prev := load(symbol)) is not None:
            df = rescale_unreturned(prev, df, symbol)
        save(df, symbol)
        return f"{len(df)} nến, {df.ts.min():%Y-%m-%d} -> {df.ts.max():%Y-%m-%d}"

    # Lùi OVERLAP_DAYS phiên (theo ngày giao dịch có trong dữ liệu đã lưu, không theo lịch).
    days = old.ts.dt.tz_convert(TZ).dt.date.drop_duplicates().sort_values()
    start_day = days.iloc[-min(OVERLAP_DAYS, len(days))]
    since = datetime.combine(start_day, time.min, TZ).astimezone(timezone.utc)
    new = fetch(symbol, since, until)
    if new.empty:
        return "không có nến mới"

    max_diff, n = overlap_diff(old, new)
    if max_diff > ADJ_TOL:
        log.warning("%s: đoạn trùng lệch %.2f%% -> giá đã điều chỉnh, lấy lại toàn bộ", symbol, max_diff * 100)
        log_adjustment(symbol, max_diff, n)
        fresh = fetch(symbol, None, until)
        merged = rescale_unreturned(old, fresh, symbol)
    else:
        merged = pd.concat([old[old.ts < since], new]).sort_values("ts").reset_index(drop=True)

    assert not merged.ts.duplicated().any(), f"{symbol}: trùng ts"
    added = len(merged) - len(old)
    save(merged, symbol)
    return f"+{added} nến, tới {merged.ts.max():%Y-%m-%d %H:%M} UTC"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--symbols", nargs="+", help="mặc định: VNINDEX, VN30 + stock_list.csv")
    ap.add_argument("--full", action="store_true", help="lấy lại toàn bộ lịch sử API còn giữ")
    args = ap.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(LOG_DIR / "crawl_intraday.log", encoding="utf-8"),
                                  logging.StreamHandler()])

    symbols = args.symbols or INDEX_CODES + pd.read_csv(RAW_DIR / "stock_list.csv").ticker.tolist()
    until = cutoff()
    log.info("Crawl nến 1 phút cho %d mã, tới %s (giờ VN, không gồm)", len(symbols),
             until.astimezone(TZ).strftime("%Y-%m-%d %H:%M"))
    failed = []
    for s in symbols:
        try:
            log.info("%s: %s", s, crawl_symbol(s, until, args.full))
        except Exception as e:  # một mã lỗi không làm dừng cả lượt
            log.error("%s: %s", s, e)
            failed.append(s)
    log.info("Xong. Lỗi: %s", failed or "không có")


if __name__ == "__main__":
    main()
