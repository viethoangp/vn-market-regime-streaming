"""Crawl giá EOD (VN100 theo stock_list.csv + VNINDEX, VN30) từ 01/2021 đến phiên đã chốt gần nhất.

Chỉ số (VNINDEX, VN30) lấy từ INDEX_START_DATE (10/2019): phần trước 2021 chỉ dùng làm quá khứ để tính
ngưỡng nhãn regime và feature cửa sổ dài, không dùng làm mẫu train.

Vì sao crawl lại toàn bộ lịch sử thay vì chỉ nối thêm từ 01/10/2026:
API trả giá *điều chỉnh*. Khi một mã chia cổ tức hoặc phát hành thêm sau 09/2026, toàn bộ giá quá khứ của mã đó
bị điều chỉnh lại. Nối bản mới vào bản cũ sẽ tạo bước nhảy giả ở ranh giới. Mỗi mã chỉ tốn một lần gọi API,
nên crawl lại cả 2021–nay vẫn nhanh (khoảng 2 phút cho 102 mã).

Đầu ra: data/raw/eod/<MÃ>.csv (dữ liệu thô của API, mỗi lần chạy ghi đè).
Chạy lại an toàn: mã nào đã có file với phiên cuối trùng phiên cuối của VNINDEX thì bỏ qua (--force để lấy lại hết).
Sau khi crawl, so với bản cũ trong data/reference/vn_stock_portfolio/prices_raw để phát hiện mã bị điều chỉnh giá.

Chạy: .venv/bin/python -m ingest.crawl_eod [--end YYYY-MM-DD] [--force]
"""
import argparse
import logging
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from ingest import vci
from ingest.config import (INDEX_CODES, INDEX_START_DATE, LOG_DIR, MARKET_TZ, RAW_DIR, REFERENCE_DIR,
                           SESSION_CLOSE, START_DATE)

OUT_DIR = RAW_DIR / "eod"
OLD_DIR = REFERENCE_DIR / "vn_stock_portfolio" / "prices_raw"
COLS = ["ticker", "date", "open", "high", "low", "close", "volume", "value_api", "crawled_at"]
log = logging.getLogger("crawl_eod")


def default_end() -> date:
    """Phiên đã chốt gần nhất có thể có: hôm nay nếu đã qua giờ đóng cửa (giờ VN), ngược lại là hôm qua."""
    now = datetime.now(ZoneInfo(MARKET_TZ))
    close = time.fromisoformat(SESSION_CLOSE)
    return now.date() if now.time() >= close else now.date() - timedelta(days=1)


def fetch(symbol: str, start: date, end: date) -> pd.DataFrame | None:
    to_ts = int(datetime.combine(end + timedelta(days=1), time.min, timezone.utc).timestamp())
    # Số ngày lịch luôn >= số phiên, nên lấy dư rồi lọc theo ngày.
    r = vci.daily_ohlcv(symbol, to_ts, (end - start).days + 1)
    if not r or not r.get("t"):
        return None
    keys = ("t", "o", "h", "l", "c", "v")
    assert len({len(r[k]) for k in keys}) == 1, f"{symbol}: các mảng lệch độ dài"
    df = pd.DataFrame({
        "ticker": symbol,
        # Timestamp lấy từ dữ liệu nguồn (00:00 UTC của ngày giao dịch), không lấy giờ máy.
        "date": pd.to_datetime(pd.Series(r["t"]).astype("int64"), unit="s").dt.date,
        "open": r["o"], "high": r["h"], "low": r["l"], "close": r["c"],
        "volume": r["v"],
        # Giá trị giao dịch của API lệch đơn vị theo giai đoạn (đồng / triệu đồng) và thiếu nhiều phiên.
        # Giữ nguyên ở tầng raw, bước làm sạch sẽ tính lại (xem VN_Stock_Portfolio/src/clean.py).
        "value_api": r.get("accumulatedValue", [None] * len(r["t"])),
    })
    df = df[(df.date >= start) & (df.date <= end)]
    assert not df.date.duplicated().any(), f"{symbol}: trùng ngày"
    df["crawled_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return df[COLS].sort_values("date").reset_index(drop=True)


def save(df: pd.DataFrame, symbol: str) -> None:
    path = OUT_DIR / f"{symbol}.csv"
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)  # ghi nguyên tử: máy tắt giữa chừng không để lại file dở


def date_range(symbol: str) -> tuple[date, date] | None:
    path = OUT_DIR / f"{symbol}.csv"
    if not path.exists():
        return None
    d = pd.to_datetime(pd.read_csv(path, usecols=["date"]).date)
    return d.min().date(), d.max().date()


def is_complete(symbol: str, start: date | None, ref_last: date) -> bool:
    """Đã có đủ: phiên cuối trùng VNINDEX và (nếu có start) phiên đầu không muộn hơn start quá 10 ngày (nghỉ lễ)."""
    r = date_range(symbol)
    return r is not None and r[1] == ref_last and (start is None or r[0] <= start + timedelta(days=10))


def compare_with_old(symbols: list[str]) -> pd.DataFrame:
    """So giá close trên đoạn trùng với bản cũ (đến 09/2026). Lệch nhiều = API đã điều chỉnh lại giá quá khứ."""
    rows = []
    for s in symbols:
        new_p, old_p = OUT_DIR / f"{s}.csv", OLD_DIR / f"{s}.csv"
        if not (new_p.exists() and old_p.exists()):
            continue
        new = pd.read_csv(new_p, usecols=["date", "close"]).set_index("date").close
        old = pd.read_csv(old_p, usecols=["date", "close"]).set_index("date").close
        both = new.index.intersection(old.index)
        rel = ((new[both] - old[both]).abs() / old[both])
        rows.append({"ticker": s, "overlap": len(both), "only_old": len(old.index.difference(new.index)),
                     "max_rel_diff": rel.max(), "n_diff_gt_0.1pct": int((rel > 1e-3).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start", type=date.fromisoformat, default=date.fromisoformat(START_DATE))
    ap.add_argument("--index-start", type=date.fromisoformat, default=date.fromisoformat(INDEX_START_DATE))
    ap.add_argument("--end", type=date.fromisoformat, default=None, help="mặc định: phiên đã chốt gần nhất")
    ap.add_argument("--force", action="store_true", help="crawl lại cả các mã đã đủ dữ liệu")
    args = ap.parse_args()
    end = args.end or default_end()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(LOG_DIR / "crawl_eod.log", encoding="utf-8"),
                                  logging.StreamHandler()])

    tickers = pd.read_csv(RAW_DIR / "stock_list.csv").ticker.tolist()
    # VNINDEX trước: phiên cuối của nó là mốc để biết mã nào đã đủ dữ liệu.
    symbols = ["VNINDEX"] + [s for s in INDEX_CODES if s != "VNINDEX"] + tickers
    log.info("Crawl %d mã, %s -> %s (chỉ số từ %s)", len(symbols), args.start, end, args.index_start)

    ref_last, failed, skipped = None, [], 0
    for s in symbols:
        start = args.index_start if s in INDEX_CODES else args.start
        # Mã niêm yết sau start thì phiên đầu luôn muộn hơn start: chỉ xét phiên đầu với chỉ số.
        if not args.force and ref_last is not None and is_complete(s, start if s in INDEX_CODES else None, ref_last):
            skipped += 1
            continue
        try:
            df = fetch(s, start, end)
        except Exception as e:  # một mã lỗi không làm dừng cả lượt
            log.error("%s: %s", s, e)
            failed.append(s)
            continue
        if df is None or df.empty:
            log.warning("%s: không có dữ liệu", s)
            failed.append(s)
            continue
        save(df, s)
        if s == "VNINDEX":
            ref_last = df.date.max()
        elif df.date.max() != ref_last:
            log.warning("%s: phiên cuối %s khác VNINDEX %s (tạm ngừng giao dịch?)", s, df.date.max(), ref_last)
        log.info("%s: %d phiên (%s -> %s)", s, len(df), df.date.min(), df.date.max())

    log.info("Xong. Bỏ qua %d mã đã đủ. Lỗi: %s", skipped, failed or "không có")

    # Kiểm tra phiên mới của VNINDEX từ 01/10/2026: tháng 10–11 không có ngày nghỉ lễ,
    # nên số phiên phải bằng số ngày thường.
    vni = pd.read_csv(OUT_DIR / "VNINDEX.csv", parse_dates=["date"])
    new = vni[vni.date >= "2026-10-01"]
    weekdays = pd.bdate_range("2026-10-01", ref_last or end)
    missing = weekdays.difference(new.date)
    log.info("VNINDEX từ 01/10/2026: %d phiên, %d ngày thường; thiếu: %s",
             len(new), len(weekdays), [d.date().isoformat() for d in missing] or "không")

    cmp = compare_with_old(symbols)
    if not cmp.empty:
        cmp.to_csv(LOG_DIR / "crawl_eod_vs_old.csv", index=False)
        adj = cmp[cmp["n_diff_gt_0.1pct"] > 0].sort_values("max_rel_diff", ascending=False)
        log.info("So với bản cũ: %d/%d mã có giá quá khứ lệch > 0,1%% (đã điều chỉnh lại). Top: %s",
                 len(adj), len(cmp), adj.head(10)[["ticker", "max_rel_diff"]].round(4).to_dict("records"))
        lost = cmp[cmp.only_old > 0]
        if not lost.empty:
            log.warning("Có phiên ở bản cũ mà bản mới không có: %s", lost[["ticker", "only_old"]].to_dict("records"))


if __name__ == "__main__":
    main()
