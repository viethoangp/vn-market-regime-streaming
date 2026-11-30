"""Làm sạch giá EOD thô (data/raw/eod/<MÃ>.csv) thành một bảng dùng chung cho feature và nhãn.

Đầu ra (ghi đè mỗi lần chạy, tính lại được hoàn toàn từ raw):
- data/processed/eod/eod.parquet         bảng dài: ticker, date, OHLCV, value, cờ chất lượng
- data/processed/eod/calendar.parquet    lịch phiên giao dịch (= các ngày VNINDEX có phiên), kèm session_idx
- data/processed/eod/quality.csv         mỗi mã một dòng: số phiên, phiên thiếu, số dòng bị sửa/đánh dấu

Quy tắc làm sạch (không bỏ dòng nào, không tự điền phiên thiếu):
1. value (đồng):
   - Chỉ số (VNINDEX, VN30): value_api; từ 12/08/2025 API đổi sang triệu đồng nên nhân 1e6.
     Nhận biết theo độ lớn (value_api < 1e10 là triệu đồng), không viết cứng ngày.
   - Cổ phiếu: value_api trống 2021–2022 và tỷ lệ không ổn định, nên ước lượng close * volume.
     close là giá điều chỉnh, nên đây chỉ là xấp xỉ thanh khoản (đủ cho trọng số / lọc). Cột value_src ghi nguồn.
2. OHLC sai logic (open/close nằm ngoài [low, high]): nới high/low để bao 4 giá, cờ ohlc_fixed.
3. volume = 0: giữ nguyên, cờ no_trade.
4. |log return| > 0.16 so với phiên trước của chính mã đó (vượt xa biên độ 7%/10%/15%): cờ suspect_jump, không sửa.
5. Phiên của lịch chung nhưng mã không có (sau ngày giao dịch đầu tiên của mã): không điền, ghi vào quality.csv.

Chạy: .venv/bin/python -m features.clean_eod
"""
import logging

import numpy as np
import pandas as pd

from ingest.config import INDEX_CODES, LOG_DIR, PROCESSED_DIR, RAW_DIR

log = logging.getLogger("clean_eod")

RAW_EOD = RAW_DIR / "eod"
OUT_DIR = PROCESSED_DIR / "eod"
CALENDAR_TICKER = "VNINDEX"
MILLION_VND_MAX = 1e10   # giá trị giao dịch cả sàn bằng đồng luôn > 1e12; bằng triệu đồng luôn < 1e9
JUMP_LOG_RET = 0.16


def load_raw(ticker: str) -> pd.DataFrame:
    df = pd.read_csv(RAW_EOD / f"{ticker}.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def clean_one(df: pd.DataFrame, is_index: bool) -> pd.DataFrame:
    out = df[["ticker", "date", "open", "high", "low", "close", "volume"]].copy()
    if out["date"].duplicated().any():
        raise ValueError(f"{out['ticker'].iat[0]}: trùng ngày")
    if (out[["open", "high", "low", "close"]] <= 0).any().any() or out[["open", "high", "low", "close"]].isna().any().any():
        raise ValueError(f"{out['ticker'].iat[0]}: giá <= 0 hoặc thiếu giá")

    if is_index:
        v = df["value_api"].astype(float)
        out["value"] = np.where(v < MILLION_VND_MAX, v * 1e6, v)
        out["value_src"] = "api"
    else:
        out["value"] = out["close"] * out["volume"]
        out["value_src"] = "close_x_volume"

    hi = out[["open", "high", "low", "close"]].max(axis=1)
    lo = out[["open", "high", "low", "close"]].min(axis=1)
    out["ohlc_fixed"] = (hi > out["high"]) | (lo < out["low"])
    out["high"], out["low"] = hi, lo

    out["no_trade"] = out["volume"] <= 0
    out["suspect_jump"] = np.log(out["close"]).diff().abs() > JUMP_LOG_RET
    return out


def build_calendar(index_df: pd.DataFrame) -> pd.DataFrame:
    cal = index_df[["date"]].drop_duplicates().sort_values("date").reset_index(drop=True)
    cal["session_idx"] = np.arange(len(cal))
    return cal


def run() -> None:
    tickers = sorted(p.stem for p in RAW_EOD.glob("*.csv"))
    cal = build_calendar(load_raw(CALENDAR_TICKER))
    cal_dates = set(cal["date"])
    parts, quality = [], []
    for t in tickers:
        c = clean_one(load_raw(t), is_index=t in INDEX_CODES)
        extra = set(c["date"]) - cal_dates
        if extra:
            raise ValueError(f"{t}: có {len(extra)} ngày không nằm trong lịch phiên của {CALENDAR_TICKER}")
        expected = cal[cal["date"] >= c["date"].min()]
        missing = sorted(set(expected["date"]) - set(c["date"]))
        quality.append({"ticker": t, "first_date": c["date"].min().date(), "last_date": c["date"].max().date(),
                        "n_sessions": len(c), "n_missing": len(missing),
                        "missing_sample": ";".join(str(d.date()) for d in missing[:5]),
                        "n_ohlc_fixed": int(c["ohlc_fixed"].sum()), "n_no_trade": int(c["no_trade"].sum()),
                        "n_suspect_jump": int(c["suspect_jump"].sum())})
        parts.append(c)
    eod = pd.concat(parts, ignore_index=True)
    q = pd.DataFrame(quality)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in [("eod.parquet", eod), ("calendar.parquet", cal)]:
        tmp = OUT_DIR / f"{name}.tmp"
        frame.to_parquet(tmp, index=False)
        tmp.replace(OUT_DIR / name)
    q.to_csv(OUT_DIR / "quality.csv", index=False)

    log.info("%d mã, %d dòng, lịch %d phiên (%s → %s)", len(tickers), len(eod), len(cal),
             cal["date"].min().date(), cal["date"].max().date())
    log.info("sửa OHLC %d dòng, không giao dịch %d dòng, nhảy giá bất thường %d dòng, %d mã thiếu phiên",
             q["n_ohlc_fixed"].sum(), q["n_no_trade"].sum(), q["n_suspect_jump"].sum(), (q["n_missing"] > 0).sum())


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(LOG_DIR / "clean_eod.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    run()


if __name__ == "__main__":
    main()
