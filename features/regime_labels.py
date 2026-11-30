"""Nhãn regime nhìn về phía trước cho VN-Index (đáp án mà model dự báo). Xem docs/PLAN.md mục 2.

Tại phiên t (đếm theo phiên giao dịch, không theo lịch), với horizon H:
- r_i       = ln(C_i / C_{i-1})
- rv(i, H)  = sqrt(mean(r_{i-H+1..i}^2))                realized volatility của H phiên kết thúc tại i
- rv_fwd    = rv(t+H, H)                                 biến động của t+1..t+H  (tương lai)
- vol_thr   = phân vị VOL_Q của rv(i, H), i = t-L+1..t   chỉ dùng quá khứ (L = LOOKBACK phiên)
- sigma     = độ lệch chuẩn r_{t-L+1..t}                 chỉ dùng quá khứ
- r_fwd     = ln(C_{t+H} / C_t)                          (tương lai)
Gán theo thứ tự ưu tiên:
  rv_fwd > vol_thr              -> high_vol
  r_fwd  > +k * sigma * sqrt(H) -> bull
  r_fwd  < -k * sigma * sqrt(H) -> bear
  còn lại                       -> sideways
Phiên nào thiếu quá khứ (< L phiên) hoặc thiếu tương lai (< H phiên) thì không có nhãn.
Giá chỉ số có từ 10/2019 để phiên đầu 2021 đã đủ quá khứ; file nhãn chỉ giữ các phiên từ START_DATE (01/2021).

Cột label_end_date (= ngày của phiên t+H) dùng để purge khi chia train/val/test.

Đầu ra (ghi đè, tính lại được từ data/processed/eod):
- data/processed/labels/regime_vnindex.parquet    mỗi dòng một (date, horizon)
- data/processed/labels/regime_distribution.csv   phân bố nhãn theo năm, theo k

Chạy: .venv/bin/python -m features.regime_labels [--k 0.5]
"""
import argparse
import logging

import numpy as np
import pandas as pd

from ingest.config import LOG_DIR, PROCESSED_DIR, START_DATE

log = logging.getLogger("regime_labels")

LABEL_VERSION = "regime-v1"
HORIZONS = (20, 5)
LOOKBACK = 252
VOL_Q = 0.80
DEFAULT_K = 0.5
CLASSES = ["bull", "bear", "sideways", "high_vol"]
OUT_DIR = PROCESSED_DIR / "labels"


def regime_labels(close: pd.Series, horizon: int, k: float = DEFAULT_K, lookback: int = LOOKBACK,
                  vol_q: float = VOL_Q) -> pd.DataFrame:
    """close: giá đóng cửa theo thứ tự phiên (index là ngày). Trả về một dòng mỗi phiên, label NaN nếu thiếu dữ liệu."""
    close = close.sort_index()
    logc = np.log(close.astype(float))
    r = logc.diff()
    rv = np.sqrt((r ** 2).rolling(horizon, min_periods=horizon).mean())
    out = pd.DataFrame(index=close.index)
    out["horizon"] = horizon
    out["r_fwd"] = logc.shift(-horizon) - logc
    out["rv_fwd"] = rv.shift(-horizon)
    out["vol_thr"] = rv.rolling(lookback, min_periods=lookback).quantile(vol_q)
    out["sigma"] = r.rolling(lookback, min_periods=lookback).std()
    out["ret_thr"] = k * out["sigma"] * np.sqrt(horizon)
    dates = pd.Series(close.index, index=close.index)
    out["label_end_date"] = dates.shift(-horizon)

    valid = out[["r_fwd", "rv_fwd", "vol_thr", "ret_thr"]].notna().all(axis=1)
    label = np.select(
        [out["rv_fwd"] > out["vol_thr"], out["r_fwd"] > out["ret_thr"], out["r_fwd"] < -out["ret_thr"]],
        ["high_vol", "bull", "bear"], default="sideways")
    out["label"] = pd.Series(label, index=out.index).where(valid)
    out["k"] = k
    out["label_version"] = LABEL_VERSION
    return out


def distribution(lab: pd.DataFrame) -> pd.DataFrame:
    d = lab.dropna(subset=["label"]).rename_axis("date").reset_index()
    d["year"] = d["date"].dt.year
    t = pd.crosstab([d["k"], d["horizon"], d["year"]], d["label"], normalize="index").reindex(columns=CLASSES)
    t["n"] = d.groupby(["k", "horizon", "year"]).size()
    return t.round(3)


def run(k: float) -> None:
    eod = pd.read_parquet(PROCESSED_DIR / "eod" / "eod.parquet")
    cal = pd.read_parquet(PROCESSED_DIR / "eod" / "calendar.parquet")
    close = eod[eod["ticker"] == "VNINDEX"].set_index("date")["close"]
    assert close.index.equals(pd.DatetimeIndex(cal["date"])), "VNINDEX phải có đủ mọi phiên của lịch"

    labs = []
    for h in HORIZONS:
        lab = regime_labels(close, h, k)
        lab["session_idx"] = cal["session_idx"].to_numpy()
        labs.append(lab)
    # Giá trước START_DATE chỉ là quá khứ để tính ngưỡng; nhãn chỉ giữ từ START_DATE.
    lab = pd.concat(labs).rename_axis("date").reset_index()
    lab = lab[lab["date"] >= START_DATE].reset_index(drop=True)

    # Độ nhạy theo k: chỉ để chọn k, không ghi vào file nhãn.
    sens = pd.concat([regime_labels(close, h, kk) for h in HORIZONS for kk in (0.25, 0.5, 0.75)])
    sens = sens[sens.index >= START_DATE]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_DIR / "regime_vnindex.parquet.tmp"
    lab.to_parquet(tmp, index=False)
    tmp.replace(OUT_DIR / "regime_vnindex.parquet")
    distribution(sens).to_csv(OUT_DIR / "regime_distribution.csv")

    for h in HORIZONS:
        x = lab[(lab["horizon"] == h) & lab["label"].notna()]
        share = x["label"].value_counts(normalize=True).reindex(CLASSES).round(3).to_dict()
        log.info("H=%d, k=%.2f: %d phiên có nhãn (%s → %s), %s", h, k, len(x), x["date"].min().date(),
                 x["date"].max().date(), share)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--k", type=float, default=DEFAULT_K)
    args = ap.parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(LOG_DIR / "regime_labels.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    run(args.k)


if __name__ == "__main__":
    main()
