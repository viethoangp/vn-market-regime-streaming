"""Feature giá (mức ngày) cho model regime. Hàm pandas thuần, dùng chung cho offline và Spark.

market_features(index, stocks) trả về một dòng mỗi phiên của VNINDEX. Dòng của phiên t chỉ dùng giá tới hết phiên t,
và chỉ cần WINDOW phiên gần nhất: job streaming truyền vào WINDOW phiên cuối là ra đúng dòng như offline
(kiểm tra ở tests/test_market_features.py).

Nhóm feature:
- xu hướng: lợi suất 1/5/20/60 phiên, khoảng cách tới MA20/50/200, RSI14
- biến động: rv 5/20/60, rv5/rv20, ATR14/giá, biến động chiều giảm, vị trí của rv20 trong 252 phiên
- sụt giảm: mức giảm từ đỉnh 60 và 252 phiên
- thanh khoản: giá trị giao dịch VNINDEX so với trung bình 20 và 60 phiên (không dùng value của cổ phiếu vì chỉ là ước lượng)
- độ rộng: tỷ lệ mã tăng (1 phiên, trung bình 5 phiên), tỷ lệ mã trên MA20/MA50, độ phân tán lợi suất

Độ rộng tính trên danh sách VN100 hiện tại nên có survivorship bias. Cổ phiếu chỉ có từ 2021 nên breadth_ma50 trống ~50 phiên đầu.

Feature thêm ngày 16/12 cho model hai tầng (models/regime/two_stage.py), hàm riêng vol_gap_features, KHÔNG nằm trong
FEATURES (model v1 và API v1 giữ nguyên 24 cột):
- vol_gap5, vol_gap20 = log(rv_H(t) / vol_thr_H(t)): biến động hiện tại so với đúng ngưỡng high_vol của nhãn
  (phân vị VOL_Q của rv_H trong LOOKBACK phiên tới t, chỉ dùng quá khứ; công thức như features/regime_labels.py).
"""
import numpy as np
import pandas as pd

from features.regime_labels import LOOKBACK, VOL_Q
from ingest.config import INDEX_CODES, PROCESSED_DIR

WINDOW = 280          # số phiên quá khứ đủ cho mọi feature (rv20 trong 252 phiên cần 272)
MIN_STOCKS = 30       # dưới số mã này thì không tính độ rộng
FEATURES = ["r1", "r5", "r20", "r60", "ma20_gap", "ma50_gap", "ma200_gap", "rsi14",
            "rv5", "rv20", "rv60", "rv5_rv20", "atr14", "downvol20", "rv20_pct252",
            "dd60", "dd252", "value_ratio20", "value_ratio60",
            "adv1", "adv5", "breadth_ma20", "breadth_ma50", "dispersion"]


def _rv(r: pd.Series, n: int) -> pd.Series:
    return np.sqrt((r ** 2).rolling(n).mean())


def index_features(ix: pd.DataFrame) -> pd.DataFrame:
    """ix: index là ngày (tăng dần), cột open, high, low, close, value."""
    c = ix["close"].astype(float)
    logc = np.log(c)
    r = logc.diff()
    f = pd.DataFrame(index=ix.index)
    for n in (1, 5, 20, 60):
        f[f"r{n}"] = logc.diff(n)
    for n in (20, 50, 200):
        f[f"ma{n}_gap"] = c / c.rolling(n).mean() - 1
    up, down = r.clip(lower=0).rolling(14).mean(), (-r.clip(upper=0)).rolling(14).mean()
    f["rsi14"] = up / (up + down)
    for n in (5, 20, 60):
        f[f"rv{n}"] = _rv(r, n)
    f["rv5_rv20"] = f["rv5"] / f["rv20"]
    prev = c.shift(1)
    tr = pd.concat([ix["high"] - ix["low"], (ix["high"] - prev).abs(), (ix["low"] - prev).abs()], axis=1).max(axis=1, skipna=False)
    f["atr14"] = tr.rolling(14).mean() / c
    f["downvol20"] = _rv(r.clip(upper=0), 20)
    f["rv20_pct252"] = f["rv20"].rolling(252).rank(pct=True)
    f["dd60"] = c / c.rolling(60).max() - 1
    f["dd252"] = c / c.rolling(252).max() - 1
    for n in (20, 60):
        f[f"value_ratio{n}"] = np.log(ix["value"] / ix["value"].rolling(n).mean())
    return f


def breadth_features(stocks: pd.DataFrame, dates: pd.DatetimeIndex, min_stocks: int = MIN_STOCKS) -> pd.DataFrame:
    """stocks: bảng dài ticker, date, close, no_trade, suspect_jump. Phiên thiếu của một mã để trống, không điền.

    min_stocks: dưới số mã có dữ liệu này thì để trống (mặc định MIN_STOCKS cho VN100; rổ nhỏ hơn như VN30 dùng số nhỏ hơn).
    """
    px = stocks.pivot(index="date", columns="ticker", values="close").reindex(dates)
    bad = stocks.assign(b=stocks["no_trade"] | stocks["suspect_jump"]).pivot(index="date", columns="ticker", values="b")
    bad = bad.reindex(dates).eq(True)
    r = (px / px.shift(1) - 1).mask(bad)
    n = r.notna().sum(axis=1)
    f = pd.DataFrame(index=dates)
    f["adv1"] = ((r > 0).sum(axis=1) / n).where(n >= min_stocks)
    f["adv5"] = f["adv1"].rolling(5).mean()
    for k in (20, 50):
        ma = px.rolling(k).mean()
        m = ma.notna() & px.notna()
        cnt = m.sum(axis=1)
        f[f"breadth_ma{k}"] = (((px > ma) & m).sum(axis=1) / cnt).where(cnt >= min_stocks)
    f["dispersion"] = r.std(axis=1).where(n >= min_stocks)
    return f


def market_features(index: pd.DataFrame, stocks: pd.DataFrame) -> pd.DataFrame:
    ix = index.sort_values("date").set_index("date")
    f = index_features(ix).join(breadth_features(stocks, ix.index))
    return f[FEATURES]


VOL_GAP_FEATURES = ["vol_gap5", "vol_gap20"]


def vol_gap_features(index: pd.DataFrame) -> pd.DataFrame:
    """index: bảng VNINDEX (cột date, close). Cần LOOKBACK + 20 phiên (272 <= WINDOW)."""
    c = index.sort_values("date").set_index("date")["close"].astype(float)
    r = np.log(c).diff()
    f = pd.DataFrame(index=c.index)
    for h in (5, 20):
        rv = _rv(r, h)
        thr = rv.rolling(LOOKBACK, min_periods=LOOKBACK).quantile(VOL_Q)
        f[f"vol_gap{h}"] = np.log(rv / thr)
    return f[VOL_GAP_FEATURES]


def load_vol_gap_features() -> pd.DataFrame:
    eod = pd.read_parquet(PROCESSED_DIR / "eod" / "eod.parquet")
    return vol_gap_features(eod[eod["ticker"] == "VNINDEX"])


def load_market_features() -> pd.DataFrame:
    eod = pd.read_parquet(PROCESSED_DIR / "eod" / "eod.parquet")
    return market_features(eod[eod["ticker"] == "VNINDEX"], eod[~eod["ticker"].isin(INDEX_CODES)])
