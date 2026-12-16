"""Feature tin tức (sự kiện, sentiment, entity) mức phiên cho model regime. Hàm pandas thuần, dùng chung offline và Spark.

Đầu vào là bảng bài đã gán nhãn (một dòng mỗi bài), cột:
    url_hash, published_at (chuỗi ISO có múi giờ, có thể trống), published_date ("YYYY-MM-DD"), time_precision,
    group ("A"/"B"/"C"/"none"), mkt_sent (số trong [-1, 1]), is_market (bool, tùy chọn: bài nói về thị trường chung,
    xem market_flag; thiếu cột thì coi như False),
    ticker_sents (list[{"ticker": str, "sent": float}]: mã do linker từ điển tìm thấy, sentiment do model tin)
sent = P(dương) - P(âm) của model sentiment.

1. Gán phiên (không dùng thông tin tương lai):
   - bài có giờ: đăng trước hoặc đúng 14:45 của một ngày giao dịch -> phiên đó; còn lại -> phiên giao dịch kế tiếp.
   - bài chỉ có ngày (VnExpress lịch sử, time_precision = "day"): coi như đăng sau 14:45 -> phiên kế tiếp.
2. Gộp theo phiên (session_aggregates): số bài, số bài từng nhóm A/B/C, tổng sentiment theo nhóm (sentiment của bài
   là mkt_sent), tổng sentiment thị trường, tổng sentiment mã (trọng số đều và trọng số vốn hóa).
3. Feature (event_features): trung bình có decay trên NEWS_WINDOW phiên gần nhất, trọng số 0,5^(k/h) với k = số phiên
   lùi lại, h = 5 và 20. Cửa sổ hữu hạn để job streaming chỉ cần NEWS_WINDOW phiên cuối là ra đúng như offline.
   Tỷ lệ = tổng có decay của tử / tổng có decay của mẫu; mẫu bằng 0 thì để 0 (không có tin là trung tính).

Nhóm feature cho ablation (FEATURE_SETS):
- sentiment: sentiment thị trường + sentiment mã trọng số đều
- events: số tin, tỷ lệ và sentiment của từng nhóm A/B/C
- entity: sentiment mã trọng số vốn hóa (thay cho trọng số đều)
- market_rel: sentiment thị trường chỉ trên bài nói về thị trường chung (is_market). Thêm ngày 15/12 sau ablation đầu:
  mkt_sent trên mọi bài biến thiên rất ít (độ lệch chuẩn mức phiên khoảng 0,03) vì phần lớn bài không nói về thị trường.

Trọng số vốn hóa lấy từ data/processed/entities/vn100_entities.csv: số cổ phiếu niêm yết là ảnh chụp 12/2026 nên trọng
số quá khứ chỉ gần đúng (ghi ở phần hạn chế). Mỗi mã bị chặn trần WEIGHT_CAP (VIC chiếm 27% VN100) rồi chuẩn hóa lại.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ingest.config import PROCESSED_DIR

CUTOFF = "14:45"
NEWS_WINDOW = 60
HALFLIVES = (5, 20)
WEIGHT_CAP = 0.10
GROUPS = ("A", "B", "C")
# Từ khóa nhận ra bài nói về thị trường chung (tiêu đề + sapo, chữ thường). Khoảng 6,9% số bài.
MARKET_TERMS = ("vn-index", "vnindex", "vn30", "thị trường chứng khoán", "chứng khoán việt nam", "khối ngoại",
                "margin", "phiên giao dịch", "hose")
ENTITIES_PATH = PROCESSED_DIR / "entities" / "vn100_entities.csv"

_SUMS = (["n_all"] + [f"n_{g}" for g in GROUPS] + [f"s_{g}" for g in GROUPS]
         + ["s_mkt", "n_tick", "s_tick", "w_tick", "sw_tick", "n_mrel", "s_mrel"])


def market_flag(title: str, sapo: str) -> bool:
    text = f"{title or ''} {sapo or ''}".lower()
    return any(k in text for k in MARKET_TERMS)


def feature_names(halflives: tuple[int, ...] = HALFLIVES) -> dict[str, list[str]]:
    sets = {"sentiment": [], "events": [], "entity": [], "market_rel": []}
    for h in halflives:
        sets["sentiment"] += [f"mkt_sent_h{h}", f"tick_sent_eq_h{h}"]
        sets["events"] += [f"news_cnt_h{h}"] + [f"grp{g}_share_h{h}" for g in GROUPS] + [f"grp{g}_sent_h{h}" for g in GROUPS]
        sets["entity"] += [f"tick_sent_cap_h{h}"]
        sets["market_rel"] += [f"mkt_rel_sent_h{h}"]
    return sets


FEATURE_SETS = feature_names()
FEATURES = [f for fs in FEATURE_SETS.values() for f in fs]


# ---------- 1. gán phiên ----------
def assign_session(articles: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.Series:
    """-> ngày phiên (Timestamp) của từng bài; NaT nếu sau phiên cuối của lịch."""
    cal = pd.DatetimeIndex(sorted(calendar)).normalize()
    day = pd.to_datetime(articles["published_date"]).dt.normalize()
    ts = pd.to_datetime(articles["published_at"], errors="coerce", utc=True).dt.tz_convert("Asia/Ho_Chi_Minh")
    hhmm = ts.dt.strftime("%H:%M")
    has_time = (articles["time_precision"] == "minute") & ts.notna()
    same_day_ok = has_time & (hhmm <= CUTOFF) & day.isin(cal)
    # phiên đầu tiên >= ngày (nếu được tính cùng ngày) hoặc > ngày (còn lại)
    pos = np.where(same_day_ok, cal.searchsorted(day, side="left"), cal.searchsorted(day, side="right"))
    out = pd.Series(pd.NaT, index=articles.index, dtype="datetime64[ns]")
    ok = pos < len(cal)
    out[ok] = cal[pos[ok]]
    return out


# ---------- trọng số ----------
def load_weights(path=ENTITIES_PATH, cap: float | None = WEIGHT_CAP) -> dict[str, float]:
    w = pd.read_csv(path).set_index("ticker")["weight_vn100"].astype(float)
    if cap is not None:
        for _ in range(20):                     # chặn trần rồi chuẩn hóa lại tới khi ổn định
            w = w.clip(upper=cap)
            w = w / w.sum()
            if w.max() <= cap + 1e-12:
                break
    return w.to_dict()


# ---------- 2. gộp theo phiên ----------
def session_aggregates(articles: pd.DataFrame, calendar: pd.DatetimeIndex, weights: dict[str, float]) -> pd.DataFrame:
    """-> một dòng mỗi phiên trong lịch (kể cả phiên không có tin), cột là các tổng trong _SUMS."""
    a = articles.copy()
    a["session"] = assign_session(a, calendar)
    a = a[a["session"].notna()]
    rows = pd.DataFrame(index=a.index)
    rows["session"] = a["session"]
    rows["n_all"] = 1.0
    for g in GROUPS:
        is_g = (a["group"] == g).astype(float)
        rows[f"n_{g}"] = is_g
        rows[f"s_{g}"] = is_g * a["mkt_sent"].astype(float)
    rows["s_mkt"] = a["mkt_sent"].astype(float)
    is_m = (a["is_market"].fillna(False).astype(bool) if "is_market" in a else pd.Series(False, index=a.index)).astype(float)
    rows["n_mrel"] = is_m
    rows["s_mrel"] = is_m * a["mkt_sent"].astype(float)
    n_t, s_t, w_t, sw_t = [], [], [], []
    for ts in a["ticker_sents"]:
        ts = [x for x in (ts if ts is not None else []) if x["ticker"] in weights]
        n_t.append(float(len(ts)))
        s_t.append(float(sum(x["sent"] for x in ts)))
        w_t.append(float(sum(weights[x["ticker"]] for x in ts)))
        sw_t.append(float(sum(weights[x["ticker"]] * x["sent"] for x in ts)))
    rows["n_tick"], rows["s_tick"], rows["w_tick"], rows["sw_tick"] = n_t, s_t, w_t, sw_t
    cal = pd.DatetimeIndex(sorted(calendar)).normalize()
    agg = rows.groupby("session")[_SUMS].sum().reindex(cal, fill_value=0.0)
    agg.index.name = "date"
    return agg


# ---------- 3. feature ----------
def _decayed(x: pd.DataFrame, h: int, window: int) -> pd.DataFrame:
    w = 0.5 ** (np.arange(window)[::-1] / h)      # phần tử cuối (phiên hiện tại) trọng số 1
    return x.rolling(window, min_periods=1).apply(lambda v: float(np.dot(v, w[-len(v):])), raw=True)


def _ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.where(den > 0)).fillna(0.0)


def event_features(agg: pd.DataFrame, halflives: tuple[int, ...] = HALFLIVES, window: int = NEWS_WINDOW) -> pd.DataFrame:
    """agg: kết quả session_aggregates (index ngày, tăng dần). Dòng của phiên t chỉ dùng tin gán cho phiên <= t."""
    f = pd.DataFrame(index=agg.index)
    for h in halflives:
        d = _decayed(agg[_SUMS], h, window)
        norm = _decayed(pd.DataFrame({"one": np.ones(len(agg))}, index=agg.index), h, window)["one"]
        f[f"mkt_sent_h{h}"] = _ratio(d["s_mkt"], d["n_all"])
        f[f"tick_sent_eq_h{h}"] = _ratio(d["s_tick"], d["n_tick"])
        f[f"news_cnt_h{h}"] = np.log1p(d["n_all"] / norm)            # số bài trung bình mỗi phiên (log)
        for g in GROUPS:
            f[f"grp{g}_share_h{h}"] = _ratio(d[f"n_{g}"], d["n_all"])
            f[f"grp{g}_sent_h{h}"] = _ratio(d[f"s_{g}"], d[f"n_{g}"])
        f[f"tick_sent_cap_h{h}"] = _ratio(d["sw_tick"], d["w_tick"])
        f[f"mkt_rel_sent_h{h}"] = _ratio(d["s_mrel"], d["n_mrel"])
    return f[[c for c in FEATURES if c in f.columns]]


def news_features(articles: pd.DataFrame, calendar: pd.DatetimeIndex, weights: dict[str, float] | None = None) -> pd.DataFrame:
    weights = load_weights() if weights is None else weights
    return event_features(session_aggregates(articles, calendar, weights))
