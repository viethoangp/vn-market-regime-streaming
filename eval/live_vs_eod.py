"""So bản chốt live (ingest/live_bars.py) với dữ liệu EOD chính thức của cùng phiên, sau daily update.

Ba tầng, mỗi phiên có ảnh chụp chốt (lượt chụp sau 15:00) trong data/raw/live/bars/<ngày>.jsonl:
  1. nến: dựng lại nến chốt từ ảnh chụp thô (đúng hàm ingest.live_bars.board_to_bars đã gửi vào Kafka), so từng mã
     với data/processed/eod/eod.parquet: open/high/low/close, volume, value, cờ no_trade/suspect_jump
  2. feature giá: bảng market_features (TimescaleDB, run live) so với features.market.load_market_features()
  3. dự báo: regime_forecast (run live, model chính) so với data/predictions/regime_daily.jsonl (daily_forecast offline)
Phiên không có ảnh chụp chốt (live_bars tắt trước 15:00) được ghi là bỏ qua.

Ra eval/live_vs_eod.json (tóm tắt) và eval/live_vs_eod_bars.csv (chênh lệch từng mã). Mã thoát 1 nếu tầng nào lệch.

Chạy sau scripts/daily_update.sh của phiên đó:
    .venv/bin/python -m eval.live_vs_eod [--date 2026-12-16 ...] [--run live]
"""
import argparse
import json
import os
import sys
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from features.market import FEATURES, load_market_features
from ingest.config import MARKET_TZ, RAW_DIR
from ingest.live_bars import LIVE_DIR, SESSION_END, board_to_bars
from ingest.replay import load_bars

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "eval" / "live_vs_eod.json"
OUT_CSV = ROOT / "eval" / "live_vs_eod_bars.csv"
DAILY = ROOT / "data" / "predictions" / "regime_daily.jsonl"
PRICE_COLS = ["open", "high", "low", "close"]
RTOL_PRICE = 1e-9          # giá phải trùng
RTOL_FLOW = 1e-3           # volume/value: cho phép lệch 0,1 %
ATOL_FEAT = 1e-6
ATOL_PROBA = 1e-6


def final_snapshot(day: date) -> dict | None:
    """Ảnh chụp cuối của phiên nếu nó là lượt chốt (chụp sau giờ đóng cửa; từ 17/12/2026 lượt chốt chụp từ 15:30)."""
    path = LIVE_DIR / "bars" / f"{day.isoformat()}.jsonl"
    if not path.exists():
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[-1]) if lines else None
    if rec is None or datetime.fromisoformat(rec["fetched_at"]).time() < SESSION_END:
        return None
    return rec


def live_bars(rec: dict, day: date, eod: pd.DataFrame) -> pd.DataFrame:
    prev = eod[eod["date"] < pd.Timestamp(day)].sort_values("date").groupby("ticker")["close"].last().to_dict()
    tickers = set(pd.read_csv(RAW_DIR / "stock_list.csv")["ticker"])
    index_day = {**rec["index"], "date": date.fromisoformat(rec["index"]["date"])}
    bars, _ = board_to_bars(rec["board"], index_day, day, prev, tickers)
    return pd.DataFrame(bars).set_index("ticker")


def compare_bars(live: pd.DataFrame, off: pd.DataFrame, day: date) -> tuple[dict, pd.DataFrame]:
    common = live.index.intersection(off.index)
    rows = []
    for t in common:
        a, b = live.loc[t], off.loc[t]
        r = {"date": day.isoformat(), "ticker": t}
        for c in PRICE_COLS + ["volume", "value"]:
            r[f"live_{c}"], r[f"eod_{c}"] = float(a[c]), float(b[c])
            r[f"rel_{c}"] = abs(float(a[c]) - float(b[c])) / max(abs(float(b[c])), 1e-12)
        r["flags_equal"] = bool(a["no_trade"] == b["no_trade"] and a["suspect_jump"] == b["suspect_jump"])
        rows.append(r)
    df = pd.DataFrame(rows)
    price_bad = df[[f"rel_{c}" for c in PRICE_COLS]].max(axis=1) > RTOL_PRICE
    flow_bad = df[["rel_volume", "rel_value"]].max(axis=1) > RTOL_FLOW
    summ = {
        "n_live": len(live), "n_eod": len(off), "n_common": len(common),
        "only_live": sorted(set(live.index) - set(off.index)), "only_eod": sorted(set(off.index) - set(live.index)),
        "price_exact": int((~price_bad).sum()), "price_mismatch": sorted(df.loc[price_bad, "ticker"]),
        "max_rel_price": float(df[[f"rel_{c}" for c in PRICE_COLS]].to_numpy().max()),
        "flow_within_tol": int((~flow_bad).sum()), "flow_mismatch": sorted(df.loc[flow_bad, "ticker"]),
        "max_rel_volume": float(df["rel_volume"].max()), "max_rel_value": float(df["rel_value"].max()),
        "median_rel_value": float(df["rel_value"].median()),
        "flags_mismatch": sorted(df.loc[~df["flags_equal"], "ticker"]),
    }
    idx = df.set_index("ticker").loc["VNINDEX"] if "VNINDEX" in common else None
    if idx is not None:
        summ["vnindex"] = {c: {"live": idx[f"live_{c}"], "eod": idx[f"eod_{c}"]} for c in PRICE_COLS + ["volume", "value"]}
    summ["ok"] = bool(not summ["only_live"] and not summ["only_eod"] and not summ["price_mismatch"]
                      and not summ["flow_mismatch"] and not summ["flags_mismatch"])
    return summ, df


def db():
    import psycopg
    return psycopg.connect(host=os.getenv("TSDB_HOST", "localhost"), port=os.getenv("TSDB_PORT", "5433"),
                           dbname=os.getenv("TSDB_DB", "se363"), user=os.getenv("TSDB_USER", "se363"),
                           password=os.environ["TSDB_PASSWORD"])


def compare_features(conn, run: str, day: date, offline: pd.DataFrame) -> dict:
    row = conn.execute("SELECT features, created_at FROM market_features WHERE run = %s AND session_date = %s "
                       "ORDER BY created_at DESC LIMIT 1", (run, day)).fetchone()
    if row is None:
        return {"ok": False, "error": "chưa có feature live của phiên này"}
    if pd.Timestamp(day) not in offline.index:
        return {"ok": False, "error": "offline chưa có phiên này (chạy daily update trước)"}
    a = np.array([np.nan if row[0].get(f) is None else float(row[0][f]) for f in FEATURES])
    b = offline.loc[pd.Timestamp(day), FEATURES].to_numpy(float)
    nan_mismatch = int((np.isnan(a) != np.isnan(b)).sum())
    both = ~np.isnan(a) & ~np.isnan(b)
    diff = np.where(both, np.abs(a - b), 0.0)
    worst = FEATURES[int(diff.argmax())]
    return {"live_created_at": row[1].isoformat(), "n_features": len(FEATURES), "nan_mismatch": nan_mismatch,
            "max_abs_diff": float(diff.max()), "worst_feature": worst,
            "n_over_atol": int((diff > ATOL_FEAT).sum()), "atol": ATOL_FEAT,
            "ok": bool(nan_mismatch == 0 and diff.max() <= ATOL_FEAT)}


def compare_forecasts(conn, run: str, day: date) -> dict:
    off = [json.loads(x) for x in DAILY.read_text(encoding="utf-8").splitlines() if x.strip()]
    off = {(r["horizon"], r["model_id"]): r for r in off if r["date"] == day.isoformat()}
    rows = conn.execute("SELECT DISTINCT ON (horizon, model_id) horizon, model_id, label, p_bull, p_bear, p_sideways, "
                        "p_high_vol FROM regime_forecast WHERE run = %s AND session_date = %s "
                        "ORDER BY horizon, model_id, ts DESC", (run, day)).fetchall()
    out = []
    for h, mid, label, *p in rows:
        o = off.get((h, mid))
        if o is None:
            continue  # model chỉ có trên live (ví dụ model đủ 4 nguồn): không có bản offline để so
        po = [o["proba"][k] for k in ("bull", "bear", "sideways", "high_vol")]
        d = float(np.max(np.abs(np.array(p) - np.array(po))))
        out.append({"horizon": h, "model_id": mid, "live_label": label, "offline_label": o["label"],
                    "max_abs_proba_diff": d, "ok": bool(label == o["label"] and d <= ATOL_PROBA)})
    return {"pairs": out, "ok": bool(out) and all(x["ok"] for x in out)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--date", nargs="*", type=date.fromisoformat, help="mặc định: mọi phiên có ảnh chụp thô")
    ap.add_argument("--run", default="live")
    args = ap.parse_args()
    days = args.date or sorted(date.fromisoformat(p.stem) for p in (LIVE_DIR / "bars").glob("*.jsonl"))
    eod = load_bars()
    offline_eod = eod.set_index(["date", "ticker"]).sort_index()
    offline_feat = load_market_features()
    results, frames = [], []
    with db() as conn:
        for day in days:
            res = {"date": day.isoformat()}
            rec = final_snapshot(day)
            if rec is None:
                res.update(skipped="không có ảnh chụp chốt (live_bars không chạy tới 15:00)")
            elif pd.Timestamp(day) not in offline_eod.index.get_level_values(0):
                res.update(skipped="eod.parquet chưa có phiên này: chạy daily update trước")
            else:
                live = live_bars(rec, day, eod)
                off = offline_eod.loc[pd.Timestamp(day)]
                res["final_fetched_at"], res["as_of"] = rec["fetched_at"], rec["as_of"]
                res["bars"], df = compare_bars(live, off, day)
                frames.append(df)
                res["features"] = compare_features(conn, args.run, day, offline_feat)
                res["forecasts"] = compare_forecasts(conn, args.run, day)
                res["ok"] = res["bars"]["ok"] and res["features"]["ok"] and res["forecasts"]["ok"]
            results.append(res)
    checked = [r for r in results if "skipped" not in r]
    summary = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run": args.run, "tz": MARKET_TZ,
               "rtol_price": RTOL_PRICE, "rtol_flow": RTOL_FLOW, "sessions": results,
               "ok": bool(checked) and all(r["ok"] for r in checked)}
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n")
    if frames:
        pd.concat(frames).to_csv(OUT_CSV, index=False)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    sys.exit(0 if summary["ok"] else 1)


if __name__ == "__main__":
    main()
