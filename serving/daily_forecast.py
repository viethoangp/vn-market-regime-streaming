"""Ghi dự báo regime hằng ngày (append-only) bằng cách gọi FastAPI, trước khi có TimescaleDB.

Chạy sau khi đã cập nhật EOD và chạy features.clean_eod (sau 15:00):
    .venv/bin/python -m serving.daily_forecast                 # dự báo phiên mới nhất chưa có
    .venv/bin/python -m serving.daily_forecast --since 2026-12-01   # bù các phiên từ ngày này
    .venv/bin/python -m serving.daily_forecast --local         # không qua API (khi API chưa chạy)

Mỗi dòng trong data/predictions/regime_daily.jsonl là dự báo cho phiên t (dùng giá tới hết phiên t) cho H phiên tới.
- Không sửa hay xóa dòng cũ; (date, horizon, model_id) đã có thì bỏ qua.
- mode = "live" nếu tạo trong chính ngày t (giờ VN), ngược lại "backfill". Chỉ dòng live mới được tính là dự báo
  thời gian thực khi chấm; dòng backfill vẫn là ngoài mẫu (model chỉ train tới 2024) nhưng được tạo sau sự kiện.
"""
import argparse
import json
import math
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from features.market import FEATURES, load_market_features
from ingest.config import DATA_DIR, MARKET_TZ

OUT = DATA_DIR / "predictions" / "regime_daily.jsonl"
HORIZONS = (20, 5)


def _clean(v: float) -> float | None:
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def existing_keys() -> set[tuple[str, int, str]]:
    if not OUT.exists():
        return set()
    with OUT.open() as f:
        return {(r["date"], r["horizon"], r["model_id"]) for r in map(json.loads, f)}


def predict_api(url: str, horizon: int, rows: pd.DataFrame) -> dict:
    body = {"horizon": horizon, "rows": [{"date": d.date().isoformat(), "features": {k: _clean(v) for k, v in r.items()}}
                                         for d, r in rows.iterrows()]}
    resp = requests.post(f"{url}/predict", json=body, timeout=30)
    resp.raise_for_status()
    return resp.json()


def predict_local(horizon: int, rows: pd.DataFrame) -> dict:
    from features.regime_labels import CLASSES
    from models.regime.artifact import load_models
    from serving.regime_api import pick_model
    m = pick_model(load_models(), horizon, None)
    proba = m.predict_proba(rows)
    return {"model_id": m.model_id, "horizon": horizon, "label_version": m.meta["label_version"],
            "predictions": [{"date": d.date().isoformat(), "label": CLASSES[p.argmax()], "proba": dict(zip(CLASSES, map(float, p)))}
                            for d, p in zip(rows.index, proba)]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--since", help="bù dự báo cho mọi phiên từ ngày này (YYYY-MM-DD)")
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--local", action="store_true", help="nạp model trực tiếp, không gọi API")
    args = ap.parse_args()

    feats = load_market_features()[FEATURES]
    rows = feats[feats.index >= pd.Timestamp(args.since)] if args.since else feats.iloc[[-1]]
    last = feats.index.max().date()
    now = datetime.now(timezone.utc)
    today_vn = now.astimezone(ZoneInfo(MARKET_TZ)).date()
    done = existing_keys()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n_new = 0
    with OUT.open("a") as f:
        for h in HORIZONS:
            res = predict_local(h, rows) if args.local else predict_api(args.api, h, rows)
            for p in res["predictions"]:
                if (p["date"], h, res["model_id"]) in done:
                    continue
                rec = {"date": p["date"], "horizon": h, "model_id": res["model_id"], "label_version": res["label_version"],
                       "label": p["label"], "proba": p["proba"], "data_last_date": last.isoformat(),
                       "mode": "live" if p["date"] == today_vn.isoformat() else "backfill",
                       "via": "local" if args.local else "api", "created_at": now.isoformat(timespec="seconds")}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_new += 1
                print(f"{p['date']} H={h:<2} {p['label']:<9} " + " ".join(f"{k}={v:.2f}" for k, v in p["proba"].items()))
    print(f"Ghi {n_new} dòng mới vào {OUT} (dữ liệu giá tới {last})")


if __name__ == "__main__":
    main()
