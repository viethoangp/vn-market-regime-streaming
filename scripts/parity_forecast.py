"""Parity test cho dự báo: dự báo trong TimescaleDB (Spark -> FastAPI) phải trùng với chạy model offline trên feature offline.

Với mỗi (phiên, horizon) của một lần chạy (--run): so 4 xác suất (chênh <= ATOL) và nhãn. Kèm thống kê độ trễ gọi API.
Ghi kết quả vào eval/parity_forecast.json. Mã thoát 1 nếu không khớp.

Chạy: .venv/bin/python scripts/parity_forecast.py --run replay
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from features.market import load_market_features  # noqa: E402
from features.regime_labels import CLASSES  # noqa: E402
from ingest import config  # noqa: E402,F401  (nạp .env)
from models.regime.artifact import load_models  # noqa: E402

ATOL = 1e-9
OUT = ROOT / "eval" / "parity_forecast.json"


def read_db(run: str) -> pd.DataFrame:
    with psycopg.connect(host=os.getenv("TSDB_HOST", "localhost"), port=os.getenv("TSDB_PORT", "5432"), user=os.environ["TSDB_USER"],
                         password=os.environ["TSDB_PASSWORD"], dbname=os.environ["TSDB_DB"]) as conn:
        cur = conn.execute("SELECT session_date, horizon, model_id, label, p_bull, p_bear, p_sideways, p_high_vol, batch_rows, "
                           "latency_ms, server_ms FROM regime_forecast WHERE run = %s ORDER BY session_date, horizon", (run,))
        return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default="replay")
    args = ap.parse_args()
    db = read_db(args.run)
    if db.empty:
        raise SystemExit(f"chưa có dự báo nào của run={args.run}")
    feats, models = load_market_features(), load_models()
    res = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run": args.run, "atol": ATOL, "by_model": {}}
    ok = True
    for mid, part in db.groupby("model_id"):
        m = models[mid]
        dates = pd.to_datetime(part["session_date"])
        offline = m.predict_proba(feats.loc[dates])
        got = part[[f"p_{c}" for c in CLASSES]].to_numpy(float)
        diff = float(np.abs(got - offline).max())
        label_ok = bool((part["label"].to_numpy() == np.array(CLASSES)[offline.argmax(axis=1)]).all())
        lat = part.drop_duplicates(["session_date"])  # một request mỗi batch, lặp lại theo từng phiên trong batch
        res["by_model"][mid] = {"horizon": m.horizon, "n": len(part), "first": str(part["session_date"].min()),
                                "last": str(part["session_date"].max()), "max_abs_diff": diff, "labels_equal": label_ok,
                                "label_counts": part["label"].value_counts().to_dict(),
                                "api_latency_ms": {"median": float(lat["latency_ms"].median()), "max": float(lat["latency_ms"].max())},
                                "api_server_ms_median": float(lat["server_ms"].median())}
        ok &= diff <= ATOL and label_ok
    res["ok"] = bool(ok)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
