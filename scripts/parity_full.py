"""Parity cho model "đủ 4 nguồn" (track full): dự báo trên Spark phải trùng với offline.

Spark (replay + market_features_job + news_enrich_job + news_features_job đã nạp sẵn lịch sử bằng
scripts/seed_news_state.py + forecast_job --tracks price full) ghi TimescaleDB. So với offline:
- feature tin mỗi phiên (bảng news_features) với features.events.news_features trên bảng tin đã gán nhãn offline và lịch
  phiên đầy đủ (đúng feature lúc train model, models/regime/train_full.full_features);
- xác suất và nhãn của model full (bảng regime_forecast) với model nạp offline trên feature giá + tin offline.
Lệch nhỏ chấp nhận được: bảng tin offline gán sentiment bằng PyTorch GPU, Spark bằng ONNX CPU (lệch sentiment tối đa
khoảng 7e-6), nên feature tin và xác suất có thể lệch ở mức đó; nhãn phải trùng.
Ghi eval/parity_full.json. Mã thoát 1 nếu không khớp.

Chạy: .venv/bin/python scripts/parity_full.py --run rp3 --start 2026-10-01 --end 2026-11-30
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from features.regime_labels import CLASSES  # noqa: E402
from ingest import config  # noqa: E402,F401  (nạp .env)
from ingest.config import PROCESSED_DIR  # noqa: E402
from models.regime.artifact import latest_for, load_models  # noqa: E402
from models.regime.train_full import NEWS_FEATURES, full_features  # noqa: E402

ATOL_FEAT = 1e-4
ATOL_PROBA = 1e-3
OUT = ROOT / "eval" / "parity_full.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--enriched", type=Path, default=PROCESSED_DIR / "news" / "enriched__news-v1.parquet")
    args = ap.parse_args()

    with psycopg.connect(host=os.getenv("TSDB_HOST", "localhost"), port=os.getenv("TSDB_PORT", "5433"),
                         user=os.environ.get("TSDB_USER", "se363"), password=os.environ["TSDB_PASSWORD"],
                         dbname=os.environ.get("TSDB_DB", "se363")) as conn:
        nf = conn.execute("SELECT DISTINCT ON (session_date) session_date::text, features, forced FROM news_features "
                          "WHERE run = %s ORDER BY session_date, created_at DESC", (args.run,)).fetchall()
        fc = conn.execute("SELECT session_date::text, horizon, model_id, label, p_bull, p_bear, p_sideways, p_high_vol "
                          "FROM regime_forecast WHERE run = %s", (args.run,)).fetchall()
    offline, _ = full_features(args.enriched)
    sessions = [d.date().isoformat() for d in offline.index if args.start <= d.date().isoformat() <= args.end]

    nf = {d: (f, forced) for d, f, forced in nf}
    feat_diff = [max(abs((nf[d][0][k] if nf[d][0][k] is not None else np.nan) - offline.loc[d, k])
                     if not (nf[d][0][k] is None and pd.isna(offline.loc[d, k])) else 0.0 for k in NEWS_FEATURES)
                 for d in sessions if d in nf]
    res = {"run": args.run, "sessions": len(sessions), "news_feature_sessions": sum(d in nf for d in sessions),
           "news_forced": sum(bool(nf[d][1]) for d in sessions if d in nf),
           "news_feat_max_abs_diff": float(np.nanmax(feat_diff)) if feat_diff else None}

    models = load_models()
    fc = pd.DataFrame(fc, columns=["date", "horizon", "model_id", "label", *[f"p_{c}" for c in CLASSES]])
    for h in (20, 5):
        m = latest_for(models, h, "full")
        got = fc[(fc["model_id"] == m.model_id) & fc["date"].isin(sessions)].drop_duplicates("date").set_index("date").sort_index()
        ref = m.predict_proba(offline.loc[pd.DatetimeIndex(got.index)])
        diff = np.abs(got[[f"p_{c}" for c in CLASSES]].to_numpy() - ref)
        same = (got["label"].to_numpy() == np.array(m.decide(ref)))
        res[f"h{h}"] = {"model_id": m.model_id, "n": int(len(got)), "proba_max_abs_diff": float(diff.max()) if len(got) else None,
                        "label_match": int(same.sum())}
    ok = (res["news_feature_sessions"] == len(sessions) and res["news_forced"] == 0
          and res["news_feat_max_abs_diff"] is not None and res["news_feat_max_abs_diff"] <= ATOL_FEAT
          and all(res[f"h{h}"]["n"] == len(sessions) and res[f"h{h}"]["label_match"] == len(sessions)
                  and res[f"h{h}"]["proba_max_abs_diff"] <= ATOL_PROBA for h in (20, 5)))
    res["ok"] = bool(ok)
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
