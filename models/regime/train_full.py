"""Train model regime "đủ 4 nguồn" (track "full"): giá + sự kiện + sentiment + entity từ tin, chạy song song với model
chính (chỉ giá, models/regime/train.py) để hệ thống thể hiện cả 4 nguồn từ dữ liệu vào tới dự báo.

Chốt trước khi chạy (16/12/2026), giữ đúng quy trình của model chính để so sánh công bằng, chỉ khác bộ feature:
- Feature: 24 feature giá (features.market.FEATURES) + feature tin của cấu hình "+entity" trong ablation
  (sentiment thị trường, sentiment mã trọng số vốn hóa, số tin / tỷ lệ / sentiment từng nhóm sự kiện A/B/C; h5 và h20),
  tính bằng features.events.news_features trên bảng tin đã gán nhãn (model tin news-v1). Đây là cấu hình có đủ 4 nguồn
  mà không thêm feature giá mở rộng (cấu hình "full" của ablation có thêm feature giá khác, không dùng).
- Model: LightGBM, cùng lưới 8 cấu hình với model chính (models.regime.baselines.CONFIGS). Chọn cấu hình có macro-F1 gộp
  5 kỳ val walk-forward cao nhất (như models/regime/train.py), ghi kết quả chọn vào eval/runs.csv.
- Train lại trên toàn bộ 2021 tới hết 2024 (eval.splits.final_split, đã purge với tập test). Không dùng tập test.
Kết quả ablation đã biết: thêm tin không làm tốt hơn model chỉ dùng giá trên val. Model này chỉ để minh họa luồng dữ liệu
4 nguồn; model chính vẫn là model chỉ dùng giá. Ghi rõ trong báo cáo.

Phục vụ: meta có "track": "full". serving.regime_api và streaming/forecast_job chọn model theo track (mặc định "price"),
nên thêm model này không đổi model chính.

Chạy: .venv/bin/python -m models.regime.train_full --enriched data/processed/news/enriched__news-v1.parquet
      [--horizon 20 5] [--no-log]
"""
from __future__ import annotations

import argparse
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from eval.metrics import evaluate, log_runs
from eval.splits import SEED, final_split, load_labels, walk_forward
from features.events import FEATURE_SETS, news_features
from features.market import FEATURES, load_market_features
from features.regime_labels import LABEL_VERSION
from models.regime.artifact import save_model
from models.regime.baselines import CONFIGS, Y, lightgbm, make_lightgbm
from models.regime.train import _git_commit

MODEL_VERSION = "full-v1"
NEWS_FEATURE_VERSION = "news-v1"          # streaming/news_features_job.FEATURE_VERSION
NEWS_FEATURES = ([f for f in FEATURE_SETS["sentiment"] if f.startswith("mkt_sent")] + FEATURE_SETS["entity"]
                 + FEATURE_SETS["events"])  # = cấu hình "+entity" của models/regime/ablation.py
FULL_FEATURES = FEATURES + NEWS_FEATURES
LGBM_GRID = [p for fn, p in CONFIGS if fn is lightgbm]


def model_id(horizon: int) -> str:
    return f"lgbm-h{horizon}-{LABEL_VERSION}-{MODEL_VERSION}"


def full_features(enriched: Path) -> tuple[pd.DataFrame, str]:
    articles = pd.read_parquet(enriched)
    market = load_market_features()[FEATURES]
    news = news_features(articles, market.index)
    return market.join(news.reindex(market.index)[NEWS_FEATURES]), str(articles["model_id"].iloc[0])


def select(feats: pd.DataFrame, horizon: int, news_model: str) -> tuple[dict, float, list[dict]]:
    lab = load_labels(horizon)
    folds = walk_forward(lab)
    y = np.concatenate([s.evaluation["label"].to_numpy(dtype=object) for s in folds])
    rows = []
    for params in LGBM_GRID:
        proba = np.vstack([lightgbm(s, feats, lab, horizon, **params) for s in folds])
        rows.append({"label_version": LABEL_VERSION, "horizon": horizon, "eval_set": "val_pooled", "model": "full4_lightgbm",
                     "params": json.dumps({**params, "news_model": news_model}), **evaluate(y, proba, horizon)})
    best = max(range(len(rows)), key=lambda i: rows[i]["macro_f1"])
    return LGBM_GRID[best], rows[best]["macro_f1"], rows


def train(horizon: int, feats: pd.DataFrame, news_model: str, log: bool) -> str:
    params, val_f1, rows = select(feats, horizon, news_model)
    if log:
        log_runs(rows)
    split = final_split(load_labels(horizon))
    tr = split.train
    clf = make_lightgbm(**params).fit(feats.loc[tr["date"], FULL_FEATURES], tr["label"].map(Y).to_numpy())
    meta = {
        "model_id": model_id(horizon), "model_type": "lightgbm", "track": "full", "horizon": horizon,
        "label_version": LABEL_VERSION, "features": FULL_FEATURES, "news_features": NEWS_FEATURES,
        "news_model": news_model, "news_feature_version": NEWS_FEATURE_VERSION, "params": params, "seed": SEED,
        "val_pooled_macro_f1": val_f1, "train_start": tr["date"].min().date(), "train_end": tr["date"].max().date(),
        "train_label_end_max": tr["label_end_date"].max().date(), "n_train": len(tr), "n_purged": split.n_purged,
        "train_label_counts": tr["label"].value_counts().to_dict(),
        "git_commit": _git_commit(), "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    print(f"H={horizon}: chọn {params}, macro-F1 val gộp {val_f1:.4f}")
    return str(save_model(clf, meta))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--enriched", type=Path, required=True)
    ap.add_argument("--horizon", type=int, nargs="+", default=[20, 5], choices=[20, 5])
    ap.add_argument("--no-log", action="store_true", help="không ghi kết quả chọn vào eval/runs.csv")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    feats, news_model = full_features(args.enriched)
    for h in args.horizon:
        print(train(h, feats, news_model, log=not args.no_log))


if __name__ == "__main__":
    main()
