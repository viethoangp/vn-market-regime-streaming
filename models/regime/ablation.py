"""Ablation "event-aware": thêm dần nguồn tin vào model regime, chấm walk-forward lồng nhau như models/regime/improve.py.

Cấu hình (feature tin từ features/events.py, tính trên bảng bài đã gán nhãn của models/news/enrich.py):
1. market   : 24 feature giá (features.market.FEATURES)
2. +sent    : + sentiment thị trường và sentiment mã trọng số đều
3. +events  : + số tin, tỷ lệ và sentiment của 3 nhóm sự kiện A/B/C
4. +entity  : như 3, nhưng sentiment mã trọng số vốn hóa thay cho trọng số đều
5. full     : 3 + sentiment mã trọng số vốn hóa + feature giá mở rộng (regime đã biết, độ rộng VN30)

Mỗi cấu hình: chọn cấu hình model (logreg / LightGBM / ensemble) lồng nhau trên các kỳ val trước, chấm gộp 4 kỳ
2023H1–2024H2, kèm khoảng tin cậy bootstrap theo khối. Không chỉnh ngưỡng (đã thử ở improve.py: không giúp).
Không đụng tới tập test.

Lưu ý: model tin distill từ nhãn silver của bài 2021–07/2024, trùng thời gian với các kỳ val. Nhãn silver chỉ đọc
tiêu đề + sapo, không dùng thông tin giá hay regime, nên không rò rỉ nhãn regime; ghi rõ ở phần hạn chế.

Chạy: .venv/bin/python -m models.regime.ablation --enriched data/processed/news/enriched__news-v1.int8.parquet [--no-log]
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from eval.metrics import evaluate, log_runs
from eval.splits import load_labels, walk_forward
from features.events import FEATURE_SETS, news_features
from features.regime_labels import CLASSES, LABEL_VERSION
from models.regime.improve import feature_sets, fold_predictions, nested

SENT_EQ = [f for f in FEATURE_SETS["sentiment"] if "tick_sent_eq" in f]
SENT_MKT = [f for f in FEATURE_SETS["sentiment"] if f.startswith("mkt_sent")]


def configs(price: dict[str, pd.DataFrame], news: pd.DataFrame) -> dict[str, pd.DataFrame]:
    base, extended = price["base"], price["all"]
    ev, ent = FEATURE_SETS["events"], FEATURE_SETS["entity"]
    n = news.reindex(base.index)
    return {
        "market": base,
        "+sent": base.join(n[SENT_MKT + SENT_EQ]),
        "+events": base.join(n[SENT_MKT + SENT_EQ + ev]),
        "+entity": base.join(n[SENT_MKT + ent + ev]),
        "full": extended.join(n[SENT_MKT + SENT_EQ + ent + ev]),
    }


def run(enriched: Path, log: bool) -> pd.DataFrame:
    articles = pd.read_parquet(enriched)
    model_id = articles["model_id"].iloc[0]
    price = feature_sets()
    news = news_features(articles, price["base"].index)
    sets = configs(price, news)
    rows, notes = [], []
    for h in (5, 20):
        lab = load_labels(h)
        folds = walk_forward(lab)
        ys = [s.evaluation["label"].to_numpy(dtype=object) for s in folds]
        y_eval = np.concatenate(ys[1:])
        for name, feats in sets.items():
            preds = fold_predictions(feats, lab, folds, h)
            p, chosen = nested(preds, ys, tune_weights=False)
            rows.append({"label_version": LABEL_VERSION, "horizon": h, "eval_set": "val_nested_2023H1-2024H2",
                         "model": f"ablation_{name}", "params": json.dumps({"n_features": feats.shape[1], "news_model": model_id}),
                         **evaluate(y_eval, p, h)})
            notes.append((h, name, chosen))
    df = log_runs(rows) if log else pd.DataFrame(rows)
    for h, name, chosen in notes:
        print(f"H={h} {name}: " + " | ".join(chosen))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--enriched", type=Path, required=True)
    ap.add_argument("--no-log", action="store_true", help="không ghi vào eval/runs.csv")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    df = run(args.enriched, log=not args.no_log)
    cols = ["horizon", "model", "params", "macro_f1", "macro_f1_lo", "macro_f1_hi", "brier", *[f"f1_{c}" for c in CLASSES]]
    print(df[cols].round(3).to_string(index=False))
