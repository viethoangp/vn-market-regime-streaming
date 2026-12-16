"""Phân tích theo giai đoạn biến cố: feature tin có giúp model regime vào lúc thị trường có biến cố lớn không, dù tính
trung bình cả kỳ val thì không giúp (models/regime/ablation.py).

Cách làm (chỉ trên 5 kỳ val walk-forward 2022H2–2024H2, không đụng tập test):
- Cùng một model cố định (ensemble = trung bình logreg C = 0,01 và LightGBM nhỏ, như improve.py) cho mọi bộ feature, để
  khác biệt chỉ đến từ feature. Không chọn cấu hình lồng nhau, nhờ vậy dùng được cả kỳ 2022H2 (khủng hoảng trái phiếu).
- Giai đoạn biến cố chốt trước theo sự kiện đã biết (không chọn theo kết quả):
    bond_2022     01/10–30/11/2022  bắt lãnh đạo Vạn Thịnh Phát (10/2022), khủng hoảng trái phiếu doanh nghiệp, call margin
    liquidity_2023 15/09–15/11/2023 NHNN phát hành tín phiếu hút thanh khoản, VN-Index giảm mạnh từ đỉnh tháng 9
    fx_2024       08/04–10/05/2024  tỷ giá tăng, căng thẳng Trung Đông, phiên giảm mạnh giữa tháng 4
- Thêm nhóm "nhiều tin rủi ro": 10% phiên val có grpB_share_h5 cao nhất. Chỉ dùng để chia nhóm khi mô tả, không đưa vào
  model. (Bản đầu lấy ngưỡng từ 2021-01..2022-06 thì 557/608 phiên val vượt ngưỡng: tin nhóm B tăng hẳn từ sau 2022.)
- Chỉ số mỗi nhóm phiên: số phiên, accuracy, xác suất trung bình gán cho nhãn đúng, recall của high_vol. Nhóm nhỏ và nhãn
  chồng lên nhau (H phiên) nên chỉ đọc như mô tả, không kiểm định.

Chạy: .venv/bin/python -m models.regime.event_periods --enriched data/processed/news/enriched__news-v1.parquet
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from eval.splits import load_labels, walk_forward
from features.events import news_features
from features.regime_labels import CLASSES
from models.regime.ablation import configs
from models.regime.improve import fold_predictions, feature_sets

PERIODS = {
    "bond_2022": ("2022-10-01", "2022-11-30"),
    "liquidity_2023": ("2023-09-15", "2023-11-15"),
    "fx_2024": ("2024-04-08", "2024-05-10"),
}
CONFIGS = ("market", "+sent", "+events", "+mkt_rel", "full")


def predictions(feats: pd.DataFrame, h: int) -> pd.DataFrame:
    lab = load_labels(h)
    folds = walk_forward(lab)
    p = np.vstack(fold_predictions(feats, lab, folds, h)["ensemble"])
    ev = pd.concat([s.evaluation for s in folds], ignore_index=True)
    out = pd.DataFrame(p, columns=CLASSES)
    out["date"], out["label"] = ev["date"].to_numpy(), ev["label"].to_numpy()
    return out


def summarize(pred: pd.DataFrame, mask: pd.Series) -> dict:
    d = pred[mask.to_numpy()]
    if d.empty:
        return {"n": 0}
    guess = np.array(CLASSES, dtype=object)[d[list(CLASSES)].to_numpy().argmax(1)]
    p_true = d[list(CLASSES)].to_numpy()[np.arange(len(d)), [CLASSES.index(y) for y in d["label"]]]
    hv = d["label"] == "high_vol"
    return {"n": len(d), "acc": float((guess == d["label"].to_numpy()).mean()), "p_true": float(p_true.mean()),
            "hv_recall": float((guess[hv.to_numpy()] == "high_vol").mean()) if hv.any() else np.nan,
            "n_high_vol": int(hv.sum())}


def run(enriched: Path) -> pd.DataFrame:
    articles = pd.read_parquet(enriched)
    price = feature_sets()
    news = news_features(articles, price["base"].index)
    sets = {k: v for k, v in configs(price, news).items() if k in CONFIGS}
    rows = []
    for h in (5, 20):
        for name, feats in sets.items():
            pred = predictions(feats, h)
            dates = pd.to_datetime(pred["date"])
            groups = {"all_val": pd.Series(True, index=pred.index)}
            in_any = pd.Series(False, index=pred.index)
            for p, (a, b) in PERIODS.items():
                m = (dates >= a) & (dates <= b)
                groups[p], in_any = m, in_any | m
            groups["calm"] = ~in_any
            b = news["grpB_share_h5"].reindex(dates).to_numpy()
            groups["risk_news_top10"] = pd.Series(b > np.quantile(b, 0.9), index=pred.index)
            for g, m in groups.items():
                rows.append({"horizon": h, "config": name, "period": g, **summarize(pred, m)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--enriched", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("eval/event_periods.csv"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    pd.set_option("display.width", 250, "display.max_rows", 200)
    df = run(args.enriched)
    df.round(4).to_csv(args.out, index=False)
    for h in (5, 20):
        d = df[df["horizon"] == h]
        print(f"\nH = {h}: accuracy (xác suất trung bình cho nhãn đúng)")
        t = d.assign(v=d["acc"].map("{:.2f}".format) + " (" + d["p_true"].map("{:.2f}".format) + ")")
        print(t.pivot(index="period", columns="config", values="v")[list(CONFIGS)].join(
            d[d["config"] == "market"].set_index("period")[["n", "n_high_vol"]]).to_string())
    print(f"\n→ {args.out}")
