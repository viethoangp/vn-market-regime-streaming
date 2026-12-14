"""Thí nghiệm tăng baseline chỉ dùng giá: thêm feature, chỉnh ngưỡng, chọn cấu hình bằng walk-forward lồng nhau.

Bộ feature (đều chỉ dùng thông tin đã biết tại phiên t):
- base   : features.market.FEATURES (24 feature giá đang dùng)
- known  : regime đã biết gần nhất. Với mỗi H' trong (5, 20): nhãn của phiên có label_end_date <= t (one-hot),
           số phiên liên tiếp nhãn đó giữ nguyên, và vị trí của phiên hiện tại so với ngưỡng gán nhãn của chính H'
           (log(rv_H'(t) / vol_thr), r_H'(t) / ret_thr; ngưỡng tại t chỉ dùng quá khứ). Dùng cả nhãn H = 5 cho model H = 20
           vì nhãn H = 5 biết sớm hơn (tới t-5).
- vn30   : độ rộng tính riêng trên các mã VN30 (danh sách hiện tại, cùng survivorship bias như độ rộng VN100) và
           chênh lệch lợi suất 5/20 phiên giữa chỉ số VN30 và VNINDEX.
- all    : base + known + vn30
Cấu hình model: logreg và LightGBM như models/regime/baselines.py, thêm ensemble = trung bình logreg (C = 0,01) và LightGBM nhỏ nhất.

Chỉnh ngưỡng: nhân xác suất từng lớp với một trọng số (lưới 0,5–2) rồi lấy argmax, chọn trọng số tối đa macro-F1.

Đánh giá lồng nhau: với kỳ val thứ k (k = 2..5), cấu hình model và trọng số ngưỡng được chọn chỉ bằng dự báo của các kỳ val
trước nó (1..k-1); rồi chấm trên kỳ k. Gộp 4 kỳ 2023H1–2024H2. Kỳ 2022H2 chỉ dùng để chọn, không chấm.
Các baseline cũ cũng chấm lại trên đúng 4 kỳ đó để so được với nhau. Không đụng tới tập test.

Chạy: .venv/bin/python -m models.regime.improve [--no-log]
"""
import argparse
import itertools
import json
import warnings

import numpy as np
import pandas as pd

from eval.metrics import evaluate, log_runs, macro_f1
from eval.splits import load_labels, walk_forward
from features.market import FEATURES, breadth_features, load_market_features
from features.regime_labels import CLASSES, LABEL_VERSION
from ingest.config import PROCESSED_DIR, RAW_DIR
from models.regime.baselines import CONFIGS, Y, last_label, lightgbm, logreg

KNOWN_HORIZONS = (5, 20)
VN30_MIN_STOCKS = 20
ENSEMBLE_LGBM = {"n_estimators": 100, "num_leaves": 4, "min_child_samples": 20}
WEIGHT_GRID = (0.5, 0.75, 1.0, 1.5, 2.0)
MODEL_CONFIGS = [(fn, p) for fn, p in CONFIGS if fn in (logreg, lightgbm)]


# ---------------------------------------------------------------- feature thêm

def _rv(r: pd.Series, n: int) -> pd.Series:
    return np.sqrt((r ** 2).rolling(n).mean())


def known_features(dates: pd.DatetimeIndex, close: pd.Series) -> pd.DataFrame:
    """close: giá đóng cửa VNINDEX theo ngày (đủ dài để tính rv)."""
    r = np.log(close).diff()
    out = pd.DataFrame(index=dates)
    for h in KNOWN_HORIZONS:
        lab = pd.read_parquet(PROCESSED_DIR / "labels" / "regime_vnindex.parquet")
        lab = lab[lab["horizon"] == h].sort_values("date")
        done = lab[lab["label"].notna()].sort_values("label_end_date")
        m = pd.merge_asof(pd.DataFrame({"date": dates}), done[["label_end_date", "label"]],
                          left_on="date", right_on="label_end_date")
        known = m["label"].to_numpy(dtype=object)
        for c in CLASSES:
            out[f"known{h}_{c}"] = np.where(pd.isna(known), np.nan, (known == c).astype(float))
        s = pd.Series(known, index=dates)
        run_id = (s != s.shift()).cumsum()
        out[f"known{h}_run"] = s.groupby(run_id).cumcount().add(1).where(s.notna())
        thr = lab.set_index("date")[["vol_thr", "ret_thr"]].reindex(dates)
        out[f"vol_gap{h}"] = np.log(_rv(r, h).reindex(dates) / thr["vol_thr"])
        out[f"ret_gap{h}"] = (np.log(close).diff(h).reindex(dates)) / thr["ret_thr"]
    return out


def vn30_features(eod: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    members = set(pd.read_csv(RAW_DIR / "stock_list.csv").query("is_vn30")["ticker"])
    stocks = eod[eod["ticker"].isin(members)]
    f = breadth_features(stocks, dates, min_stocks=VN30_MIN_STOCKS).add_suffix("_vn30")
    lc = {t: np.log(eod[eod["ticker"] == t].set_index("date")["close"]).reindex(dates) for t in ("VN30", "VNINDEX")}
    for n in (5, 20):
        f[f"vn30_rel{n}"] = lc["VN30"].diff(n) - lc["VNINDEX"].diff(n)
    return f


def feature_sets() -> dict[str, pd.DataFrame]:
    base = load_market_features()
    eod = pd.read_parquet(PROCESSED_DIR / "eod" / "eod.parquet")
    close = eod[eod["ticker"] == "VNINDEX"].set_index("date")["close"].sort_index()
    known = known_features(base.index, close)
    vn30 = vn30_features(eod, base.index)
    return {"base": base, "known": base.join(known), "vn30": base.join(vn30), "all": base.join(known).join(vn30)}


# ---------------------------------------------------------------- chỉnh ngưỡng + chọn lồng nhau

WEIGHTS = [np.array(w) for w in itertools.product(WEIGHT_GRID, repeat=len(CLASSES))]


def apply_weights(proba: np.ndarray, w: np.ndarray) -> np.ndarray:
    p = proba * w
    return p / p.sum(axis=1, keepdims=True)


def _fast_macro_f1(y_idx: np.ndarray, pred_idx: np.ndarray) -> float:
    """Như eval.metrics.macro_f1 (lớp vắng mặt cả ở y lẫn dự báo được tính F1 = 0), nhưng nhanh để dò lưới."""
    k = len(CLASSES)
    cm = np.bincount(y_idx * k + pred_idx, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))


def best_weights(y: np.ndarray, proba: np.ndarray) -> tuple[np.ndarray, float]:
    y_idx = pd.Series(y).map(Y).to_numpy()
    scores = [_fast_macro_f1(y_idx, (proba * w).argmax(axis=1)) for w in WEIGHTS]
    i = int(np.argmax(scores))  # hòa thì lấy trọng số đứng trước trong lưới (lưới cố định, không ngẫu nhiên)
    return WEIGHTS[i], scores[i]


def fold_predictions(feats: pd.DataFrame, lab: pd.DataFrame, folds, h: int) -> dict[str, list[np.ndarray]]:
    """Dự báo của mỗi cấu hình model trên từng kỳ val (model train trên train của kỳ đó)."""
    out = {}
    for fn, params in MODEL_CONFIGS:
        key = f"{fn.__name__} {json.dumps(params)}"
        out[key] = [fn(s, feats, lab, h, **params) for s in folds]
    # ensemble: trung bình logreg C = 0,01 và LightGBM nhỏ nhất (hai họ model sai theo kiểu khác nhau)
    a, b = out['logreg {"C": 0.01}'], out[f'lightgbm {json.dumps(ENSEMBLE_LGBM)}']
    out["ensemble"] = [(x + y) / 2 for x, y in zip(a, b)]
    return out


def nested(preds: dict[str, list[np.ndarray]], ys: list[np.ndarray], tune_weights: bool) -> tuple[np.ndarray, list[str]]:
    """Với kỳ k >= 1: chọn cấu hình (và trọng số) trên các kỳ 0..k-1, dự báo kỳ k. Trả về xác suất gộp các kỳ 1..n-1."""
    out, chosen = [], []
    for k in range(1, len(ys)):
        y_in = np.concatenate(ys[:k])
        best = None
        for key, ps in preds.items():
            p_in = np.vstack(ps[:k])
            if tune_weights:
                w, score = best_weights(y_in, p_in)
            else:
                w, score = np.ones(len(CLASSES)), macro_f1(y_in, np.array(CLASSES, dtype=object)[p_in.argmax(axis=1)])
            if best is None or score > best[0] + 1e-12:
                best = (score, key, w)
        _, key, w = best
        out.append(apply_weights(preds[key][k], w))
        chosen.append(f"{key} w={w.tolist()}" if tune_weights else key)
    return np.vstack(out), chosen


def run(log: bool) -> pd.DataFrame:
    sets = feature_sets()
    base = sets["base"]
    rows, notes = [], []
    for h in (20, 5):
        lab = load_labels(h)
        folds = walk_forward(lab)
        ys = [s.evaluation["label"].to_numpy(dtype=object) for s in folds]
        y_eval = np.concatenate(ys[1:])
        common = {"label_version": LABEL_VERSION, "horizon": h, "eval_set": "val_nested_2023H1-2024H2"}
        # baseline cũ trên cùng 4 kỳ
        p = np.vstack([last_label(s, base, lab, h) for s in folds[1:]])
        rows.append({**common, "model": "market_last_label", "params": "{}", **evaluate(y_eval, p, h)})
        for name, feats in sets.items():
            preds = fold_predictions(feats, lab, folds, h)
            for tune in (False, True):
                p, chosen = nested(preds, ys, tune)
                model = f"{name}_nested" + ("_thr" if tune else "")
                rows.append({**common, "model": model, "params": json.dumps({"n_features": feats.shape[1]}),
                             **evaluate(y_eval, p, h)})
                notes.append((h, model, chosen))
    df = log_runs(rows) if log else pd.DataFrame(rows)
    for h, model, chosen in notes:
        print(f"H={h} {model}: " + " | ".join(chosen))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-log", action="store_true", help="không ghi vào eval/runs.csv")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    df = run(log=not args.no_log)
    cols = ["horizon", "model", "params", "macro_f1", "macro_f1_lo", "macro_f1_hi", "balanced_acc", "brier",
            *[f"f1_{c}" for c in CLASSES]]
    print(df[cols].round(3).to_string(index=False))
