"""Model regime hai tầng (biến động -> hướng giá) và khung đánh giá mới. Đặc tả chốt trước: docs/STAGE1_PLAN.md mục 0a.

Vì sao: chẩn đoán 16/12 cho thấy model 4 lớp (v1) gần như không có năng lực dự báo (H = 20 thua đoán ngẫu nhiên theo tỷ lệ
lớp; Brier tệ hơn climatology), trong khi biến động dự báo được (rv20 / vol_thr cho AUC high_vol 0,81 trên val) còn hướng
giá thì tín hiệu đổi dấu giữa các giai đoạn. Nhãn regime-v1 gán high_vol trước rồi mới xét hướng, nên model tách đúng
theo hai bước đó:
- tầng 1: P(high_vol), logistic nhị phân trên vài feature biến động tương đối (VOL_FEATURES)
- tầng 2: P(bull / bear / sideways | không high_vol), logistic đa lớp regularize mạnh, hoặc chỉ tỷ lệ lớp (prior)
- ghép: P(lớp hướng) = (1 - p_hv) * P(lớp | không high_vol); nhãn là argmax (không chỉnh ngưỡng)
Hai tầng không dùng trọng số lớp để xác suất giữ đúng tỷ lệ (chỉ số chính là BSS).

Chọn lồng nhau như models/regime/improve.py: với kỳ val k (k >= 1), C của tầng 1 chọn theo log-loss nhị phân, ứng viên
tầng 2 chọn theo log-loss 3 lớp (chỉ trên mẫu không high_vol) của các kỳ val trước nó; chấm gộp 4 kỳ 2023H1–2024H2.

Baseline thêm (so sánh công bằng hơn prior / last_label):
- climatology : xác suất = tỷ lệ lớp trong train của fold (cũng là mốc của BSS)
- random_prior: đoán ngẫu nhiên theo tỷ lệ lớp của train, chỉ báo macro-F1 (trung bình, khoảng 2,5–97,5% của 500 lần)
- vol_rule    : P(high_vol) = tần suất high_vol trong train tách theo vol_gap_H > 0; các lớp còn lại theo tỷ lệ trong train
- v1_market   : model v1 "market" chấm lồng nhau, đúng như ablation_market trong eval/runs.csv

Ghi eval/runs_v2.csv (đủ chỉ số mới, hiệu số ghép cặp so với ref_model) và eval/runs.csv (cột cũ). Không đụng tập test.

Chạy:
  .venv/bin/python -m models.regime.two_stage [--no-log]                       # bước 0 + 1: baseline, v1, two_stage
  .venv/bin/python -m models.regime.two_stage --ablation --enriched data/processed/news/enriched__news-v1.parquet
  .venv/bin/python -m models.regime.two_stage --round2 --enriched data/processed/news/enriched__news-v1.parquet
  .venv/bin/python -m models.regime.two_stage --train-final 20      # model v2 để phục vụ live (STAGE1_PLAN.md mục 0a)

Vòng hai (chốt trước, STAGE1_PLAN.md mục 0a): giữ nguyên xác suất, chỉ đổi cách chọn nhãn thành argmax(p / π), π là tỷ lệ
lớp trong train (quyết định Bayes cho macro-F1 / balanced accuracy). Hậu tố _pc trong tên model.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eval.metrics import DIR, HV, evaluate, evaluate_v2, log_runs, log_runs_v2, macro_f1, paired_delta
from eval.splits import SEED, Split, load_labels, walk_forward
from features.market import load_vol_gap_features
from features.regime_labels import CLASSES, LABEL_VERSION
from models.regime.baselines import last_label, prior
from models.regime.improve import feature_sets, fold_predictions, nested

EVAL_SET = "val_nested_2023H1-2024H2"
VOL_FEATURES = ["vol_gap5", "vol_gap20", "rv5_rv20", "rv20_pct252"]
DIR_FEATURES = ["r5", "r20", "r60", "ma20_gap", "ma50_gap", "ma200_gap", "rsi14", "dd60", "dd252", "adv5", "breadth_ma50"]
S1_GRID = (0.01, 0.1, 1.0)
S2_GRID = ("prior", 0.001, 0.01, 0.1)
DIR_CLASSES = [CLASSES[i] for i in DIR]

# Ablation tin (chốt trước, STAGE1_PLAN.md mục 0a). Tên feature theo features/events.py.
NEWS_S1 = ["news_cnt_h5", "grpB_share_h5", "grpB_share_h20", "mkt_rel_sent_h5"]
NEWS_S2 = ["mkt_rel_sent_h5", "mkt_rel_sent_h20", "tick_sent_cap_h5", "tick_sent_cap_h20"]


# ---------------------------------------------------------------- hai tầng

def _logit(C: float):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def stage1(s: Split, feats: pd.DataFrame, cols: list[str], C: float) -> np.ndarray:
    """P(high_vol) cho các phiên của kỳ chấm."""
    y = (s.train["label"] == "high_vol").to_numpy().astype(int)
    xe = feats.loc[s.evaluation["date"], cols]
    if y.min() == y.max():
        return np.full(len(xe), float(y[0]))
    m = _logit(C).fit(feats.loc[s.train["date"], cols], y)
    return m.predict_proba(xe)[:, 1]


def stage2(s: Split, feats: pd.DataFrame, cols: list[str], cand) -> np.ndarray:
    """P(bull, bear, sideways | không high_vol), cột theo DIR_CLASSES."""
    tr = s.train[s.train["label"] != "high_vol"]
    n = len(s.evaluation)
    freq = tr["label"].value_counts(normalize=True).reindex(DIR_CLASSES, fill_value=0).to_numpy()
    if cand == "prior":
        return np.tile(freq, (n, 1))
    y = tr["label"].map({c: i for i, c in enumerate(DIR_CLASSES)}).to_numpy()
    m = _logit(cand).fit(feats.loc[tr["date"], cols], y)
    out = np.zeros((n, len(DIR_CLASSES)))
    out[:, m[-1].classes_] = m.predict_proba(feats.loc[s.evaluation["date"], cols])
    return out


def combine(p_hv: np.ndarray, q: np.ndarray) -> np.ndarray:
    out = np.zeros((len(p_hv), len(CLASSES)))
    out[:, DIR] = (1 - p_hv)[:, None] * q
    out[:, HV] = p_hv
    return out


def _bin_ll(y_hv: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y_hv * np.log(p) + (1 - y_hv) * np.log(1 - p)).mean())


def _dir_ll(y: np.ndarray, q: np.ndarray) -> float:
    idx = pd.Series(y).map({c: i for i, c in enumerate(DIR_CLASSES)}).to_numpy()
    return float(-np.log(np.clip(q[np.arange(len(y)), idx], 1e-6, 1)).mean())


def two_stage_nested(feats: pd.DataFrame, folds: list[Split], s1_cols: list[str], s2_cols: list[str]):
    """Dự báo lồng nhau gộp các kỳ 1..n-1, kèm cấu hình được chọn cho từng kỳ."""
    ys = [s.evaluation["label"].to_numpy(dtype=object) for s in folds]
    s1 = {C: [stage1(s, feats, s1_cols, C) for s in folds] for C in S1_GRID}
    s2 = {c: [stage2(s, feats, s2_cols, c) for s in folds] for c in S2_GRID}
    out, chosen = [], []
    for k in range(1, len(folds)):
        y_in = np.concatenate(ys[:k])
        hv_in = (y_in == "high_vol").astype(int)
        # hòa thì lấy ứng viên đứng trước trong lưới (lưới cố định)
        c1 = min(S1_GRID, key=lambda C: _bin_ll(hv_in, np.concatenate(s1[C][:k])))
        nv = hv_in == 0
        c2 = min(S2_GRID, key=lambda c: _dir_ll(y_in[nv], np.vstack(s2[c][:k])[nv]))
        out.append(combine(s1[c1][k], s2[c2][k]))
        chosen.append(f"C1={c1} s2={c2}")
    return np.vstack(out), chosen


# ---------------------------------------------------------------- baseline mới

def vol_rule(s: Split, feats: pd.DataFrame, h: int) -> np.ndarray:
    col = f"vol_gap{h}"
    above_tr = (feats.loc[s.train["date"], col] > 0).to_numpy()
    hv_tr = (s.train["label"] == "high_vol").to_numpy()
    p_bin = {a: (hv_tr[above_tr == a].mean() if (above_tr == a).any() else hv_tr.mean()) for a in (True, False)}
    above_ev = (feats.loc[s.evaluation["date"], col] > 0).to_numpy()
    p_hv = np.where(above_ev, p_bin[True], p_bin[False])
    freq = s.train.loc[~hv_tr, "label"].value_counts(normalize=True).reindex(DIR_CLASSES, fill_value=0).to_numpy()
    return combine(p_hv, np.tile(freq, (len(p_hv), 1)))


def random_prior_f1(folds: list[Split], n: int = 500, seed: int = SEED) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    y = np.concatenate([s.evaluation["label"].to_numpy(dtype=object) for s in folds])
    scores = []
    for _ in range(n):
        pred = np.concatenate([rng.choice(CLASSES, size=len(s.evaluation),
                                          p=s.train["label"].value_counts(normalize=True).reindex(CLASSES, fill_value=0).to_numpy())
                               for s in folds])
        scores.append(macro_f1(y, pred))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(np.mean(scores)), float(lo), float(hi)


# ---------------------------------------------------------------- chạy

def _row(h: int, model: str, params: dict, y, p, clim, ref_name: str | None, ref: np.ndarray | None) -> dict:
    r = {"label_version": LABEL_VERSION, "horizon": h, "eval_set": EVAL_SET, "model": model,
         "params": json.dumps(params, ensure_ascii=False), **evaluate_v2(y, p, h, clim)}
    if ref is not None:
        r.update({"ref_model": ref_name, **paired_delta(y, p, ref, block=2 * h)})
    return r


def _price_feats() -> tuple[pd.DataFrame, pd.DataFrame]:
    base = feature_sets()["base"]
    return base, base.join(load_vol_gap_features())


def run_main(log: bool) -> pd.DataFrame:
    base, feats = _price_feats()
    rows, decisions = [], []
    for h in (5, 20):
        lab = load_labels(h)
        folds = walk_forward(lab)
        ev = folds[1:]
        ys = [s.evaluation["label"].to_numpy(dtype=object) for s in folds]
        y = np.concatenate(ys[1:])
        clim = np.vstack([prior(s, feats, lab, h) for s in ev])

        p_v1, ch_v1 = nested(fold_predictions(base, lab, folds, h), ys, tune_weights=False)
        p_v2, ch_v2 = two_stage_nested(feats, folds, VOL_FEATURES, DIR_FEATURES)
        models = {
            "climatology": (clim, {}),
            "last_label": (np.vstack([last_label(s, feats, lab, h) for s in ev]), {}),
            "vol_rule": (np.vstack([vol_rule(s, feats, h) for s in ev]), {"feature": f"vol_gap{h}", "cut": 0}),
            "v1_market": (p_v1, {"n_features": base.shape[1], "chosen": ch_v1}),
            "two_stage": (p_v2, {"s1": VOL_FEATURES, "s2": DIR_FEATURES, "chosen": ch_v2}),
        }
        for name, (p, params) in models.items():
            rows.append(_row(h, name, params, y, p, clim, None if name == "v1_market" else "v1_market",
                             None if name == "v1_market" else p_v1))
        # so thêm two_stage với climatology và vol_rule (dòng riêng, ref_model khác)
        for ref_name in ("climatology", "vol_rule"):
            rows.append(_row(h, "two_stage", models["two_stage"][1], y, p_v2, clim, ref_name, models[ref_name][0]))
        m, lo, hi = random_prior_f1(ev)
        rows.append({"label_version": LABEL_VERSION, "horizon": h, "eval_set": EVAL_SET, "model": "random_prior",
                     "params": json.dumps({"n_draws": 500}), "n_eval": len(y), "macro_f1": m, "macro_f1_lo": lo, "macro_f1_hi": hi})

        v2 = next(r for r in rows if r["horizon"] == h and r["model"] == "two_stage" and r.get("ref_model") == "v1_market")
        ok = v2["bss"] > 0 and v2["d_macro_f1"] >= 0
        decisions.append(f"H={h}: BSS(v2)={v2['bss']:.3f}, Δmacro-F1(v2-v1)={v2['d_macro_f1']:+.3f} -> "
                         + ("ĐẠT: thay v1 bằng v2 trong live" if ok else "KHÔNG ĐẠT: live giữ v1"))
    if log:
        log_runs_v2(rows)
        log_runs([r for r in rows if r["model"] != "random_prior" and r.get("ref_model") in (None, "v1_market")
                  and r["model"] != "v1_market"])
    df = pd.DataFrame(rows)
    print("\n".join(decisions))
    return df


def run_ablation(enriched: Path, log: bool) -> pd.DataFrame:
    from features.events import FEATURE_SETS, news_features

    articles = pd.read_parquet(enriched)
    model_id = articles["model_id"].iloc[0]
    _, price = _price_feats()
    news = news_features(articles, price.index)
    feats = price.join(news)
    sent_mkt = [f for f in FEATURE_SETS["sentiment"] if f.startswith("mkt_sent")]
    sent_eq = [f for f in FEATURE_SETS["sentiment"] if "tick_sent_eq" in f]
    ev, ent = FEATURE_SETS["events"], FEATURE_SETS["entity"]
    cfg = {  # (thêm vào tầng 1, thêm vào tầng 2)
        "market": ([], []),
        "s1_news": (NEWS_S1, []),
        "s2_news": ([], NEWS_S2),
        "+sent": (sent_mkt + sent_eq, sent_mkt + sent_eq),
        "+events": (sent_mkt + sent_eq + ev, sent_mkt + sent_eq + ev),
        "+entity": (sent_mkt + ent + ev, sent_mkt + ent + ev),
        "full": (sent_mkt + sent_eq + ent + ev, sent_mkt + sent_eq + ent + ev),
    }
    rows = []
    for h in (5, 20):
        lab = load_labels(h)
        folds = walk_forward(lab)
        y = np.concatenate([s.evaluation["label"].to_numpy(dtype=object) for s in folds[1:]])
        clim = np.vstack([prior(s, feats, lab, h) for s in folds[1:]])
        preds = {}
        for name, (a1, a2) in cfg.items():
            preds[name] = two_stage_nested(feats, folds, VOL_FEATURES + a1, DIR_FEATURES + a2)
        for name, (p, chosen) in preds.items():
            a1, a2 = cfg[name]
            params = {"news_model": model_id, "s1_add": a1, "s2_add": a2, "chosen": chosen}
            ref = None if name == "market" else preds["market"][0]
            rows.append(_row(h, f"two_stage_{name}", params, y, p, clim, None if ref is None else "two_stage_market", ref))
    if log:
        log_runs_v2(rows)
        log_runs(rows)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- vòng hai: quyết định chia theo tỷ lệ lớp

PC_DECISION = "argmax(p/prior_train)"
DEC_KEYS = ["macro_f1", "macro_f1_lo", "macro_f1_hi", "balanced_acc", *[f"f1_{c}" for c in CLASSES]]


def prior_corrected(p: np.ndarray, clim: np.ndarray) -> np.ndarray:
    """Đưa về "xác suất" có argmax = argmax(p / π). Chỉ dùng để chọn nhãn, không dùng cho Brier / log-loss.

    CẢNH BÁO (16/12): khi tầng 2 là "prior" (cùng tỷ lệ lớp train với π), p_c / π_c của bull, bear, sideways bằng nhau tuyệt
    đối và argmax giữa chúng do sai số làm tròn quyết định. Kết quả vòng hai vì vậy không hợp lệ (STAGE1_PLAN.md mục 0a).
    """
    q = np.where(clim > 0, p / np.where(clim > 0, clim, 1), 0.0)
    return q / q.sum(axis=1, keepdims=True)


def _row_pc(h: int, model: str, params: dict, y, p, clim, ref_name: str, ref_dec: np.ndarray) -> dict:
    """Chỉ số xác suất trên p (không đổi); chỉ số theo nhãn và Δmacro-F1 ghép cặp theo cách quyết định mới."""
    r = {"label_version": LABEL_VERSION, "horizon": h, "eval_set": EVAL_SET, "model": model,
         "params": json.dumps({**params, "decision": PC_DECISION}, ensure_ascii=False), **evaluate_v2(y, p, h, clim)}
    pc = prior_corrected(p, clim)
    dec = evaluate(y, pc, h)
    r.update({k: dec[k] for k in DEC_KEYS})
    d = paired_delta(y, pc, ref_dec, block=2 * h)
    r.update({"ref_model": ref_name, **{k: d[k] for k in ("d_macro_f1", "d_macro_f1_lo", "d_macro_f1_hi")}})
    return r


def run_round2(enriched: Path, log: bool) -> pd.DataFrame:
    from features.events import FEATURE_SETS, news_features

    base, price = _price_feats()
    articles = pd.read_parquet(enriched)
    feats = price.join(news_features(articles, price.index))
    sent_mkt = [f for f in FEATURE_SETS["sentiment"] if f.startswith("mkt_sent")]
    sent_eq = [f for f in FEATURE_SETS["sentiment"] if "tick_sent_eq" in f]
    ev, ent = FEATURE_SETS["events"], FEATURE_SETS["entity"]
    abl = {"s1_news": (NEWS_S1, []), "s2_news": ([], NEWS_S2),
           "+sent": (sent_mkt + sent_eq, sent_mkt + sent_eq), "+events": (sent_mkt + sent_eq + ev, sent_mkt + sent_eq + ev),
           "+entity": (sent_mkt + ent + ev, sent_mkt + ent + ev),
           "full": (sent_mkt + sent_eq + ent + ev, sent_mkt + sent_eq + ent + ev)}
    rows, decisions, checks = [], [], []
    for h in (5, 20):
        lab = load_labels(h)
        folds = walk_forward(lab)
        ev_folds = folds[1:]
        ys = [s.evaluation["label"].to_numpy(dtype=object) for s in folds]
        y = np.concatenate(ys[1:])
        clim = np.vstack([prior(s, price, lab, h) for s in ev_folds])
        p_v1, _ = nested(fold_predictions(base, lab, folds, h), ys, tune_weights=False)
        p_v2, ch_v2 = two_stage_nested(feats, folds, VOL_FEATURES, DIR_FEATURES)
        p_vr = np.vstack([vol_rule(s, price, h) for s in ev_folds])
        checks.append(f"H={h}: Brier v1 {evaluate_v2(y, p_v1, h, clim)['brier']:.4f}, two_stage {evaluate_v2(y, p_v2, h, clim)['brier']:.4f}")

        main = {"two_stage_pc": (p_v2, {"s1": VOL_FEATURES, "s2": DIR_FEATURES, "chosen": ch_v2}),
                "vol_rule_pc": (p_vr, {"feature": f"vol_gap{h}", "cut": 0, "supplementary": True}),
                "v1_market_pc": (p_v1, {"supplementary": True})}
        for name, (p, params) in main.items():
            rows.append(_row_pc(h, name, params, y, p, clim, "v1_market", p_v1))
        v2 = rows[-3]
        ok = v2["bss"] > 0 and v2["d_macro_f1"] >= 0
        decisions.append(f"H={h}: BSS={v2['bss']:.3f}, macro-F1 two_stage_pc={v2['macro_f1']:.3f} "
                         f"(Δ so với v1 {v2['d_macro_f1']:+.3f}, 95% {v2['d_macro_f1_lo']:+.3f}..{v2['d_macro_f1_hi']:+.3f}) -> "
                         + ("ĐẠT: thay v1 bằng v2 trong live" if ok else "KHÔNG ĐẠT: live giữ v1"))

        ref_dec = prior_corrected(p_v2, clim)
        for name, (a1, a2) in abl.items():
            p, chosen = two_stage_nested(feats, folds, VOL_FEATURES + a1, DIR_FEATURES + a2)
            rows.append(_row_pc(h, f"two_stage_{name}_pc", {"s1_add": a1, "s2_add": a2, "chosen": chosen,
                                                            "news_model": articles["model_id"].iloc[0], "supplementary": True},
                                y, p, clim, "two_stage_market_pc", ref_dec))
    if log:
        log_runs_v2(rows)
    print("\n".join(checks + decisions))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- model cuối để phục vụ (v2)

MODEL_VERSION = "v2"


def final_model_id(horizon: int) -> str:
    return f"twostage-h{horizon}-{LABEL_VERSION}-{MODEL_VERSION}"


def select_final(feats: pd.DataFrame, folds: list[Split]) -> tuple[float, object, dict]:
    """Cùng tiêu chí với two_stage_nested nhưng gộp cả 5 kỳ val (chốt trước: STAGE1_PLAN.md mục 0a)."""
    y = np.concatenate([s.evaluation["label"].to_numpy(dtype=object) for s in folds])
    hv = (y == "high_vol").astype(int)
    l1 = {C: _bin_ll(hv, np.concatenate([stage1(s, feats, VOL_FEATURES, C) for s in folds])) for C in S1_GRID}
    nv = hv == 0
    l2 = {c: _dir_ll(y[nv], np.vstack([stage2(s, feats, DIR_FEATURES, c) for s in folds])[nv]) for c in S2_GRID}
    c1 = min(S1_GRID, key=lambda C: l1[C])
    c2 = min(S2_GRID, key=lambda c: l2[c])
    return c1, c2, {"stage1_log_loss": {str(k): v for k, v in l1.items()}, "stage2_log_loss": {str(k): v for k, v in l2.items()}}


def train_final(horizon: int) -> str:
    import subprocess
    from datetime import datetime, timezone

    from eval.splits import final_split
    from models.regime.artifact import TwoStageModel, logit_params, save_two_stage

    _, feats = _price_feats()
    lab = load_labels(horizon)
    c1, c2, sel = select_final(feats, walk_forward(lab))
    tr = final_split(lab).train
    hv = (tr["label"] == "high_vol").to_numpy().astype(int)
    m1 = _logit(c1).fit(feats.loc[tr["date"], VOL_FEATURES], hv)
    nv = tr[tr["label"] != "high_vol"]
    if c2 == "prior":
        s2 = {"kind": "prior", "dir_classes": DIR_CLASSES,
              "prior": nv["label"].value_counts(normalize=True).reindex(DIR_CLASSES, fill_value=0).tolist()}
        m2 = None
    else:
        y2 = nv["label"].map({c: i for i, c in enumerate(DIR_CLASSES)}).to_numpy()
        m2 = _logit(c2).fit(feats.loc[nv["date"], DIR_FEATURES], y2)
        s2 = {"kind": "logit", "C": c2, "dir_classes": DIR_CLASSES, "features": DIR_FEATURES, **logit_params(m2)}
    pi = tr["label"].value_counts(normalize=True).reindex(CLASSES, fill_value=0)
    params = {"stage1": {"kind": "logit", "C": c1, "features": VOL_FEATURES, **logit_params(m1)}, "stage2": s2,
              "decision": PC_DECISION, "decision_prior": pi.tolist()}
    features = VOL_FEATURES + (DIR_FEATURES if m2 is not None else [])
    meta = {"model_id": final_model_id(horizon), "horizon": horizon, "label_version": LABEL_VERSION, "features": features,
            "selection": {"C1": c1, "stage2": c2, **sel, "rule": "gộp 5 kỳ val, log-loss từng tầng"},
            "seed": SEED, "train_start": tr["date"].min().date(), "train_end": tr["date"].max().date(),
            "train_label_end_max": tr["label_end_date"].max().date(), "n_train": len(tr),
            "train_label_counts": tr["label"].value_counts().to_dict(),
            "git_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    # Kiểm tra trước khi lưu: dự báo numpy từ tham số JSON khớp sklearn trên toàn bộ phiên có feature.
    x = feats[features].dropna(subset=VOL_FEATURES)
    got = TwoStageModel(meta, params).predict_proba(x)
    want = combine(m1.predict_proba(x[VOL_FEATURES])[:, 1],
                   np.tile(s2["prior"], (len(x), 1)) if m2 is None else m2.predict_proba(x[DIR_FEATURES]))
    diff = float(np.abs(got - want).max())
    if diff > 1e-10:
        raise AssertionError(f"tham số JSON không tái tạo được dự báo sklearn (lệch {diff})")
    out = save_two_stage(params, meta)
    print(f"C1={c1}, tầng 2={c2}, π={dict(zip(CLASSES, np.round(pi.to_numpy(), 3)))}, lệch numpy/sklearn {diff:.1e}")
    return str(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ablation", action="store_true", help="ablation tin trên model hai tầng (bước 2)")
    ap.add_argument("--round2", action="store_true", help="vòng hai: quyết định argmax(p / tỷ lệ lớp train)")
    ap.add_argument("--train-final", type=int, nargs="+", metavar="H", help="train và lưu model v2 cho các horizon này")
    ap.add_argument("--enriched", type=Path, help="bảng tin đã gán nhãn (models/news/enrich.py), cần cho --ablation, --round2")
    ap.add_argument("--no-log", action="store_true", help="không ghi eval/runs_v2.csv, eval/runs.csv")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    pd.set_option("display.width", 250, "display.max_columns", 40)
    if args.train_final:
        for h in args.train_final:
            print(f"H={h}: {train_final(h)}")
        raise SystemExit(0)
    if (args.ablation or args.round2) and not args.enriched:
        ap.error("--ablation / --round2 cần --enriched")
    if args.round2:
        df = run_round2(args.enriched, log=not args.no_log)
    elif args.ablation:
        df = run_ablation(args.enriched, log=not args.no_log)
    else:
        df = run_main(log=not args.no_log)
    cols = ["horizon", "model", "ref_model", "macro_f1", "macro_f1_lo", "macro_f1_hi", "brier", "bss", "log_loss",
            "auc_high_vol", "hv_log_loss", "dir_log_loss", "f1_high_vol", "f1_bear",
            "d_macro_f1", "d_macro_f1_lo", "d_macro_f1_hi", "d_brier", "d_brier_lo", "d_brier_hi",
            "d_hv_log_loss", "d_hv_log_loss_lo", "d_hv_log_loss_hi", "d_auc_high_vol", "d_dir_log_loss",
            "d_dir_log_loss_lo", "d_dir_log_loss_hi"]
    print(df.reindex(columns=cols).round(3).to_string(index=False))
