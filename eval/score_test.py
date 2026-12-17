"""Chấm tập test (02/2025 -> nhãn kết thúc trước ngày khóa 14/12/2026) MỘT LẦN cho các model regime. Đặc tả chốt trước:
docs/STAGE1_PLAN.md mục 0b.

Model (H = 5 và H = 20; mọi model chỉ train trên 2021–2024, đã purge với tập test, eval.splits.final_split):
- v1        : model đang phục vụ lgbm-h*-regime-v1-v1 (LightGBM 24 feature giá), nạp đúng file đã lưu.
- full4     : model đủ 4 nguồn lgbm-h*-regime-v1-full-v1 (giá + feature tin news-v1), nạp đúng file đã lưu.
- two_stage : model hai tầng, chọn C tầng 1 / ứng viên tầng 2 bằng select_final (gộp 5 kỳ val), fit trên train cuối,
              nhãn = argmax. Không chấm two_stage_pc (vòng hai không hợp lệ, STAGE1_PLAN.md mục 0a).
- baseline  : climatology (tỷ lệ lớp train), random_prior (500 lần), last_label, vol_rule.
Chỉ số: eval.metrics.evaluate_v2 (macro-F1 + khoảng 95% block bootstrap khối 2H, balanced acc, Brier, log-loss, BSS so với
climatology, AUC high_vol, F1 từng lớp) và hiệu số ghép cặp so với v1 (paired_delta, khối 2H, 1.000 lần, seed 42).
Log: eval/runs_v2.csv (eval_set = "test") và eval/runs.csv (cột cũ).

Chạy:
  .venv/bin/python -m eval.score_test --dry-run      # chạy thử trên kỳ val 2024H2 (v1/full4 đã thấy kỳ này: chỉ kiểm code)
  .venv/bin/python -m eval.score_test                # chấm test, một lần; đã có dòng test trong log thì dừng
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from eval.metrics import RUNS_V2_CSV, evaluate, evaluate_v2, log_runs, log_runs_v2, macro_f1, paired_delta
from eval.splits import DATA_LOCK, SEED, TEST_START, Split, final_split, load_labels, walk_forward
from features.regime_labels import CLASSES, LABEL_VERSION
from models.regime.artifact import MODEL_DIR, load_model
from models.regime.baselines import last_label
from models.regime.two_stage import (DIR_FEATURES, VOL_FEATURES, _price_feats, combine, select_final, stage1, stage2,
                                     vol_rule)

EVAL_SET = "test"
ENRICHED = Path("data/processed/news/enriched__news-v1.parquet")
SAVED = {"v1": "lgbm-h{h}-regime-v1-v1", "full4": "lgbm-h{h}-regime-v1-full-v1"}


def climatology(s: Split) -> np.ndarray:
    p = s.train["label"].value_counts(normalize=True).reindex(CLASSES, fill_value=0).to_numpy()
    return np.tile(p, (len(s.evaluation), 1))


def random_prior(s: Split, n: int = 500, seed: int = SEED) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    y = s.evaluation["label"].to_numpy(dtype=object)
    p = s.train["label"].value_counts(normalize=True).reindex(CLASSES, fill_value=0).to_numpy()
    scores = [macro_f1(y, rng.choice(CLASSES, size=len(y), p=p)) for _ in range(n)]
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(np.mean(scores)), float(lo), float(hi)


def saved_model(name: str, h: int, s: Split, feats: pd.DataFrame, check_test: bool):
    m = load_model(MODEL_DIR / SAVED[name].format(h=h))
    if check_test and pd.Timestamp(m.meta["train_label_end_max"]) >= TEST_START:
        raise AssertionError(f"{m.model_id}: nhãn train chạm tập test")
    x = feats.loc[s.evaluation["date"], m.features]
    return m.predict_proba(x), m.model_id


def two_stage_final(h: int, s: Split, feats: pd.DataFrame, lab: pd.DataFrame) -> tuple[np.ndarray, dict]:
    c1, c2, _ = select_final(feats, walk_forward(lab))
    p = combine(stage1(s, feats, VOL_FEATURES, c1), stage2(s, feats, DIR_FEATURES, c2))
    return p, {"C1": c1, "stage2": c2, "selection": "select_final, gộp 5 kỳ val"}


def score(h: int, s: Split, price: pd.DataFrame, full: pd.DataFrame, lab: pd.DataFrame, check_test: bool,
          eval_set: str) -> list[dict]:
    y = s.evaluation["label"].to_numpy(dtype=object)
    clim = climatology(s)
    probs, params = {}, {}
    probs["v1"], mid = saved_model("v1", h, s, price, check_test)
    params["v1"] = {"model_id": mid}
    probs["full4"], mid = saved_model("full4", h, s, full, check_test)
    params["full4"] = {"model_id": mid}
    probs["two_stage"], params["two_stage"] = two_stage_final(h, s, price, lab)
    probs["climatology"], params["climatology"] = clim, {}
    probs["last_label"], params["last_label"] = last_label(s, price, lab, h), {}
    probs["vol_rule"], params["vol_rule"] = vol_rule(s, price, h), {}
    rows = []
    for name, p in probs.items():
        r = {"label_version": LABEL_VERSION, "horizon": h, "eval_set": eval_set, "model": name,
             "params": json.dumps(params[name], ensure_ascii=False, default=str), **evaluate_v2(y, p, h, clim)}
        if name != "v1":
            r.update({"ref_model": "v1", **paired_delta(y, p, probs["v1"], block=2 * h)})
        rows.append(r)
    mean, lo, hi = random_prior(s)
    rows.append({"label_version": LABEL_VERSION, "horizon": h, "eval_set": eval_set, "model": "random_prior",
                 "params": json.dumps({"n": 500, "seed": SEED}), "n_eval": len(y), "macro_f1": mean,
                 "macro_f1_lo": lo, "macro_f1_hi": hi})
    return rows


def already_scored() -> bool:
    if not RUNS_V2_CSV.exists():
        return False
    return bool((pd.read_csv(RUNS_V2_CSV, usecols=["eval_set"])["eval_set"] == EVAL_SET).any())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="chạy trên kỳ val 2024H2, không ghi log, không đụng test")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    if not args.dry_run and already_scored():
        raise SystemExit(f"{RUNS_V2_CSV} đã có kết quả test; tập test chỉ chấm một lần.")
    from models.regime.train_full import full_features
    _, price = _price_feats()
    full, _ = full_features(ENRICHED)
    rows = []
    for h in (5, 20):
        lab = load_labels(h)
        if args.dry_run:
            s = walk_forward(lab)[-1]
        else:
            s = final_split(lab)
            if s.evaluation["label_end_date"].max() > DATA_LOCK or s.evaluation["date"].min() < TEST_START:
                raise AssertionError("tập test vượt ranh giới")
        print(f"H={h}: {s.name}, {len(s.evaluation)} phiên chấm "
              f"({s.evaluation['date'].min().date()} -> {s.evaluation['date'].max().date()}), train {len(s.train)}")
        rows += score(h, s, price, full, lab, check_test=not args.dry_run,
                      eval_set="dryrun_val2024H2" if args.dry_run else EVAL_SET)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    cols = ["horizon", "model", "n_eval", "macro_f1", "macro_f1_lo", "macro_f1_hi", "balanced_acc", "brier", "bss",
            "auc_high_vol", "d_macro_f1", "d_macro_f1_lo", "d_macro_f1_hi", "d_brier", "d_brier_lo", "d_brier_hi",
            *[f"f1_{c}" for c in CLASSES]]
    print(df.reindex(columns=cols).round(3).to_string(index=False))
    if not args.dry_run:
        log_runs_v2(rows)
        log_runs([r for r in rows if "brier" in r])
        print(f"→ {RUNS_V2_CSV}")


if __name__ == "__main__":
    main()
