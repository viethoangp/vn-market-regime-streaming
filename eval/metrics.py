"""Chỉ số đánh giá regime và log thí nghiệm. Mọi model dùng chung file này để so sánh được với nhau."""
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from features.regime_labels import CLASSES

RUNS_CSV = Path(__file__).resolve().parent / "runs.csv"
RUNS_V2_CSV = Path(__file__).resolve().parent / "runs_v2.csv"   # khung đánh giá 16/12 (STAGE1_PLAN mục 0a)
COLUMNS = ["run_at", "git_commit", "dirty", "label_version", "horizon", "eval_set", "model", "params", "n_eval",
           "macro_f1", "macro_f1_lo", "macro_f1_hi", "balanced_acc", "brier",
           *[f"f1_{c}" for c in CLASSES], *[f"n_{c}" for c in CLASSES]]


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    return f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0)


def block_bootstrap_ci(y: np.ndarray, pred: np.ndarray, block: int, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """Khoảng 95% của macro-F1. Nhãn các phiên liền nhau chồng lấn H phiên nên lấy mẫu lại theo khối, không theo từng phiên."""
    rng = np.random.default_rng(seed)
    n = len(y)
    k = int(np.ceil(n / block))
    out = []
    for _ in range(n_boot):
        start = rng.integers(0, n - block + 1, k)
        idx = (start[:, None] + np.arange(block)).ravel()[:n]
        out.append(macro_f1(y[idx], pred[idx]))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi)


def evaluate(y: np.ndarray, proba: np.ndarray, horizon: int) -> dict:
    """proba: (n, 4) theo thứ tự CLASSES."""
    y = np.asarray(y, dtype=object)
    if not np.allclose(proba.sum(axis=1), 1, atol=1e-6):
        raise ValueError("xác suất mỗi dòng phải có tổng bằng 1")
    pred = np.array(CLASSES, dtype=object)[proba.argmax(axis=1)]
    onehot = (y[:, None] == np.array(CLASSES, dtype=object)).astype(float)
    per_class = f1_score(y, pred, labels=CLASSES, average=None, zero_division=0)
    lo, hi = block_bootstrap_ci(y, pred, block=2 * horizon)
    return {"n_eval": len(y), "macro_f1": macro_f1(y, pred), "macro_f1_lo": lo, "macro_f1_hi": hi,
            "balanced_acc": balanced_accuracy_score(y, pred), "brier": float(((proba - onehot) ** 2).sum(axis=1).mean()),
            **{f"f1_{c}": v for c, v in zip(CLASSES, per_class)}, **{f"n_{c}": int((y == c).sum()) for c in CLASSES}}


def log_runs(rows: list[dict]) -> pd.DataFrame:
    """Ghi thêm vào eval/runs.csv (không sửa dòng cũ)."""
    root = RUNS_CSV.parent.parent

    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, check=True).stdout.strip()

    meta = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "*.py"))}
    df = pd.DataFrame([{**meta, **r} for r in rows])[COLUMNS]
    df.round(4).to_csv(RUNS_CSV, mode="a", header=not RUNS_CSV.exists(), index=False)
    return df


# ---------------------------------------------------------------- khung đánh giá 16/12 (STAGE1_PLAN.md mục 0a)
# Thêm chỉ số xác suất và so sánh ghép cặp. Không đổi các hàm ở trên (eval/runs.csv giữ nguyên cột).

EPS = 1e-6          # chặn xác suất khi tính log-loss (baseline one-hot như last_label sẽ có log-loss rất lớn)
HV = CLASSES.index("high_vol")
DIR = [CLASSES.index(c) for c in ("bull", "bear", "sideways")]
DELTA_KEYS = ["macro_f1", "brier", "log_loss", "hv_log_loss", "auc_high_vol", "dir_log_loss"]
COLUMNS_V2 = (["run_at", "git_commit", "dirty", "label_version", "horizon", "eval_set", "model", "params", "n_eval",
               "macro_f1", "macro_f1_lo", "macro_f1_hi", "balanced_acc", "brier", "log_loss", "bss", "auc_high_vol",
               "hv_log_loss", "dir_log_loss", *[f"f1_{c}" for c in CLASSES], *[f"n_{c}" for c in CLASSES], "ref_model"]
              + [f"d_{k}{s}" for k in DELTA_KEYS for s in ("", "_lo", "_hi")])


def onehot(y: np.ndarray) -> np.ndarray:
    return (np.asarray(y, dtype=object)[:, None] == np.array(CLASSES, dtype=object)).astype(float)


def prob_scores(y: np.ndarray, proba: np.ndarray) -> dict:
    """Chỉ số xác suất của dự báo 4 lớp.

    - brier, log_loss: trên 4 lớp
    - hv_log_loss, auc_high_vol: bài toán nhị phân high_vol / không (chỉ dùng cột P(high_vol))
    - dir_log_loss: chỉ trên mẫu không phải high_vol, xác suất 3 lớp còn lại chuẩn hóa lại (phần "hướng giá")
    So được giữa mọi model 4 lớp, kể cả model hai tầng.
    """
    y = np.asarray(y, dtype=object)
    oh = onehot(y)
    p = np.clip(proba, EPS, 1)
    out = {"brier": float(((proba - oh) ** 2).sum(axis=1).mean()),
           "log_loss": float(-np.log((p * oh).sum(axis=1)).mean())}
    is_hv = oh[:, HV]
    phv = np.clip(proba[:, HV], EPS, 1 - EPS)
    out["hv_log_loss"] = float(-(is_hv * np.log(phv) + (1 - is_hv) * np.log(1 - phv)).mean())
    out["auc_high_vol"] = float(roc_auc_score(is_hv, proba[:, HV])) if 0 < is_hv.sum() < len(y) else float("nan")
    nv = is_hv == 0
    q = proba[nv][:, DIR]
    q = np.clip(q / np.clip(q.sum(axis=1, keepdims=True), EPS, None), EPS, 1)
    out["dir_log_loss"] = float(-np.log((q * oh[nv][:, DIR]).sum(axis=1)).mean()) if nv.any() else float("nan")
    return out


def evaluate_v2(y: np.ndarray, proba: np.ndarray, horizon: int, clim: np.ndarray) -> dict:
    """evaluate() + chỉ số xác suất + BSS so với climatology (clim: xác suất theo tỷ lệ lớp của train, cùng kích thước)."""
    out = {**evaluate(y, proba, horizon), **prob_scores(y, proba)}
    out["bss"] = 1 - out["brier"] / prob_scores(y, clim)["brier"]
    return out


def _all_scores(y: np.ndarray, proba: np.ndarray) -> dict:
    pred = np.array(CLASSES, dtype=object)[proba.argmax(axis=1)]
    return {"macro_f1": macro_f1(y, pred), **prob_scores(y, proba)}


def block_indices(n: int, block: int, n_boot: int = 1000, seed: int = 42) -> list[np.ndarray]:
    """Cùng cách lấy mẫu khối như block_bootstrap_ci; dùng chung cho hai model để so ghép cặp."""
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n / block))
    out = []
    for _ in range(n_boot):
        start = rng.integers(0, n - block + 1, k)
        out.append((start[:, None] + np.arange(block)).ravel()[:n])
    return out


def paired_delta(y: np.ndarray, proba: np.ndarray, ref: np.ndarray, block: int, n_boot: int = 1000,
                 seed: int = 42) -> dict:
    """Hiệu số (model - ref) của từng chỉ số, kèm khoảng 95% bằng block bootstrap ghép cặp (cùng chỉ số mẫu cho hai model).

    macro_f1, auc_high_vol: dương là tốt hơn. brier, các log-loss: âm là tốt hơn.
    """
    y = np.asarray(y, dtype=object)
    a, b = _all_scores(y, proba), _all_scores(y, ref)
    out = {f"d_{k}": a[k] - b[k] for k in DELTA_KEYS}
    boot = {k: [] for k in DELTA_KEYS}
    for idx in block_indices(len(y), block, n_boot, seed):
        a, b = _all_scores(y[idx], proba[idx]), _all_scores(y[idx], ref[idx])
        for k in DELTA_KEYS:
            boot[k].append(a[k] - b[k])
    for k in DELTA_KEYS:
        v = np.array(boot[k], dtype=float)
        v = v[~np.isnan(v)]
        out[f"d_{k}_lo"], out[f"d_{k}_hi"] = (np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan))
    return out


def log_runs_v2(rows: list[dict]) -> pd.DataFrame:
    """Ghi thêm vào eval/runs_v2.csv (không sửa dòng cũ). Cột thiếu để trống."""
    root = RUNS_V2_CSV.parent.parent

    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, check=True).stdout.strip()

    meta = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "*.py"))}
    df = pd.DataFrame([{**meta, **r} for r in rows]).reindex(columns=COLUMNS_V2)
    df.round(4).to_csv(RUNS_V2_CSV, mode="a", header=not RUNS_V2_CSV.exists(), index=False)
    return df
