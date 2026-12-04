"""Chỉ số đánh giá regime và log thí nghiệm. Mọi model dùng chung file này để so sánh được với nhau."""
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from features.regime_labels import CLASSES

RUNS_CSV = Path(__file__).resolve().parent / "runs.csv"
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
