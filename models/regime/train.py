"""Train model regime LightGBM dùng để phục vụ (FastAPI) và chấm test sau này.

- Cấu hình: cấu hình có macro-F1 gộp cao nhất trên 5 kỳ val (eval/runs.csv, chạy ngày 04/12/2026). Ghi cứng ở SELECTED
  để train lại ra đúng model, không phụ thuộc runs.csv về sau.
- Dữ liệu train: toàn bộ nhãn từ 2021 tới trước TRAINVAL_END, đã purge với tập test (eval.splits.final_split).
  Model không thấy phiên nào của tập test, nên dự báo của nó trên test/replay/live đều là ngoài mẫu.
- Mỗi model ghi ra thư mục riêng và không ghi đè (models/regime/artifact.py).

Chạy: .venv/bin/python -m models.regime.train [--horizon 20 5]
"""
import argparse
import subprocess
from datetime import datetime, timezone

from eval.splits import SEED, final_split, load_labels
from features.market import FEATURES, load_market_features
from features.regime_labels import LABEL_VERSION
from models.regime.artifact import MODEL_DIR, save_model
from models.regime.baselines import Y, make_lightgbm

MODEL_VERSION = "v1"
SELECTED = {  # horizon -> (tham số, macro-F1 val gộp lúc chọn)
    20: ({"n_estimators": 100, "num_leaves": 4, "min_child_samples": 20}, 0.2941),
    5: ({"n_estimators": 100, "num_leaves": 8, "min_child_samples": 20}, 0.3857),
}


def model_id(horizon: int) -> str:
    return f"lgbm-h{horizon}-{LABEL_VERSION}-{MODEL_VERSION}"


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def train(horizon: int) -> str:
    feats = load_market_features()
    split = final_split(load_labels(horizon))
    tr = split.train
    x, y = feats.loc[tr["date"], FEATURES], tr["label"].map(Y).to_numpy()
    params, val_f1 = SELECTED[horizon]
    clf = make_lightgbm(**params).fit(x, y)
    meta = {
        "model_id": model_id(horizon), "model_type": "lightgbm", "horizon": horizon, "label_version": LABEL_VERSION,
        "features": FEATURES, "params": params, "seed": SEED, "val_pooled_macro_f1": val_f1,
        "train_start": tr["date"].min().date(), "train_end": tr["date"].max().date(),
        "train_label_end_max": tr["label_end_date"].max().date(), "n_train": len(tr), "n_purged": split.n_purged,
        "train_label_counts": tr["label"].value_counts().to_dict(),
        "git_commit": _git_commit(), "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return str(save_model(clf, meta))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--horizon", type=int, nargs="+", default=[20, 5], choices=sorted(SELECTED))
    args = ap.parse_args()
    for h in args.horizon:
        print(f"H={h}: {train(h)}")
    print(f"Thư mục model: {MODEL_DIR}")


if __name__ == "__main__":
    main()
