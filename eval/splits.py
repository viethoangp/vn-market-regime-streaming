"""Chia train / val / test cố định cho mọi model regime (docs/PLAN.md mục 2). Không chia ngẫu nhiên.

- Walk-forward, train mở rộng dần: mỗi fold train từ 01/2021 tới trước kỳ val, val là 6 tháng kế tiếp.
  5 kỳ val: 2022H2, 2023H1, 2023H2, 2024H1, 2024H2. Dùng để chọn tham số.
- Final: train toàn bộ 01/2021–12/2024, test từ 02/2025. Chỉ chấm test một lần sau khi đã chốt tham số.
- Purge: bỏ mọi mẫu train/val có label_end_date (ngày của phiên t+H) >= ngày bắt đầu tập kế tiếp.
  label_end_date tính theo phiên giao dịch có trong dữ liệu giá, nên không phụ thuộc số ngày nghỉ lễ.
  Train luôn nằm trước val/test nên không cần embargo phía sau val.
- Test chỉ lấy mẫu có label_end_date <= DATA_LOCK.

Mọi split đều đi qua check_split(); sai là dừng chương trình (dùng raise, không phụ thuộc cờ -O của Python).

Chạy để in bảng: .venv/bin/python -m eval.splits
"""
from dataclasses import dataclass

import pandas as pd

from ingest.config import PROCESSED_DIR

TRAIN_START = pd.Timestamp("2021-01-01")
VAL_STARTS = [pd.Timestamp(d) for d in ("2022-07-01", "2023-01-01", "2023-07-01", "2024-01-01", "2024-07-01")]
TRAINVAL_END = pd.Timestamp("2025-01-01")   # không gồm ngày này
TEST_START = pd.Timestamp("2025-02-01")
REPLAY_START, REPLAY_END = pd.Timestamp("2026-10-01"), pd.Timestamp("2026-11-30")  # nằm trong test
DATA_LOCK = pd.Timestamp("2026-12-14")
SEED = 42
LABELS_PATH = PROCESSED_DIR / "labels" / "regime_vnindex.parquet"


@dataclass(frozen=True)
class Split:
    """Mỗi tập là một DataFrame nhãn (cột date, label, label_end_date, ...), theo thứ tự thời gian."""
    name: str
    train: pd.DataFrame
    evaluation: pd.DataFrame      # val của fold, hoặc test của final
    eval_start: pd.Timestamp
    n_purged: int                 # số mẫu train bị bỏ ở ranh giới


def load_labels(horizon: int) -> pd.DataFrame:
    lab = pd.read_parquet(LABELS_PATH)
    lab = lab[(lab["horizon"] == horizon) & lab["label"].notna()]
    if lab.empty:
        raise ValueError(f"không có nhãn cho horizon={horizon}")
    return lab.sort_values("date").reset_index(drop=True)


def _between(lab: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return lab[(lab["date"] >= start) & (lab["date"] < end)]


def purge(part: pd.DataFrame, next_start: pd.Timestamp) -> pd.DataFrame:
    return part[part["label_end_date"] < next_start]


def check_split(s: Split, next_start: pd.Timestamp | None) -> None:
    """next_start: ngày bắt đầu tập đứng sau tập đánh giá (None với test)."""
    if s.train.empty or s.evaluation.empty:
        raise AssertionError(f"{s.name}: tập rỗng")
    for part in (s.train, s.evaluation):
        if part["date"].duplicated().any() or part["label_end_date"].isna().any():
            raise AssertionError(f"{s.name}: trùng ngày hoặc thiếu label_end_date (mỗi lần chỉ dùng một horizon)")
    if s.evaluation["date"].min() < s.eval_start:
        raise AssertionError(f"{s.name}: tập đánh giá bắt đầu trước {s.eval_start.date()}")
    if s.train["label_end_date"].max() >= s.eval_start:
        raise AssertionError(f"{s.name}: cửa sổ nhãn của train chạm tập đánh giá")
    if next_start is not None and s.evaluation["label_end_date"].max() >= next_start:
        raise AssertionError(f"{s.name}: cửa sổ nhãn của val chạm tập kế tiếp")


def _make(name: str, lab: pd.DataFrame, train_end: pd.Timestamp, evaluation: pd.DataFrame,
          eval_start: pd.Timestamp, next_start: pd.Timestamp | None) -> Split:
    raw = _between(lab, TRAIN_START, train_end)
    train = purge(raw, eval_start)
    s = Split(name, train.reset_index(drop=True), evaluation.reset_index(drop=True), eval_start, len(raw) - len(train))
    check_split(s, next_start)
    return s


def walk_forward(lab: pd.DataFrame) -> list[Split]:
    """Các fold train/val. Val cũng được purge với kỳ val kế tiếp (fold cuối: với test)."""
    out = []
    ends = VAL_STARTS[1:] + [TRAINVAL_END]
    nexts = VAL_STARTS[1:] + [TEST_START]
    for start, end, nxt in zip(VAL_STARTS, ends, nexts):
        name = f"val_{start.year}H{1 if start.month == 1 else 2}"
        out.append(_make(name, lab, start, purge(_between(lab, start, end), nxt), start, nxt))
    return out


def final_split(lab: pd.DataFrame) -> Split:
    test = lab[(lab["date"] >= TEST_START) & (lab["label_end_date"] <= DATA_LOCK)]
    return _make("test", lab, TRAINVAL_END, test, TEST_START, None)


def summary(splits: list[Split]) -> pd.DataFrame:
    rows = []
    for s in splits:
        share = s.evaluation["label"].value_counts()
        rows.append({"split": s.name, "train_from": s.train["date"].min().date(), "train_to": s.train["date"].max().date(),
                     "n_train": len(s.train), "n_purged": s.n_purged, "eval_from": s.evaluation["date"].min().date(),
                     "eval_to": s.evaluation["date"].max().date(), "n_eval": len(s.evaluation),
                     **{c: int(share.get(c, 0)) for c in ("bull", "bear", "sideways", "high_vol")}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for h in (20, 5):
        labels = load_labels(h)
        print(f"H = {h} (4 cột cuối: số mẫu mỗi lớp trong tập đánh giá)")
        print(summary(walk_forward(labels) + [final_split(labels)]).to_string(index=False), "\n")
