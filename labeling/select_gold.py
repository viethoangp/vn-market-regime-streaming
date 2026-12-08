"""Chọn bài cho tập gold v1 (người gán) và ghi ra labeling/gold_pool_v1.csv. Chạy một lần; file đã có thì không ghi đè.

- Nguồn: tin lớp 1 của CafeF và VnExpress, đăng từ START tới END (đủ mọi giai đoạn, kể cả test 2025–2026).
- trial: N_TRIAL bài ngẫu nhiên để gán thử và sửa guideline; không tính vào gold (guideline mục 5).
- gold : N_GOLD bài, chia đều theo tháng; trong mỗi tháng lấy ngẫu nhiên từ cả hai nguồn (giữ tỷ lệ tự nhiên giữa
         các nguồn và các loại tin, kể cả tin không có sự kiện).
- overlap: N_OVERLAP bài gold đầu tiên (theo thứ tự ngẫu nhiên) mà mọi người gán đều gán, để đo độ đồng thuận.
- Loại bài dùng làm ví dụ trong guideline (guideline_examples.txt) và bài thiếu tiêu đề.
- Tập silver (LLM) phải loại mọi bài trong file này.

Chạy: .venv/bin/python -m labeling.select_gold
"""
import argparse

import numpy as np
import pandas as pd

from eval.splits import SEED
from labeling.store import LABELING_DIR, POOL_PATH, load_listing

START, END = "2021-01-01", "2026-11-30"
N_TRIAL, N_GOLD, N_OVERLAP = 30, 300, 50


def excluded() -> set[str]:
    lines = (LABELING_DIR / "guideline_examples.txt").read_text().splitlines()
    return {s.strip() for s in lines if s.strip() and not s.startswith("#")}


def select(df: pd.DataFrame, n_trial: int, n_gold: int, n_overlap: int, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = df.sort_index()                         # kết quả không phụ thuộc thứ tự file
    trial = df.loc[rng.choice(df.index, n_trial, replace=False)]
    rest = df.drop(trial.index)
    month = rest["published_date"].str[:7]
    months = sorted(month.unique())
    base, extra = divmod(n_gold, len(months))
    quota = {m: base for m in months}
    for m in rng.choice(months, extra, replace=False):
        quota[m] += 1
    picks = [rng.choice(rest.index[month == m], q, replace=False) for m, q in quota.items()]
    gold = rest.loc[rng.permutation(np.concatenate(picks))]
    out = pd.concat([trial.assign(set="trial"), gold.assign(set="gold")])
    out["overlap"] = False
    out.loc[gold.index[:n_overlap], "overlap"] = True
    out["order"] = range(len(out))
    return out.rename_axis("url_hash").reset_index()[["order", "url_hash", "set", "overlap", "source", "published_date"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-trial", type=int, default=N_TRIAL)
    ap.add_argument("--n-gold", type=int, default=N_GOLD)
    ap.add_argument("--n-overlap", type=int, default=N_OVERLAP)
    args = ap.parse_args()
    if POOL_PATH.exists():
        raise SystemExit(f"{POOL_PATH} đã có; pool gold phải cố định. Muốn chọn lại thì đổi sang v2.")
    df = load_listing()
    df = df[(df["published_date"] >= START) & (df["published_date"] <= END) & (df["title"].str.strip().str.len() > 0)]
    df = df.drop(excluded() & set(df.index))
    pool = select(df, args.n_trial, args.n_gold, args.n_overlap)
    pool.to_csv(POOL_PATH, index=False)
    print(f"Ghi {len(pool)} bài vào {POOL_PATH} (chọn từ {len(df)} bài)")
    print(pool.groupby(["set", "source"]).size().unstack(fill_value=0))
    print("Gold theo năm:", pool[pool["set"] == "gold"]["published_date"].str[:4].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
