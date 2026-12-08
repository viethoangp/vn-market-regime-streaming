"""Parity test: feature giá do job Spark tính (qua Kafka) phải trùng với offline (features.market.load_market_features).

Đọc toàn bộ <prefix>market.features, mỗi ngày lấy bản ghi cuối (job có thể ghi lại một batch sau sự cố), so từng feature:
- cùng chỗ trống (NaN) và chênh lệch tuyệt đối <= ATOL ở chỗ có giá trị
- đủ mọi phiên offline trong khoảng ngày của lần replay
Ghi kết quả vào eval/parity_market_features.json. Mã thoát 1 nếu không khớp.

Chạy sau ingest.replay + scripts/run_market_features.sh:
    .venv/bin/python scripts/parity_market_features.py --prefix replay.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from confluent_kafka import Consumer, TopicPartition

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from features.market import FEATURES, load_market_features  # noqa: E402

BOOTSTRAP = "localhost:9094"
ATOL = 1e-9
OUT = ROOT / "eval" / "parity_market_features.json"


def read_topic(topic: str) -> list[dict]:
    """Đọc từ đầu tới hết các partition (theo high watermark lúc bắt đầu)."""
    c = Consumer({"bootstrap.servers": BOOTSTRAP, "group.id": f"parity-{time.time_ns()}", "enable.auto.commit": False})
    parts = c.list_topics(topic, timeout=10).topics[topic].partitions
    ends = {p: c.get_watermark_offsets(TopicPartition(topic, p), timeout=10)[1] for p in parts}
    c.assign([TopicPartition(topic, p, 0) for p in parts])
    out, done = [], {p for p, e in ends.items() if e == 0}
    deadline = time.time() + 60
    while len(done) < len(parts) and time.time() < deadline:
        m = c.poll(1.0)
        if m is None or m.error():
            continue
        out.append(json.loads(m.value()))
        if m.offset() + 1 >= ends[m.partition()]:
            done.add(m.partition())
    c.close()
    return out


def compare(stream: pd.DataFrame, offline: pd.DataFrame) -> dict:
    off = offline.loc[stream.index.min():stream.index.max()]
    missing = sorted(set(off.index.strftime("%Y-%m-%d")) - set(stream.index.strftime("%Y-%m-%d")))
    extra = sorted(set(stream.index.strftime("%Y-%m-%d")) - set(off.index.strftime("%Y-%m-%d")))
    common = stream.index.intersection(off.index)
    a, b = stream.loc[common, FEATURES].to_numpy(float), off.loc[common, FEATURES].to_numpy(float)
    nan_mismatch = int((np.isnan(a) != np.isnan(b)).sum())
    both = ~np.isnan(a) & ~np.isnan(b)
    diff = np.abs(a - b)[both]
    worst = {}
    if diff.size:
        d = pd.DataFrame(np.where(both, np.abs(a - b), 0), index=common, columns=FEATURES)
        worst = {"feature": d.max().idxmax(), "date": str(d[d.max().idxmax()].idxmax().date())}
    return {"n_dates": len(common), "first": str(common.min().date()), "last": str(common.max().date()),
            "missing_dates": missing, "extra_dates": extra, "nan_mismatch": nan_mismatch,
            "max_abs_diff": float(diff.max()) if diff.size else 0.0, "worst": worst, "atol": ATOL,
            "ok": bool(not missing and not extra and nan_mismatch == 0 and (not diff.size or diff.max() <= ATOL))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prefix", default="replay.")
    args = ap.parse_args()
    recs = read_topic(f"{args.prefix}market.features")
    if not recs:
        raise SystemExit("topic feature trống: chạy replay và job Spark trước")
    df = pd.DataFrame([{"date": r["date"], **r["features"]} for r in recs])
    n_dup = int(df["date"].duplicated().sum())
    stream = df.drop_duplicates("date", keep="last").assign(date=lambda x: pd.to_datetime(x["date"])).set_index("date").sort_index()
    res = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "topic": f"{args.prefix}market.features",
           "n_records": len(recs), "n_duplicate_dates": n_dup, "feature_version": recs[-1].get("feature_version"),
           **compare(stream, load_market_features())}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
