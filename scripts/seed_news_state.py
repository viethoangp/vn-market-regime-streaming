"""Nạp sẵn lịch sử cho streaming/news_features_job.py trước một lần chạy mới (live hoặc replay).

Feature tin của phiên d nhìn NEWS_WINDOW (60) phiên trước. Job streaming bắt đầu từ trạng thái trống thì các phiên đầu
thiếu lịch sử, khác với feature lúc train (tính trên toàn bộ tin). Script này ghi trạng thái ban đầu của job:
- tin: bảng tin đã gán nhãn offline (data/processed/news/enriched__<model>.parquet) của NEWS_WINDOW + 10 phiên tới hết
  --until; giống cách job feature giá nạp phiên warmup;
- lịch phiên: các phiên có feature giá tới hết --until, đánh dấu đã xong (job không tính lại, chỉ dùng làm lịch sử).
Phiên sau --until do job tính như bình thường. Tin streaming trùng url_hash với tin nạp sẵn thì giữ bản nạp sẵn (job
khử trùng giữ bản đầu tiên).
Lệch nhỏ đã biết: bảng offline gán sentiment bằng PyTorch GPU, job streaming bằng ONNX CPU (lệch tối đa khoảng 7e-6).

Không ghi đè: thư mục trạng thái đã có thì dừng (đổi --name nếu muốn chạy lại từ đầu).

Chạy (Docker đang chạy; ghi vào volume /spark-data qua container spark-master):
    .venv/bin/python scripts/seed_news_state.py --name live-full --until 2026-12-15
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from features.events import NEWS_WINDOW  # noqa: E402
from features.market import load_market_features  # noqa: E402
from ingest.config import PROCESSED_DIR  # noqa: E402
from streaming.common import NEWS_ART_COLS, NEWS_KEEP  # noqa: E402

CONTAINER = "se363-spark-master-1"
KEEP = NEWS_KEEP                   # như streaming.common.trim_state


def build_state(enriched: pd.DataFrame, sessions: pd.DatetimeIndex, until: str) -> tuple[pd.DataFrame, dict]:
    cal = [d.date().isoformat() for d in sessions if d <= pd.Timestamp(until)][-KEEP:]
    if not cal or cal[-1] != until:
        raise ValueError(f"{until} không phải phiên có feature giá (phiên gần nhất: {cal[-1] if cal else None})")
    arts = enriched[(enriched["published_date"] >= cal[0]) & (enriched["published_date"] <= until)]
    arts = arts.reindex(columns=NEWS_ART_COLS).astype(object)
    arts["event_conf"] = arts["event_conf"].astype(float)
    arts["mkt_sent"] = arts["mkt_sent"].astype(float)
    arts["is_market"] = arts["is_market"].astype(bool)
    arts["ticker_sents"] = [[{"ticker": x["ticker"], "sent": float(x["sent"])} for x in ts] if ts is not None else []
                            for ts in arts["ticker_sents"]]
    meta = {"calendar": cal, "pending": {}, "done": cal[-NEWS_WINDOW:], "marks": {},
            "seeded": {"until": until, "n_articles": int(len(arts)), "model_id": str(enriched["model_id"].iloc[0])}}
    return arts.reset_index(drop=True), meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True, help="tên lần chạy (--name của news_features_job)")
    ap.add_argument("--until", required=True, help="phiên cuối cùng nạp sẵn (YYYY-MM-DD); job tính từ phiên sau")
    ap.add_argument("--enriched", type=Path, default=PROCESSED_DIR / "news" / "enriched__news-v1.parquet")
    args = ap.parse_args()

    target = f"/spark-data/state/news-{args.name}"
    if subprocess.run(["docker", "exec", CONTAINER, "test", "-e", target]).returncode == 0:
        sys.exit(f"{target} đã có, không ghi đè; dùng --name khác")
    enriched = pd.read_parquet(args.enriched)
    arts, meta = build_state(enriched, load_market_features().index, args.until)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / f"news-{args.name}"
        d.mkdir()
        arts.to_parquet(d / "articles.parquet", index=False)
        (d / "meta.json").write_text(json.dumps(meta))
        subprocess.run(["docker", "exec", CONTAINER, "mkdir", "-p", "/spark-data/state"], check=True)
        subprocess.run(["docker", "cp", str(d), f"{CONTAINER}:{target}"], check=True)
    print(f"{target}: {len(arts)} tin, lịch {meta['calendar'][0]} → {meta['calendar'][-1]} ({len(meta['calendar'])} phiên)")


if __name__ == "__main__":
    main()
