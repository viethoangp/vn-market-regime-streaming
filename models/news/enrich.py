"""Gán nhãn tin bằng model ONNX (event, sentiment) + linker từ điển (mã): đầu vào cho features/events.py.

Cùng một hàm enrich() dùng cho offline (toàn bộ lớp 1) và job Spark news-enrich (từng micro-batch), để hai bên khớp nhau.

Mỗi bài:
- event: lớp có xác suất cao nhất trong 16 lớp; group: nhóm A/B/C/none của lớp đó; event_conf: xác suất đó.
- mkt_sent: sentiment của cặp ("thị trường chứng khoán", bài) = P(dương) - P(âm).
- ticker_sents: với mỗi mã VN100 linker tìm thấy trong tiêu đề + sapo (bỏ lần nhắc chỉ với vai trò nguồn nhận định),
  sentiment của cặp (mã + tên công ty, bài).

Hai backend cùng giao diện:
- OnnxScorer: model.onnx fp32 trên CPU (onnxruntime). Đây là bản chạy embedded trong Spark. Bản int8 lệch nhãn quá
  nhiều (khớp event 80%, sentiment 85% so với fp32; xem onnx_check.json) nên mặc định không dùng.
- TorchScorer: cùng trọng số, PyTorch fp32 trên GPU; chỉ để chạy offline toàn bộ kho tin cho nhanh (CPU khoảng 40 ms
  mỗi mẫu, khoảng 5 giờ cho 200 nghìn bài). ONNX fp32 và PyTorch fp32 lệch logits tối đa khoảng 2e-5, nhãn trùng 100%.

Chạy offline toàn bộ lớp 1:
    .venv/bin/python -m models.news.enrich --model-id news-v1 --torch-cuda
→ data/processed/news/enriched__<model_id>.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from features.entities import default_linker
from features.events import market_flag
from ingest.config import PROCESSED_DIR
from models.news.data import MARKET_TEXT, article_text, event_groups, segment, target_text

OUT_DIR = PROCESSED_DIR / "news"
MAX_LEN = 160


class OnnxScorer:
    def __init__(self, model_dir: Path, quantized: bool = False, threads: int | None = None):
        import onnxruntime as ort
        from transformers import AutoTokenizer
        self.meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        self.model_id = self.meta["model_id"] + (".int8" if quantized else "")
        self.tok = AutoTokenizer.from_pretrained(model_dir / "tokenizer")
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        path = model_dir / ("model.int8.onnx" if quantized else "model.onnx")
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.event_classes = self.meta["event_classes"]
        self.sent_classes = self.meta["sent_classes"]
        self.groups = event_groups()

    def _logits(self, enc: dict, k: int) -> np.ndarray:
        return self.sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64),
                                    "attention_mask": enc["attention_mask"].astype(np.int64)})[k]

    def _run(self, texts: list[str], pairs: list[str] | None, k: int, batch: int = 64) -> np.ndarray:
        out = []
        order = np.argsort([len(t) for t in texts])          # gom bài cùng độ dài để padding ít
        for i in range(0, len(texts), batch):
            idx = order[i:i + batch]
            t = [texts[j] for j in idx]
            if pairs is None:
                enc = self.tok(t, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="np")
            else:
                enc = self.tok([pairs[j] for j in idx], t, truncation="only_second", max_length=MAX_LEN,
                               padding=True, return_tensors="np")
            logits = self._logits(enc, k)
            e = np.exp(logits - logits.max(1, keepdims=True))
            out.append((idx, e / e.sum(1, keepdims=True)))
        res = np.zeros((len(texts), len(self.event_classes) if k == 0 else len(self.sent_classes)), dtype=np.float32)
        for idx, p in out:
            res[idx] = p
        return res

    def event_probs(self, texts: list[str]) -> np.ndarray:
        return self._run(texts, None, 0) if texts else np.zeros((0, len(self.event_classes)))

    def sent_scores(self, texts: list[str], targets: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0)
        p = self._run(texts, targets, 1)
        return p[:, self.sent_classes.index("pos")] - p[:, self.sent_classes.index("neg")]


class TorchScorer(OnnxScorer):
    """Cùng giao diện với OnnxScorer, chạy PyTorch fp32 (GPU nếu có). Chỉ dùng offline."""

    def __init__(self, model_dir: Path, device: str = "cuda"):
        import torch
        from models.news.export_onnx import load_torch
        self.torch = torch
        self.model, self.tok, self.meta = load_torch(model_dir)
        self.device = device
        self.model.to(device)
        self.model_id = self.meta["model_id"]
        self.event_classes = self.meta["event_classes"]
        self.sent_classes = self.meta["sent_classes"]
        self.groups = event_groups()

    def _logits(self, enc: dict, k: int) -> np.ndarray:
        t = self.torch
        with t.no_grad():
            out = self.model(t.from_numpy(enc["input_ids"].astype(np.int64)).to(self.device),
                             t.from_numpy(enc["attention_mask"].astype(np.int64)).to(self.device))
        return out[k].float().cpu().numpy()


_CACHE: dict = {}


def cached_scorer(model_dir: Path, threads: int | None = None) -> tuple[OnnxScorer, object]:
    """(OnnxScorer, linker) nạp một lần cho mỗi tiến trình. Job Spark gọi hàm này trong mapInPandas: Python worker của
    executor được dùng lại giữa các task (spark.python.worker.reuse), nên model khoảng 2 GB RAM chỉ nạp một lần."""
    key = (str(model_dir), threads)
    if key not in _CACHE:
        _CACHE[key] = (OnnxScorer(Path(model_dir), threads=threads), default_linker())
    return _CACHE[key]


def enrich(articles: pd.DataFrame, scorer: OnnxScorer, linker=None) -> pd.DataFrame:
    """articles: cột url_hash, title, sapo (+ các cột khác giữ nguyên). -> thêm event, group, event_conf, mkt_sent,
    ticker_sents, is_market, model_id."""
    linker = linker or default_linker()
    df = articles.copy()
    raw = [article_text(t, s) for t, s in zip(df["title"].fillna(""), df["sapo"].fillna(""))]
    seg = [segment(x) for x in raw]
    probs = scorer.event_probs(seg)
    best = probs.argmax(1) if len(seg) else np.zeros(0, dtype=int)
    df["event"] = [scorer.event_classes[i] for i in best]
    df["group"] = [scorer.groups[e] for e in df["event"]]
    df["event_conf"] = probs[np.arange(len(best)), best] if len(seg) else []
    df["mkt_sent"] = scorer.sent_scores(seg, [segment(MARKET_TEXT)] * len(seg))
    pair_row, pair_tick, pair_text, pair_tgt = [], [], [], []
    for i, text in enumerate(raw):
        for t in linker.tickers(text):
            pair_row.append(i)
            pair_tick.append(t)
            pair_text.append(seg[i])
            pair_tgt.append(segment(target_text(t, "ticker")))
    s = scorer.sent_scores(pair_text, pair_tgt)
    ticks: list[list[dict]] = [[] for _ in range(len(df))]
    for i, t, v in zip(pair_row, pair_tick, s):
        ticks[i].append({"ticker": t, "sent": float(v)})
    df["ticker_sents"] = ticks
    df["is_market"] = [market_flag(t, s) for t, s in zip(df["title"].fillna(""), df["sapo"].fillna(""))]
    df["model_id"] = scorer.model_id
    return df


def run(model_id: str, quantized: bool, torch_cuda: bool, chunk: int = 5000) -> Path:
    from labeling.store import load_listing
    from models.news.distill import MODEL_DIR
    scorer = (TorchScorer(MODEL_DIR / model_id) if torch_cuda
              else OnnxScorer(MODEL_DIR / model_id, quantized=quantized, threads=os.cpu_count()))
    listing = load_listing().reset_index()
    listing = listing[listing["title"].fillna("").str.strip().str.len() > 0]
    # load_listing không có time_precision: bài có giờ đăng là "minute", còn lại "day" (đúng như lớp 1 ghi)
    listing["time_precision"] = np.where(listing["published_at"].notna(), "minute", "day")
    cols = ["url_hash", "source", "published_at", "published_date", "time_precision"]
    out = OUT_DIR / f"enriched__{scorer.model_id}.parquet"
    # mỗi đoạn xong ghi ra một file riêng: dừng giữa chừng (máy sleep, GPU treo) thì chạy lại sẽ bỏ qua bài đã có
    parts_dir = OUT_DIR / f"enriched__{scorer.model_id}.parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    done_hashes = set()
    for f in sorted(parts_dir.glob("part-*.parquet")):
        done_hashes |= set(pd.read_parquet(f, columns=["url_hash"])["url_hash"])
    todo = listing[~listing["url_hash"].isin(done_hashes)]
    print(f"{len(done_hashes)} bài đã có, còn {len(todo)} bài", flush=True)
    t0, n_parts = time.time(), len(list(parts_dir.glob("part-*.parquet")))
    linker = default_linker()
    for i in range(0, len(todo), chunk):
        part = enrich(todo.iloc[i:i + chunk], scorer, linker)
        part = part[cols + ["event", "group", "event_conf", "mkt_sent", "ticker_sents", "is_market", "model_id"]]
        tmp = parts_dir / f".part-{n_parts:05d}.parquet.tmp"
        part.to_parquet(tmp, index=False)
        tmp.rename(parts_dir / f"part-{n_parts:05d}.parquet")
        n_parts += 1
        done = min(i + chunk, len(todo))
        el = time.time() - t0
        print(f"  {done}/{len(todo)} bài, {el / 60:.1f} phút, còn khoảng {(len(todo) - done) * el / done / 60:.0f} phút",
              flush=True)
    df = pd.concat([pd.read_parquet(f) for f in sorted(parts_dir.glob("part-*.parquet"))], ignore_index=True)
    df = df.drop_duplicates("url_hash", keep="first")
    # is_market chỉ dựa vào từ khóa trong văn bản (không cần model): tính lại cho mọi bài, kể cả phần chạy trước khi có cột
    flags = pd.Series([market_flag(a, b) for a, b in zip(listing["title"].fillna(""), listing["sapo"].fillna(""))],
                      index=listing["url_hash"].to_numpy())
    df["is_market"] = df["url_hash"].map(flags).fillna(False).astype(bool)
    df = df[[c for c in df.columns if c != "model_id"] + ["model_id"]]
    df.to_parquet(out, index=False)
    print(f"→ {out}: {len(df)} bài; nhóm {df['group'].value_counts(normalize=True).round(3).to_dict()}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--int8", action="store_true", help="dùng model.int8.onnx (nhanh hơn nhưng lệch nhãn nhiều)")
    ap.add_argument("--torch-cuda", action="store_true", help="chạy PyTorch fp32 trên GPU (offline)")
    a = ap.parse_args()
    run(a.model_id, quantized=a.int8, torch_cuda=a.torch_cuda)


if __name__ == "__main__":
    main()
