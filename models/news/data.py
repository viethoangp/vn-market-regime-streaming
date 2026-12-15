"""Dữ liệu cho model tin (event + sentiment) distill từ nhãn silver.

- Làm sạch silver (không sửa file gốc, chỉ tạo bảng trong bộ nhớ):
  - "invalid" vì chọn `none` cùng loại khác: bỏ `none` (LLM đã nêu loại cụ thể). Ghi `fixed_by`.
  - "invalid" vì đối tượng trùng: trùng cùng điểm thì giữ một; khác điểm thì bỏ đối tượng đó (không rõ điểm nào đúng).
  - Bỏ đối tượng có giá trị "none" (LLM viết chữ none thay vì để trống).
  - Còn lỗi khác thì bỏ bài.
- Chia theo thời gian, giống nguyên tắc walk-forward của model regime: bài từ TEST_START (02/2025) trở đi không
  vào train (giữ làm "silver_test" để đo độ khớp với LLM); val là 6 tháng cuối trước TEST_START.
- Đầu vào model là tiêu đề + sapo đã tách từ (PhoBERT cần tách từ; dùng pyvi, chạy được cả trong Spark).
- Hai tác vụ dùng chung một encoder:
  - event: một bài -> một trong 16 lớp (15 loại + `none`). 98,7% bài silver chỉ có một loại; bài nhiều loại lấy
    loại đầu tiên LLM nêu (loại chính).
  - sentiment: cặp (đối tượng, bài) -> âm (-2, -1) / trung tính (0) / dương (1, 2).
"""
from __future__ import annotations

import json
import unicodedata
from functools import lru_cache
from pathlib import Path

import pandas as pd

from eval.splits import TEST_START
from ingest.config import DATA_DIR
from labeling.store import _short_name, load_listing, load_schema, load_stocks

SILVER_PATH = DATA_DIR / "labeling" / "silver" / "v1.0__silver-p1-082854e3.jsonl"
VAL_START = TEST_START - pd.DateOffset(months=6)
SENT_CLASSES = ["neg", "neu", "pos"]
MARKET_TEXT = "thị trường chứng khoán"


@lru_cache(maxsize=1)
def event_classes() -> list[str]:
    return [e["code"] for e in load_schema()["events"]]       # 15 loại + none, đúng thứ tự trong schema


@lru_cache(maxsize=1)
def event_groups() -> dict[str, str]:
    return {e["code"]: e["group"] for e in load_schema()["events"]}


def sent_class(score: int) -> str:
    return "neg" if score < 0 else "pos" if score > 0 else "neu"


def clean_record(rec: dict) -> dict | None:
    """Một dòng silver -> nhãn sạch, hoặc None nếu bỏ."""
    events = list(rec.get("events") or [])
    targets = [t for t in rec.get("targets") or [] if str(t.get("target", "")).strip().casefold() != "none"]
    fixed = []
    if rec["status"] == "invalid":
        errs = set(rec.get("errors") or [])
        if "none không chọn cùng loại khác" in errs and len(events) > 1:
            events = [e for e in events if e != "none"]
            errs.discard("none không chọn cùng loại khác")
            fixed.append("drop_none")
        if "đối tượng bị trùng" in errs:
            errs.discard("đối tượng bị trùng")
            fixed.append("dedup_targets")
        if errs:
            return None
    if not events:
        return None
    by_key: dict[tuple, set] = {}
    for t in targets:
        by_key.setdefault((t["type"], t["target"]), set()).add(int(t["score"]))
    targets = [{"type": k[0], "target": k[1], "score": s.pop()} for k, s in by_key.items() if len(s) == 1]
    return {"url_hash": rec["url_hash"], "source": rec["source"], "published_date": rec["published_date"],
            "events": events, "event": events[0], "targets": targets, "fixed_by": ",".join(fixed)}


def load_silver(path: Path = SILVER_PATH) -> pd.DataFrame:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    clean = [c for r in rows if (c := clean_record(r)) is not None]
    df = pd.DataFrame(clean)
    df["split"] = split_of(pd.to_datetime(df["published_date"]))
    return df


def split_of(dates: pd.Series) -> pd.Series:
    out = pd.Series("train", index=dates.index)
    out[dates >= VAL_START] = "val"
    out[dates >= TEST_START] = "silver_test"
    return out


# ---------- văn bản ----------
def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").split())


@lru_cache(maxsize=1)
def _segmenter():
    from pyvi import ViTokenizer          # import chậm (nạp model CRF), chỉ nạp khi cần
    return ViTokenizer.tokenize


def segment(text: str) -> str:
    text = normalize(text)
    return _segmenter()(text) if text else ""


def article_text(title: str, sapo: str) -> str:
    title, sapo = normalize(title), normalize(sapo)
    return f"{title} . {sapo}" if sapo else title


@lru_cache(maxsize=1)
def ticker_names() -> dict[str, str]:
    stocks = load_stocks()
    return {r.ticker: _short_name(r.company_name) for r in stocks.itertuples()}


def target_text(target: str, type_: str) -> str:
    """Đối tượng -> chuỗi đưa vào model (cặp với bài)."""
    if type_ == "market":
        return MARKET_TEXT
    if type_ == "ticker":
        name = ticker_names().get(target)
        return f"{target} {name}" if name else target
    return target


def build_examples(silver: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (event_df, sentiment_df), mỗi bảng có cột text (đã tách từ), label, split."""
    listing = load_listing(set(silver["url_hash"]))
    df = silver.join(listing[["title", "sapo"]], on="url_hash", how="inner")
    df["text"] = [segment(article_text(t, s)) for t, s in zip(df["title"], df["sapo"])]
    ev = df[["url_hash", "source", "published_date", "split", "text", "event", "events"]].rename(columns={"event": "label"})
    pairs = [{"url_hash": r.url_hash, "published_date": r.published_date, "split": r.split, "text": r.text,
              "target": t["target"], "target_type": t["type"], "target_text": segment(target_text(t["target"], t["type"])),
              "score": t["score"], "label": sent_class(t["score"])}
             for r in df.itertuples() for t in r.targets]
    return ev.reset_index(drop=True), pd.DataFrame(pairs)
