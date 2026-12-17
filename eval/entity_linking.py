"""Đánh giá entity linking bằng từ điển (features/entities.py) trên tiêu đề + sapo.

Tập đối chiếu: các đối tượng loại "ticker" (mã VN100) của một bộ nhãn:
- gold   : data/labeling/annotations/*.jsonl, set = gold; hoặc file gold sau phân xử qua --gold-file (chỉ số chính)
- trial  : cùng file, set = trial (30 bài gán thử, chỉ để tham khảo)
- silver : file silver của LLM (status ok)
Bộ nhãn chỉ ghi tối đa 3 đối tượng chính của bài, còn linker tìm mọi mã được nhắc tới, nên:
- recall (mã của bộ nhãn mà linker tìm thấy) là chỉ số chính;
- precision so với bộ nhãn là cận dưới (mã linker tìm thấy nhưng bộ nhãn không chọn chưa chắc là sai).

Chạy: .venv/bin/python -m eval.entity_linking [--set trial silver gold] [--show-misses 20]
      .venv/bin/python -m eval.entity_linking --set gold --gold-file data/labeling/gold/v1.0__gold200.jsonl
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from features.entities import default_linker
from ingest.config import DATA_DIR, RAW_DIR
from labeling.adjudicate import gold_hashes

ANNOTATIONS = DATA_DIR / "labeling" / "annotations"
SILVER = DATA_DIR / "labeling" / "silver" / "v1.0__silver-p1-082854e3.jsonl"


def load_texts(hashes: set[str]) -> dict[str, str]:
    out = {}
    for src in ("cafef", "vnexpress"):
        with (RAW_DIR / "news" / "listing" / f"{src}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if '"url_hash"' not in line:
                    continue
                r = json.loads(line)
                if r["url_hash"] in hashes and r["url_hash"] not in out:
                    out[r["url_hash"]] = ". ".join(x for x in (r.get("title"), r.get("sapo")) if x)
    return out


def _tickers(targets) -> set[str]:
    return {t["target"] for t in targets or [] if t.get("type") == "ticker"}


def load_reference(name: str, gold_file: Path | None = None) -> dict[str, set[str]]:
    ref: dict[str, set[str]] = {}
    if name == "gold" and gold_file:
        keep = gold_hashes()
        with gold_file.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["url_hash"] in keep:
                    ref[r["url_hash"]] = _tickers(r.get("targets"))
        return ref
    if name == "silver":
        with SILVER.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("status") == "ok":
                    ref[r["url_hash"]] = _tickers(r.get("targets"))
        return ref
    for path in sorted(Path(ANNOTATIONS).glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("set") == name:
                    ref[r["url_hash"]] = _tickers(r.get("targets"))  # bài gán nhiều lần: lấy lần cuối
    return ref


def evaluate(name: str, show_misses: int, gold_file: Path | None = None) -> dict:
    ref = load_reference(name, gold_file)
    if not ref:
        return {"set": name, "n_items": 0}
    texts = load_texts(set(ref))
    linker = default_linker()
    tp = fp = fn = exact = 0
    misses, extras = Counter(), Counter()
    examples = []
    for h, gold in ref.items():
        found = set(linker.tickers(texts.get(h, "")))
        tp += len(found & gold)
        fp += len(found - gold)
        fn += len(gold - found)
        exact += found == gold
        misses.update(gold - found)
        extras.update(found - gold)
        if gold - found and len(examples) < show_misses:
            examples.append((sorted(gold - found), texts.get(h, "")[:160]))
    res = {"set": name, "n_items": len(ref), "n_ref_tickers": tp + fn,
           "recall": tp / max(tp + fn, 1), "precision_lower_bound": tp / max(tp + fp, 1),
           "exact_set_match": exact / len(ref),
           "top_missed": misses.most_common(10), "top_extra": extras.most_common(10)}
    for miss, text in examples:
        print(f"  [{name}] thiếu {miss}: {text}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", nargs="+", default=["trial", "silver", "gold"])
    ap.add_argument("--show-misses", type=int, default=0)
    ap.add_argument("--gold-file", type=Path, help="nhãn gold sau phân xử (thay cho annotations/ khi --set gold)")
    args = ap.parse_args()
    rows = [evaluate(s, args.show_misses, args.gold_file) for s in args.set]
    pd.set_option("display.width", 250, "display.max_colwidth", 120)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
