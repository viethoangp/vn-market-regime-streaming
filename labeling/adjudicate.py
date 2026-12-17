"""Phân xử gold v1: so nhãn của người gán chính với người gán thứ hai, người gán chính quyết bài lệch, xuất bộ gold cuối.

- Tập bài: 200 bài gold trong data/labeling/second/gold200_input.jsonl (đúng thứ tự app). Bài gold người gán chính gán
  thêm ngoài 200 bài này không vào bộ gold.
- Bài lệch (disputes): lệch loại sự kiện chính (cùng cách so của eval/news_gold.py), hoặc khác danh sách đối tượng, hoặc
  lệch lớp sentiment trên đối tượng chung.
- Quyết định chỉ ghi thêm vào data/labeling/adjudicated/<người phân xử>.jsonl (dòng mới nhất của mỗi bài là quyết định).
  Không sửa file annotations của ai.
- Xuất: bài không lệch lấy nhãn người gán chính, bài lệch lấy quyết định phân xử -> data/labeling/gold/v1.0__gold200.jsonl
  (định dạng annotations, dùng cho eval/news_gold.py --gold-file). File đã có thì không ghi đè.

Chạy: .venv/bin/python -m labeling.adjudicate            # đếm bài lệch, số bài đã phân xử
      .venv/bin/python -m labeling.adjudicate --export   # xuất bộ gold khi đã phân xử hết
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from ingest.config import DATA_DIR
from labeling.store import latest
from models.news.data import sent_class

LABEL_DIR = DATA_DIR / "labeling"
INPUT_PATH = LABEL_DIR / "second" / "gold200_input.jsonl"
SECOND_PATH = LABEL_DIR / "second" / "claude.jsonl"
ADJ_DIR = LABEL_DIR / "adjudicated"
GOLD_PATH = LABEL_DIR / "gold" / "v1.0__gold200.jsonl"
PRIMARY = "hoang"


def read_latest(path: Path) -> dict[str, dict]:
    out = {}
    if path.exists():
        for line in path.open(encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                out[rec["url_hash"]] = rec
    return out


def gold_hashes(path: Path = INPUT_PATH) -> list[str]:
    return [json.loads(line)["url_hash"] for line in path.open(encoding="utf-8") if line.strip()]


def _targets(rec: dict) -> dict[tuple[str, str], str]:
    return {(t["type"], t["target"]): sent_class(int(t["score"])) for t in rec.get("targets") or []
            if str(t.get("target", "")).casefold() != "none"}


def diff(a: dict, b: dict) -> list[str]:
    """Lý do hai nhãn của một bài bị coi là lệch; rỗng = khớp."""
    reasons = []
    ea, eb = a.get("events") or [], b.get("events") or []
    if not set(ea) & set(eb):
        reasons.append("event")
    ta, tb = _targets(a), _targets(b)
    if set(ta) != set(tb):
        reasons.append("targets")
    if any(ta[k] != tb[k] for k in set(ta) & set(tb)):
        reasons.append("sentiment")
    return reasons


def disputes(primary: dict[str, dict], second: dict[str, dict], hashes: list[str]) -> dict[str, list[str]]:
    return {h: r for h in hashes if h in primary and h in second and (r := diff(primary[h], second[h]))}


def decision_record(h: str, base: dict, events: list[str], targets: list[dict], decision: str, adjudicator: str,
                    reasons: list[str], note: str = "") -> dict:
    return {"url_hash": h, "set": base["set"], "overlap": bool(base.get("overlap")), "events": events, "targets": targets,
            "note": note, "guideline_version": base["guideline_version"], "decision": decision, "reasons": reasons,
            "adjudicator": adjudicator,
            "decided_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def append_decision(rec: dict, adj_dir: Path = ADJ_DIR) -> None:
    adj_dir.mkdir(parents=True, exist_ok=True)
    with (adj_dir / f"{rec['adjudicator']}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_gold(primary: dict[str, dict], decisions: dict[str, dict], hashes: list[str],
               todo: dict[str, list[str]]) -> list[dict]:
    if missing := [h for h in todo if h not in decisions]:
        raise ValueError(f"còn {len(missing)} bài lệch chưa phân xử")
    out = []
    for h in hashes:
        rec = dict(decisions[h]) if h in todo else dict(primary[h])
        rec["annotator"] = "gold-v1"
        rec["source_label"] = f"adjudicated:{rec['decision']}" if h in todo else f"agreed:{PRIMARY}"
        out.append(rec)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--adjudicator", default=PRIMARY)
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()
    hashes, primary, second = gold_hashes(), latest(PRIMARY), read_latest(SECOND_PATH)
    todo = disputes(primary, second, hashes)
    decisions = read_latest(ADJ_DIR / f"{args.adjudicator}.jsonl")
    done = sum(h in decisions for h in todo)
    print(f"Bộ gold: {len(hashes)} bài · lệch: {len(todo)} · đã phân xử: {done}")
    if args.export:
        if GOLD_PATH.exists():
            raise SystemExit(f"{GOLD_PATH} đã có; không ghi đè.")
        gold = build_gold(primary, decisions, hashes, todo)
        GOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
        with GOLD_PATH.open("w", encoding="utf-8") as f:
            for rec in gold:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"→ {GOLD_PATH} ({len(gold)} bài)")


if __name__ == "__main__":
    main()
