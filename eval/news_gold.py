"""Chấm model tin (event, sentiment) trên tập gold, và đo đồng thuận giữa các bộ nhãn.

Bộ nhãn tham chiếu (gold):
- mặc định: nhãn mới nhất của một người gán (--annotator, mặc định hoang) trong data/labeling/annotations/, chỉ các bài
  thuộc --set (gold: tập chính; trial: 30 bài gán thử, chỉ để chạy thử script);
- sau khi phân xử: --gold-file <jsonl> (cùng định dạng file annotations).
Hệ thống được chấm (mỗi cái là một "bộ nhãn"):
- phobert : chạy lại model ONNX fp32 (--model-id) trên tiêu đề + sapo của bài gold. Event: argmax 16 lớp. Sentiment: cặp
            (đối tượng của gold, bài) -> argmax 3 lớp; đối tượng lấy từ gold, giống cách distill (chấm phần phân loại
            sentiment, phần tìm mã do eval/entity_linking.py chấm riêng).
- --labels ten=duong_dan.jsonl : bộ nhãn khác (Qwen, Claude, người gán thứ hai). Dòng định dạng silver (có status) được
            làm sạch như models/news/data.py:clean_record.
Chỉ số:
- Event. Bài gold có nhiều loại: dự báo trùng một loại bất kỳ là đúng (nhãn chính của bài lấy theo loại trùng đó, không
  trùng thì lấy loại đầu tiên). Macro-F1 nhóm A/B/C/none (chỉ số chính), 15 loại không tính none, 16 lớp; F1 từng nhóm.
- Sentiment: 3 lớp (âm < 0, trung tính = 0, dương > 0) trên các cặp (bài, đối tượng) của gold. Bộ nhãn có danh sách đối
  tượng riêng (LLM, người) chỉ chấm cặp mà cả hai cùng có; báo độ phủ.
- Khoảng tin cậy 95%: bootstrap theo bài, 1000 lần.
- --agreement A B: Cohen's kappa giữa hai bộ nhãn (nhóm, loại 16 lớp, sentiment trên cặp chung), trên bài cả hai cùng gán.
  Tên "gold" chỉ bộ nhãn tham chiếu.
Kết quả ghi thêm vào eval/news_gold.csv (trừ khi --no-log).

Chạy:
    .venv/bin/python -m eval.news_gold --model-id news-v1 \\
        --labels qwen=data/labeling/llm_gold/v1.0__silver-p1-082854e3__gold200.jsonl claude=data/labeling/second/claude.jsonl \\
        --agreement gold claude
    .venv/bin/python -m eval.news_gold --set trial --model-id news-v1 \\
        --labels qwen=data/labeling/silver/trial__silver-p1-082854e3.jsonl --agreement gold qwen --no-log   # chạy thử
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

from labeling.adjudicate import gold_hashes
from labeling.store import latest, load_listing
from models.news.data import (article_text, clean_record, event_classes, event_groups, segment, sent_class,
                              target_text)

LOG_PATH = Path(__file__).resolve().parent / "news_gold.csv"
GROUPS = ["A", "B", "C", "none"]
SENTS = ["neg", "neu", "pos"]
N_BOOT = 1000


# ---------- đọc bộ nhãn ----------
def _norm(rec: dict) -> dict | None:
    """Một dòng nhãn -> {"events": [...], "targets": {(type, target): "neg"/"neu"/"pos"}}, hoặc None nếu bỏ."""
    if "status" in rec:                                     # định dạng silver
        rec = clean_record({"source": "", "published_date": "", **rec})
        if rec is None:
            return None
    events = [e for e in rec.get("events") or [] if e]
    if not events:
        return None
    tg = {}
    for t in rec.get("targets") or []:
        if str(t.get("target", "")).strip().casefold() == "none":
            continue
        tg[(t["type"], t["target"])] = t["sclass"] if "sclass" in t else sent_class(int(t["score"]))
    return {"events": events, "targets": tg}


def read_jsonl(path: Path) -> dict[str, dict]:
    """Dòng sau ghi đè dòng trước cùng url_hash (app gán nhãn chỉ ghi thêm khi sửa)."""
    out = {}
    for line in path.open(encoding="utf-8"):
        if line.strip():
            rec = json.loads(line)
            out[rec["url_hash"]] = rec
    return out


def load_reference(annotator: str, gold_file: Path | None, set_name: str) -> dict[str, dict]:
    recs = read_jsonl(gold_file) if gold_file else latest(annotator)
    # Only the 200 articles of gold200_input: the annotator file may hold extra gold-pool articles.
    keep = gold_hashes() if set_name == "gold" else None
    out = {}
    for h, r in recs.items():
        if keep is not None and h not in keep:
            continue
        if r.get("set") == set_name and (n := _norm(r)) is not None:
            out[h] = n
    return out


def load_labelset(path: Path) -> dict[str, dict]:
    return {h: n for h, r in read_jsonl(path).items() if (n := _norm(r)) is not None}


def phobert_labels(model_id: str, gold: dict[str, dict]) -> dict[str, dict]:
    from models.news.distill import MODEL_DIR
    from models.news.enrich import OnnxScorer
    scorer = OnnxScorer(MODEL_DIR / model_id, threads=os.cpu_count())
    listing = load_listing(set(gold))
    hashes = [h for h in gold if h in listing.index]
    seg = {h: segment(article_text(listing.at[h, "title"] or "", listing.at[h, "sapo"] or "")) for h in hashes}
    probs = scorer.event_probs([seg[h] for h in hashes])
    out = {h: {"events": [scorer.event_classes[i]], "targets": {}} for h, i in zip(hashes, probs.argmax(1))}
    pairs = [(h, k) for h in hashes for k in gold[h]["targets"]]
    if pairs:
        p = scorer._run([seg[h] for h, _ in pairs], [segment(target_text(k[1], k[0])) for _, k in pairs], 1)
        for (h, k), i in zip(pairs, p.argmax(1)):
            out[h]["targets"][k] = scorer.sent_classes[i]
    return out


# ---------- chỉ số ----------
def _primary(ref: list[str], pred: list[str]) -> tuple[str, str]:
    """-> (nhãn tham chiếu chính, nhãn dự báo chính); trùng một loại bất kỳ thì lấy loại đó cho cả hai."""
    common = [e for e in pred if e in ref]
    return (common[0], common[0]) if common else (ref[0], pred[0])


def event_table(ref: dict[str, dict], pred: dict[str, dict], hashes: list[str]) -> pd.DataFrame:
    groups = event_groups()
    rows = []
    for h in hashes:
        r, p = _primary(ref[h]["events"], pred[h]["events"])
        rg, pg = _primary(sorted({groups[e] for e in ref[h]["events"]}), sorted({groups[e] for e in pred[h]["events"]}))
        rows.append({"url_hash": h, "ref": r, "pred": p, "ref_g": rg, "pred_g": pg})
    return pd.DataFrame(rows)


def sent_table(ref: dict[str, dict], pred: dict[str, dict], hashes: list[str]) -> tuple[pd.DataFrame, int]:
    rows, n_ref = [], 0
    for h in hashes:
        for k, s in ref[h]["targets"].items():
            n_ref += 1
            if k in pred[h]["targets"]:
                rows.append({"url_hash": h, "ref": s, "pred": pred[h]["targets"][k]})
    return pd.DataFrame(rows, columns=["url_hash", "ref", "pred"]), n_ref


def _mf1(df: pd.DataFrame, a: str, b: str, labels: list[str]) -> float:
    return float(f1_score(df[a], df[b], labels=labels, average="macro", zero_division=0)) if len(df) else np.nan


def _boot(df: pd.DataFrame, fn, seed: int = 42) -> tuple[float, float]:
    if df.empty:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    groups = {h: g for h, g in df.groupby("url_hash")}
    keys = np.array(list(groups))
    vals = [fn(pd.concat([groups[k] for k in rng.choice(keys, len(keys))])) for _ in range(N_BOOT)]
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def score(name: str, ref: dict[str, dict], pred: dict[str, dict]) -> dict:
    hashes = [h for h in ref if h in pred]
    ev = event_table(ref, pred, hashes)
    types = [c for c in event_classes() if c != "none"]
    st, n_ref_pairs = sent_table(ref, pred, hashes)
    grp = lambda d: _mf1(d, "ref_g", "pred_g", GROUPS)                     # noqa: E731
    sen = lambda d: _mf1(d, "ref", "pred", SENTS)                          # noqa: E731
    out = {"system": name, "n_articles": len(hashes), "n_ref_articles": len(ref),
           "group_f1": grp(ev), **dict(zip(["group_f1_lo", "group_f1_hi"], _boot(ev, grp))),
           "type15_f1": _mf1(ev, "ref", "pred", types), "type16_f1": _mf1(ev, "ref", "pred", event_classes()),
           "sent_f1": sen(st), **dict(zip(["sent_f1_lo", "sent_f1_hi"], _boot(st, sen))),
           "n_sent_pairs": len(st), "sent_coverage": len(st) / n_ref_pairs if n_ref_pairs else np.nan}
    if len(ev):
        per = f1_score(ev["ref_g"], ev["pred_g"], labels=GROUPS, average=None, zero_division=0)
        out.update({f"f1_{g}": float(v) for g, v in zip(GROUPS, per)})
        out.update({f"n_{g}": int((ev["ref_g"] == g).sum()) for g in GROUPS})
    return out


def agreement(a: dict[str, dict], b: dict[str, dict]) -> dict:
    hashes = [h for h in a if h in b]
    ev = event_table(a, b, hashes)
    st, _ = sent_table(a, b, hashes)
    k = lambda x, y: float(cohen_kappa_score(x, y)) if len(x) > 1 and len(set(x) | set(y)) > 1 else np.nan  # noqa: E731
    return {"n_articles": len(hashes), "kappa_group": k(ev["ref_g"], ev["pred_g"]), "kappa_type": k(ev["ref"], ev["pred"]),
            "agree_group": float((ev["ref_g"] == ev["pred_g"]).mean()) if len(ev) else np.nan,
            "n_sent_pairs": len(st), "kappa_sent": k(st["ref"], st["pred"]) if len(st) else np.nan}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", default="gold", choices=["gold", "trial"])
    ap.add_argument("--annotator", default="hoang")
    ap.add_argument("--gold-file", type=Path, help="nhãn gold sau phân xử (định dạng annotations)")
    ap.add_argument("--model-id", help="chấm PhoBERT (thư mục data/models/news/<id>)")
    ap.add_argument("--labels", nargs="*", default=[], help="ten=duong_dan.jsonl")
    ap.add_argument("--agreement", nargs=2, action="append", default=[], metavar=("A", "B"))
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()

    ref = load_reference(args.annotator, args.gold_file, args.set)
    print(f"Tham chiếu: {len(ref)} bài ({args.set}, {args.gold_file or 'người gán ' + args.annotator})")
    sets = {"gold": ref}
    for item in args.labels:
        name, path = item.split("=", 1)
        sets[name] = load_labelset(Path(path))
    if args.model_id:
        sets[f"phobert:{args.model_id}"] = phobert_labels(args.model_id, ref)

    rows = [score(n, ref, s) for n, s in sets.items() if n != "gold"]
    pd.set_option("display.width", 250, "display.max_columns", 30)
    if rows:
        df = pd.DataFrame(rows)
        print(df.drop(columns=[c for c in df if c.startswith("n_") and c[2:] in GROUPS]).round(3).to_string(index=False))
    agree = []
    for a, b in args.agreement:
        agree.append({"a": a, "b": b, **agreement(sets[a], sets[b])})
    if agree:
        print("\nĐồng thuận:\n" + pd.DataFrame(agree).round(3).to_string(index=False))
    if not args.no_log and rows:
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        meta = {"run_at": stamp, "set": args.set, "reference": str(args.gold_file or f"annotator:{args.annotator}")}
        log = pd.DataFrame([{**meta, **r} for r in rows] + [{**meta, "system": f"kappa:{x['a']}~{x['b']}", **x}
                                                            for x in agree]).drop(columns=["a", "b"], errors="ignore")
        log.to_csv(LOG_PATH, mode="a", header=not LOG_PATH.exists(), index=False)
        print(f"→ {LOG_PATH}")


if __name__ == "__main__":
    main()
