"""Gán nhãn silver (event + sentiment) bằng LLM chạy local qua Ollama, theo đúng guideline gán nhãn.

- Mẫu bài cố định ở labeling/silver_sample_v1.csv (tạo một lần bằng --make-sample): chia đều theo tháng, trong
  tháng lấy ngẫu nhiên từ cả hai nguồn; loại mọi bài trong pool gold và bài ví dụ của guideline. Thứ tự ngẫu nhiên,
  nên chạy dở chừng (--limit) vẫn là một mẫu đại diện.
- Prompt dựng từ labeling/guideline.md (mục 1–4, nguyên văn) + labeling/schema.json + danh sách mã VN100 kèm tên
  thương hiệu ở labeling/aliases.json.
  prompt_id = PROMPT_NAME + 8 ký tự sha256 của prompt: sửa guideline/schema là ra prompt_id mới và file kết quả mới,
  không bao giờ lẫn nhãn của hai phiên bản.
- Đầu vào chỉ là tiêu đề + sapo (như người gán gold).
- Kết quả: data/labeling/silver/<guideline_version>__<prompt_id>.jsonl, chỉ ghi thêm, chạy lại thì bỏ qua bài đã có.
  Mỗi dòng giữ output gốc của model (raw), phần suy luận ngắn (rationale), model, tham số, thời gian chạy.
  Output không hợp lệ theo schema: thử lại một lần, vẫn sai thì ghi status "invalid" kèm lỗi (không bỏ bài).

Chạy:
    docker compose --profile llm up -d ollama            # dừng job Spark trước, RAM không đủ chạy cùng
    .venv/bin/python -m labeling.silver --make-sample     # một lần
    .venv/bin/python -m labeling.silver --print-prompt
    .venv/bin/python -m labeling.silver --limit 50        # chạy thử
    .venv/bin/python -m labeling.silver                   # chạy hết mẫu (khoảng 10–11 giờ với 10 nghìn bài)
    .venv/bin/python -m labeling.silver --gold            # cùng prompt, gán 200 bài gold (để chấm LLM trên gold)

Chế độ --gold (thêm 16/12): đầu vào là đúng 200 bài gold của cách A (GOLD200_PATH: 50 bài trùng + 150 bài gold đầu
tiên theo thứ tự app), kết quả ở data/labeling/llm_gold/<guideline_version>__<prompt_id>__gold200.jsonl. Không ghi vào
data/labeling/annotations/ (app gán nhãn đọc thư mục đó). Người gán không mở file này tới khi gán xong.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from eval.splits import SEED
from ingest.config import DATA_DIR
from labeling.select_gold import END, START, excluded
from labeling.store import (LABELING_DIR, POOL_PATH, _short_name, build_catalog, load_listing, load_schema, load_stocks,
                            resolve_target, validate)

SAMPLE_PATH = LABELING_DIR / "silver_sample_v1.csv"
GUIDELINE_PATH = LABELING_DIR / "guideline.md"
ALIASES_PATH = LABELING_DIR / "aliases.json"
OUT_DIR = DATA_DIR / "labeling" / "silver"
GOLD_OUT_DIR = DATA_DIR / "labeling" / "llm_gold"
GOLD200_PATH = DATA_DIR / "labeling" / "second" / "gold200_input.jsonl"
N_SAMPLE = 12000          # dư so với 10 nghìn để bù bài lỗi / dừng sớm
PROMPT_NAME = "silver-p1"
MODEL = os.getenv("SILVER_MODEL", "qwen2.5:7b-instruct-q4_K_M")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OPTIONS = {"temperature": 0, "seed": SEED, "num_ctx": 8192}   # prompt v1.0 khoảng 6.200 token
GUIDELINE_SECTIONS = ("## 1.", "## 2.", "## 3.", "## 4.")   # mục 5 (quy trình), 6 (lịch sử) không cần cho model


# ---------- sample ----------
def select_sample(df: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """Chia đều theo tháng; trong tháng lấy ngẫu nhiên (giữ tỷ lệ tự nhiên giữa nguồn). Tháng ít bài thì lấy hết."""
    rng = np.random.default_rng(seed)
    df = df.sort_index()
    month = df["published_date"].str[:7]
    months = sorted(month.unique())
    base, extra = divmod(n, len(months))
    quota = {m: base for m in months}
    for m in rng.choice(months, extra, replace=False):
        quota[m] += 1
    picks = [rng.choice(df.index[month == m], min(q, int((month == m).sum())), replace=False) for m, q in quota.items()]
    out = df.loc[rng.permutation(np.concatenate(picks))]
    out = out.rename_axis("url_hash").reset_index()
    out["order"] = range(len(out))
    return out[["order", "url_hash", "source", "published_date"]]


def make_sample(n: int) -> pd.DataFrame:
    if SAMPLE_PATH.exists():
        raise SystemExit(f"{SAMPLE_PATH} đã có; mẫu silver phải cố định. Muốn chọn lại thì đổi sang v2.")
    df = load_listing()
    df = df[(df["published_date"] >= START) & (df["published_date"] <= END) & (df["title"].str.strip().str.len() > 0)]
    pool = set(pd.read_csv(POOL_PATH, dtype={"url_hash": str})["url_hash"])
    df = df.drop((pool | excluded()) & set(df.index))
    sample = select_sample(df, n)
    sample.to_csv(SAMPLE_PATH, index=False)
    print(f"Ghi {len(sample)} bài vào {SAMPLE_PATH} (chọn từ {len(df)} bài, đã loại pool gold và bài ví dụ)")
    print(sample.groupby(sample["published_date"].str[:4])["source"].value_counts().unstack(fill_value=0))
    return sample


# ---------- prompt ----------
def guideline_text(path: Path = GUIDELINE_PATH) -> str:
    """Mục 1–4 của guideline, nguyên văn (bỏ dòng ghi chú cho người, như mã bài ví dụ)."""
    keep, on = [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            on = line.startswith(GUIDELINE_SECTIONS)
        if on and "guideline_examples.txt" not in line:
            keep.append(line)
    return "\n".join(keep).strip()


def company_label(name: str, is_bank: bool) -> str:
    """Tên ngắn cho danh sách mã trong prompt: bỏ tiền tố/hậu tố pháp lý; ngân hàng giữ chữ "Ngân hàng"."""
    n = _short_name(name).strip(" -–")
    n = re.sub(r"^(Tổng Công ty|Tổng công ty|Công ty)( Cổ phần)? ", "", n)
    n = re.sub(r"\s*-\s*(Công ty Cổ phần|Công ty CP|CTCP)$", "", n).strip(" -–")
    return f"Ngân hàng {n}" if is_bank and not n.startswith("Ngân hàng") else n


def load_aliases(path: Path = ALIASES_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"aliases": {}, "not": {}}


def ticker_entry(ticker: str, label: str, aliases: dict) -> str:
    """'MBB (Ngân hàng Quân đội; còn gọi: MB, MBBank)'; thêm 'không phải: ...' cho tên dễ nhầm."""
    parts = [label]
    extra = [a for a in aliases.get("aliases", {}).get(ticker, []) if a.casefold() not in label.casefold()]
    if extra:
        parts.append("còn gọi: " + ", ".join(extra))
    if ticker in aliases.get("not", {}):
        parts.append("không phải: " + ", ".join(aliases["not"][ticker]))
    return f"{ticker} ({'; '.join(parts)})"


def build_prompt(schema: dict, stocks: pd.DataFrame, guideline: str, aliases: dict | None = None) -> str:
    aliases = load_aliases() if aliases is None else aliases
    tickers = "\n".join(ticker_entry(r.ticker, company_label(r.company_name, bool(r.is_bank)), aliases)
                         for r in stocks.sort_values("ticker").itertuples())
    scores = "\n".join(f"- {k}: {v}" for k, v in sorted(schema["sentiment"].items(), key=lambda kv: -int(kv[0])))
    return f"""Bạn là người gán nhãn tin tài chính tiếng Việt cho nghiên cứu thị trường chứng khoán Việt Nam.
Bạn chỉ được đọc tiêu đề và sapo của bài. Gán nhãn đúng theo hướng dẫn dưới đây (guideline {schema['guideline_version']}).

# HƯỚNG DẪN GÁN NHÃN
{guideline}

# QUY ƯỚC ĐẦU RA
- events: danh sách mã sự kiện, chỉ dùng các mã: {', '.join(e['code'] for e in schema['events'])}. Tối đa {schema['max_events']}; `none` không đi cùng mã khác.
  - Trước khi chọn `none`, rà lần lượt cột "Gồm" của từng loại ở mục 2. Tin không cần có số liệu hay có tác động lớn mới được gán loại: chỉ cần nội dung chính khớp cột "Gồm" (ví dụ tin giá vàng là `commodity`, tin bổ nhiệm kế toán trưởng là `leadership`, kế hoạch lợi nhuận là `earnings`).
  - `none` chỉ dùng khi nội dung chính không khớp loại nào (PR, đời sống, nhận định chung, chỉ tả điểm số).
- targets: tối đa {schema['max_targets']} đối tượng chính, mỗi đối tượng gồm `target` và `score`. Không có đối tượng nào thì để danh sách rỗng.
  - Doanh nghiệp trong VN100: ghi đúng mã 3 ký tự trong danh sách dưới. Doanh nghiệp khác: ghi mã nếu biết chắc, không thì ghi tên.
  - Ngành: ghi đúng một tên trong danh sách: {'; '.join(schema['industries'])}.
  - Cả thị trường: ghi đúng `{schema['market_target']}`.
- score: số nguyên, góc nhìn cổ đông của đối tượng đó:
{scores}
- hard: true nếu phân vân nhiều giữa các phương án.
- needs_body: true nếu tiêu đề + sapo không đủ thông tin để gán chắc chắn.
- rationale: 1–2 câu tiếng Việt, viết TRƯỚC khi chọn nhãn: nêu nội dung chính của tin, rồi nêu loại sự kiện có cột "Gồm" khớp nhất (hoặc vì sao không loại nào khớp).

# DANH SÁCH MÃ VN100
{tickers}
"""


def prompt_id(prompt: str) -> str:
    return f"{PROMPT_NAME}-{hashlib.sha256(prompt.encode('utf-8')).hexdigest()[:8]}"


def output_schema(schema: dict) -> dict:
    """JSON schema cho tham số `format` của Ollama (structured output). rationale đứng đầu để model suy luận trước."""
    return {
        "type": "object",
        "properties": {
            "rationale": {"type": "string"},
            "events": {"type": "array", "items": {"type": "string", "enum": [e["code"] for e in schema["events"]]},
                       "minItems": 1, "maxItems": schema["max_events"]},
            "targets": {"type": "array", "maxItems": schema["max_targets"], "items": {
                "type": "object", "properties": {"target": {"type": "string"},
                                                 "score": {"type": "integer", "enum": sorted(int(k) for k in schema["sentiment"])}},
                "required": ["target", "score"]}},
            "hard": {"type": "boolean"},
            "needs_body": {"type": "boolean"},
        },
        "required": ["rationale", "events", "targets", "hard", "needs_body"],
    }


def user_message(title: str, sapo: str) -> str:
    return f"Tiêu đề: {' '.join(str(title).split())}\nSapo: {' '.join(str(sapo or '').split())}"


# ---------- parse ----------
def parse_output(raw: str, catalog: dict, schema: dict) -> dict:
    """Output gốc -> nhãn chuẩn (đối tượng quy về mã/ngành/MARKET như app gán nhãn) + danh sách lỗi."""
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as e:
        return {"errors": [f"JSON lỗi: {e}"]}
    if not isinstance(obj, dict):
        return {"errors": ["output không phải object"]}
    events = [str(e).strip() for e in obj.get("events") or []]
    targets, errors = [], []
    for t in obj.get("targets") or []:
        if not isinstance(t, dict):
            errors.append(f"đối tượng không hợp lệ: {t!r}")
            continue
        r = resolve_target(str(t.get("target", "")), catalog, schema)
        if r is None:
            continue
        try:
            score = int(t.get("score"))
        except (TypeError, ValueError):
            errors.append(f"điểm không phải số: {t.get('score')!r}")
            continue
        targets.append({**r, "score": score})
    errors += validate(events, targets, schema)
    return {"events": events, "targets": targets, "hard": bool(obj.get("hard", False)),
            "needs_body": bool(obj.get("needs_body", False)), "rationale": str(obj.get("rationale", "")).strip(),
            "errors": errors}


# ---------- run ----------
def call_ollama(system: str, user: str, fmt: dict, url: str = OLLAMA_URL, model: str = MODEL, timeout: int = 180) -> dict:
    r = requests.post(f"{url}/api/chat", timeout=timeout, json={
        "model": model, "stream": False, "format": fmt, "options": OPTIONS, "keep_alive": "10m",
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    r.raise_for_status()
    return r.json()


def done_hashes(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["url_hash"] for line in f if line.strip()}


def label_one(row, system: str, fmt: dict, catalog: dict, schema: dict, call=call_ollama) -> dict:
    user = user_message(row.title, row.sapo)
    t0, attempts = time.monotonic(), []
    for _ in range(2):                                  # thử lại một lần nếu output sai schema
        resp = call(system, user, fmt)
        raw = resp.get("message", {}).get("content", "")
        parsed = parse_output(raw, catalog, schema)
        attempts.append({"raw": raw, "prompt_tokens": resp.get("prompt_eval_count"), "output_tokens": resp.get("eval_count")})
        if not parsed["errors"]:
            break
    return {"parsed": parsed, "attempts": attempts, "latency_s": round(time.monotonic() - t0, 3)}


def gold_sample() -> pd.DataFrame:
    """200 bài gold (cách A) theo đúng thứ tự trong app; phải nằm trong pool gold."""
    rows = [json.loads(line) for line in GOLD200_PATH.open(encoding="utf-8") if line.strip()]
    df = pd.DataFrame(rows)[["i", "url_hash"]].rename(columns={"i": "order"})
    pool = set(pd.read_csv(POOL_PATH, dtype={"url_hash": str})["url_hash"])
    assert set(df["url_hash"]) <= pool and len(df) == df["url_hash"].nunique() == 200, "danh sách gold200 không hợp lệ"
    return df


def run(limit: int | None, url: str, model: str, gold: bool = False) -> Path:
    schema, stocks = load_schema(), load_stocks()
    catalog = build_catalog(schema, stocks)
    system = build_prompt(schema, stocks, guideline_text())
    pid = prompt_id(system)
    out_dir = GOLD_OUT_DIR if gold else OUT_DIR
    out = out_dir / f"{schema['guideline_version']}__{pid}{'__gold200' if gold else ''}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{pid}.prompt.txt").write_text(system, encoding="utf-8")       # lưu prompt cạnh kết quả

    if gold:
        sample = gold_sample().sort_values("order")
    else:
        sample = pd.read_csv(SAMPLE_PATH, dtype={"url_hash": str}).sort_values("order")
        gold_set = set(pd.read_csv(POOL_PATH, dtype={"url_hash": str})["url_hash"]) | excluded()
        assert not (set(sample["url_hash"]) & gold_set), "mẫu silver lẫn bài gold/ví dụ"
    todo = sample[~sample["url_hash"].isin(done_hashes(out))]
    if limit is not None:
        todo = todo.head(max(0, limit - (len(sample) - len(todo))))
    text = load_listing(set(todo["url_hash"]))
    fmt = output_schema(schema)
    call = lambda s, u, f: call_ollama(s, u, f, url=url, model=model)  # noqa: E731
    print(f"Prompt {pid} (guideline {schema['guideline_version']}), {len(todo)} bài cần gán → {out}")

    stats, t_start = Counter(), time.monotonic()
    with out.open("a", encoding="utf-8") as f:
        for i, h in enumerate(todo["url_hash"], 1):
            row = text.loc[h]
            try:
                res = label_one(row, system, fmt, catalog, schema, call)
            except requests.RequestException as e:          # lỗi mạng/Ollama: không ghi, lần sau chạy lại bài này
                stats["error"] += 1
                print(f"  lỗi gọi Ollama ở bài {h}: {e}")
                if stats["error"] >= 5:
                    raise SystemExit("5 lỗi gọi Ollama, dừng. Kiểm tra: docker compose --profile llm ps")
                continue
            p = res["parsed"]
            status = "ok" if not p["errors"] else "invalid"
            stats[status] += 1
            rec = {"url_hash": h, "source": row.source, "published_date": row.published_date, "status": status,
                   "events": p.get("events"), "targets": p.get("targets"), "hard": p.get("hard"),
                   "needs_body": p.get("needs_body"), "rationale": p.get("rationale"), "errors": p["errors"],
                   "raw": res["attempts"][-1]["raw"], "attempts": len(res["attempts"]),
                   "prompt_tokens": res["attempts"][-1]["prompt_tokens"],
                   "output_tokens": res["attempts"][-1]["output_tokens"], "latency_s": res["latency_s"],
                   "annotator": f"llm:{model}", "model": model, "options": OPTIONS, "prompt_id": pid,
                   "guideline_version": schema["guideline_version"], "input": "title+sapo",
                   "labeled_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(todo):
                el = time.monotonic() - t_start
                print(f"  {i}/{len(todo)}  {el / i:.2f} s/bài  ok={stats['ok']} invalid={stats['invalid']} "
                      f"lỗi={stats['error']}  còn khoảng {(len(todo) - i) * el / i / 60:.0f} phút", flush=True)
    return out


def summarize(path: Path) -> None:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    if not rows:
        return
    df = pd.DataFrame(rows)
    print(f"\n{path.name}: {len(df)} bài; status {df['status'].value_counts().to_dict()}; "
          f"thời gian trung vị {df['latency_s'].median():.2f} s/bài; prompt khoảng {df['prompt_tokens'].median():.0f} token")
    ok = df[df["status"] == "ok"]
    print("Sự kiện:", Counter(e for es in ok["events"] for e in es).most_common())
    print("Loại đối tượng:", Counter(t["type"] for ts in ok["targets"] for t in ts).most_common(),
          "| bài không có đối tượng:", int((ok["targets"].str.len() == 0).sum()))
    print("Điểm:", sorted(Counter(t["score"] for ts in ok["targets"] for t in ts).items()))
    print(f"hard: {int(ok['hard'].sum())}, needs_body: {int(ok['needs_body'].sum())}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--make-sample", action="store_true", help=f"tạo {SAMPLE_PATH.name} (một lần)")
    ap.add_argument("--n-sample", type=int, default=N_SAMPLE)
    ap.add_argument("--print-prompt", action="store_true")
    ap.add_argument("--limit", type=int, help="chỉ gán tới khi file kết quả có đủ N bài")
    ap.add_argument("--url", default=OLLAMA_URL)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--gold", action="store_true", help="gán 200 bài gold (cách A) thay vì mẫu silver")
    args = ap.parse_args()
    if args.make_sample:
        make_sample(args.n_sample)
        return
    if args.print_prompt:
        schema, stocks = load_schema(), load_stocks()
        p = build_prompt(schema, stocks, guideline_text())
        print(p)
        print(f"--- prompt_id {prompt_id(p)}, {len(p)} ký tự")
        return
    out = run(args.limit, args.url, args.model, gold=args.gold)
    if not args.gold:          # không in phân bố nhãn gold ra màn hình (giữ gán độc lập cho người gán)
        summarize(out)


if __name__ == "__main__":
    main()
