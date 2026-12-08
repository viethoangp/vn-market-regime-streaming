"""Lưu nhãn gold (event + sentiment) theo từng người gán. Dùng cho labeling/app.py và các script đo đồng thuận.

- Mỗi người gán một file data/labeling/annotations/<annotator>.jsonl, chỉ ghi thêm. Sửa nhãn = ghi thêm một dòng;
  đọc thì lấy dòng mới nhất của mỗi url_hash (latest()).
- Mỗi dòng ghi phiên bản guideline (labeling/schema.json), người gán, giờ gán, thời gian gán.
- Pool bài cố định ở labeling/gold_pool_v1.csv (labeling/select_gold.py).
"""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ingest.config import DATA_DIR, RAW_DIR

LABELING_DIR = Path(__file__).resolve().parent
SCHEMA_PATH = LABELING_DIR / "schema.json"
POOL_PATH = LABELING_DIR / "gold_pool_v1.csv"
ANN_DIR = DATA_DIR / "labeling" / "annotations"
NAME_RE = re.compile(r"^[a-z0-9_-]{2,32}$")
TICKER_RE = re.compile(r"\b[A-Z][A-Z0-9]{2}\b")
MARKET_HINTS = ("vn-index", "vnindex", "thị trường chứng khoán", "chứng khoán việt nam", "khối ngoại", "margin")


def load_schema(path: Path = SCHEMA_PATH) -> dict:
    return json.loads(path.read_text())


def normalize_annotator(name: str) -> str:
    """Tên người gán dùng làm tên file: chữ thường không dấu, số, '_' hoặc '-'."""
    slug = re.sub(r"\s+", "_", name.strip().lower())
    if not NAME_RE.match(slug):
        raise ValueError("tên người gán: 2–32 ký tự, chỉ gồm a-z, 0-9, '_' hoặc '-' (không dấu)")
    return slug


def validate(events: list[str], targets: list[dict], schema: dict) -> list[str]:
    errors = []
    codes = {e["code"] for e in schema["events"]}
    if not events:
        errors.append("chưa chọn sự kiện (không có loại nào đúng thì chọn none)")
    if len(events) > schema["max_events"]:
        errors.append(f"tối đa {schema['max_events']} loại sự kiện")
    if "none" in events and len(events) > 1:
        errors.append("none không chọn cùng loại khác")
    if unknown := set(events) - codes:
        errors.append(f"loại sự kiện lạ: {sorted(unknown)}")
    names = [t["target"] for t in targets]
    if len(names) > schema["max_targets"]:
        errors.append(f"tối đa {schema['max_targets']} đối tượng")
    if len(set(names)) != len(names):
        errors.append("đối tượng bị trùng")
    for t in targets:
        if str(t["score"]) not in schema["sentiment"]:
            errors.append(f"điểm sentiment không hợp lệ: {t['score']}")
    return errors


def clean_targets(rows: list[tuple[str, int]], market: str = "MARKET") -> list[dict]:
    """Bỏ dòng trống; mã cổ phiếu và MARKET viết hoa, tên ngành/doanh nghiệp giữ nguyên."""
    out = []
    for name, score in rows:
        name = " ".join(name.split())
        if not name:
            continue
        if re.fullmatch(r"[A-Za-z0-9]{3}", name) or name.upper() == market:
            name = name.upper()
        out.append({"target": name, "score": int(score)})
    return out


def append(annotator: str, rec: dict, ann_dir: Path | None = None) -> dict:
    ann_dir = ann_dir or ANN_DIR
    ann_dir.mkdir(parents=True, exist_ok=True)
    rec = {**rec, "annotator": annotator, "labeled_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with (ann_dir / f"{annotator}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def latest(annotator: str, ann_dir: Path | None = None) -> dict[str, dict]:
    path = (ann_dir or ANN_DIR) / f"{annotator}.jsonl"
    if not path.exists():
        return {}
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[rec["url_hash"]] = rec
    return out


def all_latest(ann_dir: Path | None = None) -> dict[str, dict[str, dict]]:
    ann_dir = ann_dir or ANN_DIR
    return {p.stem: latest(p.stem, ann_dir) for p in sorted(ann_dir.glob("*.jsonl"))}


def queue(pool: pd.DataFrame, me: str, labels: dict[str, dict[str, dict]]) -> list[str]:
    """Thứ tự bài cho một người: trial và phần overlap thì ai cũng gán; phần gold còn lại chia theo kiểu ai gán trước
    thì người khác không thấy nữa (bài mình đã gán thì vẫn thấy để sửa)."""
    taken = {h for who, recs in labels.items() if who != me for h in recs}
    mine = labels.get(me, {})
    pool = pool.sort_values("order")
    shared = pool[(pool["set"] == "trial") | pool["overlap"]]
    rest = pool[(pool["set"] == "gold") & ~pool["overlap"]]
    return shared["url_hash"].tolist() + [h for h in rest["url_hash"] if h not in taken or h in mine]


def suggest_targets(text: str, tickers: set[str], market: str = "MARKET") -> list[str]:
    """Gợi ý (không điền sẵn): mã VN100 xuất hiện trong tiêu đề + sapo, và MARKET nếu có từ khóa thị trường."""
    found = list(dict.fromkeys(t for t in TICKER_RE.findall(text) if t in tickers))
    if any(k in text.lower() for k in MARKET_HINTS):
        found.append(market)
    return found


def load_listing(hashes: set[str] | None = None) -> pd.DataFrame:
    """Bài lớp 1 của cả hai nguồn (tiêu đề, sapo, ngày đăng), bỏ trùng url_hash."""
    frames = []
    for src in ("cafef", "vnexpress"):
        df = pd.read_json(RAW_DIR / "news" / "listing" / f"{src}.jsonl", lines=True, dtype=False)
        frames.append(df[["source", "category", "url_hash", "title", "sapo", "published_at", "published_date"]])
    df = pd.concat(frames, ignore_index=True).drop_duplicates("url_hash", keep="first")
    if hashes is not None:
        df = df[df["url_hash"].isin(hashes)]
    return df.set_index("url_hash")


def load_tickers() -> set[str]:
    return set(pd.read_csv(RAW_DIR / "stock_list.csv", encoding="utf-8-sig")["ticker"])
