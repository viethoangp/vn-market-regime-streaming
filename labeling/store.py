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
    names = [(t["type"], t["target"]) for t in targets]
    if len(names) > schema["max_targets"]:
        errors.append(f"tối đa {schema['max_targets']} đối tượng")
    if len(set(names)) != len(names):
        errors.append("đối tượng bị trùng")
    for t in targets:
        if t.get("type") not in schema["target_types"]:
            errors.append(f"loại đối tượng không hợp lệ: {t.get('type')}")
        if str(t["score"]) not in schema["sentiment"]:
            errors.append(f"điểm sentiment không hợp lệ: {t['score']}")
    return errors


def _short_name(name: str) -> str:
    for prefix in ("Ngân hàng Thương mại Cổ phần ", "Tổng Công ty Cổ phần ", "Công ty Cổ phần ", "Tổng Công ty ", "Tập đoàn "):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def build_catalog(schema: dict, stocks: pd.DataFrame) -> dict[str, dict]:
    """Danh mục đối tượng chuẩn cho ô chọn: nhãn hiển thị -> {"target", "type"}. MARKET, ngành ICB cấp 2, mã VN100."""
    m = schema["market_target"]
    cat = {f"{m} · cả thị trường": {"target": m, "type": "market"}}
    cat |= {f"Ngành: {ind}": {"target": ind, "type": "industry"} for ind in schema["industries"]}
    cat |= {f"{r.ticker} · {_short_name(r.company_name)}": {"target": r.ticker, "type": "ticker"}
            for r in stocks.sort_values("ticker").itertuples()}
    return cat


def resolve_target(value: str | None, catalog: dict[str, dict], schema: dict) -> dict | None:
    """Giá trị từ ô chọn (nhãn trong danh mục) hoặc gõ tự do -> {"target", "type"}; trống -> None.
    Gõ tự do vẫn được quy về chuẩn nếu khớp mã VN100, MARKET hoặc tên ngành (không phân biệt hoa thường)."""
    value = " ".join((value or "").split())
    if not value:
        return None
    if value in catalog:
        return dict(catalog[value])
    by_target = {v["target"].casefold(): v for v in catalog.values()}
    if (hit := by_target.get(value.casefold())) is not None:
        return dict(hit)
    if re.fullmatch(r"[A-Za-z0-9]{3}", value):
        value = value.upper()
    return {"target": value, "type": "other"}


def clean_targets(rows: list[tuple[str | None, int]], catalog: dict[str, dict], schema: dict) -> list[dict]:
    """Bỏ dòng trống, quy đối tượng về chuẩn, gắn điểm."""
    out = []
    for value, score in rows:
        t = resolve_target(value, catalog, schema)
        if t is not None:
            out.append({**t, "score": int(score)})
    return out


def label_of(target: dict, catalog: dict[str, dict]) -> str:
    """Ngược lại của resolve_target, để hiện lại nhãn cũ trong ô chọn."""
    for label, v in catalog.items():
        if v["target"] == target["target"] and v["type"] == target.get("type"):
            return label
    return target["target"]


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


def load_stocks() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "stock_list.csv", encoding="utf-8-sig")


def load_tickers() -> set[str]:
    return set(load_stocks()["ticker"])
