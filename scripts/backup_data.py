"""Sao lưu dữ liệu thô và ghi chú ra file .zip (mở được trên Windows), để người dùng tự upload lên Google Drive.

Tạo 3 file trong BACKUP_DIR (đặt trong .env, ví dụ thư mục Documents trên ổ C):
- se363_notes_<ngày>.zip      docs/, CLAUDE.md, .env, .env.example     (chưa có trên GitHub)
- se363_raw_<ngày>.zip        giá EOD, nến 1 phút, tin lớp 1, checkpoint, logs, dự báo hằng ngày, nhãn gold, model
- se363_articles_<ngày>.zip   tin lớp 2 (thân bài + HTML gốc), lớn và tăng dần

Mỗi file zip có MANIFEST.json bên trong: danh sách file, kích thước, sha256.
Sau khi tạo, script mở lại file zip và kiểm tra CRC từng file. Thêm file <tên>.zip.sha256 bên cạnh để so sau khi tải về.

An toàn khi crawler đang chạy:
- Bỏ qua file *.tmp (đang ghi dở, sẽ được đổi tên khi xong).
- File .jsonl chỉ chép tới dòng hoàn chỉnh cuối cùng tại lúc đọc.
File đã nén sẵn (.gz, .parquet) cất nguyên, không nén lại; file khác nén deflate.

Giữ KEEP bản gần nhất của mỗi loại, xóa bản cũ hơn (chỉ trong BACKUP_DIR, chỉ file do script này tạo).

Chạy:
    .venv/bin/python scripts/backup_data.py                 # cả 3 loại
    .venv/bin/python scripts/backup_data.py --only notes raw
"""
import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from zoneinfo import ZoneInfo  # noqa: E402

from ingest.config import DATA_DIR, LOG_DIR, MARKET_TZ  # noqa: E402

KEEP = 3
CHUNK = 1 << 20
STORED_SUFFIXES = {".gz", ".parquet", ".zip", ".png", ".jpg"}
RAW = DATA_DIR / "raw"

# (đường dẫn nguồn, tên thư mục trong zip)
SETS: dict[str, list[tuple[Path, str]]] = {
    "notes": [(ROOT / "docs", "docs"), (ROOT / "CLAUDE.md", "CLAUDE.md"), (ROOT / ".env", ".env"),
              (ROOT / ".env.example", ".env.example")],
    "raw": [(RAW / "eod", "raw/eod"), (RAW / "intraday_1m", "raw/intraday_1m"),
            (RAW / "stock_list.csv", "raw/stock_list.csv"),
            (RAW / "news" / "listing", "raw/news/listing"), (RAW / "news" / "listing_html", "raw/news/listing_html"),
            (RAW / "news" / "state", "raw/news/state"), (LOG_DIR, "logs"),
            # Không tạo lại được: dự báo live (append-only), nhãn gold do người gán; model kèm meta để đối chiếu.
            (DATA_DIR / "predictions", "predictions"), (DATA_DIR / "labeling", "labeling"),
            (DATA_DIR / "models", "models")],
    "articles": [(RAW / "news" / "article", "raw/news/article"),
                 (RAW / "news" / "article_html", "raw/news/article_html")],
}


def backup_dir() -> Path:
    v = os.getenv("BACKUP_DIR")
    if not v:
        sys.exit("Chưa đặt BACKUP_DIR trong .env (ví dụ BACKUP_DIR=/mnt/c/Users/<user>/Documents/se363-backup)")
    return Path(v).expanduser()


def iter_files(src: Path, arc: str):
    if src.is_file():
        yield src, arc
    elif src.is_dir():
        for p in sorted(src.rglob("*")):
            if p.is_file() and p.suffix != ".tmp":
                yield p, f"{arc}/{p.relative_to(src).as_posix()}"


def complete_size(p: Path) -> int:
    """Với .jsonl: số byte tới hết dòng hoàn chỉnh cuối cùng (bỏ dòng đang ghi dở)."""
    size = p.stat().st_size
    if p.suffix != ".jsonl" or size == 0:
        return size
    with p.open("rb") as f:
        pos = size
        while pos > 0:
            start = max(0, pos - CHUNK)
            f.seek(start)
            buf = f.read(pos - start)
            i = buf.rfind(b"\n")
            if i >= 0:
                return start + i + 1
            pos = start
    return 0


def add_file(zf: zipfile.ZipFile, p: Path, arc: str) -> dict:
    size = complete_size(p)
    comp = zipfile.ZIP_STORED if p.suffix in STORED_SUFFIXES else zipfile.ZIP_DEFLATED
    zi = zipfile.ZipInfo(arc, date_time=time.localtime(p.stat().st_mtime)[:6])
    zi.compress_type = comp
    h = hashlib.sha256()
    with p.open("rb") as f, zf.open(zi, "w", force_zip64=True) as out:
        left = size
        while left > 0:
            buf = f.read(min(CHUNK, left))
            if not buf:
                break
            out.write(buf)
            h.update(buf)
            left -= len(buf)
    return {"path": arc, "bytes": size - left, "sha256": h.hexdigest()}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while buf := f.read(CHUNK):
            h.update(buf)
    return h.hexdigest()


def make(kind: str, out_dir: Path, stamp: str) -> Path:
    final = out_dir / f"se363_{kind}_{stamp}.zip"
    tmp = final.with_suffix(".zip.partial")
    t0 = time.time()
    entries = []
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as zf:
        for src, arc in SETS[kind]:
            if not src.exists():
                print(f"  (bỏ qua, không có: {src})")
                continue
            for p, name in iter_files(src, arc):
                entries.append(add_file(zf, p, name))
        manifest = {"kind": kind, "created_at": datetime.now(ZoneInfo(MARKET_TZ)).isoformat(timespec="seconds"),
                    "n_files": len(entries), "total_bytes": sum(e["bytes"] for e in entries), "files": entries}
        zf.writestr("MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=1))

    # Kiểm tra: mở lại, đọc hết từng file và so CRC, so số file với manifest.
    with zipfile.ZipFile(tmp) as zf:
        bad = zf.testzip()
        if bad:
            raise RuntimeError(f"{tmp.name}: file hỏng trong zip: {bad}")
        n = len(zf.namelist()) - 1
        if n != len(entries):
            raise RuntimeError(f"{tmp.name}: có {n} file, manifest ghi {len(entries)}")
    tmp.replace(final)
    digest = sha256_file(final)
    (out_dir / f"{final.name}.sha256").write_text(f"{digest}  {final.name}\n")
    print(f"  {final.name}: {len(entries)} file, dữ liệu {manifest['total_bytes'] / 1e6:.1f} MB, "
          f"zip {final.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f}s, kiểm tra CRC: ổn")
    return final


def prune(kind: str, out_dir: Path) -> None:
    olds = sorted(out_dir.glob(f"se363_{kind}_*.zip"))[:-KEEP]
    for p in olds:
        p.unlink()
        Path(f"{p}.sha256").unlink(missing_ok=True)
        print(f"  xóa bản cũ: {p.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="+", choices=sorted(SETS), default=sorted(SETS))
    args = ap.parse_args()
    out_dir = backup_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(ZoneInfo(MARKET_TZ)).strftime("%Y-%m-%d_%H%M")  # giờ VN
    print(f"Sao lưu vào {out_dir}")
    for kind in ["notes", "raw", "articles"]:
        if kind in args.only:
            print(f"- {kind}")
            make(kind, out_dir, stamp)
            prune(kind, out_dir)
    print("Xong. Upload các file .zip (và .sha256) trong thư mục trên lên Google Drive.")


if __name__ == "__main__":
    main()
