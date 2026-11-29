"""Parse lại bài lớp 2 từ HTML gốc đã lưu, không tải lại trang.

Chọn các bài mà bản ghi mới nhất có parser_version < PARSER_VERSION hiện tại và status thuộc --status
(mặc định no_body, unparsed). Mỗi bài parse lại được ghi thêm một dòng mới vào article/<source>.jsonl
(giữ crawled_at, html_path, http_status cũ; thêm reparsed_at). Dòng cũ không bị sửa hay xóa.
Chạy lại nhiều lần không sinh trùng: bài đã có bản ghi phiên bản hiện tại thì bỏ qua.

Không chạy khi crawler lớp 2 của cùng nguồn đang chạy (hai tiến trình cùng ghi một file).

Chạy:
    .venv/bin/python -m ingest.reparse_articles --source vnexpress
    .venv/bin/python -m ingest.reparse_articles --source cafef --status no_body unparsed ok
"""
import argparse
import collections
import gzip
import logging
import sys
from pathlib import Path

from ingest.config import LOG_DIR
from ingest.crawl_articles import PARSER_VERSION, PARSERS, ArticleStore, load_articles
from ingest.crawl_news import NEWS_DIR, now_iso

log = logging.getLogger("reparse_articles")


def crawler_running(source: str) -> bool:
    for cmd in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = cmd.read_bytes().split(b"\0")
        except OSError:
            continue
        if b"ingest.crawl_articles" in args and source.encode() in args:
            return True
    return False


def reparse(source: str, statuses: set[str]) -> None:
    if crawler_running(source):
        sys.exit(f"Crawler lớp 2 của {source} đang chạy, chờ nó xong rồi chạy lại.")
    latest = load_articles(source)
    todo = [r for r in latest.values()
            if r.get("parser_version", 1) < PARSER_VERSION and r["status"] in statuses and r.get("html_path")]
    log.info("%s: %d bài, %d cần parse lại lên v%d (status %s)", source, len(latest), len(todo), PARSER_VERSION,
             sorted(statuses))
    parse = PARSERS[source]
    store = ArticleStore(source)
    moves = collections.Counter()
    for i, old in enumerate(todo, 1):
        with gzip.open(NEWS_DIR / old["html_path"], "rt", encoding="utf-8") as f:
            html = f.read()
        try:
            parsed = parse(html)
        except Exception as e:
            log.warning("%s: lỗi parse %s: %s", source, old["url"], e)
            parsed = {}
        status = "ok" if parsed.get("body") else ("no_body" if parsed.get("title") else "unparsed")
        keep = {k: old.get(k) for k in ("source", "url", "url_hash", "listing_published_date", "final_url",
                                         "http_status", "html_path", "crawled_at")}
        store.add({**keep, "parser_version": PARSER_VERSION, "status": status, **parsed,
                   "n_chars": len(parsed.get("body") or ""), "reparsed_at": now_iso()})
        moves[(old["status"], status)] += 1
        if i % 1000 == 0:
            log.info("%s: %d/%d", source, i, len(todo))
    for (a, b), n in sorted(moves.items()):
        log.info("%s: %s -> %s: %d", source, a, b, n)
    final = collections.Counter(r["status"] for r in load_articles(source).values())
    log.info("%s: sau khi parse lại: %s", source, dict(final))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", choices=sorted(PARSERS), required=True)
    ap.add_argument("--status", nargs="+", default=["no_body", "unparsed"],
                    choices=["ok", "no_body", "unparsed"], help="chỉ parse lại các bài đang có status này")
    args = ap.parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(LOG_DIR / "reparse_articles.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    reparse(args.source, set(args.status))


if __name__ == "__main__":
    main()
