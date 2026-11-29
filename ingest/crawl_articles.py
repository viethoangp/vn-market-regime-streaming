"""Crawl tin tức lớp 2: tải trang bài (thân bài, giờ đăng chính xác, tác giả, tag) cho các bài đã có ở lớp 1.

Đầu vào: data/raw/news/listing/<source>.jsonl (do ingest/crawl_news.py tạo).

Lưu trữ (append-only, không ghi đè, không xóa):
- data/raw/news/article_html/<source>/<YYYY-MM>/<url_hash>__<UTCstamp>.html.gz   HTML gốc của trang bài
- data/raw/news/article/<source>.jsonl     mỗi dòng một bài đã xử lý (kể cả bài 404), có parser_version

Vì giữ HTML gốc, khi sửa parser chỉ cần parse lại từ file, không phải crawl lại (ingest/reparse_articles.py).
Một bài có thể có nhiều dòng (mỗi lần parse lại thêm một dòng); đọc bằng load_articles() để lấy bản mới nhất.

Chạy tiếp được: bài nào đã có trong article/<source>.jsonl thì bỏ qua. Lỗi mạng tạm thời thì không ghi gì,
lần chạy sau thử lại. Mặc định tải bài mới trước.

Chạy:
    .venv/bin/python -m ingest.crawl_articles --source vnexpress
    .venv/bin/python -m ingest.crawl_articles --source cafef --limit 20     # chạy thử
"""
import argparse
import gzip
import json
import logging
import os
import time
from datetime import datetime, timezone

from bs4 import BeautifulSoup

from ingest.config import LOG_DIR
from ingest.crawl_news import NEWS_DIR, TZ, Blocked, Fetcher, NotFound, now_iso

log = logging.getLogger("crawl_articles")

# v2: VnExpress thêm div.fck_detail (giao diện cũ), bài interactive (og:title, p.text_content),
#     đoạn ngắn duy nhất là tác giả; CafeF bài ảnh lấy chữ từ chú thích ảnh, tiêu đề dự phòng og:title.
PARSER_VERSION = 2
MAX_CONSECUTIVE_ERRORS = 20      # lỗi mạng liên tiếp: có thể mất mạng hoặc bị chặn, dừng hẳn
MAX_CONSECUTIVE_UNPARSED = 20    # trang tải được nhưng không có tiêu đề liên tiếp: có thể bị chặn hoặc đổi giao diện


# ---------------------------------------------------------------- parse

def _meta(soup: BeautifulSoup, key: str) -> str | None:
    m = soup.find("meta", attrs={"property": key}) or soup.find("meta", attrs={"name": key})
    v = m.get("content") if m else None
    return v.strip() if v and v.strip() else None


def _text_blocks(root, selector: str) -> list[str]:
    out = []
    for el in root.select(selector):
        if el.find_parent(["p", "li"]):  # đã lấy qua thẻ cha
            continue
        t = el.get_text(" ", strip=True)
        if t:
            out.append(t)
    return out


def _split_tags(s: str | None) -> list[str]:
    return [t.strip() for t in s.split(",") if t.strip()] if s else []


def parse_cafef_article(html: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    h1 = soup.select_one("h1")
    sapo = soup.select_one(".sapo")
    pub = _meta(soup, "article:published_time")  # giờ VN, không có múi giờ
    body = None
    content = soup.select_one("div.detail-content")
    if content:
        # Bài ảnh (v2): nội dung nằm trong chú thích ảnh; dùng khi không có đoạn văn thường.
        captions = [t for c in content.select("figcaption") if (t := c.get_text(" ", strip=True))]
        for junk in content.select("div.tindnd, figure, figcaption, .link-content-footer, .sda_middle, script, style"):
            junk.decompose()
        body = "\n".join(_text_blocks(content, "p, h2, h3, h4, li")) or "\n".join(captions) or None
    return {
        "title": h1.get_text(" ", strip=True) if h1 else _meta(soup, "og:title"),
        "sapo": sapo.get_text(" ", strip=True) if sapo else None,
        "body": body,
        "published_at": datetime.fromisoformat(pub).replace(tzinfo=TZ).isoformat() if pub else None,
        "published_at_field": "meta article:published_time" if pub else None,
        "modified_at": None,
        "author": _meta(soup, "article:author"),
        "tags": _split_tags(_meta(soup, "news_keywords") or _meta(soup, "keywords")),
        "section": None,
        "article_type": None,
    }


def parse_vnexpress_article(html: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    h1 = soup.select_one("h1.title-detail") or soup.select_one("h1")
    sapo = soup.select_one("p.description")
    pub, upd = _meta(soup, "its_publication"), _meta(soup, "article_updatetime")
    body, author = None, None
    # v1 chỉ tìm article.fck_detail; giao diện cũ (phần lớn bài 2021) dùng div.fck_detail.
    content = soup.select_one("article.fck_detail") or soup.select_one(".fck_detail")
    if content:
        paras = content.select("p.Normal") or [p for p in content.select("p")
                                                if not p.find_parent("figure") and "description" not in (p.get("class") or [])]
        # Tên tác giả nằm ở đoạn cuối, căn phải.
        if paras and "right" in (paras[-1].get("style") or "") and len(paras[-1].get_text(strip=True)) < 80:
            author = paras.pop().get_text(" ", strip=True)
        texts = [t for p in paras if (t := p.get_text(" ", strip=True))]
        if len(texts) == 1 and len(texts[0]) < 80:  # chỉ có tên tác giả / dòng ghi nguồn, không có thân bài
            author, texts = author or texts[0], []
        body = "\n".join(texts) or None
    if not body:  # bài interactive (v2): không có h1, thân bài trong p.text_content
        body = "\n".join(t for p in soup.select("p.text_content") if (t := p.get_text(" ", strip=True))) or None
    return {
        "title": h1.get_text(" ", strip=True) if h1 else _meta(soup, "og:title"),
        "sapo": sapo.get_text(" ", strip=True) if sapo else None,
        "body": body,
        "published_at": datetime.fromtimestamp(int(pub), TZ).isoformat() if pub and pub.isdigit() else None,
        "published_at_field": "meta its_publication" if pub else None,
        "modified_at": datetime.fromtimestamp(int(upd), TZ).isoformat() if upd and upd.isdigit() else None,
        "author": author,
        "tags": _split_tags(_meta(soup, "its_tag") or _meta(soup, "news_keywords")),
        "section": _meta(soup, "its_subsection"),
        "article_type": _meta(soup, "its_type"),
    }


PARSERS = {"cafef": parse_cafef_article, "vnexpress": parse_vnexpress_article}


# ---------------------------------------------------------------- lưu trữ

class ArticleStore:
    def __init__(self, source: str):
        self.path = NEWS_DIR / "article" / f"{source}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done: set[str] = set()
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        self.done.add(json.loads(line)["url_hash"])
                    except (json.JSONDecodeError, KeyError):
                        log.warning("%s: bỏ qua một dòng hỏng", self.path.name)
            with self.path.open("rb") as f:  # dòng cuối ghi dở: xuống dòng trước khi ghi thêm
                f.seek(0, os.SEEK_END)
                if f.tell() > 0:
                    f.seek(-1, os.SEEK_END)
                    if f.read(1) != b"\n":
                        with self.path.open("a", encoding="utf-8") as g:
                            g.write("\n")
        self.f = self.path.open("a", encoding="utf-8")

    def add(self, rec: dict) -> None:
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f.flush()
        os.fsync(self.f.fileno())
        self.done.add(rec["url_hash"])


def save_article_html(source: str, listing: dict, html: str) -> str:
    month = (listing.get("published_date") or "unknown")[:7]
    d = NEWS_DIR / "article_html" / source / month
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = d / f"{listing['url_hash']}__{stamp}.html.gz"
    tmp = path.with_suffix(".tmp")
    # Ghi tên "<...>.html" vào header gzip, để công cụ giải nén (7-Zip) không lấy tên file tạm.
    with tmp.open("wb") as raw, gzip.GzipFile(filename=path.name[:-3], mode="wb", fileobj=raw) as gz:
        gz.write(html.encode("utf-8"))
    tmp.replace(path)
    return str(path.relative_to(NEWS_DIR))


def load_articles(source: str) -> dict[str, dict]:
    """Bản ghi mới nhất của mỗi bài (theo url_hash): parser_version cao nhất, cùng phiên bản thì lấy dòng sau."""
    out: dict[str, dict] = {}
    with (NEWS_DIR / "article" / f"{source}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            old = out.get(r["url_hash"])
            if old is None or r.get("parser_version", 1) >= old.get("parser_version", 1):
                out[r["url_hash"]] = r
    return out


def load_listing(source: str) -> list[dict]:
    path = NEWS_DIR / "listing" / f"{source}.jsonl"
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


# ---------------------------------------------------------------- crawl

def crawl(source: str, oldest_first: bool, limit: int | None) -> None:
    fx = Fetcher()
    store = ArticleStore(source)
    parse = PARSERS[source]
    listing = load_listing(source)
    todo = [r for r in listing if r["url_hash"] not in store.done]
    todo.sort(key=lambda r: (r.get("published_at") or r["published_date"]), reverse=not oldest_first)
    if limit is not None:
        todo = todo[:limit]
    log.info("%s: %d bài trong lớp 1, %d đã tải, %d cần tải", source, len(listing), len(store.done), len(todo))

    n_ok = n_missing = n_err = n_unparsed = 0
    errors_in_row = unparsed_in_row = 0
    t0 = time.time()
    for i, lst in enumerate(todo, 1):
        base = {"source": source, "url": lst["url"], "url_hash": lst["url_hash"],
                "listing_published_date": lst["published_date"], "parser_version": PARSER_VERSION}
        try:
            r = fx.fetch(lst["url"])
        except NotFound as e:
            store.add({**base, "status": "not_found", "http_status": int(str(e).split()[1].rstrip(":")),
                       "crawled_at": now_iso()})
            n_missing += 1
            errors_in_row = 0
            continue
        except Exception as e:  # lỗi mạng: không ghi, lần sau thử lại
            n_err += 1
            errors_in_row += 1
            log.warning("%s: bỏ qua %s: %s", source, lst["url"], e)
            if errors_in_row >= MAX_CONSECUTIVE_ERRORS:
                raise Blocked(f"{source}: {errors_in_row} lỗi liên tiếp, dừng") from e
            continue
        errors_in_row = 0
        html = r.text
        html_path = save_article_html(source, lst, html)
        try:
            parsed = parse(html)
        except Exception as e:  # HTML gốc đã lưu, parse lại sau được
            log.warning("%s: lỗi parse %s: %s", source, lst["url"], e)
            parsed = {}
        status = "ok" if parsed.get("body") else ("no_body" if parsed.get("title") else "unparsed")
        store.add({**base, "final_url": r.url, "http_status": r.status_code, "status": status, **parsed,
                   "n_chars": len(parsed.get("body") or ""), "html_path": html_path, "crawled_at": now_iso()})
        if status == "unparsed":
            n_unparsed += 1
            unparsed_in_row += 1
            if unparsed_in_row >= MAX_CONSECUTIVE_UNPARSED:
                raise Blocked(f"{source}: {unparsed_in_row} trang liên tiếp không parse được, dừng")
        else:
            n_ok += status == "ok"
            unparsed_in_row = 0
        if i % 200 == 0:
            rate = (time.time() - t0) / i
            log.info("%s: %d/%d bài, tới %s, ok %d, 404 %d, lỗi %d, còn ~%.1f giờ", source, i, len(todo),
                     lst["published_date"], n_ok, n_missing, n_err, rate * (len(todo) - i) / 3600)
    log.info("%s: xong lượt này. ok %d, 404 %d, không parse được %d, lỗi mạng %d (sẽ thử lại lần sau). "
             "Tổng đã tải %d/%d", source, n_ok, n_missing, n_unparsed, n_err, len(store.done), len(listing))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", choices=sorted(PARSERS), required=True)
    ap.add_argument("--oldest-first", action="store_true", help="tải bài cũ trước (mặc định: mới trước)")
    ap.add_argument("--limit", type=int, default=None, help="chỉ tải tối đa N bài (để chạy thử)")
    args = ap.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(LOG_DIR / "crawl_articles.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    crawl(args.source, args.oldest_first, args.limit)


if __name__ == "__main__":
    main()
