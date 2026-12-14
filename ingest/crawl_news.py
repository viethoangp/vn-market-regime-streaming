"""Crawl tin tức lớp 1 (tiêu đề + sapo + giờ đăng) từ trang danh sách của CafeF và VnExpress.

Khảo sát nguồn: docs/NEWS_SOURCES.md.

- CafeF:    https://cafef.vn/timelinelist/<zone_id>/<page>.chn
            15 bài/trang, có giờ đăng tới phút. Đi từ trang 1 lùi dần tới trước START_DATE.
- VnExpress: https://vnexpress.net/category/day/cateid/<id>/fromdate/<epoch>/todate/<epoch>/allcate/<id>/page/<n>
            Mỗi lần lấy 1 ngày. Chỉ có ngày đăng, không có giờ (time_precision = "day").
            Bước sau phải coi bài chưa có giờ là đăng sau 14:45 (tính cho phiên kế tiếp) để không rò rỉ tương lai.

Lưu trữ (append-only, không ghi đè, không xóa):
- data/raw/news/listing/<source>.jsonl            mỗi dòng một bài, khử trùng theo URL
- data/raw/news/listing_html/<source>/<key>/...    HTML gốc của từng trang danh sách (gzip), tên file có giờ tải
- data/raw/news/state/<source>_<key>.json          checkpoint để chạy tiếp

Chạy tiếp được: dừng lúc nào cũng được (Ctrl+C, tắt máy), lần sau chạy lại cùng lệnh.
- CafeF: chạy tiếp từ trang đã lưu, lùi lại 2 trang để bù việc số trang bị trôi khi có bài mới.
  Sau khi backfill xong, các lần chạy sau chỉ lấy bài mới (dừng khi gặp một trang toàn bài đã có).
- VnExpress: bỏ qua các ngày đã xong; 3 ngày gần nhất luôn lấy lại.

Chạy:
    .venv/bin/python -m ingest.crawl_news                      # cả hai nguồn
    .venv/bin/python -m ingest.crawl_news --source cafef --max-pages 3   # chạy thử
"""
import argparse
import fcntl
import gzip
import hashlib
import json
import logging
import os
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup

from ingest.config import (LOG_DIR, MARKET_TZ, NEWS_MAX_RETRIES, NEWS_SLEEP_SECONDS, NEWS_USER_AGENT, RAW_DIR,
                           START_DATE)

NEWS_DIR = RAW_DIR / "news"
TZ = ZoneInfo(MARKET_TZ)
log = logging.getLogger("crawl_news")

CAFEF_ZONES = {  # 4 chuyên mục lõi (docs/NEWS_SOURCES.md)
    "chung-khoan": 18831,
    "vi-mo-dau-tu": 18833,
    "doanh-nghiep": 18836,
    "tai-chinh-ngan-hang": 18834,
}
VNEXPRESS_CATES = {"kinh-doanh": 1003159}

CAFEF_OVERLAP_PAGES = 2     # lùi lại khi chạy tiếp, bù số trang bị trôi
CAFEF_UPDATE_MAX_PAGES = 200
VNEXPRESS_RECENT_DAYS = 3   # các ngày gần nhất luôn lấy lại (bài đăng muộn)
VNEXPRESS_MAX_PAGES_PER_DAY = 10


class Blocked(RuntimeError):
    """Trang trả về nhưng không parse được bài nào: có thể bị chặn hoặc đổi giao diện. Dừng, không đánh dấu xong."""


class NotFound(RuntimeError):
    """HTTP 404/410: trang không còn. Không thử lại."""


# ---------------------------------------------------------------- HTTP

class Fetcher:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": NEWS_USER_AGENT, "Accept-Language": "vi,en;q=0.8"})
        self.n_requests = 0

    def get(self, url: str) -> str:
        return self.fetch(url).text

    def fetch(self, url: str) -> requests.Response:
        for attempt in range(1, NEWS_MAX_RETRIES + 1):
            try:
                r = self.s.get(url, timeout=30)
                self.n_requests += 1
                if r.status_code in (404, 410):
                    time.sleep(NEWS_SLEEP_SECONDS)
                    raise NotFound(f"HTTP {r.status_code}: {url}")
                if r.status_code in (429, 503):
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                r.raise_for_status()
                r.encoding = "utf-8"
                time.sleep(NEWS_SLEEP_SECONDS)
                return r
            except requests.RequestException as e:
                wait = NEWS_SLEEP_SECONDS * 4 ** attempt
                log.warning("Lỗi tải %s (lần %d/%d): %s, nghỉ %.0fs", url, attempt, NEWS_MAX_RETRIES, e, wait)
                time.sleep(wait)
        raise RuntimeError(f"Tải {url} thất bại sau {NEWS_MAX_RETRIES} lần")


# ---------------------------------------------------------------- lưu trữ

def norm_url(url: str) -> str:
    p = urlsplit(url)
    return urlunsplit((p.scheme or "https", p.netloc.lower(), p.path, "", ""))


def url_hash(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()[:16]


class Store:
    """File JSONL append-only cho một nguồn, khử trùng theo URL.

    Nhiều tiến trình có thể cùng ghi một file (crawl_news trong daily update và producer live_news chạy suốt ngày):
    mỗi lần ghi giữ khóa file (flock) và đọc trước các dòng tiến trình khác vừa thêm, nên không ghi trùng bài.
    """

    def __init__(self, source: str):
        self.source = source
        self.path = NEWS_DIR / "listing" / f"{source}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.seen: set[str] = set()
        self.pos = 0  # byte đã đọc tới
        self.path.touch()
        self.refresh()

    def _read_new(self, f) -> None:
        f.seek(self.pos)
        for line in f:
            if not line.endswith(b"\n"):
                break  # dòng ghi dở: đọc lại lần sau
            self.pos += len(line)
            try:
                self.seen.add(json.loads(line)["url_hash"])
            except (json.JSONDecodeError, KeyError):
                log.warning("%s: bỏ qua một dòng hỏng (có thể do máy tắt giữa lúc ghi)", self.path.name)

    def refresh(self) -> None:
        """Đọc các dòng mới (do tiến trình khác thêm) vào self.seen."""
        with self.path.open("rb") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            try:
                self._read_new(f)
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def add(self, records: list[dict]) -> int:
        return len(self.add_new(records))

    def add_new(self, records: list[dict]) -> list[dict]:
        """Ghi các bài chưa có, trả về đúng các bài vừa ghi."""
        with self.path.open("ab+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                self._read_new(f)
                new, keys = [], set()
                for r in records:
                    if r["url_hash"] not in self.seen and r["url_hash"] not in keys:
                        new.append(r)
                        keys.add(r["url_hash"])
                if new:
                    f.seek(0, os.SEEK_END)
                    end = f.tell()
                    # Dòng cuối ghi dở (máy tắt giữa lúc ghi): xuống dòng trước, để bài mới không dính vào dòng hỏng.
                    prefix = b""
                    if end > self.pos:
                        f.seek(end - 1)
                        prefix = b"" if f.read(1) == b"\n" else b"\n"
                    data = prefix + b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in new)
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                    self.pos = end + len(data)
                    self.seen.update(keys)
                return new
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)


def save_html(source: str, key: str, name: str, html: str) -> None:
    d = NEWS_DIR / "listing_html" / source / key
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with gzip.open(d / f"{name}__{stamp}.html.gz", "wt", encoding="utf-8") as f:  # tên có giờ tải: không ghi đè
        f.write(html)


class State:
    def __init__(self, source: str, key: str, default: dict):
        self.path = NEWS_DIR / "state" / f"{source}_{key}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = json.loads(self.path.read_text()) if self.path.exists() else dict(default)

    def save(self) -> None:
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1))
        tmp.replace(self.path)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- CafeF

def parse_cafef(html: str, zone: str, listing_url: str) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")
    out = []
    for item in soup.select("div.tlitem"):
        a = item.select_one("h3 a[href]")
        t = item.select_one("span.time[title]")
        if not a or not t:
            continue
        url = norm_url(urljoin("https://cafef.vn/", a["href"]))
        published = datetime.fromisoformat(t["title"]).replace(tzinfo=TZ)  # giờ VN theo trang danh sách
        sapo = item.select_one("p.sapo")
        out.append({
            "source": "cafef", "category": zone, "url": url, "url_hash": url_hash(url),
            "title": a.get_text(" ", strip=True),
            "sapo": sapo.get_text(" ", strip=True) if sapo else None,
            "published_at": published.isoformat(), "published_date": published.date().isoformat(),
            "time_precision": "minute", "listing_url": listing_url, "crawled_at": now_iso(),
        })
    return out


def crawl_cafef_zone(fx: Fetcher, store: Store, zone: str, zone_id: int, start: date, max_pages: int | None):
    st = State("cafef", zone, {"next_page": 1, "backfill_done": False, "oldest": None})
    backfill = not st.data["backfill_done"]
    page = max(1, st.data["next_page"] - CAFEF_OVERLAP_PAGES) if backfill else 1
    log.info("CafeF %s: %s từ trang %d", zone, "backfill" if backfill else "cập nhật bài mới", page)
    fetched = added_total = 0
    while True:
        if max_pages is not None and fetched >= max_pages:
            log.info("CafeF %s: dừng theo --max-pages ở trang %d", zone, page)
            break
        url = f"https://cafef.vn/timelinelist/{zone_id}/{page}.chn"
        html = fx.get(url)
        recs = parse_cafef(html, zone, url)
        if not recs:
            if "tlitem" not in html and len(html) < 500:  # trang rỗng thật: hết dữ liệu
                log.info("CafeF %s: trang %d rỗng, coi như hết", zone, page)
                if backfill:
                    st.data["backfill_done"] = True
                    st.save()
                break
            raise Blocked(f"CafeF {zone} trang {page}: không parse được bài nào ({len(html)} byte)")
        save_html("cafef", zone, f"p{page:05d}", html)
        added = store.add(recs)
        added_total += added
        fetched += 1
        oldest = min(r["published_date"] for r in recs)
        if backfill:
            st.data.update(next_page=page + 1, oldest=oldest)
            if date.fromisoformat(oldest) < start:
                st.data["backfill_done"] = True
                st.save()
                log.info("CafeF %s: backfill xong, tới %s (trang %d)", zone, oldest, page)
                break
            st.save()
        elif added == 0 or page >= CAFEF_UPDATE_MAX_PAGES:
            break  # chế độ cập nhật: gặp trang toàn bài đã có thì dừng
        if fetched % 50 == 0:
            log.info("CafeF %s: trang %d, tới %s, +%d bài", zone, page, oldest, added_total)
        page += 1
    log.info("CafeF %s: xong lượt này, %d trang, +%d bài mới", zone, fetched, added_total)


# ---------------------------------------------------------------- VnExpress

def parse_vnexpress(html: str, cate: str, day: date, listing_url: str) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")
    out = []
    for item in soup.select("article.item-news"):
        a = item.select_one("h3.title-news a[href]")
        if not a:
            continue
        url = norm_url(a["href"])
        if "vnexpress.net" not in url:
            continue
        desc = item.select_one("p.description")
        out.append({
            "source": "vnexpress", "category": cate, "url": url, "url_hash": url_hash(url),
            "title": a.get("title") or a.get_text(" ", strip=True),
            "sapo": desc.get_text(" ", strip=True) if desc else None,
            # Trang lọc theo ngày không có giờ. Giờ thật sẽ lấy ở lớp 2 (thẻ its_publication của trang bài).
            "published_at": None, "published_date": day.isoformat(),
            "time_precision": "day", "listing_url": listing_url, "crawled_at": now_iso(),
        })
    return out


def crawl_vnexpress_cate(fx: Fetcher, store: Store, cate: str, cate_id: int, start: date, end: date,
                         max_pages: int | None):
    st = State("vnexpress", cate, {"done_days": []})
    done = set(st.data["done_days"])
    recent_cutoff = end - timedelta(days=VNEXPRESS_RECENT_DAYS)
    days = [end - timedelta(days=i) for i in range((end - start).days + 1)]  # mới nhất trước
    todo = [d for d in days if d.isoformat() not in done or d > recent_cutoff]
    log.info("VnExpress %s: %d ngày cần lấy (%d ngày đã xong)", cate, len(todo), len(done))
    fetched = added_total = 0
    for i, day in enumerate(todo, 1):
        lo = int(datetime.combine(day, datetime.min.time(), TZ).timestamp())
        hi = lo + 86399
        seen_today: set[str] = set()
        for page in range(1, VNEXPRESS_MAX_PAGES_PER_DAY + 1):
            if max_pages is not None and fetched >= max_pages:
                log.info("VnExpress %s: dừng theo --max-pages", cate)
                st.save()
                return
            url = (f"https://vnexpress.net/category/day/cateid/{cate_id}/fromdate/{lo}/todate/{hi}"
                   f"/allcate/{cate_id}" + (f"/page/{page}" if page > 1 else ""))
            html = fx.get(url)
            fetched += 1
            recs = parse_vnexpress(html, cate, day, url)
            fresh = [r for r in recs if r["url_hash"] not in seen_today]
            if not fresh:  # hết trang (hoặc trang lặp lại trang trước)
                break
            save_html("vnexpress", cate, f"{day.isoformat()}_p{page:02d}", html)
            seen_today.update(r["url_hash"] for r in fresh)
            added_total += store.add(fresh)
        if day <= recent_cutoff:
            done.add(day.isoformat())
            st.data["done_days"] = sorted(done)
            st.save()
        if i % 50 == 0:
            log.info("VnExpress %s: %d/%d ngày, tới %s, +%d bài", cate, i, len(todo), day, added_total)
    log.info("VnExpress %s: xong lượt này, %d trang, +%d bài mới", cate, fetched, added_total)


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", choices=["cafef", "vnexpress", "all"], default="all")
    ap.add_argument("--start", type=date.fromisoformat, default=date.fromisoformat(START_DATE))
    ap.add_argument("--max-pages", type=int, default=None, help="giới hạn số trang mỗi chuyên mục (để chạy thử)")
    args = ap.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(LOG_DIR / "crawl_news.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    fx = Fetcher()
    today = datetime.now(TZ).date()
    failed = []
    if args.source in ("cafef", "all"):
        store = Store("cafef")
        for zone, zid in CAFEF_ZONES.items():
            try:
                crawl_cafef_zone(fx, store, zone, zid, args.start, args.max_pages)
            except Exception as e:  # một chuyên mục lỗi không làm dừng các chuyên mục khác
                log.error("CafeF %s: %s", zone, e)
                failed.append(f"cafef/{zone}")
        log.info("CafeF: tổng %d bài trong %s", len(store.seen), store.path)
    if args.source in ("vnexpress", "all"):
        store = Store("vnexpress")
        for cate, cid in VNEXPRESS_CATES.items():
            try:
                crawl_vnexpress_cate(fx, store, cate, cid, args.start, today, args.max_pages)
            except Exception as e:
                log.error("VnExpress %s: %s", cate, e)
                failed.append(f"vnexpress/{cate}")
        log.info("VnExpress: tổng %d bài trong %s", len(store.seen), store.path)
    log.info("Xong. %d request. Lỗi: %s", fx.n_requests, failed or "không có")


if __name__ == "__main__":
    main()
