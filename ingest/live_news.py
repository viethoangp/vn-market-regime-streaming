"""Producer live cho tin: đọc RSS của CafeF và VnExpress theo chu kỳ, bài mới -> Kafka <prefix>news.raw + lớp 1.

- Nguồn (docs/NEWS_SOURCES.md): RSS của 4 chuyên mục CafeF lõi và VnExpress Kinh doanh, cùng chuyên mục với crawler
  lớp 1 (ingest/crawl_news.py). RSS có giờ đăng tới phút (đã đối chiếu: trùng giờ trên trang timelinelist của CafeF).
- Bài mới (chưa có trong data/raw/news/listing/<source>.jsonl) được gửi vào Kafka trước, rồi mới ghi vào lớp 1
  (append-only, dùng chung Store với crawl_news, có khóa file nên chạy song song với daily update được).
  Máy tắt giữa hai bước thì lần sau gửi lại bài đó: Kafka nhận ít nhất một lần, phía đọc khử trùng theo url_hash.
- Bản ghi giống lớp 1, thêm via = "rss". Với VnExpress, bản ghi RSS có giờ đăng (time_precision = "minute"),
  tốt hơn trang lọc theo ngày, nên được giữ khi trang lọc theo ngày gặp lại cùng URL.
- Message Kafka cùng định dạng với ingest/replay.py: type = news, các cột lớp 1, event_time = giờ đăng (lấy từ nguồn).
- XML gốc của lần đọc có bài mới được lưu nén ở data/raw/news/listing_html/<source>/rss_<chuyên mục>/.
- Mốc watermark (thêm 16/12, như replay): sau mỗi lượt đọc mà mọi feed đều đọc được, gửi mốc tới mọi partition của
  news.raw với event_time = giờ máy chủ nguồn (header Date của phản hồi RSS, lấy min các feed) trừ WATERMARK_LAG, nghĩa là
  "mọi bài đăng trước mốc này đã được gửi". Job feature tin (streaming/news_features_job.py) nhờ đó biết lúc tính feature
  của phiên d (mốc >= 15:00 phiên d) mà không phải chờ hết thời gian. WATERMARK_LAG chừa thời gian bài mới xuất hiện trên
  RSS chậm hơn giờ đăng. Feed nào lỗi thì lượt đó không gửi mốc.

Chạy (Kafka phải đang chạy; dừng bằng Ctrl+C, chạy lại lúc nào cũng được):
    .venv/bin/python -m ingest.live_news [--interval 90] [--once]
"""
import argparse
import logging
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime

from bs4 import BeautifulSoup

from ingest.config import LOG_DIR
from ingest.crawl_news import TZ, Fetcher, Store, norm_url, now_iso, save_html, url_hash
from ingest.replay import Sender, Topics, ensure_topics

WATERMARK_LAG = timedelta(minutes=10)
FEEDS = [  # (source, category như lớp 1, URL)
    ("cafef", "chung-khoan", "https://cafef.vn/thi-truong-chung-khoan.rss"),
    ("cafef", "vi-mo-dau-tu", "https://cafef.vn/vi-mo-dau-tu.rss"),
    ("cafef", "doanh-nghiep", "https://cafef.vn/doanh-nghiep.rss"),
    ("cafef", "tai-chinh-ngan-hang", "https://cafef.vn/tai-chinh-ngan-hang.rss"),
    ("vnexpress", "kinh-doanh", "https://vnexpress.net/rss/kinh-doanh.rss"),
]
NEWS_FIELDS = ["source", "category", "url_hash", "url", "title", "sapo", "published_at", "time_precision"]
log = logging.getLogger("live_news")


def _text(el, tag: str) -> str | None:
    x = el.find(tag)
    return x.text.strip() if x is not None and x.text else None


def parse_rss(xml: str, source: str, category: str, feed_url: str) -> list[dict]:
    root = ET.fromstring(xml)
    out = []
    for item in root.iter("item"):
        link, title, pub = _text(item, "link"), _text(item, "title"), _text(item, "pubDate")
        if not link or not title or not pub:
            continue
        url = norm_url(link)
        published = parsedate_to_datetime(pub).astimezone(TZ)
        desc = _text(item, "description")
        sapo = BeautifulSoup(desc, "lxml").get_text(" ", strip=True) if desc else None
        out.append({
            "source": source, "category": category, "url": url, "url_hash": url_hash(url),
            "title": BeautifulSoup(title, "lxml").get_text(" ", strip=True),
            "sapo": sapo or None,
            "published_at": published.isoformat(), "published_date": published.date().isoformat(),
            "time_precision": "minute", "listing_url": feed_url, "crawled_at": now_iso(), "via": "rss",
        })
    return out


def news_msg(r: dict) -> dict:
    return {"type": "news", **{k: r.get(k) for k in NEWS_FIELDS}, "event_time": r["published_at"]}


def server_time(resp) -> datetime | None:
    """Giờ máy chủ nguồn (header Date), theo giờ VN; None nếu thiếu."""
    d = resp.headers.get("Date")
    return parsedate_to_datetime(d).astimezone(TZ) if d else None


def watermark_time(times: list) -> datetime | None:
    """Mốc của một lượt đọc: None nếu có feed lỗi hoặc thiếu giờ máy chủ, ngược lại min(giờ máy chủ) - WATERMARK_LAG."""
    if not times or any(t is None for t in times):
        return None
    return min(times) - WATERMARK_LAG


def poll_once(fx: Fetcher, stores: dict[str, Store], tx: Sender, topic: str) -> dict[str, int]:
    counts, times = {}, []
    tx.errors.clear()  # lỗi của lượt trước đã được ghi log
    for source, category, url in FEEDS:
        key = f"{source}/{category}"
        try:
            resp = fx.fetch(url)
            xml = resp.text
            recs = parse_rss(xml, source, category, url)
        except Exception as e:  # một feed lỗi không làm dừng các feed khác
            log.error("%s: %s", key, e)
            counts[key] = -1
            times.append(None)
            continue
        if not recs:
            log.warning("%s: RSS không có bài nào (%d byte)", key, len(xml))
        store = stores[source]
        store.refresh()
        fresh = [r for r in recs if r["url_hash"] not in store.seen]
        if fresh:
            for r in sorted(fresh, key=lambda r: r["published_at"]):
                tx.send(topic, r["url_hash"], news_msg(r))
            tx.flush()
            save_html(source, f"rss_{category}", "rss", xml)
            store.add_new(fresh)
        counts[key] = len(fresh)
        times.append(server_time(resp))
    wm = watermark_time(times)
    if wm is not None:              # sau khi mọi bài của lượt đã gửi và flush
        tx.watermark(topic, wm.isoformat())
        tx.flush()
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--interval", type=float, default=90, help="số giây giữa hai lượt đọc RSS")
    ap.add_argument("--prefix", default="live.")
    ap.add_argument("--once", action="store_true", help="đọc một lượt rồi dừng")
    args = ap.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(LOG_DIR / "live_news.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    topics = Topics.with_prefix(args.prefix)
    ensure_topics(topics)
    fx, tx = Fetcher(), Sender()
    stores = {s: Store(s) for s in sorted({f[0] for f in FEEDS})}
    log.info("Bắt đầu: %d feed, mỗi %.0fs, gửi vào %s", len(FEEDS), args.interval, topics.news)
    while True:
        t0 = time.time()
        try:
            counts = poll_once(fx, stores, tx, topics.news)
            n = sum(c for c in counts.values() if c > 0)
            log.info("+%d bài mới %s", n, {k: v for k, v in counts.items() if v})
        except Exception as e:  # Kafka tạm lỗi: bài chưa ghi vào lớp 1 nên lượt sau gửi lại
            log.error("lượt đọc lỗi: %s", e)
        if args.once:
            break
        time.sleep(max(1.0, args.interval - (time.time() - t0)))


if __name__ == "__main__":
    main()
