"""Producer live cho giá: trong giờ giao dịch, mỗi --interval giây chụp bảng giá -> nến ngày tạm tính -> Kafka.

Mỗi lượt (2 request tới API Vietcap):
  - bảng giá của các mã trong stock_list.csv: POST /price/symbols/getList, một lần gọi cho cả rổ
    (mở cửa, cao, thấp, giá khớp, khối lượng cộng dồn từ đầu phiên)
  - nến ngày đang chạy của VNINDEX: gap-chart ONE_DAY (giá trị giao dịch tính bằng triệu đồng, đổi sang đồng như
    features/clean_eod.py)
  -> mỗi mã một nến ngày tạm tính (provisional = true) gửi vào <prefix>market.bars, đúng định dạng nến của
     ingest/replay.py, rồi một bản ghi session_snapshot (n_bars, as_of). Bảng giá là số cộng dồn nên mỗi lượt
     thay thế lượt trước; bỏ lỡ vài lượt không sao.
  Từ 15:30: một lượt chốt (provisional = false) rồi bản ghi session_close như replay. Chốt muộn vì API còn cộng thêm
  khối lượng/giá trị vào nến ngày của VNINDEX sau 15:00 (16/12/2026: lúc 15:00 thiếu 3,9 % so với EOD); lượt chốt chỉ
  gửi khi khối lượng và giá trị VNINDEX giống lượt đọc trước đó (cách --interval giây), quá FINAL_DEADLINE (16:00) thì chốt
  luôn. Job Spark streaming/market_features_job.py tính feature của phiên khi nhận session_close (giống replay).

Làm sạch giống features/clean_eod.py: value của cổ phiếu = close × volume; volume = 0 -> no_trade (giá lấy giá tham chiếu);
|log(close / close phiên trước)| > 0,16 -> suspect_jump. Giá phiên trước lấy từ data/processed/eod/eod.parquet.

Lịch sử cho job Spark: khi khởi động, gửi các phiên đã có trong eod.parquet mà chưa gửi (lần đầu: WINDOW phiên gần nhất)
dưới dạng warmup (job chỉ lưu vào trạng thái, không tính feature), vì feature cần WINDOW phiên quá khứ. Cách này cũng bù
các ngày máy tắt trong giờ giao dịch (sau khi daily update đã cập nhật eod.parquet).

Thời điểm (event_time, as_of) lấy từ dữ liệu nguồn, không lấy giờ máy; giờ máy chỉ dùng để hẹn lịch chạy.
Ảnh chụp thô (các trường đã dùng) ghi thêm vào data/raw/live/bars/<ngày>.jsonl. Trạng thái: data/raw/live/state/bars.json.

Chạy (Kafka phải đang chạy; dừng bằng Ctrl+C, chạy lại lúc nào cũng được):
    .venv/bin/python -m ingest.live_bars [--interval 60] [--once] [--exit-after-close]
"""
import argparse
import json
import logging
import math
import time
from datetime import date, datetime, timedelta
from datetime import time as dtime
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from features.market import WINDOW
from ingest import vci
from ingest.config import LOG_DIR, MARKET_TZ, RAW_DIR
from ingest.replay import CLOSE_KEY, Sender, Topics, _bar_msg, close_time, ensure_topics, load_bars

TZ = ZoneInfo(MARKET_TZ)
LIVE_DIR = RAW_DIR / "live"
STATE_PATH = LIVE_DIR / "state" / "bars.json"
INDEX = "VNINDEX"
JUMP_LOG_RET = 0.16              # như features/clean_eod.py
MILLION_VND_MAX = 1e10
# Giờ máy (giờ VN) dùng để hẹn lịch: chụp trong hai đợt khớp lệnh (thêm 1 phút cho lệnh trễ), chốt sau 15:00.
WINDOWS = [(dtime(9, 0), dtime(11, 31)), (dtime(13, 0), dtime(14, 46))]
SESSION_END = dtime(15, 0)       # hết giờ giao dịch (khớp lệnh + thỏa thuận)
FINAL_AT = dtime(15, 30)         # bắt đầu thử chốt
FINAL_DEADLINE = dtime(16, 0)    # tới giờ này số liệu VNINDEX vẫn đổi: chốt luôn, ghi cảnh báo
NO_SESSION_AFTER = dtime(9, 45)  # tới giờ này VNINDEX vẫn chưa có nến hôm nay: coi như ngày nghỉ
log = logging.getLogger("live_bars")


# ---------------------------------------------------------------- dữ liệu nguồn

def fetch_board(symbols: list[str]) -> list[dict]:
    """Bảng giá của cả rổ trong một lần gọi. Trả về phần matchPrice của từng mã."""
    for attempt in range(1, vci.MAX_RETRIES + 1):
        try:
            r = requests.post(vci.BASE + "/price/symbols/getList", headers=vci.HEADERS,
                              json={"symbols": symbols}, timeout=30)
            r.raise_for_status()
            return [x["matchPrice"] for x in r.json() if x.get("matchPrice")]
        except (requests.RequestException, ValueError, KeyError) as e:
            log.warning("bảng giá lỗi (lần %d/%d): %s", attempt, vci.MAX_RETRIES, e)
            time.sleep(vci.SLEEP_SECONDS * 2 ** attempt)
    raise RuntimeError("không lấy được bảng giá")


def fetch_index_day() -> dict | None:
    """Nến ngày mới nhất của VNINDEX (có thể là phiên đang chạy)."""
    r = vci.ohlcv(INDEX, "ONE_DAY", int(time.time()) + 86400, 1)
    if not r or not r.get("t"):
        return None
    ts = int(r["t"][-1])
    value = (r.get("accumulatedValue") or [None])[-1]
    return {"date": datetime.fromtimestamp(ts, TZ).date(), "open": float(r["o"][-1]), "high": float(r["h"][-1]),
            "low": float(r["l"][-1]), "close": float(r["c"][-1]), "volume": int(r["v"][-1]),
            "value_api": None if value is None else float(value)}


# ---------------------------------------------------------------- nến tạm tính

def _flags(ticker: str, close: float, volume: int, prev_close: dict[str, float]) -> tuple[bool, bool]:
    prev = prev_close.get(ticker)
    jump = bool(prev and close > 0 and abs(math.log(close / prev)) > JUMP_LOG_RET)
    return volume == 0, jump


def board_to_bars(board: list[dict], index_day: dict, day: date, prev_close: dict[str, float],
                  tickers: set[str]) -> tuple[list[dict], str]:
    """Bảng giá + nến VNINDEX -> các nến ngày tạm tính (cột như eod.parquet) và as_of (giờ nguồn, ISO, giờ VN)."""
    bars, times = [], []
    for m in board:
        t = m.get("symbol")
        if t not in tickers:
            continue
        vol = int(m.get("accumulatedVolume") or 0)
        ref = float(m.get("referencePrice") or 0)
        if vol > 0:
            close = float(m["matchPrice"])
            open_ = float(m.get("openPrice") or m.get("firstTimeMatchPrice") or close)
            high = float(m.get("highest") or close)
            low = float(m.get("lowest") or close)
        else:  # chưa khớp lệnh nào (kể cả đợt ATO: matchPrice lúc này chỉ là giá dự kiến)
            close = open_ = high = low = ref
        if close <= 0:
            continue
        high, low = max(high, open_, close), min(low, open_, close)
        no_trade, jump = _flags(t, close, vol, prev_close)
        bars.append({"ticker": t, "date": day, "open": open_, "high": high, "low": low, "close": close,
                     "volume": vol, "value": close * vol, "no_trade": no_trade, "suspect_jump": jump})
        if m.get("time"):
            times.append(pd.Timestamp(m["time"]))
    ix = index_day
    v = ix["value_api"]
    value = v * 1e6 if v is not None and v < MILLION_VND_MAX else v
    no_trade, jump = _flags(INDEX, ix["close"], ix["volume"], prev_close)
    bars.append({"ticker": INDEX, "date": day, "open": ix["open"], "high": ix["high"], "low": ix["low"],
                 "close": ix["close"], "volume": ix["volume"], "value": value, "no_trade": no_trade, "suspect_jump": jump})
    as_of = max(times).tz_convert(TZ).isoformat() if times else close_time(pd.Timestamp(day)).isoformat()
    return sorted(bars, key=lambda b: b["ticker"]), as_of


def bar_msg(b: dict, as_of: str, provisional: bool) -> dict:
    msg = _bar_msg({**b, "date": pd.Timestamp(b["date"])})
    return {**msg, "event_time": as_of if provisional else msg["event_time"], "as_of": as_of, "provisional": provisional}


# ---------------------------------------------------------------- lịch

def phase(now: datetime) -> str:
    """pre / open / lunch / wait_final / final, theo giờ máy (giờ VN). Ngày cuối tuần: closed."""
    if now.weekday() >= 5:
        return "closed"
    t = now.time()
    if t < WINDOWS[0][0]:
        return "pre"
    if any(a <= t < b for a, b in WINDOWS):
        return "open"
    if t < WINDOWS[1][0]:
        return "lunch"
    return "wait_final" if t < FINAL_AT else "final"


def seconds_until(now: datetime, t: dtime, next_day: bool = False) -> float:
    target = datetime.combine(now.date() + timedelta(days=int(next_day)), t, TZ)
    return max(1.0, (target - now).total_seconds())


# ---------------------------------------------------------------- trạng thái + warmup

def load_state() -> dict:
    return json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}


def save_state(st: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(STATE_PATH)


def send_history(tx: Sender, topics: Topics, eod: pd.DataFrame, st: dict, today: date) -> int:
    """Gửi (dạng warmup) các phiên trong eod.parquet trước hôm nay mà chưa gửi. Trả về số phiên đã gửi."""
    sessions = sorted(d for d in eod.loc[eod["ticker"] == INDEX, "date"].unique() if pd.Timestamp(d).date() < today)
    last = st.get("last_session_sent")
    todo = [pd.Timestamp(d) for d in sessions if last is None or pd.Timestamp(d).date() > date.fromisoformat(last)]
    if last is None:
        todo = todo[-WINDOW:]
    by_date = dict(tuple(eod[eod["date"].isin(todo)].groupby("date")))
    for d in todo:
        day = by_date[d].to_dict("records")
        for r in day:
            tx.send(topics.bars, r["ticker"], _bar_msg(r))
        tx.send(topics.bars, CLOSE_KEY, {"type": "session_close", "date": d.strftime("%Y-%m-%d"), "n_bars": len(day),
                                         "event_time": close_time(d).isoformat(), "warmup": True})
    if todo:
        tx.flush()
        st["last_session_sent"] = todo[-1].strftime("%Y-%m-%d")
        save_state(st)
    return len(todo)


# ---------------------------------------------------------------- vòng chạy

class LiveBars:
    def __init__(self, prefix: str):
        self.topics = Topics.with_prefix(prefix)
        ensure_topics(self.topics)
        self.tx = Sender()
        self.st = load_state()
        self.tickers = set(pd.read_csv(RAW_DIR / "stock_list.csv")["ticker"])
        self.day: date | None = None
        self.last_as_of: str | None = None
        self.final_probe: tuple | None = None   # (volume, value_api) VNINDEX ở lượt thử chốt trước

    def start_day(self, today: date) -> None:
        """Đầu mỗi ngày: đọc lại eod.parquet (daily update có thể vừa cập nhật), gửi bù lịch sử, tính giá phiên trước."""
        self.eod = load_bars()
        past = self.eod[self.eod["date"] < pd.Timestamp(today)]
        self.prev = past.sort_values("date").groupby("ticker")["close"].last().to_dict()
        self.day, self.last_as_of, self.final_probe = today, None, None
        n = send_history(self.tx, self.topics, self.eod, self.st, today)
        last_eod = self.eod["date"].max().date()
        log.info("lịch sử: gửi %d phiên warmup, eod.parquet tới %s, đã gửi tới %s", n, last_eod,
                 self.st.get("last_session_sent"))
        if (today - last_eod).days > 4:
            log.warning("eod.parquet chỉ tới %s: chạy daily update trước, nếu không feature hôm nay thiếu phiên", last_eod)

    def tick(self, today: date, final: bool, force: bool = False) -> str:
        """Một lượt chụp. Trả về: no_session_yet / unchanged / settling / sent / closed.

        Lượt chốt (final) chỉ gửi khi khối lượng và giá trị VNINDEX không đổi so với lượt thử chốt trước, trừ khi force."""
        if self.st.get("closed") == today.isoformat():
            return "closed"
        index_day = fetch_index_day()
        if index_day is None or index_day["date"] != today:
            return "no_session_yet"
        if final:
            probe = (index_day["volume"], index_day["value_api"])
            if probe != self.final_probe and not force:
                log.info("chờ số liệu VNINDEX ổn định: volume %s, value %s", *probe)
                self.final_probe = probe
                return "settling"
            if probe != self.final_probe:
                log.warning("tới %s số liệu VNINDEX vẫn đổi, chốt luôn: volume %s", FINAL_DEADLINE, probe[0])
        board = fetch_board(sorted(self.tickers))
        bars, as_of = board_to_bars(board, index_day, today, self.prev, self.tickers)
        self._save_raw(today, board, index_day, as_of)
        if as_of == self.last_as_of and not final:
            return "unchanged"
        self.tx.errors.clear()
        for b in bars:
            self.tx.send(self.topics.bars, b["ticker"], bar_msg(b, as_of, provisional=not final))
        d = today.isoformat()
        if final:
            self.tx.send(self.topics.bars, CLOSE_KEY, {"type": "session_close", "date": d, "n_bars": len(bars),
                                                       "event_time": close_time(pd.Timestamp(today)).isoformat(),
                                                       "warmup": False, "as_of": as_of})
        else:
            self.tx.send(self.topics.bars, CLOSE_KEY, {"type": "session_snapshot", "date": d, "n_bars": len(bars),
                                                       "event_time": as_of})
        self.tx.flush()
        self.last_as_of = as_of
        ix = next(b for b in bars if b["ticker"] == INDEX)
        log.info("%s %s: %d nến, VNINDEX %.2f, as_of %s", "chốt" if final else "tạm", d, len(bars), ix["close"], as_of)
        if final:
            self.st.update(closed=d, last_session_sent=d)
            save_state(self.st)
            return "closed"
        return "sent"

    def _save_raw(self, today: date, board: list[dict], index_day: dict, as_of: str) -> None:
        keep = ["symbol", "matchPrice", "openPrice", "firstTimeMatchPrice", "highest", "lowest", "accumulatedVolume",
                "accumulatedValue", "referencePrice", "session", "time"]
        path = LIVE_DIR / "bars" / f"{today.isoformat()}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"fetched_at": datetime.now(TZ).isoformat(timespec="seconds"), "as_of": as_of,
               "index": {**index_day, "date": index_day["date"].isoformat()},
               "board": [{k: m.get(k) for k in keep} for m in board]}
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run(args) -> None:
    lb = LiveBars(args.prefix)
    if args.once:
        today = datetime.now(TZ).date()
        lb.start_day(today)
        log.info("kết quả: %s", lb.tick(today, final=False))
        return
    while True:
        now = datetime.now(TZ)
        today, ph = now.date(), phase(now)
        wait = args.interval
        try:
            if lb.day != today and ph != "closed":
                lb.start_day(today)
            if ph == "closed":
                wait = seconds_until(now, WINDOWS[0][0], next_day=True)
            elif ph == "pre":
                wait = seconds_until(now, WINDOWS[0][0])
            elif ph == "lunch":
                wait = seconds_until(now, WINDOWS[1][0])
            elif ph == "wait_final":
                wait = seconds_until(now, FINAL_AT)
            else:
                res = lb.tick(today, final=(ph == "final"), force=now.time() >= FINAL_DEADLINE)
                if res == "no_session_yet" and (ph == "final" or now.time() >= NO_SESSION_AFTER):
                    log.info("%s: VNINDEX không có nến hôm nay, coi như ngày nghỉ", today)
                    res = "closed"
                if res == "closed":
                    if args.exit_after_close:
                        return
                    wait = seconds_until(now, WINDOWS[0][0], next_day=True)
        except Exception as e:  # mạng/API/Kafka lỗi tạm thời: thử lại lượt sau
            log.error("lượt chụp lỗi: %s", e)
        if wait > 300:
            log.info("nghỉ tới %s", (now + timedelta(seconds=wait)).strftime("%a %d/%m %H:%M"))
        time.sleep(wait)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--interval", type=float, default=60, help="số giây giữa hai lượt chụp trong phiên")
    ap.add_argument("--prefix", default="live.")
    ap.add_argument("--once", action="store_true", help="chụp một lượt tạm tính rồi dừng (bỏ qua lịch, để thử)")
    ap.add_argument("--exit-after-close", action="store_true", help="dừng sau khi chốt phiên hôm nay")
    args = ap.parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(LOG_DIR / "live_bars.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    run(args)


if __name__ == "__main__":
    main()
