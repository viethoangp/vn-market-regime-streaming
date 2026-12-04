"""Kiểm tra luồng Kafka -> Spark -> Kafka bằng giá EOD thật, so kết quả với pandas chạy ngoài Docker.

Cần chạy trước: docker compose up -d --build
Chạy: .venv/bin/python scripts/smoke_kafka_spark.py
Mỗi lần chạy dùng topic riêng (smoke.in.<giờ>, smoke.out.<giờ>) và xóa topic khi xong.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
from confluent_kafka import Consumer, Producer
from confluent_kafka.admin import AdminClient, NewTopic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from features.clean_eod import clean_one, load_raw  # noqa: E402

BOOTSTRAP = "localhost:9094"
TICKERS = ["FPT", "VCB", "HPG", "SSI", "VHM"]
N_DAYS = 250
COLS = ["ticker", "date", "open", "high", "low", "close", "volume", "value_api"]


def produce(topic: str) -> dict[str, dict]:
    failed = []
    p = Producer({"bootstrap.servers": BOOTSTRAP, "enable.idempotence": True})
    expected = {}
    for t in TICKERS:
        df = load_raw(t).tail(N_DAYS).reset_index(drop=True)
        c = clean_one(df, is_index=False)
        expected[t] = {"n": len(c), "volume": int(c["volume"].sum()), "value": float(c["value"].sum())}
        for rec in df[COLS].assign(date=df["date"].dt.strftime("%Y-%m-%d")).to_dict("records"):
            p.produce(topic, key=t, value=json.dumps(rec), on_delivery=lambda err, _: failed.append(err) if err else None)
    if p.flush(30) or failed:
        raise RuntimeError(f"gửi Kafka lỗi: {failed[:3] or 'hết thời gian chờ'}")
    return expected


def consume(topic: str, n: int, timeout: float = 30) -> list[dict]:
    c = Consumer({"bootstrap.servers": BOOTSTRAP, "group.id": topic, "auto.offset.reset": "earliest",
                  "enable.auto.commit": False})
    c.subscribe([topic])
    out, end = [], time.time() + timeout
    while len(out) < n and time.time() < end:
        m = c.poll(1.0)
        if m is not None and not m.error():
            out.append(json.loads(m.value()))
    c.close()
    return out


def main() -> None:
    stamp = time.strftime("%Y%m%d%H%M%S")
    tin, tout = f"smoke.in.{stamp}", f"smoke.out.{stamp}"
    admin = AdminClient({"bootstrap.servers": BOOTSTRAP})
    for f in admin.create_topics([NewTopic(tin, 3, 1), NewTopic(tout, 1, 1)]).values():
        f.result(30)
    try:
        expected = produce(tin)
        print(f"1. Đã gửi {sum(e['n'] for e in expected.values())} nến của {len(TICKERS)} mã vào {tin}")
        t0 = time.time()
        r = subprocess.run(["docker", "compose", "exec", "-T", "spark-master", "spark-submit", "--master",
                            "spark://spark-master:7077", "--conf", "spark.driver.host=spark-master",
                            "/app/streaming/smoke_job.py", tin, tout], cwd=ROOT, capture_output=True, text=True, timeout=300)
        if r.returncode:
            sys.exit(f"spark-submit lỗi (mã {r.returncode}):\n{(r.stdout + r.stderr)[-4000:]}")
        print(f"2. Spark chạy xong sau {time.time() - t0:.0f}s")
        got = {g["ticker"]: g for g in consume(tout, len(TICKERS))}
        if set(got) != set(TICKERS):
            sys.exit(f"3. Thiếu kết quả: {sorted(set(TICKERS) - set(got))}")
        for t, e in expected.items():
            g = got[t]
            if g["n"] != e["n"] or g["volume"] != e["volume"] or abs(g["value"] / e["value"] - 1) > 1e-12:
                sys.exit(f"3. {t}: Spark {g} khác offline {e}")
        g = got[TICKERS[0]]
        print(f"3. Kết quả Spark khớp offline cho cả {len(got)} mã")
        print(f"   executor: Python {g['python']}, pandas {g['pandas']}; ngoài Docker: pandas {pd.__version__}")
        print("OK")
    finally:
        for f in admin.delete_topics([tin, tout]).values():
            f.result(30)


if __name__ == "__main__":
    main()
