"""Parity test cho nhánh tin: Spark (news_enrich_job + news_features_job) phải trùng với offline.

1. Gán nhãn: mỗi bài trong <prefix>news.enriched so với models.news.enrich.enrich chạy offline (cùng ONNX fp32 trên CPU) trên
   đúng các bài replay đã gửi (ingest.replay.load_news + bucket_news). Nhãn sự kiện, nhóm, danh sách mã, is_market phải
   trùng; sentiment lệch <= ATOL_SENT (chỉ do thứ tự cộng số thực khi gom lô khác nhau).
   Ghi thêm mức khớp với bảng offline đã gán bằng PyTorch GPU (data/processed/news/enriched__<model>.parquet), chỉ để tham khảo.
2. Feature: mỗi phiên trong <prefix>news.features so với features.events.news_features chạy offline trên các bài offline
   ở bước 1 và cùng lịch phiên (các phiên replay), lệch <= ATOL_FEAT.
Ghi eval/parity_news.json. Mã thoát 1 nếu không khớp.

Chạy sau ingest.replay + 4 job (market_features, news_enrich, news_features):
    .venv/bin/python scripts/parity_news.py --prefix rp2. --start 2026-10-01 --end 2026-11-30
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from features.events import FEATURES, news_features  # noqa: E402
from ingest.config import PROCESSED_DIR  # noqa: E402
from ingest.replay import bucket_news, load_bars, load_news  # noqa: E402
from scripts.parity_market_features import read_topic  # noqa: E402

ATOL_SENT = 1e-4
ATOL_FEAT = 1e-4
OUT = ROOT / "eval" / "parity_news.json"


def replayed_articles(start: str, end: str) -> tuple[pd.DataFrame, list[pd.Timestamp]]:
    bars = load_bars()
    sessions = [pd.Timestamp(d) for d in sorted(bars.loc[bars["ticker"] == "VNINDEX", "date"].unique())
                if pd.Timestamp(start) <= d <= pd.Timestamp(end)]
    parts = bucket_news(load_news(sessions[0], sessions[-1]), sessions)
    arts = pd.concat(parts.values(), ignore_index=True)
    arts["event_time"] = arts["event_time"].map(lambda t: t.isoformat())
    arts["published_date"] = arts["event_time"].str[:10]          # như news_enrich_job
    arts["published_at"] = arts["published_at"].where(arts["published_at"].notna(), None)
    return arts, sessions


def main() -> None:
    from models.news.enrich import OnnxScorer, enrich
    from features.entities import default_linker

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prefix", default="rp2.")
    ap.add_argument("--start", default="2026-10-01")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--model-id", default="news-v1")
    args = ap.parse_args()

    stream = [r for r in read_topic(f"{args.prefix}news.enriched") if r.get("type") == "news"]
    sdf = pd.DataFrame(stream).drop_duplicates("url_hash", keep="last").set_index("url_hash")
    arts, sessions = replayed_articles(args.start, args.end)
    t0 = time.time()
    off = enrich(arts, OnnxScorer(ROOT / "data" / "models" / "news" / args.model_id, threads=os.cpu_count()), default_linker())
    off = off.set_index("url_hash")
    t_off = time.time() - t0
    common = off.index.intersection(sdf.index)
    o, s = off.loc[common], sdf.loc[common]
    tick = lambda ts: sorted(x["ticker"] for x in ts)  # noqa: E731
    sent_pairs = [(a["sent"], b["sent"]) for x, y in zip(o["ticker_sents"], s["ticker_sents"])
                  for a, b in zip(sorted(x, key=lambda z: z["ticker"]), sorted(y, key=lambda z: z["ticker"]))]
    enrich_res = {
        "n_offline": len(off), "n_stream": len(sdf), "n_common": len(common),
        "missing_in_stream": len(off.index.difference(sdf.index)), "extra_in_stream": len(sdf.index.difference(off.index)),
        "event_equal": float((o["event"] == s["event"]).mean()), "group_equal": float((o["group"] == s["group"]).mean()),
        "tickers_equal": float(np.mean([tick(a) == tick(b) for a, b in zip(o["ticker_sents"], s["ticker_sents"])])),
        "is_market_equal": float((o["is_market"].astype(bool) == s["is_market"].astype(bool)).mean()),
        "mkt_sent_max_abs_diff": float(np.abs(o["mkt_sent"].astype(float) - s["mkt_sent"].astype(float)).max()),
        "ticker_sent_max_abs_diff": float(max((abs(a - b) for a, b in sent_pairs), default=0.0)),
        "offline_seconds": round(t_off, 1),
    }
    ref_path = PROCESSED_DIR / "news" / f"enriched__{args.model_id}.parquet"
    if ref_path.exists():
        ref = pd.read_parquet(ref_path, columns=["url_hash", "event", "mkt_sent"]).set_index("url_hash")
        c2 = ref.index.intersection(s.index)
        enrich_res["vs_torch_gpu_table"] = {"n": len(c2), "event_equal": float((ref.loc[c2, "event"] == s.loc[c2, "event"]).mean()),
                                            "mkt_sent_max_abs_diff": float(np.abs(ref.loc[c2, "mkt_sent"] - s.loc[c2, "mkt_sent"]).max())}
    lat = (pd.to_datetime(s["enriched_at"], utc=True) - pd.to_datetime(s["kafka_ts"], utc=True)).dt.total_seconds()
    enrich_res["stream_latency_s"] = {"p50": float(lat.quantile(0.5)), "p95": float(lat.quantile(0.95)),
                                      "enrich_ms_per_article_median": float(s["enrich_ms"].median()),
                                      "n_workers": int(s["worker"].nunique())}

    feats_stream = {r["date"]: r for r in read_topic(f"{args.prefix}news.features")}
    off_feat = news_features(off.reset_index(), pd.DatetimeIndex(sessions))
    rows = []
    for d in sessions:
        k = d.strftime("%Y-%m-%d")
        if k not in feats_stream:
            rows.append({"date": k, "missing": True})
            continue
        a = np.array([np.nan if feats_stream[k]["features"][f] is None else feats_stream[k]["features"][f] for f in FEATURES], float)
        b = off_feat.loc[d, FEATURES].to_numpy(float)
        rows.append({"date": k, "missing": False, "max_abs_diff": float(np.nanmax(np.abs(a - b))),
                     "nan_equal": bool((np.isnan(a) == np.isnan(b)).all()), "forced": feats_stream[k].get("forced")})
    fr = pd.DataFrame(rows)
    feat_res = {"n_sessions": len(sessions), "n_stream": len(feats_stream), "n_missing": int(fr["missing"].sum()),
                "max_abs_diff": float(fr["max_abs_diff"].max()) if "max_abs_diff" in fr else None,
                "nan_equal": bool(fr.get("nan_equal", pd.Series([True])).fillna(True).all()),
                "n_forced": int(fr.get("forced", pd.Series(dtype=bool)).fillna(False).sum())}
    ok = (enrich_res["missing_in_stream"] == 0 and enrich_res["event_equal"] == 1 and enrich_res["tickers_equal"] == 1
          and enrich_res["is_market_equal"] == 1 and enrich_res["mkt_sent_max_abs_diff"] <= ATOL_SENT
          and enrich_res["ticker_sent_max_abs_diff"] <= ATOL_SENT and feat_res["n_missing"] == 0
          and feat_res["max_abs_diff"] is not None and feat_res["max_abs_diff"] <= ATOL_FEAT and feat_res["nan_equal"])
    res = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "prefix": args.prefix, "start": args.start,
           "end": args.end, "atol_sent": ATOL_SENT, "atol_feat": ATOL_FEAT, "enrich": enrich_res, "features": feat_res, "ok": bool(ok)}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
