"""Data access for the regime dashboard: forecasts from TimescaleDB (or the daily JSONL), prices and realized labels
from the processed parquet files. Pure pandas helpers are kept separate from I/O so they can be unit-tested."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from ingest.config import DATA_DIR, PROCESSED_DIR

CLASSES = ["bull", "bear", "sideways", "high_vol"]
PROBA_COLS = [f"p_{c}" for c in CLASSES]
DAILY_SOURCE = "daily (file)"  # forecasts written by serving/daily_forecast.py, not by the streaming pipeline
DAILY_PATH = DATA_DIR / "predictions" / "regime_daily.jsonl"

FORECAST_COLS = ["session_date", "horizon", "model_id", "label", *PROBA_COLS, "via", "batch_rows", "latency_ms",
                 "server_ms", "feature_at", "created_at"]


def db_connect():
    import psycopg
    return psycopg.connect(host=os.getenv("TSDB_HOST", "localhost"), port=os.getenv("TSDB_PORT", "5433"),
                           user=os.getenv("TSDB_USER", "se363"), password=os.environ["TSDB_PASSWORD"],
                           dbname=os.getenv("TSDB_DB", "se363"), connect_timeout=5)


def _query(sql: str, params: tuple = ()) -> pd.DataFrame:
    with db_connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d.name for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


def db_runs() -> pd.DataFrame:
    return _query("SELECT run, horizon, count(*) AS n, min(session_date) AS first, max(session_date) AS last, "
                  "max(created_at) AS updated FROM regime_forecast GROUP BY run, horizon ORDER BY updated DESC")


def db_forecasts(run: str) -> pd.DataFrame:
    # Latest row per (session, horizon, model): a restarted job may write a session twice with different ts.
    df = _query(f"SELECT DISTINCT ON (session_date, horizon, model_id) {', '.join(FORECAST_COLS)} FROM regime_forecast "
                "WHERE run = %s ORDER BY session_date, horizon, model_id, created_at DESC", (run,))
    return normalize_forecasts(df)


def load_daily(path: Path = DAILY_PATH) -> pd.DataFrame:
    """Daily JSONL (append-only): keep the newest record per (date, horizon, model)."""
    if not path.exists():
        return normalize_forecasts(pd.DataFrame(columns=FORECAST_COLS))
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rows.append({"session_date": r["date"], "horizon": r["horizon"], "model_id": r["model_id"], "label": r["label"],
                     **{f"p_{c}": r["proba"][c] for c in CLASSES}, "via": r.get("via"), "mode": r.get("mode"),
                     "created_at": r.get("created_at")})
    df = normalize_forecasts(pd.DataFrame(rows))
    return (df.sort_values("created_at").drop_duplicates(["session_date", "horizon", "model_id"], keep="last")
            .sort_values(["session_date", "horizon"]).reset_index(drop=True))


TRACKS = {"price": "Model chính (chỉ giá)", "full": "Đủ 4 nguồn: giá + sự kiện + sentiment + entity (minh họa)"}


def track_of(model_id) -> str:
    """Track of a model id: models/regime/train_full.py names its models ...-full-vN."""
    return "full" if "-full-" in str(model_id) else "price"


def compare_tracks(df: pd.DataFrame) -> pd.DataFrame:
    """One row per session: label (and its probability) of the main model next to the four-source model."""
    d = df.assign(p=[r[f"p_{r['label']}"] for _, r in df.iterrows()])
    out = d.pivot_table(index="session_date", columns="track", values=["label", "p"], aggfunc="last")
    out.columns = [f"{v}_{t}" for v, t in out.columns]
    if {"label_price", "label_full"} <= set(out.columns):
        out["same"] = (out["label_price"] == out["label_full"]).where(out["label_full"].notna() & out["label_price"].notna())
    return out.sort_index(ascending=False).reset_index()


def normalize_forecasts(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in FORECAST_COLS:
        if c not in df:
            df[c] = None
    df["track"] = df["model_id"].map(track_of)
    df["session_date"] = pd.to_datetime(df["session_date"])
    df["horizon"] = df["horizon"].astype("int64")
    for c in [*PROBA_COLS, "latency_ms", "server_ms"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["feature_at", "created_at"]:
        df[c] = pd.to_datetime(df[c], utc=True, errors="coerce", format="ISO8601")
    # End-to-end: feature computed by the feature job -> forecast row committed to the database.
    df["e2e_s"] = (df["created_at"] - df["feature_at"]).dt.total_seconds()
    return df


def load_vnindex() -> pd.DataFrame:
    eod = pd.read_parquet(PROCESSED_DIR / "eod" / "eod.parquet", columns=["ticker", "date", "close"],
                          filters=[("ticker", "==", "VNINDEX")])
    return eod.assign(date=pd.to_datetime(eod["date"]))[["date", "close"]].sort_values("date").reset_index(drop=True)


def load_realized() -> pd.DataFrame:
    lab = pd.read_parquet(PROCESSED_DIR / "labels" / "regime_vnindex.parquet",
                          columns=["date", "horizon", "label", "label_end_date"])
    return lab.assign(date=pd.to_datetime(lab["date"])).rename(columns={"date": "session_date", "label": "realized"})


def with_realized(fc: pd.DataFrame, realized: pd.DataFrame) -> pd.DataFrame:
    """Attach the realized forward label; NaN while the H-session window is still open."""
    out = fc.merge(realized, on=["session_date", "horizon"], how="left")
    out["hit"] = (out["label"] == out["realized"]).where(out["realized"].notna())
    return out


def scoreboard(df: pd.DataFrame) -> dict:
    scored = df[df["realized"].notna()]
    return {"n": len(df), "scored": len(scored), "pending": len(df) - len(scored),
            "hits": int(scored["hit"].sum()) if len(scored) else 0,
            "accuracy": float(scored["hit"].mean()) if len(scored) else None}


def latency_summary(df: pd.DataFrame) -> pd.DataFrame:
    """p50 / p95 / max per latency column, skipping sources that do not record it (e.g. the daily file)."""
    rows = []
    for col, name in [("server_ms", "API xử lý (ms)"), ("latency_ms", "Request từ Spark (ms)"),
                      ("e2e_s", "Feature → database (s)")]:
        s = df[col].dropna()
        if len(s):
            rows.append({"chỉ số": name, "p50": s.quantile(0.5), "p95": s.quantile(0.95), "max": s.max(), "n": len(s)})
    return pd.DataFrame(rows)
