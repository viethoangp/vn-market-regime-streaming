"""Regime dashboard: VN-Index with forecast regimes, class probabilities, realized-label scoreboard and pipeline latency.

Chạy ngoài Docker: .venv/bin/streamlit run dashboard/app.py --server.port 8502
Trong Docker:      docker compose up -d dashboard  -> http://localhost:8502
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard.data import (CLASSES, DAILY_SOURCE, PROBA_COLS, TRACKS, compare_tracks, db_forecasts, db_runs,  # noqa: E402
                            latency_summary, load_daily, load_realized, load_vnindex, scoreboard, with_realized)

# Categorical slots 1-4 of the reference palette, fixed order (never re-assigned when a class is absent).
COLORS = {"bull": "#257de0", "bear": "#f47230", "sideways": "#00b894", "high_vol": "#f2a600"}
NAMES = {"bull": "Tăng (bull)", "bear": "Giảm (bear)", "sideways": "Đi ngang (sideways)", "high_vol": "Biến động mạnh (high_vol)"}
SCALE = alt.Scale(domain=CLASSES, range=[COLORS[c] for c in CLASSES])

st.set_page_config(page_title="VN-Index regime", layout="wide")


@st.cache_data(ttl=5, show_spinner=False)
def get_runs() -> pd.DataFrame:
    return db_runs()


@st.cache_data(ttl=5, show_spinner=False)
def get_forecasts(source: str) -> pd.DataFrame:
    return load_daily() if source == DAILY_SOURCE else db_forecasts(source)


@st.cache_data(ttl=600, show_spinner=False)
def get_reference() -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_vnindex(), load_realized()


def sources() -> tuple[list[str], str | None]:
    try:
        runs = get_runs()
        return [*runs["run"].drop_duplicates().tolist(), DAILY_SOURCE], None
    except Exception as e:  # database down: the daily file still works
        return [DAILY_SOURCE], f"Không kết nối được TimescaleDB ({type(e).__name__}); chỉ xem được dự báo hằng ngày từ file."


# ---------- sidebar ----------
st.sidebar.title("Regime VN-Index")
options, db_error = sources()
if db_error:
    st.sidebar.warning(db_error)
source = st.sidebar.selectbox("Nguồn dự báo", options, help="Các run trong TimescaleDB (replay, live, ...) hoặc file "
                              "dự báo hằng ngày của serving/daily_forecast.py")
horizon = st.sidebar.radio("Horizon (phiên)", [20, 5], horizontal=True)
refresh = st.sidebar.select_slider("Tự làm mới", options=[0, 2, 5, 10, 30], value=5,
                                   format_func=lambda s: "tắt" if s == 0 else f"{s} giây")


def latest_tiles(df: pd.DataFrame) -> None:
    cols = st.columns(4)
    for i, h in enumerate([20, 5]):
        d = df[df["horizon"] == h]
        if d.empty:
            cols[2 * i].metric(f"H = {h}", "chưa có")
            continue
        last = d.iloc[-1]
        p = last[f"p_{last['label']}"]
        cols[2 * i].metric(f"Dự báo mới nhất H = {h}", NAMES[last["label"]], f"xác suất {p:.0%}", delta_color="off")
        status = ("chờ kết quả" if pd.isna(last.get("realized")) else
                  f"thực tế: {last['realized']} ({'đúng' if last['hit'] else 'sai'})")
        cols[2 * i + 1].metric(f"Phiên {last['session_date']:%d/%m/%Y}", status)


def price_chart(fc: pd.DataFrame, px: pd.DataFrame) -> alt.Chart:
    lo, hi = fc["session_date"].min(), fc["session_date"].max()
    px = px[(px["date"] >= lo - pd.Timedelta(days=30)) & (px["date"] <= hi + pd.Timedelta(days=45))]
    pts = fc.merge(px, left_on="session_date", right_on="date")
    base = alt.Chart(px).encode(x=alt.X("date:T", title=None))
    line = base.mark_line(color="#8a8a8a", strokeWidth=2).encode(
        y=alt.Y("close:Q", title="VN-Index", scale=alt.Scale(zero=False)))
    dots = alt.Chart(pts).mark_circle(size=80, opacity=1, stroke="white", strokeWidth=2).encode(
        x="session_date:T", y="close:Q", color=alt.Color("label:N", scale=SCALE, title="Regime dự báo"),
        tooltip=[alt.Tooltip("session_date:T", title="Phiên", format="%d/%m/%Y"),
                 alt.Tooltip("close:Q", title="VN-Index", format=",.2f"), alt.Tooltip("label:N", title="Dự báo"),
                 alt.Tooltip("realized:N", title="Thực tế"),
                 *[alt.Tooltip(f"p_{c}:Q", title=c, format=".0%") for c in CLASSES]])
    return (line + dots).properties(height=320).interactive(bind_y=False)


def strip_chart(fc: pd.DataFrame) -> alt.Chart:
    long = pd.concat([fc.assign(row="Dự báo", regime=fc["label"]),
                      fc[fc["realized"].notna()].assign(row="Thực tế", regime=fc["realized"])])
    return alt.Chart(long).mark_tick(thickness=6, size=22).encode(
        x=alt.X("session_date:T", title=None), y=alt.Y("row:N", title=None, sort=["Dự báo", "Thực tế"]),
        color=alt.Color("regime:N", scale=SCALE, legend=None),
        tooltip=[alt.Tooltip("session_date:T", title="Phiên", format="%d/%m/%Y"), alt.Tooltip("row:N", title=" "),
                 alt.Tooltip("regime:N", title="Regime")]).properties(height=90)


def proba_chart(fc: pd.DataFrame) -> alt.Chart:
    long = fc.melt(id_vars=["session_date"], value_vars=PROBA_COLS, var_name="cls", value_name="p")
    long["cls"] = long["cls"].str.removeprefix("p_")
    hover = alt.selection_point(fields=["session_date"], nearest=True, on="pointerover", empty=False)
    base = alt.Chart(long).encode(x=alt.X("session_date:T", title=None))
    lines = base.mark_line(strokeWidth=2).encode(
        y=alt.Y("p:Q", title="Xác suất", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("cls:N", scale=SCALE, title="Lớp"))
    rule = base.mark_rule(color="#8a8a8a").encode(
        opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
        tooltip=[alt.Tooltip("session_date:T", title="Phiên", format="%d/%m/%Y")]).add_params(hover)
    points = lines.mark_point(size=60, filled=True).encode(opacity=alt.condition(hover, alt.value(1), alt.value(0)),
                                                           tooltip=["cls:N", alt.Tooltip("p:Q", format=".1%")])
    return (lines + rule + points).properties(height=260)


def latency_chart(fc: pd.DataFrame) -> alt.Chart:
    d = fc.dropna(subset=["e2e_s"])
    return alt.Chart(d).mark_line(point=alt.OverlayMarkDef(size=40), strokeWidth=2, color=COLORS["bull"]).encode(
        x=alt.X("created_at:T", title="Thời điểm ghi database"), y=alt.Y("e2e_s:Q", title="Feature → database (giây)"),
        tooltip=[alt.Tooltip("session_date:T", title="Phiên", format="%d/%m/%Y"), alt.Tooltip("e2e_s:Q", format=".2f"),
                 alt.Tooltip("latency_ms:Q", title="request (ms)", format=".1f"),
                 alt.Tooltip("server_ms:Q", title="API (ms)", format=".1f")]).properties(height=220)


def body() -> None:
    try:
        fc = get_forecasts(source)
    except Exception as e:
        st.error(f"Không đọc được dự báo từ '{source}': {e}")
        return
    if fc.empty:
        st.info("Nguồn này chưa có dự báo. Chạy replay + job Spark (scripts/run_forecast.sh) hoặc daily_forecast.")
        return
    px, realized = get_reference()
    fc = with_realized(fc, realized)
    both = fc[fc["horizon"] == horizon]
    tracks = [t for t in TRACKS if t in set(fc["track"])]
    track = tracks[0]
    if len(tracks) > 1:
        track = st.radio("Model", tracks, format_func=TRACKS.get, horizontal=True)
    if track == "full":
        st.caption("Model đủ 4 nguồn chạy song song để minh họa luồng dữ liệu giá + tin; trên val không tốt hơn model "
                   "chính (chỉ giá), nên model chính vẫn là kết quả của hệ thống.")
    fc = fc[fc["track"] == track]
    latest_tiles(fc)

    d = fc[fc["horizon"] == horizon].sort_values("session_date")
    if d.empty:
        st.info(f"Nguồn này chưa có dự báo H = {horizon}.")
        return
    st.subheader(f"VN-Index và regime dự báo, H = {horizon} phiên")
    st.altair_chart(price_chart(d, px), width="stretch")
    st.altair_chart(strip_chart(d), width="stretch")
    st.caption("Mỗi chấm là một phiên, màu là regime model dự báo cho H phiên tới. Dải dưới so dự báo với nhãn thực tế; "
               "phiên chưa đủ H phiên sau đó thì chưa có nhãn thực tế (chờ kết quả).")

    st.subheader("Xác suất theo thời gian")
    st.altair_chart(proba_chart(d), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Chấm điểm")
        s = scoreboard(d)
        a, b, c = st.columns(3)
        a.metric("Phiên đã có nhãn", s["scored"])
        b.metric("Đúng", f"{s['hits']}/{s['scored']}" if s["scored"] else "–",
                 f"{s['accuracy']:.0%}" if s["accuracy"] is not None else None, delta_color="off")
        c.metric("Chờ kết quả", s["pending"])
        scored = d[d["realized"].notna()]
        if len(scored):
            cm = pd.crosstab(scored["realized"], scored["label"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
            st.dataframe(cm.rename_axis(index="thực tế \\ dự báo"), width="stretch")
        st.caption("Số phiên ít nên tỉ lệ đúng chỉ để minh họa; đánh giá chính là macro-F1 trên tập test offline.")
    with right:
        st.subheader("Độ trễ pipeline")
        lat = latency_summary(d)
        if lat.empty:
            st.caption("Nguồn này không ghi độ trễ (dự báo hằng ngày chạy offline, không qua Spark).")
        else:
            st.dataframe(lat.style.format({"p50": "{:.2f}", "p95": "{:.2f}", "max": "{:.2f}"}), hide_index=True,
                         width="stretch")
            st.altair_chart(latency_chart(d), width="stretch")

    if len(tracks) > 1:
        with st.expander(f"So sánh hai model theo phiên, H = {horizon}"):
            cmp = compare_tracks(both)
            st.dataframe(cmp.rename(columns={"label_price": "model chính", "p_price": "xác suất (chính)",
                                             "label_full": "đủ 4 nguồn", "p_full": "xác suất (4 nguồn)",
                                             "same": "trùng"}),
                         hide_index=True, width="stretch")

    with st.expander("Bảng dữ liệu"):
        show = ["session_date", "model_id", "label", "realized", *PROBA_COLS, "via", "e2e_s", "server_ms", "created_at"]
        st.dataframe(d[[c for c in show if c in d]].sort_values("session_date", ascending=False), hide_index=True,
                     width="stretch")


st.fragment(run_every=refresh or None)(body)()
