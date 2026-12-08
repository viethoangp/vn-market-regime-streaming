"""App gán nhãn gold (sự kiện + sentiment) theo labeling/guideline.md. Nhiều người gán cùng lúc được.

Chạy: .venv/bin/streamlit run labeling/app.py
- Mỗi người nhập tên ở thanh bên (tên nằm trên URL, lưu bookmark là lần sau vào thẳng).
- Thứ tự bài: 30 bài gán thử → 50 bài gold mọi người cùng gán (đo đồng thuận) → phần gold còn lại chia cho ai gán trước.
- Chỉ hiện tiêu đề + sapo, không link bài gốc, không hiện nhãn của người khác hay của LLM.
- Lưu ngay khi bấm "Lưu", chỉ ghi thêm vào data/labeling/annotations/<tên>.jsonl. Sửa bài cũ = lưu lại.
"""
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labeling.store import (POOL_PATH, all_latest, append, clean_targets, latest, load_listing, load_schema,  # noqa: E402
                            load_tickers, normalize_annotator, queue, suggest_targets, validate)

SET_NAMES = {"trial": "Gán thử", "overlap": "Gold (mọi người cùng gán)", "gold": "Gold"}
SCORES = [-2, -1, 0, 1, 2]

st.set_page_config(page_title="Gán nhãn tin tài chính", layout="wide")


@st.cache_data
def load_pool() -> tuple[pd.DataFrame, pd.DataFrame]:
    pool = pd.read_csv(POOL_PATH, dtype={"url_hash": str})
    return pool, load_listing(set(pool["url_hash"]))


@st.cache_data
def tickers() -> set[str]:
    return load_tickers()


def login() -> str | None:
    name = st.sidebar.text_input("Tên người gán (không dấu, ví dụ: hoang)", value=st.query_params.get("u", ""))
    if not name:
        st.info("Nhập tên ở thanh bên trái để bắt đầu. Đọc kỹ labeling/guideline.md trước khi gán.")
        return None
    try:
        me = normalize_annotator(name)
    except ValueError as e:
        st.sidebar.error(str(e))
        return None
    if st.query_params.get("u") != me:
        st.query_params["u"] = me
    return me


def definitions(schema: dict) -> None:
    with st.expander("Định nghĩa loại sự kiện và thang sentiment"):
        st.table(pd.DataFrame(schema["events"]).rename(columns={"code": "Mã", "name": "Tên", "include": "Gồm", "exclude": "Không gồm"}))
        st.table(pd.Series(schema["sentiment"], name="Nghĩa").rename_axis("Điểm"))
        st.caption("Góc nhìn cổ đông của đối tượng; theo nội dung tin, không theo giọng giật tít; không dùng điều biết về sau. "
                   "Tối đa 3 đối tượng; không có thì để trống. Quá 2 phút chưa quyết: chọn phương án hợp lý nhất và đánh dấu khó.")


def sidebar_progress(pool: pd.DataFrame, q: list[str], mine: dict) -> None:
    sub = pool.set_index("url_hash").loc[q]
    kind = sub["set"].where(~sub["overlap"], "overlap")
    done = kind[kind.index.isin(mine)].value_counts()
    st.sidebar.markdown("**Tiến độ của bạn**")
    for k, total in kind.value_counts().reindex(SET_NAMES).dropna().items():
        st.sidebar.progress(min(done.get(k, 0) / total, 1.0), text=f"{SET_NAMES[k]}: {done.get(k, 0)}/{int(total)}")


def main() -> None:
    schema = load_schema()
    st.sidebar.caption(f"Guideline {schema['guideline_version']}")
    me = login()
    if me is None:
        return
    pool, texts = load_pool()
    q = queue(pool, me, all_latest())
    mine = latest(me)
    sidebar_progress(pool, q, mine)

    if "pos" not in st.session_state or st.session_state.get("pos_user") != me:
        st.session_state.pos = next((i for i, h in enumerate(q) if h not in mine), len(q) - 1)
        st.session_state.pos_user = me
    pos = st.session_state.pos = min(st.session_state.pos, len(q) - 1)
    if st.sidebar.button("Tới bài chưa gán đầu tiên"):
        st.session_state.pos = next((i for i, h in enumerate(q) if h not in mine), pos)
        st.rerun()
    jump = st.sidebar.number_input("Tới bài số", 1, len(q), pos + 1)
    if jump - 1 != pos and st.sidebar.button("Đi"):
        st.session_state.pos = jump - 1
        st.rerun()

    h = q[pos]
    meta, art = pool.set_index("url_hash").loc[h], texts.loc[h]
    prev = mine.get(h)
    kind = "overlap" if meta["overlap"] else meta["set"]
    st.caption(f"Bài {pos + 1}/{len(q)} · {SET_NAMES[kind]} · {art['source']} · {art['published_date']} · `{h}`"
               + (" · **đã gán, lưu lại sẽ sửa**" if prev else ""))
    st.subheader(art["title"])
    sapo = art["sapo"] if isinstance(art["sapo"], str) else ""
    st.write(sapo if sapo.strip() else "_(không có sapo)_")
    definitions(schema)

    if f"t0_{h}" not in st.session_state:
        st.session_state[f"t0_{h}"] = time.time()
    hints = suggest_targets(f"{art['title']} {sapo}", tickers(), schema["market_target"])
    old_t = (prev or {}).get("targets", [])
    names = {e["code"]: f"{e['code']} · {e['name']}" for e in schema["events"]}

    with st.form(f"form_{h}"):
        events = st.multiselect("Sự kiện (thường 1, tối đa 3)", list(names), default=(prev or {}).get("events", []),
                                format_func=names.get, max_selections=schema["max_events"])
        st.markdown("**Sentiment theo đối tượng** (mã, tên ngành, hoặc MARKET; để trống nếu không có)"
                    + (f" · gợi ý: {', '.join(hints)}" if hints else ""))
        rows = []
        for i in range(schema["max_targets"]):
            c1, c2 = st.columns([1, 2])
            old = old_t[i] if i < len(old_t) else {"target": "", "score": 0}
            name = c1.text_input(f"Đối tượng {i + 1}", old["target"], key=f"tg{i}_{h}")
            score = c2.select_slider(f"Điểm {i + 1}", SCORES, old["score"], key=f"sc{i}_{h}")
            rows.append((name, score))
        c1, c2 = st.columns([1, 3])
        hard = c1.checkbox("Khó", (prev or {}).get("hard", False))
        note = c2.text_input("Ghi chú (chỗ khó, đề xuất sửa guideline)", (prev or {}).get("note", ""))
        saved = st.form_submit_button("Lưu và sang bài tiếp", type="primary")

    if saved:
        targets = clean_targets(rows, schema["market_target"])
        errors = validate(events, targets, schema)
        if errors:
            for e in errors:
                st.error(e)
        else:
            append(me, {"url_hash": h, "set": meta["set"], "overlap": bool(meta["overlap"]), "events": events,
                        "targets": targets, "hard": hard, "note": note.strip(), "guideline_version": schema["guideline_version"],
                        "seconds": round(time.time() - st.session_state.pop(f"t0_{h}"), 1), "app": "streamlit-v1"})
            st.session_state.pos = min(pos + 1, len(q) - 1)
            st.toast("Đã lưu")
            st.rerun()

    c1, c2, _ = st.columns([1, 1, 6])
    if c1.button("← Bài trước", disabled=pos == 0):
        st.session_state.pos = pos - 1
        st.rerun()
    if c2.button("Bài sau →", disabled=pos == len(q) - 1):
        st.session_state.pos = pos + 1
        st.rerun()


main()
