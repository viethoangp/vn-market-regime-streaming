"""App gán nhãn gold (sự kiện + sentiment) theo labeling/guideline.md. Nhiều người gán cùng lúc được.

Chạy: .venv/bin/streamlit run labeling/app.py
- Mỗi người nhập tên ở thanh bên (tên nằm trên URL, lưu bookmark là lần sau vào thẳng).
- Thứ tự bài: 30 bài gán thử → 50 bài gold mọi người cùng gán (đo đồng thuận) → phần gold còn lại chia cho ai gán trước.
- Chỉ hiện tiêu đề + sapo, không link bài gốc, không hiện nhãn của người khác hay của LLM.
- Lưu ngay khi bấm "Lưu", chỉ ghi thêm vào data/labeling/annotations/<tên>.jsonl. Sửa bài cũ = lưu lại.
- Đặt LABEL_APP_PASSWORD trong .env thì phải nhập mật khẩu trước (dùng khi mở app ra ngoài qua tunnel).
"""
import hmac
import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labeling import adjudicate as adj  # noqa: E402
from labeling.store import (POOL_PATH, all_latest, append, build_catalog, clean_targets, label_of, latest,  # noqa: E402
                            load_listing, load_schema, load_stocks, normalize_annotator, queue, suggest_targets, validate)

GUIDELINE_PATH = Path(__file__).resolve().parent / "guideline.md"
SET_NAMES = {"trial": "Gán thử", "overlap": "Gold (mọi người cùng gán)", "gold": "Gold"}
SCORES = [-2, -1, 0, 1, 2]

st.set_page_config(page_title="Gán nhãn tin tài chính", layout="wide")


@st.cache_data
def load_pool() -> tuple[pd.DataFrame, pd.DataFrame]:
    pool = pd.read_csv(POOL_PATH, dtype={"url_hash": str})
    return pool, load_listing(set(pool["url_hash"]))


@st.cache_data
def stocks() -> pd.DataFrame:
    return load_stocks()


def password_ok() -> bool:
    """Cổng mật khẩu khi LABEL_APP_PASSWORD được đặt (chạy qua tunnel); chạy local không đặt thì bỏ qua."""
    secret = os.getenv("LABEL_APP_PASSWORD", "")
    if not secret or st.session_state.get("auth_ok"):
        return True
    pw = st.text_input("Mật khẩu", type="password")
    if pw and hmac.compare_digest(pw.encode(), secret.encode()):
        st.session_state["auth_ok"] = True
        st.rerun()
    if pw:
        time.sleep(1)
        st.error("Sai mật khẩu")
    return False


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
        st.table(pd.DataFrame(schema["events"]).rename(columns={"code": "Mã", "name": "Tên", "group": "Nhóm", "include": "Gồm", "exclude": "Không gồm"}))
        st.table(pd.Series(schema["sentiment"], name="Nghĩa").rename_axis("Điểm"))
        st.caption("Góc nhìn cổ đông của đối tượng; theo nội dung tin, không theo giọng giật tít; không dùng điều biết về sau. "
                   "Tối đa 3 đối tượng; không có thì để trống. Quá 2 phút chưa quyết: chọn phương án hợp lý nhất và đánh dấu khó.")
    with st.expander("Toàn văn guideline (labeling/guideline.md)"):
        st.markdown(GUIDELINE_PATH.read_text(encoding="utf-8"))


def sidebar_progress(pool: pd.DataFrame, q: list[str], mine: dict) -> None:
    sub = pool.set_index("url_hash").loc[q]
    kind = sub["set"].where(~sub["overlap"], "overlap")
    done = kind[kind.index.isin(mine)].value_counts()
    st.sidebar.markdown("**Tiến độ của bạn**")
    for k, total in kind.value_counts().reindex(SET_NAMES).dropna().items():
        st.sidebar.progress(min(done.get(k, 0) / total, 1.0), text=f"{SET_NAMES[k]}: {done.get(k, 0)}/{int(total)}")


def label_form(h: str, prev: dict | None, art: pd.Series, sapo: str, schema: dict, submit: str,
               key: str = "") -> dict | None:
    """Form gán nhãn một bài, điền sẵn từ prev. Bấm lưu và hợp lệ -> {events, targets, hard, needs_body, note}."""
    hints = suggest_targets(f"{art['title']} {sapo}", set(stocks()["ticker"]), schema["market_target"])
    catalog = build_catalog(schema, stocks())
    options = list(catalog)
    old_t = (prev or {}).get("targets", [])
    names = {e["code"]: f"{e['code']} · {e['name']}" for e in schema["events"]}
    k = f"{key}{h}"

    with st.form(f"form_{k}"):
        events = st.multiselect("Sự kiện (thường 1, tối đa 3)", list(names), default=(prev or {}).get("events", []),
                                format_func=names.get, max_selections=schema["max_events"])
        st.markdown("**Sentiment theo đối tượng** (để trống nếu không có). Gõ để tìm mã, tên công ty, `Ngành: ...` hoặc "
                    "MARKET; công ty ngoài VN100 thì gõ tên rồi Enter" + (f" · gợi ý: {', '.join(hints)}" if hints else ""))
        rows = []
        for i in range(schema["max_targets"]):
            c1, c2 = st.columns([1, 1])
            old = old_t[i] if i < len(old_t) else None
            cur = label_of(old, catalog) if old else None
            opts = options if cur is None or cur in catalog else [cur, *options]
            value = c1.selectbox(f"Đối tượng {i + 1}", opts, index=None if cur is None else opts.index(cur),
                                 placeholder="(trống)", accept_new_options=True, key=f"tg{i}_{k}")
            score = c2.select_slider(f"Điểm {i + 1}", SCORES, old["score"] if old else 0, key=f"sc{i}_{k}")
            rows.append((value, score))
        c1, c2, c3 = st.columns([1, 1, 3])
        hard = c1.checkbox("Khó", (prev or {}).get("hard", False))
        needs_body = c2.checkbox("Cần đọc thân bài mới chắc", (prev or {}).get("needs_body", False),
                                 help="Tiêu đề + sapo không đủ thông tin để gán chắc chắn (giấu tên đối tượng, thiếu số liệu, ...)")
        note = c3.text_input("Ghi chú (chỗ khó, đề xuất sửa guideline)", (prev or {}).get("note", ""))
        saved = st.form_submit_button(submit, type="primary")

    if not saved:
        return None
    targets = clean_targets(rows, catalog, schema)
    errors = validate(events, targets, schema)
    for e in errors:
        st.error(e)
    if errors:
        return None
    return {"events": events, "targets": targets, "hard": hard, "needs_body": needs_body, "note": note.strip()}


def show_label(title: str, rec: dict, names: dict[str, str], reasons: list[str]) -> None:
    st.markdown(f"**{title}**")
    ev = ", ".join(names.get(e, e) for e in rec.get("events") or [])
    st.markdown(("🔸 " if "event" in reasons else "") + f"Sự kiện: {ev}")
    tg = rec.get("targets") or []
    mark = "🔸 " if {"targets", "sentiment"} & set(reasons) else ""
    st.markdown(mark + "Đối tượng: " + ("; ".join(f"{t['target']} ({t['type']}) {t['score']:+d}" for t in tg) or "(trống)"))
    flags = [x for x, on in (("khó", rec.get("hard")), ("cần thân bài", rec.get("needs_body"))) if on]
    if flags or rec.get("note"):
        st.caption(" · ".join(flags + ([f"ghi chú: {rec['note']}"] if rec.get("note") else [])))


def adjudicate_page(me: str, schema: dict) -> None:
    """Phân xử bài lệch giữa nhãn của mình và người gán thứ hai; quyết định ghi vào data/labeling/adjudicated/<me>.jsonl."""
    hashes = adj.gold_hashes()
    mine, second = latest(me), adj.read_latest(adj.SECOND_PATH)
    todo = adj.disputes(mine, second, hashes)
    order = [h for h in hashes if h in todo]
    decisions = adj.read_latest(adj.ADJ_DIR / f"{me}.jsonl")
    done = sum(h in decisions for h in order)
    st.sidebar.progress(done / max(len(order), 1), text=f"Đã phân xử: {done}/{len(order)}")
    if not order:
        st.info("Không có bài lệch.")
        return
    if "adj_pos" not in st.session_state:
        st.session_state.adj_pos = next((i for i, h in enumerate(order) if h not in decisions), 0)
    if st.sidebar.button("Tới bài chưa phân xử đầu tiên"):
        st.session_state.adj_pos = next((i for i, h in enumerate(order) if h not in decisions), st.session_state.adj_pos)
        st.rerun()
    pos = st.session_state.adj_pos = min(st.session_state.adj_pos, len(order) - 1)
    if done == len(order):
        st.success("Đã phân xử hết. Báo Claude để xuất bộ gold và chấm.")

    h = order[pos]
    _, texts = load_pool()
    art, a, b = texts.loc[h], mine[h], second[h]
    reasons, prev = todo[h], decisions.get(h)
    why = {"event": "loại sự kiện", "targets": "danh sách đối tượng", "sentiment": "điểm sentiment"}
    st.caption(f"Bài lệch {pos + 1}/{len(order)} · lệch: {', '.join(why[r] for r in reasons)} · {art['source']} · "
               f"{art['published_date']} · `{h}`" + (f" · **đã quyết: {prev['decision']}**" if prev else ""))
    st.subheader(art["title"])
    sapo = art["sapo"] if isinstance(art["sapo"], str) else ""
    st.write(sapo if sapo.strip() else "_(không có sapo)_")
    definitions(schema)
    names = {e["code"]: f"{e['code']} · {e['name']}" for e in schema["events"]}
    c1, c2 = st.columns(2)
    with c1:
        show_label("Nhãn của bạn", a, names, reasons)
    with c2:
        show_label("Nhãn người gán thứ hai (Claude)", b, names, reasons)

    def save(decision: str, rec: dict) -> None:
        adj.append_decision(adj.decision_record(h, a, rec["events"], rec["targets"], decision, me, reasons,
                                                rec.get("note", "")))
        st.session_state.adj_pos = min(pos + 1, len(order) - 1)
        st.toast("Đã lưu quyết định")
        st.rerun()

    c1, c2, _ = st.columns([1, 1, 3])
    if c1.button("Giữ nhãn của tôi", type="primary"):
        save("primary", {**a, "note": ""})
    if c2.button("Lấy nhãn Claude"):
        save("second", {**b, "note": ""})
    st.markdown("Hoặc sửa lại (điền sẵn nhãn của bạn, hoặc quyết định đã lưu):")
    base = {**(prev or a), "hard": a.get("hard"), "needs_body": a.get("needs_body")}
    out = label_form(h, base, art, sapo, schema, "Lưu bản đã sửa", key="adj_")
    if out is not None:
        save("edited", out)

    c1, c2, _ = st.columns([1, 1, 6])
    if c1.button("← Bài trước", disabled=pos == 0, key="adj_prev"):
        st.session_state.adj_pos = pos - 1
        st.rerun()
    if c2.button("Bài sau →", disabled=pos == len(order) - 1, key="adj_next"):
        st.session_state.adj_pos = pos + 1
        st.rerun()


def main() -> None:
    if not password_ok():
        return
    schema = load_schema()
    st.sidebar.caption(f"Guideline {schema['guideline_version']}")
    me = login()
    if me is None:
        return
    if me == adj.PRIMARY and st.sidebar.radio("Chế độ", ["Gán nhãn", "Phân xử gold"], index=1) == "Phân xử gold":
        adjudicate_page(me, schema)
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
    out = label_form(h, prev, art, sapo, schema, "Lưu và sang bài tiếp")
    if out is not None:
        append(me, {"url_hash": h, "set": meta["set"], "overlap": bool(meta["overlap"]), **out,
                    "guideline_version": schema["guideline_version"],
                    "seconds": round(time.time() - st.session_state.pop(f"t0_{h}"), 1), "app": "streamlit-v2"})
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
