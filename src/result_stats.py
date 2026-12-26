"""Thống kê trong phiên hiện tại. Mỗi dòng chỉ thuộc một nhóm tổng quan."""
from pathlib import Path

import pandas as pd
import streamlit as st

from ui_parts import icon

REVIEW = "Cần xem lại"
CLEAR = "Chưa thấy dấu hiệu"
SHORT = "Quá ngắn"
TOXIC = "Lời lẽ xúc phạm"
SPAM = "Tin rác"
BOTH = "Cả hai dấu hiệu"
ALL = "Tất cả"
SINGLE = "Một bình luận"
BATCH = "Nhiều bình luận"


def classify(raw, results, keys):
    """Trả về bảng đọc được và các điều kiện lọc theo đúng thứ tự đầu vào."""
    toxic = results["doc_hai"].eq(1).fillna(False)
    spam = results["spam"].eq(1).fillna(False)
    short = results[["doc_hai", "spam"]].isna().all(axis=1)
    review = toxic | spam
    table = pd.DataFrame({"STT": range(1, len(results)+1), "Bình luận": list(raw),
                          "Kết quả": CLEAR}, index=results.index)
    table.loc[short, "Kết quả"] = SHORT
    table.loc[toxic, "Kết quả"] = "Có dấu hiệu xúc phạm"
    table.loc[spam, "Kết quả"] = "Có dấu hiệu tin rác"
    table.loc[toxic & spam, "Kết quả"] = "Xúc phạm và tin rác"
    masks = {REVIEW: review, CLEAR: ~(short | review), SHORT: short}
    if any(k.startswith("toxic") for k in keys):
        masks[TOXIC] = toxic
    if "spam" in keys:
        masks[SPAM] = spam
    if TOXIC in masks and SPAM in masks:
        masks[BOTH] = toxic & spam
    return table, masks


def number(n):
    return f"{n:,}".replace(",", ".")


def overview(counts):
    total = counts[REVIEW] + counts[CLEAR] + counts[SHORT]
    rows = []
    start = 0
    stops = []
    for name, shade in [(REVIEW, "#e66b4c"), (CLEAR, "#09866e"), (SHORT, "#c1cfcf")]:
        value = counts[name]
        end = start + value * 100 / total
        stops.append(f"{shade} {start:.6f}% {end:.6f}%")
        pct = f"{100*value/total:.1f}".replace(".", ",").removesuffix(",0")
        rows.append(f'<div class="lv-key"><i style="background:{shade}"></i><span>{name}</span>'
                    f'<b>{number(value)}</b><small>{pct}%</small></div>')
        start = end
    breakdown = "".join(
        f'<div class="lv-count"><span>{name}</span><b>{number(counts[name])}</b></div>'
        for name in (TOXIC, SPAM, BOTH) if name in counts)
    if BOTH in counts:
        note = "Câu có cả hai dấu hiệu chỉ được tính một lần trong nhóm cần xem lại."
    elif SPAM in counts:
        note = "Lần này chỉ kiểm tra tin rác trong đánh giá sản phẩm."
    else:
        note = "Lần này chỉ kiểm tra lời lẽ xúc phạm."
    return (f'<div class="lv-summary"><div class="lv-split"><div class="lv-donut" '
            f'style="background:conic-gradient({",".join(stops)})"><div><b>{number(total)}</b>'
            f'<small>bình luận</small></div></div><div class="lv-legend">{"".join(rows)}</div></div>'
            f'<div class="lv-reasons"><strong>Chi tiết cảnh báo</strong>{breakdown}'
            f'<div class="lv-footnote">{note}</div></div></div>')


def statistics_panel(intro):
    state = st.session_state
    options = []
    if "batch_df" in state:
        options.append(BATCH)
    if "res" in state:
        options.append(SINGLE)
    if not options:
        state.pop("stats_dataset", None)
        intro("Thống kê kết quả", "Xem tỷ lệ cảnh báo và tìm những câu cần đọc lại")
        with st.container(key="summary"):
            st.html(f'<div class="lv-wait">{icon("chart")}<strong>Chưa có bình luận để thống kê</strong>'
                    '<p>Kiểm tra một bình luận hoặc tải danh sách ở mục Nhiều bình luận. '
                    'Kết quả sẽ xuất hiện tại đây.</p></div>')
            if state.get("csv") is None and Path("vi_du.csv").is_file():
                with st.container(horizontal=True, horizontal_alignment="center"):
                    st.button("Thử với 7 bình luận mẫu", key="try_stats", type="primary",
                              on_click=use_sample)
        return

    title = st.empty()
    if len(options) > 1:
        preferred = state.get("last_run", BATCH)
        with st.container(key="data_switch"):
            selection = st.radio("Xem kết quả từ", options, index=options.index(preferred),
                                 key="stats_view", horizontal=True, label_visibility="collapsed")
    else:
        selection = options[0]
    if selection == BATCH:
        raw, domain, source = state.batch_info
        results = state.batch_df
        keys = state.batch_key[2]
        dataset = state.batch_key
    else:
        text, keys = state.single_key
        domain = state.single_source
        source = SINGLE
        raw = [text]
        results = pd.DataFrame([state.res[0]])
        dataset = state.single_key

    if state.get("stats_dataset") != dataset:
        state.stats_dataset = dataset
        state.pop("stats_filter", None)
        state.pop("stats_search", None)
    table, masks = classify(raw, results, keys)
    with title.container():
        intro("Thống kê kết quả", f"{source} · {domain}")
    counts = {name: int(mask.sum()) for name, mask in masks.items()}
    st.html(overview(counts))
    with st.container(key="review"):
        st.html(f'<div class="lv-title">{icon("paper")}Danh sách bình luận</div>')
        left, right = st.columns([1, 1.65])
        groups = [ALL, *masks]
        if BOTH not in masks:
            groups.remove(SPAM if SPAM in masks else TOXIC)
        chosen = left.selectbox("Lọc theo kết quả", groups, key="stats_filter")
        query = right.text_input("Tìm trong bình luận", placeholder="Từ khóa",
                                 key="stats_search").strip()
        filtered = table if chosen == ALL else table.loc[masks[chosen]]
        if query:
            filtered = filtered[filtered["Bình luận"].str.contains(query, regex=False, case=False, na=False)]
        if filtered.empty:
            st.caption("Không tìm thấy câu phù hợp. Hãy đổi bộ lọc hoặc từ cần tìm.")
            return
        st.dataframe(filtered, hide_index=True, width="stretch", height="auto",
                     column_config={"STT": st.column_config.NumberColumn(width=60),
                                    "Bình luận": st.column_config.TextColumn(width=720),
                                    "Kết quả": st.column_config.TextColumn(width=212)})
        with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
            st.caption(f"Đang hiện {number(len(filtered))} trong {number(len(table))} bình luận")
            st.download_button("Tải danh sách đang xem", filtered.to_csv(index=False).encode("utf-8-sig"),
                               "binh_luan_da_loc.csv", "text/csv", icon=":material/download:",
                               key="stats_download")


def use_sample():
    st.session_state.use_demo = True
    st.session_state.start_sample = True
