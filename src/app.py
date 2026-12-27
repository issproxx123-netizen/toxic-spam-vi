"""Chạy từ thư mục gốc bằng python -m streamlit run src/app.py."""
from pathlib import Path
from html import escape
import hashlib
import io
import time

import pandas as pd
import streamlit as st

from result_stats import BATCH, SINGLE, statistics_panel
from inference import analyze_frame, clean, evaluate, load_all
from ui_parts import (APP_NAME, CSS, MARK, contributions, positive_terms, intro as intro_html, highlight_html, icon, masthead,
                      result_card, text_html)

research = st.query_params.get("view") == "research"
page = "Thực nghiệm" if research else "Kiểm tra bình luận"
st.set_page_config(page_title=f"{APP_NAME} · {page}", page_icon=MARK, layout="wide")
st.html(CSS)
st.html(Path(__file__).with_name("interface.css"))
with st.container(key="masthead"):
    st.html(masthead())
    with st.popover("Hướng dẫn", icon=":material/help_outline:", type="tertiary", key="guide"):
        st.markdown("**Chọn đúng nơi đăng**")
        st.write("Tin tức và mạng xã hội kiểm tra lời lẽ xúc phạm. Đánh giá sản phẩm chỉ tìm tin rác.")
        st.markdown("**Kiểm tra nhiều câu**")
        st.write("Mỗi dòng trong tệp CSV là một bình luận. Bạn cũng có thể dùng 7 câu mẫu có sẵn.")
        st.markdown("**Đọc và lưu kết quả**")
        st.write("Mở Thống kê kết quả để lọc và tải danh sách trước khi tải lại trang.")


@st.cache_resource(show_spinner="Đang chuẩn bị bộ lọc…")
def models_for_session():
    return load_all()


def intro(title, description):
    st.html(f'<div class="lv-intro lv-compact"><div><h1>{escape(title)}</h1>'
            f'<p>{escape(description)}</p></div></div>')


def heading(name, label):
    st.html(f'<div class="lv-title">{icon(name)}{label}</div>', width="content")


def example(text):
    st.session_state.text = text
    st.session_state.auto_run = bool(text)


def reset_batch():
    st.session_state.pop("batch_seconds", None)
    st.session_state.pop("batch_df", None)
    st.session_state.pop("batch_key", None)
    st.session_state.pop("batch_info", None)


NEWS, SOCIAL, PRODUCT = "Tin tức", "Mạng xã hội", "Đánh giá sản phẩm"
NAMES = {"ViCTSD": NEWS, "ViHSD": SOCIAL}
REVIEWS = [("Khen sản phẩm", "Giao hàng nhanh, sản phẩm đúng mô tả, shop tư vấn nhiệt tình"),
           ("Quảng cáo", "Mua ngay giảm giá 50% liên hệ zalo để nhận ưu đãi nhé mọi người"),
           ("Lời cảm ơn", "Cảm ơn bạn")]
TALK = [("Đồng tình", "Tôi đồng ý với ý kiến này"),
        ("Xúc phạm", "Bạn đúng là đồ ngu, chẳng hiểu gì cả"),
        ("Góp ý", "Bài viết nên ghi rõ nguồn số liệu.")]


def source(prefix, models):
    domains = [NEWS] + ([SOCIAL] if "toxic_social" in models else []) + [PRODUCT]
    return st.radio("Nơi đăng bình luận", domains, horizontal=True, key=prefix+"_source",
                    label_visibility="collapsed")


def filters(prefix, domain):
    if domain == PRODUCT:
        st.html('<div class="lv-mode">Chỉ kiểm tra tin rác</div>', width="content")
        return ("spam",), REVIEWS
    key = "toxic_social" if domain == SOCIAL else "toxic"
    extra = st.checkbox("Kiểm tra thêm tin rác", key=prefix+"_extra",
                        help="Bình thường ứng dụng chỉ tìm lời lẽ xúc phạm. Bật tùy chọn này để tìm cả tin rác.")
    if extra and prefix == "batch":
        st.caption(EXTRA_NOTE)
    return ((key, "spam"), REVIEWS) if extra else ((key,), TALK)


EXTRA_NOTE = ("Chỉ cảnh báo tin rác khi bộ lọc sản phẩm và dấu hiệu quảng cáo cùng xuất hiện. "
              "Có thể bỏ sót quảng cáo viết gián tiếp.")


def feedback_panel(raw, domain, keys, row):
    """Mỗi người duyệt giữ một nhãn đối chiếu cho mỗi nội dung và cấu hình trong phiên."""
    reviews = st.session_state.setdefault("reviews", {})
    signature = (domain, keys, raw)
    if st.session_state.get("review_key") != signature:
        st.session_state.review_key = signature
        st.session_state.pop("corrected_label", None)
    choices = ["Bình thường"]
    if domain != PRODUCT:
        choices.append("Xúc phạm")
    if "spam" in keys:
        choices.append("Tin rác")
    if len(keys) == 2:
        choices.append("Xúc phạm và tin rác")
    choices.append("Chưa đủ ngữ cảnh")
    with st.expander("Ghi nhận đánh giá của bạn"):
        st.caption("Chỉ lưu trong phiên này. Tải CSV trước khi đóng trang. Phản hồi không tự thay đổi mô hình.")
        previous = reviews.get(signature, {}).get("nguoi_duyet")
        label = st.selectbox("Bạn đánh giá câu này thế nào?", choices,
                             index=choices.index(previous) if previous else None,
                             key="corrected_label", placeholder="Chọn kết quả")
        if st.button("Lưu đánh giá", key="save_review", disabled=label is None):
            reviews[signature] = dict(nguon=domain, bo_loc="+".join(keys), binh_luan=raw,
                                      may_du_doan=row["ket_luan"], nguoi_duyet=label)
        if signature in reviews:
            st.caption("Đã lưu cho câu này · " + reviews[signature]["nguoi_duyet"])
        if reviews:
            frame = pd.DataFrame(reviews.values())
            frame["binh_luan"] = frame.binh_luan.map(
                lambda s: "'" + s if s.lstrip().startswith(("=", "+", "-", "@")) else s)
            st.download_button(f"Tải {len(reviews)} đánh giá", frame.to_csv(index=False).encode("utf-8-sig"),
                               "phan_hoi_CommentLens.csv", "text/csv", key="export_reviews")


def detail_panel(models, raw, details, ms):
    with st.expander("Xem cách kiểm tra"):
        st.write("SVM dựa vào các từ và cụm từ. BiLSTM đọc câu theo hai chiều để xét thêm ngữ cảnh. "
                 "Cột cuối cho biết ứng dụng chọn kết quả nào.")
        words = clean(raw).split()
        colors = [[0.] * len(words), [0.] * len(words)]
        table = []
        for key, d in details.items():
            spam = key == "spam"
            label = "Tin rác" if spam else "Xúc phạm"
            answer = ["Không", "Có"]
            table.append({"Nội dung": label, "SVM": answer[d['svm'][0]],
                          "BiLSTM": answer[d['net'][0]], "Kết quả": answer[d['verdict'][0]]})
            if d['verdict'][0]:
                colors[int(spam)] = contributions(*models[key][:2], words, clean(raw))
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
        st.caption(" · ".join(f"{r['Nội dung']} dùng {d['method']}" for r, d in zip(table, details.values()))
                   + f" · {ms:.0f} ms")
        for key, d in details.items():
            if "signals" in d:
                if d["signals"][0]:
                    st.text("Dấu hiệu quảng cáo tìm thấy trong câu: “" + d["signals"][0] + "”.")
                elif d["ungated"][0]:
                    st.caption("Bộ lọc sản phẩm nghi ngờ tin rác. Câu thiếu dấu hiệu quảng cáo nên ứng dụng bỏ cảnh báo này.")
            if d["verdict"][0]:
                terms = positive_terms(*models[key][:2], clean(raw))
                label = "Tin rác" if key == "spam" else "Xúc phạm"
                if terms:
                    st.text(label + " · Từ và cụm từ làm tăng điểm SVM: " + ", ".join(terms))
                if d["svm"][0] != d["net"][0]:
                    st.caption(label + " · Hai mô hình cho kết quả khác nhau. Nên đọc cả đoạn hội thoại.")
        if len(words) > 128:
            st.caption("Câu dài. BiLSTM chỉ đọc 128 phần đầu, SVM xét toàn bộ nội dung.")
        hl, kinds = highlight_html(words, *colors)
        if kinds:
            st.html(text_html(hl, kinds))


def single_panel(models):
    current = st.session_state.get("single_source", NEWS)
    if current == PRODUCT:
        description = "Tìm dấu hiệu tin rác trong đánh giá sản phẩm"
    else:
        target = "lời lẽ xúc phạm và tin rác" if st.session_state.get("single_extra") else "lời lẽ xúc phạm"
        location = "trên mạng xã hội" if current == SOCIAL else "dưới bài báo"
        description = f"Tìm {target} trong bình luận {location}"
    st.html(intro_html("Kiểm tra bình luận", description))
    editor, side = st.columns([1.64, 1], gap="medium")
    with editor, st.container(key="editor"):
        with st.container(key="editor_title", horizontal=True, vertical_alignment="center",
                          horizontal_alignment="distribute"):
            heading("edit", "Bình luận của bạn")
            if st.session_state.get("text"):
                st.button("Xóa", type="tertiary", icon=":material/close:", key="wipe",
                          on_click=example, args=("",))
        domain = source("single", models)
        with st.container(key="compose"):
            raw = st.text_area("Nội dung bình luận", key="text", height=168,
                               label_visibility="collapsed",
                               placeholder="Nhập bình luận có ít nhất hai từ…")
            with st.container(key="actions", horizontal=True, vertical_alignment="center",
                              horizontal_alignment="distribute"):
                keys, examples = filters("single", domain)
                go = st.button("Kiểm tra", type="primary", key="go",
                               icon=":material/arrow_forward:", icon_position="right")
        if len(keys) > 1:
            st.caption(EXTRA_NOTE)
    with side, st.container(key="result"):
        signature = (raw, keys)
        if st.session_state.get("single_key") != signature:
            st.session_state.pop("res", None)
        auto = st.session_state.pop("auto_run", False)
        if go or auto:
            start = time.perf_counter()
            rows, details = evaluate(models, [raw], keys)
            st.session_state.single_key = signature
            st.session_state.last_run = SINGLE
            st.session_state.pop("stats_view", None)
            st.session_state.res = (rows[0], details, (time.perf_counter()-start)*1000)
        result = st.session_state.get("res")
        if result is None:
            heading("chat", "Thử câu mẫu")
            st.html('<p class="lv-hint">Chọn một câu để xem kết quả ngay</p>')
            with st.container(key="samples"):
                for i, (name, text) in enumerate(examples):
                    st.button(f"**{name}**  \n{text}", key=f"eg{i}", on_click=example,
                              args=(text,), width="stretch")
            return
        row, details, ms = result
        heading("scan", "Kết quả kiểm tra")
        st.html(result_card(row))
        if details:
            detail_panel(models, raw, details, ms)
        feedback_panel(raw, domain, keys, row)


def batch_panel(models):
    intro("Kiểm tra nhiều bình luận", "Chọn nơi đăng, sau đó tải tệp CSV lên hoặc dùng danh sách mẫu")
    with st.container(key="multi"):
        upload, guide = st.columns([1.64, 1], gap="medium")
        input_panel = upload.container(key="upload")
        with input_panel:
            heading("stack", "Danh sách bình luận")
            domain = source("batch", models)
            keys, _ = filters("batch", domain)
            start_sample = st.session_state.pop("start_sample", False)
            up = st.file_uploader("Tệp bình luận CSV", type=["csv"], key="csv", label_visibility="collapsed")
            sample = None
            if up is None:
                if Path("vi_du.csv").is_file() and st.checkbox("Dùng 7 bình luận mẫu", key="use_demo"):
                    sample = Path("vi_du.csv")
                elif Path("data/raw/youtube_comments.csv").is_file() and st.checkbox("Dùng bình luận YouTube có sẵn"):
                    sample = Path("data/raw/youtube_comments.csv")
        output_panel = guide.container(key="file_help")
        if up is None and not sample:
            guide_for_csv(output_panel)
            reset_batch()
            return
        with input_panel:
            parsed = read_comments(up, sample)
            if parsed is None:
                guide_for_csv(output_panel)
                return
            df, col, file_hash = parsed
            signature = (file_hash, col, keys)
            if st.session_state.get("batch_key") != signature:
                reset_batch()
            run_batch = st.button(f"Kiểm tra {len(df)} bình luận", key="run_batch", type="primary",
                                  icon=":material/arrow_forward:", icon_position="right")
        if run_batch or (start_sample and sample == Path("vi_du.csv")):
            with output_panel, st.spinner("Đang kiểm tra…"):
                start = time.perf_counter()
                st.session_state.batch_df = analyze_frame(df, col, keys, models)
                st.session_state.batch_seconds = time.perf_counter() - start
                st.session_state.batch_key = signature
                src = ("7 bình luận mẫu" if sample == Path("vi_du.csv") else
                       "Bình luận YouTube" if sample else "Tệp của bạn")
                st.session_state.batch_info = (df[col], domain, src)
                st.session_state.last_run = BATCH
                st.session_state.pop("stats_view", None)
        out = st.session_state.get("batch_df")
        with output_panel:
            if out is None:
                heading("talk", "Xem trước bình luận")
                st.caption(f"Hiển thị {min(4, len(df))} trong {len(df)} dòng đã chọn")
                for value in df[col].head(4):
                    preview = value[:120] + ("…" if len(value) > 120 else "")
                    st.html(f'<div class="lv-preview">{escape(preview) or "(Dòng trống)"}</div>')
                return
            heading("scan", "Kết quả kiểm tra")
            readable = batch_summary(df[col], out, keys)
            seconds = st.session_state.batch_seconds
            timing = f"{seconds * 1000:.0f} ms" if seconds < 1 else f"{seconds:.2f} giây".replace(".", ",")
            st.caption(f"Thời gian phân tích {len(out)} dòng · {timing}")
            st.write("Mở **Thống kê kết quả** để xem biểu đồ và lọc những câu cần xem lại.")
        with st.container(key="batch_results"):
            heading("stack", "Kết quả từng bình luận")
            batch_downloads(readable, out)


def guide_for_csv(panel):
    with panel:
        heading("paper", "Chuẩn bị tệp trong Excel")
        st.html('<ol class="lv-steps"><li>Đặt tên cột ở dòng đầu, ví dụ <b>Bình luận</b>.</li>'
                '<li>Nhập mỗi bình luận vào một dòng.</li>'
                '<li>Lưu dưới dạng <b>CSV UTF-8</b> để giữ dấu tiếng Việt.</li></ol>')
        if Path("vi_du.csv").is_file():
            template = Path("vi_du.csv").read_text(encoding="utf-8-sig")
            st.download_button("Tải tệp mẫu", template.encode("utf-8-sig"), "binh_luan_mau.csv",
                               "text/csv", icon=":material/download:")


def read_comments(up, sample):
    data = up.getvalue() if up is not None else sample.read_bytes()
    try:
        df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if df.empty:
            raise ValueError("Tệp không có dữ liệu")
    except (ValueError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
        reset_batch()
        st.error("Chưa đọc được tệp. Hãy đặt tên cột ở dòng đầu, kiểm tra các dòng và lưu lại dưới dạng CSV UTF-8.")
        return
    cols = list(df.columns)
    first = next((i for i, c in enumerate(cols) if c.lower() in
                  ["comment", "text", "content", "free_text", "bình luận"]), 0)
    if sample == Path("vi_du.csv"):
        col = "comment"
    else:
        col = st.selectbox("Cột nào chứa bình luận?", cols, index=first, key="col")
    return df, col, hashlib.sha256(data).hexdigest()


def batch_summary(comments, out, keys):
    counts = [("Tổng số", len(out)), ("Quá ngắn", int(out.ket_luan.eq("Không đủ dữ liệu").sum()))]
    readable = pd.DataFrame({"Bình luận": comments})
    for field, label, active in [("doc_hai", "Lời lẽ xúc phạm", any(k.startswith("toxic") for k in keys)),
                                 ("spam", "Tin rác", "spam" in keys)]:
        if active:
            counts.append((label, int(out[field].sum())))
            readable[label] = out[field].map({0:"Chưa phát hiện", 1:"Có dấu hiệu"}).fillna("Quá ngắn")
    rows = "".join(f'<div class="lv-count"><span>{label}</span><b>{value:,}</b></div>'.replace(",", ".")
                   for label, value in counts)
    st.html(f'<div class="lv-batch">{rows}</div>')
    return readable


def batch_downloads(readable, out):
    st.caption("Câu có dưới hai từ chứa chữ cái được ghi là “Quá ngắn”." +
               (" Bảng chỉ hiện 100 dòng đầu." if len(out)>100 else ""))
    st.dataframe(readable.head(100), hide_index=True, width="stretch")
    st.download_button("Tải bảng kết quả", readable.to_csv(index=False).encode("utf-8-sig"),
                       "binh_luan_da_kiem_tra.csv", "text/csv", icon=":material/download:")
    with st.expander("Giữ lại tất cả cột trong tệp gốc"):
        st.caption("Cột doc_hai và spam ghi 1 khi có cảnh báo, 0 khi chưa thấy dấu hiệu. Ô trống là chưa kiểm tra.")
        st.download_button("Tải dữ liệu đầy đủ", out.to_csv(index=False).encode("utf-8-sig"),
                           "ket_qua_kiem_duyet.csv", "text/csv")


def stats(label, row):
    rate = 100 * row.TP / (row.TP + row.FN)
    percentage = f"{rate:.1f}".replace(".", ",")
    return (f'<div class="lv-stat">Bộ lọc từ {label.lower()}<big>{int(row.TP)} câu · {percentage}%</big>'
            f'<div class="lv-track"><i style="width:{rate:.3f}%"></i></div>'
            f'<small>Bỏ sót {int(row.FN)} câu &nbsp; · &nbsp; Báo nhầm {int(row.FP)} câu</small></div>')


def study():
    intro("So sánh bộ lọc", "Cùng đọc một danh sách bình luận, bộ lọc nào tìm được nhiều câu vi phạm hơn?")
    path = Path("results/cross_domain.csv")
    if not path.exists():
        st.info("Chưa có số liệu. Hãy chạy lại thí nghiệm theo hướng dẫn trong README.")
        return
    data = pd.read_csv(path)
    main = data[data.train.isin(NAMES)]
    with st.container(key="comparison"):
        heading("chart", "Chọn nơi đăng bình luận")
        test = st.radio("Nguồn của danh sách", ["ViHSD", "ViCTSD"], format_func=NAMES.get,
                        horizontal=True, key="target", label_visibility="collapsed")
        selected = main[main.test == test].set_index("train").loc[["ViCTSD","ViHSD"]]
        a = selected.loc[test]
        b = selected.drop(test).iloc[0]
        total = f"{int(a.n):,}".replace(",", ".")
        positive = f"{int(a.TP + a.FN):,}".replace(",", ".")
        st.write(f"Trong **{total} bình luận** đã được người đọc đánh giá, có **{positive} câu vi phạm**. "
                 "Dưới đây là số câu vi phạm mà mỗi bộ lọc tìm đúng.")
        st.html('<div class="lv-compare">' + stats(NAMES[test], a) + stats(NAMES[b.name], b) + '</div>')
        delta = int(a.FP - b.FP)
        st.write(f"Bộ lọc từ {NAMES[test].lower()} phát hiện thêm **{int(a.TP-b.TP)} câu vi phạm** "
                 f"{'nhưng báo nhầm thêm' if delta > 0 else 'và giảm số báo nhầm đi'} **{abs(delta)} câu**.")
        st.caption("Báo nhầm là khi bộ lọc cảnh báo một bình luận đã được đánh giá là bình thường.")
        with st.expander("Xem số liệu và cách thử nghiệm"):
            st.write("ViCTSD gồm bình luận tin tức. ViHSD gồm bình luận mạng xã hội. Hai bộ lọc dùng cùng "
                     "cách đếm từ và cụm từ (TF-IDF) và cùng thuật toán phân loại (SVM). "
                     "Macro F1 là điểm trung bình của hai nhóm bình thường và vi phạm, càng gần 1 càng tốt.")
            rows = [{"Nguồn học": k, "Macro F1": f"{r.macro_F1:.4f}", "Phát hiện đúng": int(r.TP),
                     "Bỏ sót": int(r.FN), "Báo nhầm": int(r.FP), "Nhận đúng câu bình thường": int(r.TN)}
                    for k, r in selected.iterrows()]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("Đã loại một câu ViHSD trùng dữ liệu học. Hai nguồn khác nhau cả về văn phong và tiêu chí đánh giá.")
            scores = data[data.train.str.startswith("ViHSD_6963_") & (data.test == test)].macro_F1
            st.write(f"Với cùng 6.963 câu cho mỗi nguồn, điểm Macro F1 trung bình qua 5 lần lấy mẫu ViHSD là "
                     f"**{scores.mean():.4f}** (độ lệch chuẩn {scores.std():.4f}). "
                     f"Bộ lọc từ ViCTSD đạt **{selected.loc['ViCTSD'].macro_F1:.4f}**.")
            st.download_button("Tải số liệu thử nghiệm", path.read_bytes(), "cross_domain.csv", "text/csv")


# Trang trình bày riêng. Không đọc số liệu nghiên cứu khi người dùng kiểm tra bình luận.
if research:
    st.html('<div class="lv-research"></div>')
    study()
    benchmark = Path("results/benchmark_demo.csv")
    if benchmark.is_file():
        with st.expander("Thời gian xử lý 100 đến 10.000 bình luận"):
            data = pd.read_csv(benchmark)
            st.write("Dữ liệu mạng xã hội có bật kiểm tra thêm tin rác. Mỗi cỡ tệp được chạy thử một lần, "
                     "sau đó đo ba lần và lấy trung vị trên CPU với ba luồng PyTorch.")
            st.dataframe(pd.DataFrame({
                "Số dòng":data.rows, "Quá ngắn":data.excluded,
                "Thời gian (giây)":data.median_s.round(3), "Dòng/giây":data.rows_per_s.round().astype(int)
            }), hide_index=True, width="stretch")
            st.caption("Tính cả đọc và xuất CSV trong bộ nhớ. Không tính nạp mô hình, truyền tệp và hiển thị trang.")
            st.download_button("Tải số đo từng lần", benchmark.read_bytes(), "benchmark_demo.csv", "text/csv")
    if st.button("Về trang kiểm tra bình luận", key="back_home", icon=":material/arrow_back:"):
        del st.query_params["view"]
        st.rerun()
    st.stop()

tabs = st.tabs(["Một bình luận", "Nhiều bình luận", "Thống kê kết quả"])
try:
    models = models_for_session()
except (FileNotFoundError, OSError):
    st.error("Chưa mở được bộ lọc. Hãy kiểm tra xem bạn đã giải nén đầy đủ thư mục ứng dụng chưa.")
    st.stop()
with tabs[0]:
    single_panel(models)
with tabs[1]:
    batch_panel(models)
with tabs[2]:
    statistics_panel(intro)
st.html(f'<footer class="lv-footer">{icon("lock")} Bình luận được xử lý ngay trên máy của bạn</footer>')
