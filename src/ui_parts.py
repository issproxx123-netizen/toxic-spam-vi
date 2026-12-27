"""Các thành phần trình bày dùng chung cho ứng dụng Streamlit."""
import html
from illustrations import avatar, skyline, svg_uri


PATHS = {
    "talk": "M5 4h14a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H9l-6 4V6a2 2 0 0 1 2-2ZM7 9h10M7 13h6",
    "stack": "M3 4h18v13H3zM6 21h12M8 4v13M3 9h18M3 13h18",
    "quote": "M11 6H4v7h4q0 4-4 5M21 6h-7v7h4q0 4-4 5",
    "arrow": "M4 12h16M14 6l6 6-6 6",
    "note": "M12 8v.1m0 3V16M22 12A10 10 0 1 1 2 12a10 10 0 1 1 20 0Z",
    "paper": "M5 20h14a2 2 0 0 0 2-2V8h-4M3 18V4h14v14a2 2 0 0 0 2 2M3 18a2 2 0 0 0 2 2M7 8h6M7 12h2v3H7zM12 12h1m-1 3h1",
    "chat": "M14 15H8l-5 4V6a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2ZM19 9h1a1 1 0 0 1 1 1v11l-4-3h-6",
    "bag": "M5 7h14l1 14H4L5 7Zm4 2V6a3 3 0 0 1 6 0v3",
    "lock": "M6 10h12a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1v-9a1 1 0 0 1 1-1Zm2 0V7a4 4 0 0 1 8 0v3m-4 4v3",
    "scan": "M8 3H5a2 2 0 0 0-2 2v3m13-5h3a2 2 0 0 1 2 2v3M3 16v3a2 2 0 0 0 2 2h3m13-5v3a2 2 0 0 1-2 2h-3M8 12l3 3 5-6",
    "check": "M12 2 3 6v5c0 5 4 9 9 11 5-2 9-6 9-11V6zM8 12l3 3 5-6",
    "warn": "M12 8v5m0 3v.2M10.5 4a1.75 1.75 0 0 1 3 0l8 14a1.75 1.75 0 0 1-1.5 2.5H4a1.75 1.75 0 0 1-1.5-2.5z",
    "edit": "M13 5H5a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-8M17 4l3 3M9 12l9-9a2.1 2.1 0 0 1 3 3l-9 9-4 1z",
    "chart": "M4 3v17h17M8 16v-4m5 4V5m5 11V9",
}


def line(name, color="#102f37"):
    return svg_uri(f'<path d="{PATHS[name]}" fill="none" stroke="{color}" stroke-width="1.8" '
                   'stroke-linecap="round" stroke-linejoin="round"/>')


def icon(name, color="#102f37"):
    return f'<img alt="" class="lv-icon" src="{line(name, color)}"/>'


CSS = ("<style>:root{" + "".join(f'--{k}-icon:url("{line(k)}");' for k in PATHS)
       + "".join(f'--face-{i}:url("{avatar(i)}");' for i in range(3)) + "}</style>")

APP_NAME = "CommentLens"
MARK = svg_uri("""
<path d="M11 2h17a10 10 0 0 1 10 10v10a10 10 0 0 1-10 10H15L5 39v-9Q1 27 1 22V12A10 10 0 0 1 11 2Z" fill="#00745e"/>
<circle cx="18" cy="16" r="8" fill="none" stroke="white" stroke-width="3.2"/>
<path d="M24 22l6 6" fill="none" stroke="white" stroke-width="3.6" stroke-linecap="round"/>
<g fill="white"><circle cx="14" cy="16" r="1.2"/><circle cx="18" cy="16" r="1.2"/><circle cx="22" cy="16" r="1.2"/></g>
""", "0 0 40 40")


ART = skyline()


def masthead():
    return f'<div class="lv-brand"><img alt="" src="{MARK}">{APP_NAME}</div>'


def intro(title, description):
    return (f'<div class="lv-hero"><div><h1>{html.escape(title)}</h1>'
            f'<p>{html.escape(description)}</p></div><img src="{ART}" alt=""></div>')


def result_card(row):
    toxic, spam = row["doc_hai"], row["spam"]
    missing = toxic is None and spam is None
    if missing:
        title, tip = "Cần thêm nội dung", "Nhập ít nhất hai từ có chữ cái để kiểm tra."
    elif toxic or spam:
        title = "Nên xem lại"
        tip = ("Kiểm tra xem nội dung quảng cáo có liên quan đến chủ đề đang bàn không."
               if spam and not toxic else "Đọc thêm các câu xung quanh trước khi quyết định ẩn bình luận.")
    else:
        title, tip = "Chưa thấy dấu hiệu", "Kết quả chỉ dựa trên câu bạn nhập."
    symbol = "note" if missing else ("warn" if toxic or spam else "check")
    tone = {"note": "#925300", "warn": "#ae3925", "check": "#006a54"}[symbol]
    msg = (f'<div class="lv-verdict lv-{symbol}" role="status"><div>{icon(symbol, tone)}'
           f'<strong>{title}</strong></div><p>{tip}</p></div>')
    for label, value in [("Lời lẽ xúc phạm", toxic), ("Tin rác", spam)]:
        if value is not None:
            decision = '<b class="flag">Có dấu hiệu</b>' if value else '<b>Chưa phát hiện</b>'
            msg += f'<div class="lv-line"><span>{label}</span>{decision}</div>'
    return msg


TOX_RGB, SPAM_RGB = "155,51,32", "255,207,98"


def contributions(vec, clf, words, text):
    """Đóng góp của từng từ (unigram) vào điểm của SVM tuyến tính; dương nghĩa là đẩy về nhãn 1."""
    X = vec.transform([text]).tocoo()
    coef = clf.coef_[0]
    by_idx = {int(j): float(v) * float(coef[j]) for j, v in zip(X.col, X.data)}
    out = []
    for w in words:
        j = vec.vocabulary_.get(w)
        out.append(by_idx.get(int(j), 0.0) if j is not None else 0.0)
    return out


def positive_terms(vec, clf, text, limit=3):
    """Chỉ chọn đặc trưng hiện diện, theo đóng góp vào điểm SVM."""
    x = vec.transform([text]).tocoo()
    effects = {int(j): float(v) * float(clf.coef_[0, j]) for j, v in zip(x.col, x.data)}
    terms = set(vec.build_analyzer()(text))
    scored = [(effects.get(vec.vocabulary_.get(term), 0.), term) for term in terms]
    return [term for score, term in sorted(scored, reverse=True) if score > 0][:limit]


def highlight_html(words, tox_c, spam_c):
    mt = max([c for c in tox_c if c > 0], default=0)
    ms = max([c for c in spam_c if c > 0], default=0)
    parts, kinds = [], set()
    for w, t, s in zip(words, tox_c, spam_c):
        st_t = t / mt if mt and t > 0 else 0
        st_s = s / ms if ms and s > 0 else 0
        if max(st_t, st_s) < 0.2:
            parts.append(html.escape(w))
            continue
        if st_t >= st_s:
            rgb, a = TOX_RGB, 0.85 + 0.15 * st_t
            kinds.add("tox")
        else:
            rgb, a = SPAM_RGB, 0.45 + 0.5 * st_s
            kinds.add("spam")
        color = "#fff" if rgb == TOX_RGB else "#111"
        parts.append(f'<span class="w" style="color:{color};background:rgba({rgb},{a:.2f})">{html.escape(w)}</span>')
    return " ".join(parts), kinds


def text_html(hl_html, kinds):
    if kinds:
        items = []
        if "tox" in kinds:
            items.append(f'<span><i class="sw" style="background:rgba({TOX_RGB},.95)"></i>gợi ý lời lẽ xúc phạm</span>')
        if "spam" in kinds:
            items.append(f'<span><i class="sw" style="background:rgba({SPAM_RGB},.55)"></i>gợi ý tin rác</span>')
        legend = ('<div class="legend">' + "".join(items) + '</div>'
                  '<p class="note">Độ đậm thể hiện đóng góp của từ đơn vào điểm SVM, chưa tính cụm từ hoặc BiLSTM.</p>')
        title = "Từ ảnh hưởng đến kết quả của SVM"
    else:
        legend, title = "", "Câu sau khi làm sạch"
    return f'<div class="panel"><div class="ptitle">{title}</div><div class="hl">{hl_html}</div>{legend}</div>'
