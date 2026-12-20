import html

CSS_RAW = """
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&display=swap');
.stApp, .stMarkdown, .stTextArea textarea, .stButton button { font-family: 'Be Vietnam Pro', system-ui, -apple-system, 'Segoe UI', sans-serif !important; }
.stApp { background: #F3F5F9; color: #17233B; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; height: 0; }
.block-container { max-width: 1080px; padding: 2.6rem 1.5rem 3rem; }
.title { font-size: 2.1rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.15; color: #17233B; margin: 0 0 .5rem; }
.sub { font-size: 1.05rem; line-height: 1.55; color: #5B6780; max-width: 60ch; margin: 0 0 1.8rem; }
.stTextArea label p { font-weight: 600; font-size: .98rem; color: #17233B; }
.stTextArea div[data-baseweb="textarea"], .stTextArea div[data-baseweb="base-input"] { background: #FFFFFF !important; border-radius: 14px !important; }
.stTextArea div[data-baseweb="textarea"] { border: 1.5px solid #D9DFEA !important; }
.stTextArea div[data-baseweb="textarea"]:focus-within { border-color: #17233B !important; box-shadow: 0 0 0 3px rgba(23,35,59,.14) !important; }
.stTextArea textarea { font-size: 1.02rem !important; line-height: 1.6 !important; color: #17233B !important; padding: 14px 16px !important; }
.stButton > button { width: 100%; border-radius: 12px; font-weight: 600; padding: .62rem 1rem; border: 1.5px solid #D9DFEA; background: #FFFFFF; color: #17233B; }
.stButton > button p { margin: 0; color: inherit; }
.stButton > button:hover { border-color: #17233B; color: #17233B; }
.stButton > button:focus-visible { outline: 3px solid #17233B; outline-offset: 2px; }
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] { background: #17233B; border-color: #17233B; color: #FFFFFF; }
.stButton > button[kind="primary"] p, .stButton > button[data-testid="stBaseButton-primary"] p { color: #FFFFFF !important; }
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover { background: #24345A; border-color: #24345A; }
.eg-title { margin: 1.3rem 0 .5rem; font-size: .92rem; font-weight: 600; color: #5B6780; }
.empty { border: 1.5px dashed #BAC4D6; border-radius: 16px; padding: 28px 24px; color: #5B6780; line-height: 1.6; }
.empty b { display: block; color: #17233B; font-size: 1.1rem; margin-bottom: .3rem; }
.stale { background: #FFF4D6; color: #6B4A00; border-radius: 10px; padding: 9px 12px; font-size: .9rem; margin: 0 0 12px; }
.verdict { border-radius: 16px; padding: 22px 24px; background: var(--tint); border-left: 8px solid var(--bar); }
.verdict .word { font-size: 2.5rem; font-weight: 700; line-height: 1.1; letter-spacing: -0.02em; color: var(--txt); }
.verdict .desc { margin-top: .55rem; font-size: 1rem; line-height: 1.5; color: #25314B; max-width: 46ch; }
.verdict.ok { --tint: #E4F4EF; --bar: #1F8A70; --txt: #0F5C49; }
.verdict.spam { --tint: #FBF0DA; --bar: #D9962A; --txt: #7A4F08; }
.verdict.toxic { --tint: #FBE7E4; --bar: #C0392B; --txt: #A12B20; }
.panel { background: #FFFFFF; border: 1px solid #D9DFEA; border-radius: 12px; padding: 16px 20px; margin-top: 14px; }
.panel .ptitle { font-size: .92rem; font-weight: 600; color: #5B6780; margin-bottom: .45rem; }
.models { width: 100%; border-collapse: collapse; font-size: .95rem; }
.models th, .models td { padding: 9px 6px; text-align: left; border-bottom: 1px solid #E7EBF3; }
.models thead th { color: #5B6780; font-weight: 500; font-size: .85rem; }
.models tbody th { font-weight: 600; }
.models tbody tr:last-child th, .models tbody tr:last-child td { border-bottom: none; }
.pill { display: inline-block; padding: 3px 11px; border-radius: 999px; font-weight: 600; font-size: .88rem; border: 1.5px solid transparent; }
.pill.no { background: #E9F5F1; color: #146C57; }
.pill.yes.tox { background: #FBE7E4; color: #A12B20; }
.pill.yes.spam { background: #FBF0DA; color: #7A4F08; }
.pill.main { border-color: #17233B; }
.pill .pp { font-weight: 500; margin-left: 5px; opacity: .85; }
.note { color: #5B6780; font-size: .85rem; line-height: 1.5; margin: .65rem 0 0; }
.hl { font-size: 1.06rem; line-height: 2.1; color: #17233B; }
.hl .w { padding: 2px 4px; border-radius: 5px; }
.legend { margin-top: .5rem; font-size: .85rem; color: #5B6780; display: flex; flex-wrap: wrap; gap: 6px 18px; }
.legend .sw { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
.foot { margin-top: 2.2rem; font-size: .85rem; line-height: 1.55; color: #5B6780; max-width: 78ch; }
"""
# bỏ xuống dòng và thụt lề để Streamlit không hiểu nhầm là Markdown
CSS = "<style>" + "".join(l.strip() for l in CSS_RAW.splitlines()) + "</style>"

TOX_RGB, SPAM_RGB = "192,57,43", "217,150,42"


def header_html():
    return ('<div class="title" role="heading" aria-level="1">Kiểm duyệt bình luận tiếng Việt</div>'
            '<div class="sub">Dán một bình luận để xem hệ thống đánh giá mức độ độc hại và spam. '
            'Các mô hình được tự huấn luyện từ đầu trên dữ liệu công khai.</div>')


def empty_html():
    return ('<div class="empty"><b>Kết quả sẽ hiện ở đây</b>'
            'Nhập bình luận hoặc chọn một câu mẫu, rồi bấm Kiểm tra bình luận.</div>')


def verdict_html(tox, spam):
    if tox and spam:
        cls, word, desc = "toxic", "Độc hại và spam", "Bình luận có dấu hiệu xúc phạm và cũng giống nội dung spam."
    elif tox:
        cls, word, desc = "toxic", "Độc hại", "Bình luận có dấu hiệu xúc phạm, công kích hoặc châm biếm."
    elif spam:
        cls, word, desc = "spam", "Spam", "Bình luận giống đánh giá spam: quảng cáo, lạc đề hoặc viết cho có."
    else:
        cls, word, desc = "ok", "Bình thường", "Chưa thấy dấu hiệu độc hại hay spam."
    return f'<div class="verdict {cls}"><div class="word">{word}</div><div class="desc">{desc}</div></div>'


def _pill(kind, flag, conf=None, main=False):
    cls = f"pill {'yes' if flag else 'no'} {kind}" + (" main" if main else "")
    extra = f'<span class="pp">{conf:.0%}</span>' if conf is not None else ""
    return f'<span class="{cls}">{"Có" if flag else "Không"}{extra}</span>'


def models_html(tox_svm, tox_lstm, p_tox, spam_svm, spam_lstm, p_spam, spam_ens=None, tox_ens=None):
    c_tox = p_tox if tox_lstm else 1 - p_tox          # độ chắc chắn của BiLSTM
    c_spam = p_spam if spam_lstm else 1 - p_spam
    if tox_ens is not None:
        tox_svm_cell = _pill("tox", tox_svm, None, False)
        tox_ens_cell = _pill("tox", tox_ens, None, True)
        tox_main = "Ghép SVM+BiLSTM"
    else:
        tox_svm_cell = _pill("tox", tox_svm, None, True)
        tox_ens_cell = '<span class="note">—</span>'
        tox_main = "SVM"
    if spam_ens is not None:
        spam_ens_cell = _pill("spam", spam_ens, None, True)
        spam_lstm_cell = _pill("spam", spam_lstm, c_spam, False)
    else:
        spam_ens_cell = '<span class="note">—</span>'
        spam_lstm_cell = _pill("spam", spam_lstm, c_spam, True)
    rows = (
        f'<tr><th scope="row">Độc hại</th><td>{tox_svm_cell}</td>'
        f'<td>{_pill("tox", tox_lstm, c_tox)}</td><td>{tox_ens_cell}</td></tr>'
        f'<tr><th scope="row">Spam</th><td>{_pill("spam", spam_svm)}</td>'
        f'<td>{spam_lstm_cell}</td><td>{spam_ens_cell}</td></tr>'
    )
    notes = [f"Viền đậm là mô hình dùng cho kết luận (Độc hại: {tox_main}; Spam: Ghép SVM+BiLSTM). Phần trăm là độ chắc chắn của BiLSTM."]
    diff = [n for n, a, b in [("độc hại", tox_svm, tox_lstm), ("spam", spam_svm, spam_lstm)] if a != b]
    if diff:
        notes.append("SVM và BiLSTM chưa thống nhất về " + " và ".join(diff) + ".")
    return ('<div class="panel"><div class="ptitle">Từng mô hình nhận định</div>'
            '<table class="models"><thead><tr><th></th><th>SVM</th><th>BiLSTM</th><th>Ghép</th></tr></thead>'
            f'<tbody>{rows}</tbody></table><p class="note">{" ".join(notes)}</p></div>')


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
            rgb, a = TOX_RGB, 0.18 + 0.45 * st_t
            kinds.add("tox")
        else:
            rgb, a = SPAM_RGB, 0.22 + 0.5 * st_s
            kinds.add("spam")
        parts.append(f'<span class="w" style="background:rgba({rgb},{a:.2f})">{html.escape(w)}</span>')
    return " ".join(parts), kinds


def text_html(hl_html, kinds):
    if kinds:
        items = []
        if "tox" in kinds:
            items.append(f'<span><i class="sw" style="background:rgba({TOX_RGB},.5)"></i>đẩy về độc hại</span>')
        if "spam" in kinds:
            items.append(f'<span><i class="sw" style="background:rgba({SPAM_RGB},.55)"></i>đẩy về spam</span>')
        legend = ('<div class="legend">' + "".join(items) + '</div>'
                  '<p class="note">Màu càng đậm, từ đó càng ảnh hưởng đến kết quả của SVM.</p>')
        title = "Từ ảnh hưởng đến kết quả của SVM"
    else:
        legend, title = "", "Câu sau khi làm sạch"
    return f'<div class="panel"><div class="ptitle">{title}</div><div class="hl">{hl_html}</div>{legend}</div>'


def footer_html():
    return ('<div class="foot">Mô hình độc hại học từ bình luận dưới các bài báo điện tử, mô hình spam học từ đánh giá '
            'sản phẩm trên sàn thương mại điện tử. Với kiểu bình luận khác, hoặc khi câu mỉa mai, quá ngắn, '
            'kết quả có thể sai.</div>')