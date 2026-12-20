import json, os, re, unicodedata
import joblib, torch, torch.nn as nn
import streamlit as st
from paths import MODELS
from ui_parts import (CSS, header_html, empty_html, verdict_html, models_html,
                      text_html, footer_html, contributions, highlight_html)

st.set_page_config(page_title="Kiểm duyệt bình luận", page_icon="💬", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)


# ---- Tiền xử lý: giống hệt prepare_data.py ----
def clean(t):
    t = unicodedata.normalize("NFC", str(t)).lower()
    t = re.sub(r"https?://\S+|www\.\S+", " url ", t)
    t = re.sub(r"(.)\1{2,}", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


# ---- Cấu trúc BiLSTM: giống train_scratch.py ----
class BiLSTM(nn.Module):
    def __init__(self, V, d, h, drop):
        super().__init__()
        self.emb = nn.Embedding(V, d, padding_idx=0)
        self.lstm = nn.LSTM(d, h, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(2 * h, 2)

    def forward(self, x):
        o, _ = self.lstm(self.emb(x))
        o = o.masked_fill((x == 0).unsqueeze(-1), -1e9)
        return self.fc(self.drop(o.max(dim=1).values))


@st.cache_resource
def load_all():
    svm = {t: joblib.load(f"{MODELS}/final/svm_{t}.joblib") for t in ["toxic", "spam"]}
    lstm, ens = {}, {}
    for t in ["toxic", "spam"]:
        ck = torch.load(f"{MODELS}/final/{t}_bilstm.pt", map_location="cpu", weights_only=True)
        hp = ck["hp"]
        m = BiLSTM(len(ck["vocab"]), hp["emb"], hp["hid"], hp["drop"])
        m.load_state_dict(ck["state"])
        m.eval()
        lstm[t] = (m, ck["vocab"], hp["maxlen"])
        ep = f"{MODELS}/final/ensemble_{t}.json"
        if os.path.exists(ep):
            with open(ep, encoding="utf-8") as f:
                ens[t] = json.load(f)
    return svm, lstm, ens


svm, lstm, ens = load_all()


def lstm_out(task, text):
    m, vocab, maxlen = lstm[task]
    ids = [vocab.get(w, 1) for w in text.split()][:maxlen] or [1]
    with torch.no_grad():
        lo = m(torch.tensor([ids]))
        prob = torch.softmax(lo, dim=1)[0, 1].item()
        logit_diff = (lo[0, 1] - lo[0, 0]).item()
    return prob, logit_diff


def ensemble_pred(task, svm_score, lstm_logit_diff):
    cfg = ens.get(task)
    if not cfg:
        return None
    zs = (svm_score - cfg["mu_svm"]) / (cfg["sd_svm"] or 1.0)
    zl = (lstm_logit_diff - cfg["mu_lstm"]) / (cfg["sd_lstm"] or 1.0)
    score = cfg["w_svm"] * zs + (1.0 - cfg["w_svm"]) * zl
    return int(score >= cfg["threshold"])


def analyze(raw):
    c = clean(raw)
    words = c.split()
    r = {"raw": raw, "short": len(words) < 2}
    for task in ["toxic", "spam"]:
        vec, clf = svm[task]
        X = vec.transform([c])
        s_svm = float(clf.decision_function(X)[0])
        r[task + "_svm"] = int(clf.predict(X)[0])
        p, ld = lstm_out(task, c)
        r[task + "_p"] = p
        r[task + "_lstm"] = int(p >= 0.5)
        r[task + "_ens"] = ensemble_pred(task, s_svm, ld)
    # Độc hại: SVM (0.7216) tốt nhất trong nhóm tự train; Spam: Ghép SVM+BiLSTM (0.7992) tốt nhất
    r["toxic_verdict"] = bool(r["toxic_svm"])
    r["spam_verdict"] = bool(r["spam_ens"] if r["spam_ens"] is not None else r["spam_lstm"])
    zeros = [0.0] * len(words)
    tox_c = contributions(*svm["toxic"], words, c) if r["toxic_verdict"] else zeros
    spam_c = contributions(*svm["spam"], words, c) if r["spam_verdict"] else zeros
    r["hl"], r["kinds"] = highlight_html(words, tox_c, spam_c)
    return r


EXAMPLES = [
    ("Khen sản phẩm", "Giao hàng nhanh, sản phẩm đúng mô tả, shop tư vấn nhiệt tình"),
    ("Quảng cáo rao vặt", "Mua ngay giảm giá 50% liên hệ zalo để nhận ưu đãi nhé mọi người"),
    ("Mỉa mai", "Các thánh cuồng vào biện hộ cái đi nào :)"),
    ("Bức xúc về tin xấu", "Vụ án nghiêm trọng như vậy mà chỉ bị phạt nhẹ là sao hả trời?"),
]


def use_example(t):
    st.session_state["text"] = t
    st.session_state["auto_run"] = True


if "text" not in st.session_state:
    st.session_state["text"] = ""

st.markdown(header_html(), unsafe_allow_html=True)
left, right = st.columns([1.05, 1], gap="large")

with left:
    st.text_area("Bình luận cần kiểm tra", key="text", height=170,
                 placeholder="Dán hoặc gõ một bình luận tiếng Việt vào đây")
    go = st.button("Kiểm tra bình luận", type="primary")
    st.markdown('<div class="eg-title">Hoặc thử một câu mẫu</div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, (label, t) in enumerate(EXAMPLES):
        cols[i % 2].button(label, key=f"eg{i}", on_click=use_example, args=(t,))

auto = st.session_state.pop("auto_run", False)
if go or auto:
    txt = st.session_state["text"]
    st.session_state["res"] = analyze(txt) if clean(txt) else None

with right:
    res = st.session_state.get("res")
    if res is None:
        st.markdown(empty_html(), unsafe_allow_html=True)
    else:
        if res["raw"] != st.session_state["text"]:
            st.markdown('<p class="stale">Bình luận đã thay đổi. Bấm Kiểm tra bình luận để cập nhật kết quả.</p>',
                        unsafe_allow_html=True)
        if res.get("short"):
            st.markdown('<p class="stale">Bình luận quá ngắn (dưới 2 từ sau khi làm sạch), kết quả chỉ mang tính tham khảo.</p>',
                        unsafe_allow_html=True)
        tox = res["toxic_verdict"]
        spam = res["spam_verdict"]
        st.markdown(
            verdict_html(tox, spam)
            + models_html(res["toxic_svm"], res["toxic_lstm"], res["toxic_p"],
                          res["spam_svm"], res["spam_lstm"], res["spam_p"], res["spam_ens"])
            + text_html(res["hl"], res["kinds"]),
            unsafe_allow_html=True)

st.markdown(footer_html(), unsafe_allow_html=True)