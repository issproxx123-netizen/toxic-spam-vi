import json, os, re, unicodedata
import joblib, numpy as np, pandas as pd, torch, torch.nn as nn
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


def _load_bilstm(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    hp = ck["hp"]
    m = BiLSTM(len(ck["vocab"]), hp["emb"], hp["hid"], hp["drop"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck["vocab"], hp["maxlen"]


@st.cache_resource
def load_all():
    svm = {t: joblib.load(f"{MODELS}/final/svm_{t}.joblib") for t in ["toxic", "spam"]}
    lstm, ens = {}, {}
    for t in ["toxic", "spam"]:
        lstm[t] = _load_bilstm(f"{MODELS}/final/{t}_bilstm.pt")
        ep = f"{MODELS}/final/ensemble_{t}.json"
        if os.path.exists(ep):
            with open(ep, encoding="utf-8") as f:
                ens[t] = json.load(f)
    if os.path.exists("models_social/final/svm_toxic.joblib"):
        svm["toxic_social"] = joblib.load("models_social/final/svm_toxic.joblib")
    if os.path.exists("models_social/final/toxic_bilstm.pt"):
        lstm["toxic_social"] = _load_bilstm("models_social/final/toxic_bilstm.pt")
    if os.path.exists("models_social/final/ensemble_toxic.json"):
        with open("models_social/final/ensemble_toxic.json", encoding="utf-8") as f:
            ens["toxic_social"] = json.load(f)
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


def lstm_batch(task, texts, bs=256):
    m, vocab, maxlen = lstm[task]
    X = [([vocab.get(w, 1) for w in t.split()][:maxlen] or [1]) for t in texts]
    probs, diffs = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            b = X[i:i + bs]
            L = max(5, max(len(x) for x in b))
            arr = np.zeros((len(b), L), dtype=np.int64)
            for k, x in enumerate(b):
                arr[k, :len(x)] = x
            lo = m(torch.from_numpy(arr))
            probs += torch.softmax(lo, dim=1)[:, 1].tolist()
            diffs += (lo[:, 1] - lo[:, 0]).tolist()
    return np.array(probs), np.array(diffs)


def analyze(raw, toxic_key="toxic"):
    c = clean(raw)
    words = c.split()
    r = {"raw": raw, "short": len(words) < 2}
    tox_lstm_key = toxic_key if toxic_key in lstm else "toxic"
    for task, sk, lk in [("toxic", toxic_key, tox_lstm_key), ("spam", "spam", "spam")]:
        vec, clf = svm[sk]
        X = vec.transform([c])
        s_svm = float(clf.decision_function(X)[0])
        r[task + "_svm"] = int(clf.predict(X)[0])
        p, ld = lstm_out(lk, c)
        r[task + "_p"] = p
        r[task + "_lstm"] = int(p >= 0.5)
        use_ens = (task == "spam") or (sk == "toxic_social" and sk in ens)
        r[task + "_ens"] = ensemble_pred(sk if task == "toxic" else "spam", s_svm, ld) if use_ens else None
    r["toxic_verdict"] = bool(r["toxic_ens"] if r["toxic_ens"] is not None else r["toxic_svm"])
    r["spam_verdict"] = bool(r["spam_ens"] if r["spam_ens"] is not None else r["spam_lstm"])
    zeros = [0.0] * len(words)
    tox_c = contributions(*svm[toxic_key], words, c) if r["toxic_verdict"] else zeros
    spam_c = contributions(*svm["spam"], words, c) if r["spam_verdict"] else zeros
    r["hl"], r["kinds"] = highlight_html(words, tox_c, spam_c)
    return r


def analyze_batch(raw_texts, toxic_key="toxic"):
    cleaned = [clean(t) for t in raw_texts]
    vec_t, clf_t = svm[toxic_key]
    s_tox = clf_t.decision_function(vec_t.transform(cleaned))
    if toxic_key == "toxic_social" and "toxic_social" in ens and "toxic_social" in lstm:
        cfg_t = ens["toxic_social"]
        _, ld_t = lstm_batch("toxic_social", cleaned)
        zs_t = (s_tox - cfg_t["mu_svm"]) / (cfg_t["sd_svm"] or 1.0)
        zl_t = (ld_t - cfg_t["mu_lstm"]) / (cfg_t["sd_lstm"] or 1.0)
        tox_pred = ((cfg_t["w_svm"] * zs_t + (1.0 - cfg_t["w_svm"]) * zl_t) >= cfg_t["threshold"]).astype(int)
    else:
        tox_pred = clf_t.predict(vec_t.transform(cleaned)).astype(int)

    vec_s, clf_s = svm["spam"]
    s_svm = clf_s.decision_function(vec_s.transform(cleaned))
    _, ld_s = lstm_batch("spam", cleaned)
    cfg = ens.get("spam")
    if cfg:
        zs = (s_svm - cfg["mu_svm"]) / (cfg["sd_svm"] or 1.0)
        zl = (ld_s - cfg["mu_lstm"]) / (cfg["sd_lstm"] or 1.0)
        spam_pred = ((cfg["w_svm"] * zs + (1.0 - cfg["w_svm"]) * zl) >= cfg["threshold"]).astype(int)
    else:
        p_s, _ = lstm_batch("spam", cleaned)
        spam_pred = (p_s >= 0.5).astype(int)

    verdicts = [
        "Độc hại + Spam" if (t and s) else "Độc hại" if t else "Spam" if s else "Bình thường"
        for t, s in zip(tox_pred, spam_pred)
    ]
    return tox_pred, spam_pred, verdicts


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

toxic_key = "toxic"
if "toxic_social" in svm:
    domain = st.radio(
        "Mô hình phân loại độc hại",
        ["Tin tức (ViCTSD)", "Mạng xã hội (ViHSD)"],
        horizontal=True,
        help="Chọn bộ dữ liệu huấn luyện cho mô hình nhận diện bình luận độc hại.",
    )
    toxic_key = "toxic_social" if "Mạng xã hội" in domain else "toxic"

tab_one, tab_batch = st.tabs(["Kiểm tra một bình luận", "Kiểm tra hàng loạt (CSV)"])

with tab_one:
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
        st.session_state["res"] = analyze(txt, toxic_key) if clean(txt) else None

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
                              res["spam_svm"], res["spam_lstm"], res["spam_p"],
                              res["spam_ens"], res["toxic_ens"])
                + text_html(res["hl"], res["kinds"]),
                unsafe_allow_html=True)

with tab_batch:
    up = st.file_uploader("Tải lên file CSV chứa bình luận", type=["csv"])
    use_yt = False
    if up is None and os.path.exists("data/raw/youtube_comments.csv"):
        use_yt = st.checkbox("Dùng thử tập bình luận YouTube đã thu thập (youtube_comments.csv)")
    df_in = pd.read_csv(up) if up is not None else (
        pd.read_csv("data/raw/youtube_comments.csv") if use_yt else None
    )
    if df_in is not None and not df_in.empty:
        pref = [c for c in ["comment", "Comment", "text", "free_text", "content"] if c in df_in.columns]
        col = st.selectbox("Cột chứa nội dung bình luận", list(df_in.columns),
                           index=list(df_in.columns).index(pref[0]) if pref else 0)
        if st.button("Phân tích toàn bộ file", type="primary", key="run_batch"):
            texts = df_in[col].fillna("").astype(str).tolist()
            t_pred, s_pred, verdicts = analyze_batch(texts, toxic_key)
            out_df = df_in.copy()
            out_df["doc_hai"] = t_pred
            out_df["spam"] = s_pred
            out_df["ket_luan"] = verdicts
            st.session_state["batch_df"] = out_df
        out_df = st.session_state.get("batch_df")
        if out_df is not None:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Tổng số", len(out_df))
            c2.metric("Bình thường", int((out_df["ket_luan"] == "Bình thường").sum()))
            c3.metric("Độc hại", int(out_df["doc_hai"].sum()))
            c4.metric("Spam", int(out_df["spam"].sum()))
            st.dataframe(out_df[[col, "doc_hai", "spam", "ket_luan"]].head(100), width="stretch")
            st.download_button(
                "Tải xuống kết quả CSV",
                out_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
                file_name="ket_qua_kiem_duyet.csv",
                mime="text/csv",
            )

st.markdown(footer_html(), unsafe_allow_html=True)