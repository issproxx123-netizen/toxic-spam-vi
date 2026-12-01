import re, unicodedata
import joblib, torch, torch.nn as nn
import streamlit as st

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
    svm = {t: joblib.load(f"models/final/svm_{t}.joblib") for t in ["toxic", "spam"]}
    lstm = {}
    for t in ["toxic", "spam"]:
        ck = torch.load(f"models/final/{t}_bilstm.pt", map_location="cpu", weights_only=True)
        hp = ck["hp"]
        m = BiLSTM(len(ck["vocab"]), hp["emb"], hp["hid"], hp["drop"])
        m.load_state_dict(ck["state"])
        m.eval()
        lstm[t] = (m, ck["vocab"], hp["maxlen"])
    return svm, lstm

svm, lstm = load_all()

def svm_pred(task, text):
    vec, clf = svm[task]
    return int(clf.predict(vec.transform([text]))[0])

def lstm_pred(task, text):
    m, vocab, maxlen = lstm[task]
    ids = [vocab.get(w, 1) for w in text.split()][:maxlen] or [1]
    with torch.no_grad():
        p = torch.softmax(m(torch.tensor([ids])), dim=1)[0, 1].item()
    return int(p >= 0.5), p

# ---- Giao diện ----
st.set_page_config(page_title="Phân loại bình luận", page_icon="💬")
st.title("Phân loại bình luận độc hại / spam")
st.caption("Đồ án chuyên ngành Máy học và ứng dụng. Mô hình tự huấn luyện từ đầu trên dữ liệu công khai (ViCTSD, ViSpamReviews).")

examples = {
    "(tự nhập)": "",
    "Đánh giá khen bình thường": "Giao hàng nhanh, sản phẩm đúng mô tả, shop tư vấn nhiệt tình",
    "Quảng cáo": "Mua ngay giảm giá 50% liên hệ zalo để nhận ưu đãi nhé mọi người",
    "Bình luận mỉa mai": "Các thánh cuồng vào biện hộ cái đi nào :)",
    "Bình luận bức xúc": "Vụ án nghiêm trọng như vậy mà chỉ bị phạt nhẹ là sao hả trời?",
}
choice = st.selectbox("Chọn câu mẫu hoặc tự nhập:", list(examples))
text = st.text_area("Nội dung bình luận:", value=examples[choice], height=120)

if st.button("Phân loại") and text.strip():
    c = clean(text)
    st.write("**Sau khi làm sạch:**", c if c else "(rỗng)")
    tox = svm_pred("toxic", c)                  # mô hình chính cho bài độc hại: SVM
    spam, p_spam = lstm_pred("spam", c)         # mô hình chính cho bài spam: BiLSTM

    labels = []
    if tox: labels.append("ĐỘC HẠI")
    if spam: labels.append("SPAM")
    st.subheader("Kết quả: " + (" và ".join(labels) if labels else "BÌNH THƯỜNG"))

    col1, col2 = st.columns(2)
    col1.metric("Độc hại (SVM)", "Có" if tox else "Không")
    col2.metric("Spam (BiLSTM)", "Có" if spam else "Không", f"xác suất {p_spam:.2f}")

    with st.expander("Dự đoán của các mô hình còn lại (tham khảo)"):
        t2, p2 = lstm_pred("toxic", c)
        st.write(f"Độc hại, BiLSTM: {'Có' if t2 else 'Không'} (xác suất {p2:.2f})")
        st.write(f"Spam, SVM: {'Có' if svm_pred('spam', c) else 'Không'}")

st.info("Lưu ý: mô hình học từ bình luận báo điện tử (độc hại) và đánh giá sản phẩm trên sàn TMĐT (spam), "
        "nên có thể sai với các kiểu bình luận khác như mỉa mai hoặc đánh giá ngắn chung chung.")