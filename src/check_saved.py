import joblib, torch
from paths import MODELS

for t in ["toxic", "spam"]:
    vec, clf = joblib.load(f"{MODELS}/final/svm_{t}.joblib")
    print(t, "SVM dự đoán:", clf.predict(vec.transform(["giao hàng nhanh đóng gói cẩn thận", "mua ngay giảm giá 50% liên hệ zalo"])))
ck = torch.load(f"{MODELS}/final/spam_bilstm.pt", weights_only=True)
print("BiLSTM spam: từ điển", len(ck["vocab"]), "từ; thông số:", ck["hp"])