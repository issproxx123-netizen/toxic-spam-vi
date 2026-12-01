import joblib, torch

for t in ["toxic", "spam"]:
    vec, clf = joblib.load(f"models/final/svm_{t}.joblib")
    print(t, "SVM dự đoán:", clf.predict(vec.transform(["giao hàng nhanh đóng gói cẩn thận", "mua ngay giảm giá 50% liên hệ zalo"])))
ck = torch.load("models/final/spam_bilstm.pt", weights_only=True)
print("BiLSTM spam: từ điển", len(ck["vocab"]), "từ; thông số:", ck["hp"])