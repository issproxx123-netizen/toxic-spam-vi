"""Ghép SVM + BiLSTM (đều tự train): trung bình có trọng số của điểm đã chuẩn hoá.
Trọng số và ngưỡng chọn trên tập VAL; TEST chỉ đọc kết quả một lần.

    python src/ensemble.py toxic
    python src/ensemble.py spam

Cần trước:  python src/save_svm.py   và   python src/train_scratch.py <task> bilstm ... --save
"""
import json, os, sys
import joblib, numpy as np, pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support
from paths import DATA, RES, MODELS


def macro(y, p):
    return f1_score(y, p, average="macro")


def zscore(v, mu, sd):
    return (v - mu) / (sd if sd > 0 else 1.0)


def best_threshold(score, y):
    cand = np.unique(np.quantile(score, np.linspace(0.02, 0.98, 97)))
    f = [macro(y, (score >= t).astype(int)) for t in cand]
    i = int(np.argmax(f))
    return float(cand[i]), float(f[i])


def best_combo(zs, zl, y):
    best = (-1, None, None)
    for w in np.round(np.linspace(0, 1, 11), 2):
        t, f = best_threshold(w * zs + (1 - w) * zl, y)
        if f > best[0]:
            best = (f, float(w), t)
    return best


def report(name, y, p):
    pr, rc, f1c, _ = precision_recall_fscore_support(y, p, labels=[1], zero_division=0)
    return {"mô hình": name, "f1_macro": round(macro(y, p), 4), "p1": round(pr[0], 3), "r1": round(rc[0], 3)}


if __name__ == "__main__":
    import torch, torch.nn as nn

    task = sys.argv[1]
    df = pd.read_csv(f"{DATA}/{task}.csv")
    va, te = (df[df["split"] == s].reset_index(drop=True) for s in ["val", "test"])

    class BiLSTM(nn.Module):                                  # giống train_scratch.py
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

    vec, clf = joblib.load(f"{MODELS}/final/svm_{task}.joblib")
    ck = torch.load(f"{MODELS}/final/{task}_bilstm.pt", map_location="cpu", weights_only=True)
    hp, vocab = ck["hp"], ck["vocab"]
    net = BiLSTM(len(vocab), hp["emb"], hp["hid"], hp["drop"])
    net.load_state_dict(ck["state"])
    net.eval()

    def svm_score(d):
        return clf.decision_function(vec.transform(d["text"]))

    def lstm_score(d, bs=256):                                # logit nhãn 1 trừ logit nhãn 0
        X = [([vocab.get(w, 1) for w in str(t).split()][:hp["maxlen"]] or [1]) for t in d["text"]]
        out = []
        with torch.no_grad():
            for i in range(0, len(X), bs):
                b = X[i:i + bs]
                L = max(5, max(len(x) for x in b))
                arr = np.zeros((len(b), L), dtype=np.int64)
                for k, x in enumerate(b):
                    arr[k, :len(x)] = x
                lo = net(torch.from_numpy(arr))
                out += (lo[:, 1] - lo[:, 0]).tolist()
        return np.array(out)

    sv, sl, tv, tl = svm_score(va), lstm_score(va), svm_score(te), lstm_score(te)
    yv, yt = va["label"].values, te["label"].values
    mu_s, sd_s, mu_l, sd_l = sv.mean(), sv.std(), sl.mean(), sl.std()   # chuẩn hoá theo VAL
    zsv, zlv = zscore(sv, mu_s, sd_s), zscore(sl, mu_l, sd_l)
    zst, zlt = zscore(tv, mu_s, sd_s), zscore(tl, mu_l, sd_l)

    f_ens, w, thr = best_combo(zsv, zlv, yv)
    t_s, f_s = best_threshold(zsv, yv)
    t_l, f_l = best_threshold(zlv, yv)

    rows = [
        ("SVM (ngưỡng mặc định)", macro(yv, (sv > 0).astype(int)), report("SVM (ngưỡng mặc định)", yt, (tv > 0).astype(int))),
        ("SVM (ngưỡng chọn trên val)", f_s, report("SVM (ngưỡng chọn trên val)", yt, (zst >= t_s).astype(int))),
        ("BiLSTM (ngưỡng mặc định)", macro(yv, (sl > 0).astype(int)), report("BiLSTM (ngưỡng mặc định)", yt, (tl > 0).astype(int))),
        ("BiLSTM (ngưỡng chọn trên val)", f_l, report("BiLSTM (ngưỡng chọn trên val)", yt, (zlt >= t_l).astype(int))),
        (f"Ghép w_svm={w}", f_ens, report(f"Ghép w_svm={w}", yt, ((w * zst + (1 - w) * zlt) >= thr).astype(int))),
    ]
    out = pd.DataFrame([{"mô hình": n, "val_f1_macro": round(v, 4), **{k: x for k, x in r.items() if k != "mô hình"}}
                        for n, v, r in rows])
    out = out.rename(columns={"f1_macro": "test_f1_macro"})
    print(f"\n=== {task} (val: {len(va)} mẫu, test: {len(te)} mẫu; 1 seed BiLSTM) ===")
    print(out.to_string(index=False))
    print("\nLưu ý: so SÁNH CÔNG BẰNG là cột 'ngưỡng chọn trên val' với 'Ghép', vì cả hai đều được chỉnh ngưỡng trên val.")

    os.makedirs(RES, exist_ok=True)
    out.to_csv(f"{RES}/ensemble_{task}.csv", index=False, encoding="utf-8-sig")
    cfg = {"w_svm": w, "threshold": thr, "mu_svm": float(mu_s), "sd_svm": float(sd_s),
           "mu_lstm": float(mu_l), "sd_lstm": float(sd_l)}
    json.dump(cfg, open(f"{MODELS}/final/ensemble_{task}.json", "w", encoding="utf-8"), indent=2)
    print(f"Đã lưu {RES}/ensemble_{task}.csv và {MODELS}/final/ensemble_{task}.json")
