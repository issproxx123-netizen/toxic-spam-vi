import argparse, os, collections
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support
from paths import DATA, RES, MODELS

ap = argparse.ArgumentParser()
ap.add_argument("task")                                   # toxic | spam
ap.add_argument("model", choices=["cnn", "bilstm"])
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--w1", type=float, default=1.0)          # trọng số nhãn 1
ap.add_argument("--emb", type=int, default=128)           # số chiều embedding
ap.add_argument("--hid", type=int, default=128)           # BiLSTM: hidden; CNN: số filter
ap.add_argument("--drop", type=float, default=0.5)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--maxlen", type=int, default=128)
ap.add_argument("--minfreq", type=int, default=2)
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--final", action="store_true")           # có cờ này mới đo trên tập TEST
ap.add_argument("--save", action="store_true")            # chỉ lưu mô hình cho demo
a = ap.parse_args()

tag = (f"{a.task}_{a.model}_e{a.emb}_h{a.hid}_d{a.drop:g}_lr{a.lr:g}"
       f"_b{a.batch}_w{a.w1:g}_s{a.seed}")
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"

df = pd.read_csv(f"{DATA}/{a.task}.csv")
tr, va, te = (df[df["split"] == s].reset_index(drop=True) for s in ["train", "val", "test"])

cnt = collections.Counter(w for t in tr["text"] for w in str(t).split())
vocab = {"<pad>": 0, "<unk>": 1}
for w, c in cnt.items():
    if c >= a.minfreq:
        vocab[w] = len(vocab)

def encode(texts):
    out = []
    for t in texts:
        ids = [vocab.get(w, 1) for w in str(t).split()][:a.maxlen]
        out.append(ids if ids else [1])
    return out

_enc = {}                                                 # mã hoá 1 lần cho mỗi tập, không lặp lại mỗi epoch

def batches(texts, labels, shuffle, key):
    if key not in _enc:
        _enc[key] = encode(texts)
    X, y = _enc[key], np.array(labels)
    idx = np.random.permutation(len(X)) if shuffle else np.arange(len(X))
    for i in range(0, len(X), a.batch):
        b = idx[i:i + a.batch]
        L = max(5, max(len(X[j]) for j in b))
        arr = np.zeros((len(b), L), dtype=np.int64)
        for k, j in enumerate(b):
            arr[k, :len(X[j])] = X[j]
        yield torch.from_numpy(arr).to(dev), torch.tensor(y[b]).to(dev)

class TextCNN(nn.Module):
    def __init__(self, V, d, nf, drop, ks=(2, 3, 4, 5)):
        super().__init__()
        self.emb = nn.Embedding(V, d, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(d, nf, k) for k in ks])
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(nf * len(ks), 2)
    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        h = torch.cat([torch.relu(c(e)).max(dim=2).values for c in self.convs], dim=1)
        return self.fc(self.drop(h))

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

V = len(vocab)
model = (TextCNN(V, a.emb, a.hid, a.drop) if a.model == "cnn"
         else BiLSTM(V, a.emb, a.hid, a.drop)).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=a.lr)
lossf = nn.CrossEntropyLoss(weight=torch.tensor([1.0, a.w1], device=dev))

def predict(d, key):
    model.eval(); P = []
    with torch.no_grad():
        for xb, _ in batches(d["text"], d["label"], False, key):
            P += model(xb).argmax(1).cpu().tolist()
    return np.array(P)

best, best_ep, best_state = -1, 0, None
for ep in range(a.epochs):
    model.train()
    for xb, yb in batches(tr["text"], tr["label"], True, "tr"):
        opt.zero_grad()
        lossf(model(xb), yb).backward()
        opt.step()
    f = f1_score(va["label"], predict(va, "va"), average="macro")
    if f > best:
        best, best_ep = f, ep + 1
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
model.load_state_dict(best_state)

def append(path, row):
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)

os.makedirs(RES, exist_ok=True)
hp = {"task": a.task, "model": a.model, "emb": a.emb, "hid": a.hid, "drop": a.drop,
      "lr": a.lr, "batch": a.batch, "maxlen": a.maxlen, "minfreq": a.minfreq,
      "w1": a.w1, "seed": a.seed}
print(f"{tag}: val macro F1 tốt nhất = {best:.4f} (epoch {best_ep})")

if a.save:                                                # lưu mô hình cho demo rồi dừng
    os.makedirs(f"{MODELS}/final", exist_ok=True)
    torch.save({"state": model.state_dict(), "vocab": vocab, "hp": hp},
               f"{MODELS}/final/{a.task}_{a.model}.pt")
    print(f"Đã lưu mô hình vào {MODELS}/final/")
    raise SystemExit

if not a.final:                                           # chế độ tinh chỉnh: chỉ dùng VAL
    append(f"{RES}/tuning.csv", {**hp, "best_epoch": best_ep, "val_f1": round(best, 4)})
else:                                                     # chế độ cuối: đo trên TEST
    pred, y = predict(te, "te"), te["label"].values
    p, r, f1c, _ = precision_recall_fscore_support(y, pred, labels=[1], zero_division=0)
    row = {**hp, "acc": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro"),
           "p1": p[0], "r1": r[0], "f1_1": f1c[0]}
    print("==== TEST ====", {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    append(f"{RES}/metrics_scratch.csv", row)
    te[["text", "label"]].assign(pred=pred).to_csv(
        f"{RES}/pred_{tag}.csv", index=False, encoding="utf-8-sig")