import os, sys, itertools
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support
from paths import DATA, RES

task = sys.argv[1]                       # toxic | spam
df = pd.read_csv(f"{DATA}/{task}.csv")
tr, va, te = (df[df["split"] == s] for s in ["train", "val", "test"])

rows = []
for ng, mindf, C, cw in itertools.product([(1, 1), (1, 2), (1, 3)], [1, 2, 3],
                                          [0.1, 0.3, 1, 3], ["balanced", None]):
    vec = TfidfVectorizer(ngram_range=ng, min_df=mindf, sublinear_tf=True)
    clf = LinearSVC(C=C, class_weight=cw).fit(vec.fit_transform(tr["text"]), tr["label"])
    f = f1_score(va["label"], clf.predict(vec.transform(va["text"])), average="macro")
    rows.append({"ngram": ng, "min_df": mindf, "C": C, "class_weight": cw, "val_f1": round(f, 4)})

res = pd.DataFrame(rows).sort_values("val_f1", ascending=False)
print("5 cấu hình tốt nhất trên tập VALIDATION:")
print(res.head(5).to_string(index=False))

best = res.iloc[0]
cw = None if pd.isna(best["class_weight"]) else best["class_weight"]
vec = TfidfVectorizer(ngram_range=best["ngram"], min_df=int(best["min_df"]), sublinear_tf=True)
clf = LinearSVC(C=float(best["C"]), class_weight=cw).fit(vec.fit_transform(tr["text"]), tr["label"])
pred = clf.predict(vec.transform(te["text"])); y = te["label"].values
p, r, f1c, _ = precision_recall_fscore_support(y, pred, labels=[1], zero_division=0)
print("\n==== TEST (SVM đã tinh chỉnh) ====")
print({"acc": round(accuracy_score(y, pred), 4),
       "f1_macro": round(f1_score(y, pred, average="macro"), 4),
       "p1": round(p[0], 4), "r1": round(r[0], 4), "f1_1": round(f1c[0], 4)})

os.makedirs(RES, exist_ok=True)
res.to_csv(f"{RES}/tuning_svm_{task}.csv", index=False)