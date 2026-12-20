import sys, os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from paths import DATA, RES

task = sys.argv[1]
df = pd.read_csv(f"{DATA}/{task}.csv")
tr, va, te = (df[df["split"] == s] for s in ["train", "val", "test"])

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
clf = LinearSVC(class_weight="balanced").fit(vec.fit_transform(tr["text"]), tr["label"])

test_pred = None
for name, d in [("VAL", va), ("TEST", te)]:
    pred = clf.predict(vec.transform(d["text"]))
    if name == "TEST":
        test_pred = pred
    print(f"==== {name} ====")
    print(classification_report(d["label"], pred, digits=4))

os.makedirs(RES, exist_ok=True)
ConfusionMatrixDisplay.from_predictions(te["label"], test_pred)
plt.savefig(f"{RES}/cm_baseline_{task}.png", dpi=120)
plt.close()