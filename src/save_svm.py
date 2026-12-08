import os
import joblib, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from paths import DATA, MODELS

CFG = {"toxic": dict(ng=(1, 2), mindf=1, C=0.3),
       "spam": dict(ng=(1, 3), mindf=2, C=0.1)}
os.makedirs(f"{MODELS}/final", exist_ok=True)
for task, c in CFG.items():
    tr = pd.read_csv(f"{DATA}/{task}.csv").query("split == 'train'")
    vec = TfidfVectorizer(ngram_range=c["ng"], min_df=c["mindf"], sublinear_tf=True)
    clf = LinearSVC(C=c["C"], class_weight="balanced").fit(vec.fit_transform(tr["text"]), tr["label"])
    joblib.dump((vec, clf), f"{MODELS}/final/svm_{task}.joblib")
    print("Đã lưu SVM", task)