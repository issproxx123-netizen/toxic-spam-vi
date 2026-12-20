import ast, os
import joblib, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from paths import DATA, RES, MODELS

DEFAULT_CFG = {
    "toxic": dict(ng=(1, 2), mindf=1, C=0.3, cw="balanced"),
    "spam": dict(ng=(1, 3), mindf=2, C=0.1, cw="balanced"),
}


def load_cfg(task):
    p = f"{RES}/tuning_svm_{task}.csv"
    if os.path.exists(p):
        best = pd.read_csv(p).sort_values("val_f1", ascending=False).iloc[0]
        cw = None if pd.isna(best["class_weight"]) else str(best["class_weight"])
        return dict(ng=ast.literal_eval(str(best["ngram"])),
                    mindf=int(best["min_df"]), C=float(best["C"]), cw=cw)
    return DEFAULT_CFG[task]


os.makedirs(f"{MODELS}/final", exist_ok=True)
for task in ["toxic", "spam"]:
    p = f"{DATA}/{task}.csv"
    if not os.path.exists(p):
        continue
    c = load_cfg(task)
    tr = pd.read_csv(p).query("split == 'train'")
    vec = TfidfVectorizer(ngram_range=c["ng"], min_df=c["mindf"], sublinear_tf=True)
    clf = LinearSVC(C=c["C"], class_weight=c["cw"]).fit(vec.fit_transform(tr["text"]), tr["label"])
    joblib.dump((vec, clf), f"{MODELS}/final/svm_{task}.joblib")
    print("Đã lưu SVM", task, c)