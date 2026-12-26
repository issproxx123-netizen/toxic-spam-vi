"""So sánh SVM giữa ViCTSD và ViHSD. Chỉ ghi bảng số liệu, không đổi trọng số ứng dụng."""
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC


def score(source, train, tests):
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),
        LinearSVC(C=0.3, class_weight="balanced", random_state=42, max_iter=5000),
    )
    model.fit(train.text, train.label)
    for target, ev in tests.items():
        pred = model.predict(ev.text)
        tn, fp, fn, tp = confusion_matrix(ev.label, pred, labels=[0, 1]).ravel()
        yield dict(train=source, test=target, n=len(ev), TN=tn, FP=fp, FN=fn, TP=tp,
                   macro_F1=f1_score(ev.label, pred, average="macro"),
                   precision=tp / (tp + fp) if tp + fp else 0.,
                   recall=tp / (tp + fn) if tp + fn else 0.)


def run(project):
    train, tests = {}, {}
    for name, folder in [("ViCTSD", "processed"), ("ViHSD", "processed_social")]:
        data = pd.read_csv(project / "data" / folder / "toxic.csv")
        train[name] = data[data.split == "train"]
        tests[name] = data[data.split == "test"]

    # Giữ cố định các câu kiểm thử ngay cả khi giảm số mẫu huấn luyện.
    seen = set(pd.concat(list(train.values())).text)
    for name, test in tests.items():
        tests[name] = test[~test.text.isin(seen)]
        print(name, "train", len(train[name]), "test", len(tests[name]),
              "removed", len(test) - len(tests[name]))

    rows = []
    for name, frame in train.items():
        rows.extend(score(name, frame, tests))
    size = len(train["ViCTSD"])
    for seed in range(1, 6):
        part, _ = train_test_split(train["ViHSD"], train_size=size,
                                   stratify=train["ViHSD"].label, random_state=seed)
        rows.extend(score(f"ViHSD_{size}_s{seed}", part, tests))

    out = pd.DataFrame(rows)
    print(out.iloc[4:].groupby("test").macro_F1.agg(["mean", "std"]))
    dest = project / "results" / "cross_domain.csv"
    dest.parent.mkdir(exist_ok=True)
    out.to_csv(dest, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1])
