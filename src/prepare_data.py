import os, re, unicodedata
import pandas as pd

os.makedirs("data/processed", exist_ok=True)

def clean(t):
    t = unicodedata.normalize("NFC", str(t)).lower()
    t = re.sub(r"https?://\S+|www\.\S+", " url ", t)
    t = re.sub(r"(.)\1{2,}", r"\1", t)          # quáaaa -> quá, !!! -> !
    return re.sub(r"\s+", " ", t).strip()

def finish(df, name):
    order = {"train": 0, "val": 1, "test": 2}
    df = df.dropna(subset=["text", "label", "split"]).copy()
    df["text"] = df["text"].map(clean)
    df = df[df["text"].str.split().str.len() >= 2]
    # train đứng trước: bình luận trùng sẽ bị xoá ở val/test, tránh rò rỉ dữ liệu
    df = df.assign(_o=df["split"].map(order)).sort_values("_o", kind="stable").drop(columns="_o")
    df = df.drop_duplicates(subset="text")
    df["label"] = df["label"].astype(int)
    df.to_csv(f"data/processed/{name}.csv", index=False, encoding="utf-8-sig")
    print(f"\n=== {name}: {df.shape} ===")
    print(df.groupby(["split", "label"]).size())
    print("Ví dụ nhãn 1:", df[df.label == 1]["text"].head(5).tolist())

# --- Độc hại (ViCTSD) ---
parts = []
for s, sp in [("train", "train"), ("validation", "val"), ("test", "test")]:
    d = pd.read_csv(f"data/raw/victsd_{s}.csv")
    parts.append(pd.DataFrame({"text": d["Comment"], "label": d["Toxicity"], "split": sp}))
finish(pd.concat(parts), "toxic")

# --- Spam (ViSpamReviews) ---
d = pd.read_csv("data/raw/vispamreviews.csv")
finish(pd.DataFrame({
    "text": d["Comment"],
    "label": d["Label"],
    "split": d["type"].map({"train": "train", "dev": "val", "test": "test"}),
}), "spam")