"""Chuẩn bị tập dữ liệu mạng xã hội ViHSD cho biến thể VARIANT=social."""
import os, re, unicodedata
import pandas as pd

OUT_DIR = "data/processed_social"
os.makedirs(OUT_DIR, exist_ok=True)


def clean(t):
    t = unicodedata.normalize("NFC", str(t)).lower()
    t = re.sub(r"https?://\S+|www\.\S+", " url ", t)
    t = re.sub(r"(.)\1{2,}", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


parts = []
for s, sp in [("train", "train"), ("validation", "val"), ("test", "test")]:
    d = pd.read_csv(f"data/raw/vihsd_{s}.csv")
    lab = d["label_id"]
    if not pd.api.types.is_numeric_dtype(lab):
        lab = lab.astype(str).str.upper().map({"CLEAN": 0, "OFFENSIVE": 1, "HATE": 2})
    parts.append(pd.DataFrame({"text": d["free_text"], "label": (lab.astype(int) >= 1).astype(int), "split": sp}))

order = {"train": 0, "val": 1, "test": 2}
df = pd.concat(parts).dropna(subset=["text", "label", "split"]).copy()
df["text"] = df["text"].map(clean)
df = df[df["text"].str.split().str.len() >= 2]
df = df.assign(_o=df["split"].map(order)).sort_values("_o", kind="stable").drop(columns="_o")
df = df.drop_duplicates(subset="text")
df["label"] = df["label"].astype(int)
df.to_csv(f"{OUT_DIR}/toxic.csv", index=False, encoding="utf-8-sig")

print(f"=== social toxic (ViHSD): {df.shape} ===")
print(df.groupby(["split", "label"]).size())
