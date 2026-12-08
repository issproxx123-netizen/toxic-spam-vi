# Tải ViHSD từ bản sao công khai visolex/ViHSD (bản gốc sonlam1102/vihsd yêu cầu đăng nhập Hugging Face)
import os
import pandas as pd
from datasets import load_dataset

os.makedirs("data/raw", exist_ok=True)
ds = load_dataset("visolex/ViHSD")
df = pd.concat([ds[s].to_pandas() for s in ds.keys()], ignore_index=True)
print("Các cột:", list(df.columns), "| tổng:", len(df))


def pick(names):
    for c in names:
        if c in df.columns:
            return c
    raise KeyError(f"Không thấy cột nào trong {names}; các cột hiện có: {list(df.columns)}")


tcol = pick(["free_text", "text", "content"])
lcol = pick(["label_id", "label"])
print(df[lcol].value_counts())
split_col = next((c for c in ["type", "split"] if c in df.columns), None)

out = pd.DataFrame({"free_text": df[tcol], "label_id": df[lcol]})
if split_col is None:
    print("Không có cột chia tập, ghi tất cả vào vihsd_train.csv")
    out["sp"] = "train"
else:
    print(df[split_col].value_counts())
    out["sp"] = df[split_col].astype(str).str.lower().replace({"dev": "validation", "val": "validation"})

known = {"train", "validation", "test"}
if not set(out["sp"]) <= known:
    print("Giá trị chia tập lạ:", sorted(set(out["sp"]) - known), "-> gộp hết vào vihsd_train.csv")
    out["sp"] = "train"          # build_more_data.py dùng cả ba tập làm dữ liệu thêm nên không ảnh hưởng

for s in ["train", "validation", "test"]:
    d = out[out["sp"] == s][["free_text", "label_id"]]
    d.to_csv(f"data/raw/vihsd_{s}.csv", index=False, encoding="utf-8-sig")
    print(s, d.shape)
