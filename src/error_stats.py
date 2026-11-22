import sys
import pandas as pd

d = pd.read_csv(sys.argv[1])
d["n_words"] = d["text"].str.split().str.len()
d["sai"] = d["label"] != d["pred"]
d["khong_dau"] = ~d["text"].str.contains(
    r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]")
d["nhom_dai"] = pd.cut(d["n_words"], [0, 5, 10, 20, 40, 1000],
                       labels=["<=5", "6-10", "11-20", "21-40", ">40"])
print("Tỉ lệ sai chung:", round(d["sai"].mean(), 3))
print("\nTỉ lệ sai theo độ dài:")
print(d.groupby("nhom_dai", observed=True)["sai"].agg(["mean", "count"]).round(3))
print("\nTỉ lệ sai theo việc không có dấu tiếng Việt:")
print(d.groupby("khong_dau")["sai"].agg(["mean", "count"]).round(3))