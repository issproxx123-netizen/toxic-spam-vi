import sys
import pandas as pd

path = sys.argv[1]                      # ví dụ results/pred_toxic_s1_w3_e3.csv
d = pd.read_csv(path)
d["n_words"] = d["text"].str.split().str.len()
fn = d[(d.label == 1) & (d.pred == 0)]  # bỏ sót
fp = d[(d.label == 0) & (d.pred == 1)]  # báo nhầm

print("Tổng:", len(d), "| bỏ sót:", len(fn), "| báo nhầm:", len(fp))
print("Độ dài TB, dự đoán đúng:", round(d[d.label == d.pred].n_words.mean(), 1),
      "| sai:", round(d[d.label != d.pred].n_words.mean(), 1))

for name, x in [("BỎ SÓT", fn), ("BÁO NHẦM", fp)]:
    print(f"\n--- 15 ca {name} ---")
    for t in x["text"].sample(min(15, len(x)), random_state=1):
        print("-", t[:200])

out = path.replace("pred_", "errors_")
errors = pd.concat([fn.assign(loai="bo_sot"), fp.assign(loai="bao_nham")])
errors["kieu_loi"] = ""
errors[["loai", "label", "pred", "text", "kieu_loi"]].to_csv(out, index=False, encoding="utf-8-sig")
print("\nĐã lưu:", out)