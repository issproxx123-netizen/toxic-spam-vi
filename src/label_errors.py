import sys, os
import pandas as pd

src = sys.argv[1]                                           # file errors_...csv
n_max = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9    # số ca tối đa mỗi loại
out = src.replace("errors_", "labeled_")

CATS = {
    "toxic": [
        ("xuc_pham_gian_tiep", "mỉa mai, biệt danh, chế giễu"),
        ("buc_xuc_thuong_cam", "bức xúc/thương cảm, nhãn thật là bình thường"),
        ("ngoai_hinh", "nói về ngoại hình, cân nặng"),
        ("tu_long_khong_dau", "viết tắt, không dấu, từ lóng"),
        ("nhan_mo_ho", "nhãn gốc đáng nghi"),
        ("khac", "không thuộc nhóm nào"),
    ],
    "spam": [
        ("ngan_chung_chung", "rất ngắn, chung chung"),
        ("lac_de", "không liên quan sản phẩm"),
        ("chua_dung_sp", "chưa dùng, chưa biết chất lượng"),
        ("nhan_xu", "viết để nhận xu"),
        ("hoi_dap_ho_tro", "hỏi đáp, hướng dẫn, nhờ hỗ trợ"),
        ("nhan_mau_thuan", "gần giống ca khác nhưng nhãn ngược"),
        ("khac", "không thuộc nhóm nào"),
    ],
}
task = "toxic" if "toxic" in src else "spam"
cats = CATS[task]

if os.path.exists(out):
    d = pd.read_csv(out)                                    # tiếp tục bản đã gắn dở
else:
    d = pd.read_csv(src)
    parts = [x.sample(min(len(x), n_max), random_state=1) for _, x in d.groupby("loai")]
    d = pd.concat(parts).reset_index(drop=True)
d["kieu_loi"] = d["kieu_loi"].astype("object")

def save_and_report():
    d.to_csv(out, index=False, encoding="utf-8-sig")
    print("\nĐã lưu:", out)
    done = d[d["kieu_loi"].notna() & (d["kieu_loi"] != "")]
    if len(done):
        print(done.groupby(["kieu_loi", "loai"]).size().unstack(fill_value=0))

todo = list(d.index[d["kieu_loi"].isna() | (d["kieu_loi"] == "")])
print(f"Còn {len(todo)}/{len(d)} ca. Gõ số để chọn, s = bỏ qua, q = lưu và thoát.")

for k, i in enumerate(todo, 1):
    r = d.loc[i]
    print("\n" + "=" * 70)
    print(f"[{k}/{len(todo)}] {'BỎ SÓT' if r['loai'] == 'bo_sot' else 'BÁO NHẦM'}"
          f" | nhãn thật = {r['label']} | mô hình đoán = {r['pred']}")
    print(r["text"], "\n")
    for j, (name, hint) in enumerate(cats, 1):
        print(f"  {j}. {name}  ({hint})")
    while True:
        a = input("Chọn: ").strip().lower()
        if a == "q":
            save_and_report()
            sys.exit()
        if a == "s":
            break
        if a.isdigit() and 1 <= int(a) <= len(cats):
            d.at[i, "kieu_loi"] = cats[int(a) - 1][0]
            break
        print("Không hợp lệ, gõ lại.")
    if k % 10 == 0:
        d.to_csv(out, index=False, encoding="utf-8-sig")

print("\nXong!")
save_and_report()