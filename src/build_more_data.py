"""Tạo bộ dữ liệu mở rộng data/processed_<variant>/{toxic,spam}.csv (cùng định dạng prepare_data.py).

Nguyên tắc:
  - Tập val và test GIỮ NGUYÊN 100% bản gốc (data/processed), nên điểm số so sánh được với bản cũ.
  - Mọi dữ liệu thêm chỉ vào tập train. Văn bản trùng với bất kỳ dòng nào của bản gốc (kể cả val/test) bị bỏ.
  - Giới hạn theo máy: --max-train auto đọc data/hw_profile.json (tạo bằng hw_profile.py).

Nguồn thêm:
  toxic  ViHSD (đã tải sẵn bởi download_data.py): HATE/OFFENSIVE -> 1, CLEAN -> 0
  crawl  bình luận tự thu thập (youtube/shop), gán nhãn giả bằng SVM, chỉ giữ ca rất chắc chắn (tuỳ chọn)
  nhiễu  sinh thêm bản bị nhiễu nhẹ của các mẫu nhãn 1 trong train (tuỳ chọn)

Ví dụ:
  python src/build_more_data.py                                  # toxic + ViHSD, spam giữ nguyên
  python src/build_more_data.py --max-train auto                 # cắt theo giới hạn máy
  python src/build_more_data.py --vihsd hate --aug-pos 1
  python src/build_more_data.py --crawled-toxic data/raw/youtube_comments.csv --pseudo-margin 1.0
Sau đó:  set VARIANT=plus   rồi chạy lại baseline / tune_svm / run_tuning / train_scratch như bình thường.
"""
import argparse, json, os, random, re, unicodedata
import numpy as np, pandas as pd

BASE = "data/processed"       # bản gốc do prepare_data.py tạo, script này KHÔNG sửa
RAW = "data/raw"
EXTRA_SRC = ("vihsd", "crawl", "aug")

ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="plus", help="tên bản mở rộng -> data/processed_<variant>")
ap.add_argument("--tasks", default="toxic,spam")
ap.add_argument("--vihsd", choices=["both", "hate", "off"], default="both",
                help="both: HATE+OFFENSIVE=1 | hate: chỉ HATE=1, bỏ OFFENSIVE | off: không dùng")
ap.add_argument("--vihsd-splits", default="train,validation,test")
ap.add_argument("--crawled-toxic", default="", help="CSV có cột 'comment' (vd data/raw/youtube_comments.csv)")
ap.add_argument("--crawled-spam", default="", help="CSV có cột 'comment' (vd data/raw/shop_comments.csv)")
ap.add_argument("--pseudo-margin", type=float, default=1.0,
                help="chỉ giữ bình luận crawl có |điểm SVM| >= ngưỡng này (càng cao càng ít nhưng chắc)")
ap.add_argument("--aug-pos", type=int, default=0, help="số bản nhiễu cho mỗi mẫu nhãn 1 (0 = tắt)")
ap.add_argument("--max-train", default="none", help="none | auto | số dòng tối đa của tập train")
ap.add_argument("--cap-for", choices=["scratch", "phobert", "all"], default="scratch",
                help="với auto: giới hạn theo mô hình tự train, PhoBERT, hay chặt nhất trong cả hai")
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()


def clean(t):  # GIỐNG HỆT prepare_data.py và app.py: sửa chỗ nào phải sửa cả ba
    t = unicodedata.normalize("NFC", str(t)).lower()
    t = re.sub(r"https?://\S+|www\.\S+", " url ", t)
    t = re.sub(r"(.)\1{2,}", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def prep(d, src, min_words=2):
    d = d.dropna(subset=["text", "label"]).copy()
    d["text"] = d["text"].map(clean)
    d = d[d["text"].str.split().str.len() >= min_words]
    d["label"] = d["label"].astype(int)
    d["src"] = src
    return d[["text", "label", "src"]]


def pick(d, names, path):
    for c in names:
        if c in d.columns:
            return c
    raise KeyError(f"{path}: không thấy cột nào trong {names}; các cột hiện có: {list(d.columns)}")


def load_vihsd():
    frames = []
    for s in a.vihsd_splits.split(","):
        p = f"{RAW}/vihsd_{s}.csv"
        if not os.path.exists(p):
            print(f"  [thiếu] {p} -> chạy python src/download_data.py")
            continue
        d = pd.read_csv(p)
        lab = d[pick(d, ["label_id", "label", "Label"], p)]
        if not pd.api.types.is_numeric_dtype(lab):             # nhãn dạng chữ: CLEAN / OFFENSIVE / HATE
            lab = lab.astype(str).str.upper().map({"CLEAN": 0, "OFFENSIVE": 1, "HATE": 2})
        frames.append(pd.DataFrame({"text": d[pick(d, ["free_text", "content", "text", "Comment"], p)], "raw": lab}))
    if not frames:
        return None
    d = pd.concat(frames).dropna(subset=["text", "raw"])
    d["raw"] = d["raw"].astype(int)
    if a.vihsd == "hate":
        d = d[d["raw"] != 1]                       # OFFENSIVE nằm giữa hai nhãn nên bỏ, không ép về 0
        d["label"] = (d["raw"] == 2).astype(int)
    else:
        d["label"] = (d["raw"] >= 1).astype(int)
    return prep(d[["text", "label"]], "vihsd")


def pseudo_label(base_train, path):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    if not os.path.exists(path):
        print(f"  [thiếu] {path}")
        return None
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    clf = LinearSVC(class_weight="balanced").fit(vec.fit_transform(base_train["text"]), base_train["label"])
    d = pd.read_csv(path)
    d = pd.DataFrame({"text": d[pick(d, ["comment", "Comment", "text"], path)], "label": 0})
    d = prep(d, "crawl", min_words=3).drop_duplicates("text")
    score = clf.decision_function(vec.transform(d["text"]))
    keep = np.abs(score) >= a.pseudo_margin
    d = d[keep].assign(label=(score[keep] > 0).astype(int))
    print(f"  crawl {path}: giữ {len(d)} ca chắc chắn (nhãn 1: {int(d['label'].sum())}, nhãn 0: {int((d['label'] == 0).sum())})")
    return d


def noisy(text, rng, p_del=0.1, p_swap=0.1):
    w = text.split()
    if len(w) < 4:
        return text
    kept = [x for x in w if rng.random() > p_del]
    w = kept if len(kept) >= 2 else w
    for i in range(len(w) - 1):
        if rng.random() < p_swap:
            w[i], w[i + 1] = w[i + 1], w[i]
    return " ".join(w)


def take(df, n, seed):
    """Lấy n dòng, giữ tỉ lệ nhãn."""
    if n >= len(df):
        return df
    if n <= 0:
        return df.iloc[0:0]
    parts = [g.sample(n=max(1, round(n * len(g) / len(df))), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts).sample(frac=1, random_state=seed).head(n)


def resolve_cap():
    if a.max_train == "none":
        return None
    if a.max_train != "auto":
        return int(a.max_train)
    p = "data/hw_profile.json"
    if not os.path.exists(p):
        print("  [auto] chưa có data/hw_profile.json -> không giới hạn. Chạy python src/hw_profile.py trước.")
        return None
    caps = json.load(open(p, encoding="utf-8")).get("max_train_rows", {})
    keys = {"scratch": ["cnn", "bilstm"], "phobert": ["phobert"], "all": list(caps)}[a.cap_for]
    vals = [caps[k] for k in keys if k in caps]
    if not vals:
        print(f"  [auto] hw_profile.json không có số liệu cho {a.cap_for} -> không giới hạn.")
        return None
    return min(vals)


cap = resolve_cap()
out_dir = f"{BASE}_{a.variant}"
os.makedirs(out_dir, exist_ok=True)
rng = random.Random(a.seed)

for task in a.tasks.split(","):
    print(f"\n=== {task} ===")
    base = pd.read_csv(f"{BASE}/{task}.csv").assign(src="base")
    seen = set(base["text"])
    tr_base = base[base["split"] == "train"]

    extras = []
    if task == "toxic" and a.vihsd != "off":
        v = load_vihsd()
        if v is not None:
            extras.append(v)
    crawled = a.crawled_toxic if task == "toxic" else a.crawled_spam
    if crawled:
        c = pseudo_label(tr_base, crawled)
        if c is not None:
            extras.append(c)

    ex = pd.concat(extras) if extras else pd.DataFrame(columns=["text", "label", "src"])
    n_raw = len(ex)
    ex = ex[~ex["text"].isin(seen)].drop_duplicates("text")        # chống rò rỉ và trùng lặp
    print(f"  dữ liệu thêm: {n_raw} -> {len(ex)} sau khi bỏ ca trùng bản gốc / trùng nhau")

    if a.aug_pos > 0:
        pos = pd.concat([tr_base, ex])
        pos = pos[pos["label"] == 1]
        aug = pd.DataFrame([{"text": noisy(t, rng), "label": 1, "src": "aug"}
                            for t in pos["text"] for _ in range(a.aug_pos)])
        known = seen | set(ex["text"])
        aug = aug[~aug["text"].isin(known)].drop_duplicates("text")
        print(f"  bản nhiễu của nhãn 1: {len(aug)}")
        ex = pd.concat([ex, aug])

    if cap is not None:
        room = cap - len(tr_base)
        if room <= 0:
            print(f"  [cảnh báo] giới hạn {cap} <= số dòng train gốc ({len(tr_base)}): bỏ toàn bộ dữ liệu thêm")
            ex = ex.iloc[0:0]
        elif len(ex) > room:
            real, aug = ex[ex["src"] != "aug"], ex[ex["src"] == "aug"]
            ex = pd.concat([take(real, room, a.seed), take(aug, room - min(room, len(real)), a.seed)])
            print(f"  cắt theo giới hạn máy {cap:,} dòng train: giữ {len(ex)} dòng thêm")

    ex = ex.assign(split="train")
    out = pd.concat([base, ex[["text", "label", "split", "src"]]], ignore_index=True)

    # kiểm tra: val/test không đổi và không trùng với train
    tr_text = set(out.loc[out["split"] == "train", "text"])
    leak = sum(len(tr_text & set(out.loc[out["split"] == s, "text"])) for s in ["val", "test"])
    for s in ["val", "test"]:
        assert out[out["split"] == s].shape[0] == base[base["split"] == s].shape[0], f"{s} bị thay đổi"
    print(f"  kiểm tra rò rỉ train/val/test: {leak} ca trùng (phải = 0 với dữ liệu thêm)")

    out.to_csv(f"{out_dir}/{task}.csv", index=False, encoding="utf-8-sig")
    print(f"  Đã lưu {out_dir}/{task}.csv")
    print(out.groupby(["split", "src", "label"]).size().unstack(fill_value=0).to_string())
    pos_rate = out[out["split"] == "train"]["label"].mean()
    print(f"  tỉ lệ nhãn 1 trong train: {pos_rate:.3f} (gốc: {tr_base['label'].mean():.3f})")

print(f"\nXong. Chạy tiếp:  set VARIANT={a.variant}   (PowerShell: $env:VARIANT = \"{a.variant}\")")
print("rồi baseline.py / tune_svm.py / run_tuning.py / train_scratch.py như bình thường; kết quả nằm ở"
      f" results_{a.variant}/ và models_{a.variant}/")
