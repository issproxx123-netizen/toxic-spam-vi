"""Thí nghiệm độc lập. Lưu kết quả theo lần chạy, giữ nguyên mô hình web."""
import os
import sys
import unicodedata
from pathlib import Path
from datetime import datetime

HERE = Path(__file__).resolve().parent
APP = HERE.parent
os.environ["VARIANT"] = ""
os.environ["MKL_NUM_THREADS"] = "3"
os.environ["OMP_NUM_THREADS"] = "3"
sys.path.insert(0, str(APP / "src"))
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import torch
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score
from inference import clean, load_all, predict, valid

SOURCES = [
    ("Tin tức", "toxic", "processed/toxic"),
    ("Mạng xã hội", "toxic_social", "processed_social/toxic"),
    ("Sản phẩm", "spam", "processed/spam"),
]


def khong_dau(s):
    s = unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def metrics(y, pred):
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return {"Macro_F1": f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0),
            "Precision": tp/max(1, tp+fp), "Recall": tp/max(1, tp+fn),
            "Bao_nham": fp, "Bo_sot": fn, "Phat_hien_dung": tp, "Am_dung": tn}


def chon_cau_hinh(y, pairs):
    # Chỉ sử dụng tập xác thực. Tối ưu trung bình hai điểm Macro-F1.
    # Mỗi phần tử pairs chứa hai mảng điểm cho cùng văn bản, có dấu hoặc bỏ dấu.
    best = None
    for w in (0., .25, .5, .75, 1.):
        signals = [w*word + (1-w)*char for word, char in pairs]
        thresholds = np.unique(np.r_[0., np.quantile(np.concatenate(signals), np.linspace(.05,.99,95))])
        scores = []
        for signal in signals:
            guesses = signal[:,None] > thresholds
            tp = guesses[y == 1].sum(axis=0)
            fp = guesses[y == 0].sum(axis=0)
            fn = (y == 1).sum()-tp
            tn = (y == 0).sum()-fp
            scores.append(tp/(2*tp+fp+fn) + tn/(2*tn+fp+fn))
        avg = (scores[0]+scores[1])/2
        j = int(np.argmax(avg))
        item = (float(avg[j]), w, float(thresholds[j]), float(scores[0][j]), float(scores[1][j]))
        if best is None or item[0] > best[0]:
            best = item
    return best


def run():
    os.chdir(APP)
    torch.set_num_threads(3)
    models = load_all()
    reference = pd.read_csv("results/check_consistency.csv")
    rows, choices, priority = [], [], []
    for name, key, path in SOURCES:
        print("Đang xử lý", name, flush=True)
        data = pd.read_csv("data/"+path+".csv")
        train = data.query("split=='train'")
        val = data.query("split=='val'")
        bundle = models[key]
        vec, clf = bundle[:2]

        # Học mô hình ký tự từ văn bản đã bỏ dấu. Mô hình từ của dự án giữ nguyên.
        chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5),
                                min_df=3, max_features=60000, sublinear_tf=True)
        xtrain = chars.fit_transform(train.text.map(khong_dau))
        svm = LinearSVC(C=.3, class_weight="balanced", max_iter=5000, random_state=42)
        svm.fit(xtrain, train.label)
        del xtrain

        def inputs(part):
            text = part.text.map(clean).tolist()
            return [text, [khong_dau(s) for s in text]]

        def scores(text):
            return (clf.decision_function(vec.transform(text)),
                    svm.decision_function(chars.transform([khong_dau(t) for t in text])))

        val_signals = [scores(x) for x in inputs(val)]
        avg, w, cut, s1, s2 = chon_cau_hinh(val.label.to_numpy(), val_signals)
        for signals, expected in zip(val_signals, (s1,s2)):
            guess = w*signals[0]+(1-w)*signals[1] > cut
            assert abs(metrics(val.label, guess)["Macro_F1"]-expected) < 1e-9
        choices.append(dict(Nguon=name, Trong_so_tu=w, Trong_so_ky_tu=1-w, Nguong=cut,
                            F1_val_goc=s1, F1_val_bo_dau=s2, Trung_binh=avg))

        # Cố định w và cut trước khi tính kết quả kiểm thử.
        test = data.query("split=='test'")
        y = test.label.to_numpy()
        variants = inputs(test)
        for variant, text in zip(["Gốc","Bỏ dấu"], variants):
            base = predict(bundle, text, key)
            sw, sc = scores(text)
            proposed = (w*sw + (1-w)*sc > cut).astype(int)
            for method, pred in [("Ứng dụng", base["verdict"]), ("Thử nghiệm", proposed)]:
                m = metrics(y, pred)
                rows.append(dict(Nguon=name, Kieu=variant, Cach=method, So_cau=len(y), **m))
                if method == "Ứng dụng" and variant == "Gốc":
                    ref = reference.query("source==@key and subset=='full' and model=='verdict'").iloc[0]
                    assert (m["Am_dung"],m["Bao_nham"],m["Bo_sot"],m["Phat_hien_dung"]) == (ref.TN,ref.FP,ref.FN,ref.TP)
            if variant == "Gốc":
                # Minh họa xếp hàng chờ duyệt, không coi đồng thuận là xác suất.
                ok = np.array([valid(s) for s in text])
                both = (base["svm"]==1) & (base["net"]==1)
                any_flag = (base["svm"]==1) | (base["net"]==1) | (base["verdict"]==1)
                groups = [("Ưu tiên",ok & both), ("Xem lại",ok & any_flag & ~both),
                          ("Chưa có cờ",ok & ~any_flag), ("Quá ngắn",~ok)]
                assert np.all(np.sum([mask for _,mask in groups],axis=0)==1)
                for label,mask in groups:
                    n,positive = int(mask.sum()), int(y[mask].sum())
                    priority.append(dict(Nguon=name, Nhom=label, So_cau=n, Duong_thuc=positive,
                                         Ty_le_duong=positive/n if n else None))
    dest = HERE / 'runs' / datetime.now().strftime("Ket_qua_%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True)
    for name, data in [("So_sanh",rows),("Cau_hinh",choices),("Uu_tien",priority)]:
        frame = pd.DataFrame(data)
        frame.to_csv(dest/(name+".csv"), encoding="utf-8-sig", index=False, float_format="%.6f")
        print(frame.round(4).to_string(index=False))
    from xem_ket_qua import write_html
    write_html(dest, rows, choices, priority)
    print("Thư mục kết quả", dest, flush=True)


if __name__=="__main__":
    run()
