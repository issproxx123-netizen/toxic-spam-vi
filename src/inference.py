"""Dùng chung cho ô nhập, CSV và kiểm tra hồi quy. Không ghi đè mô hình đã lưu."""
from collections import defaultdict
import json
from pathlib import Path
import re
import unicodedata

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from paths import MODELS


def clean(t):
    text = unicodedata.normalize("NFC", str(t)).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " url ", text)
    text = re.sub(r"(.)\1{2,}", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def valid(text):
    return sum(any(ch.isalpha() for ch in w) for w in text.split()) >= 2


# Không dùng nhãn "đánh giá rác" như nhãn quảng cáo ngoài miền sản phẩm.
# Chỉ dùng khi người kiểm duyệt chủ động bật bộ lọc bổ sung.
PROMO = re.compile(
    r"\b(?:mua ngay|đặt hàng|chốt đơn|giảm giá|khuyến mãi|ưu đãi|mã giảm|"
    r"miễn phí|freeship|sale|voucher|kiếm tiền|tuyển cộng tác viên|"
    r"inbox|nhắn tin ngay|liên hệ|zalo|hotline|đăng ký ngay|click vào|"
    r"bấm vào|truy cập|xem tại|mua tại|dùng thử|"
    r"lien he|giam gia|khuyen mai|dat hang|kiem tien|chot don)\b"
    r"|\b(?:giảm|sale|off)\s*\d{1,3}\s*%"
)


def promo_signal(text):
    match = PROMO.search(text)
    return match.group() if match else ""


class BiLSTM(nn.Module):
    def __init__(self, V, d, h, drop):
        super().__init__()
        self.emb = nn.Embedding(V, d, padding_idx=0)
        self.lstm = nn.LSTM(d, h, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(2*h, 2)

    def forward(self, x):
        o, _ = self.lstm(self.emb(x))
        return self.fc(self.drop(o.max(dim=1).values))


def load_all():
    bundles = {}
    for key, folder, task in [('toxic', MODELS, 'toxic'), ('spam', MODELS, 'spam'),
                              ('toxic_social', 'models_social', 'toxic')]:
        base = Path(folder) / 'final'
        path = base / f'svm_{task}.joblib'
        pt = base / f'{task}_bilstm.pt'
        if key == 'toxic_social' and (not path.exists() or not pt.exists()):
            continue
        # Chỉ sử dụng tệp do quy trình huấn luyện cục bộ tạo ra.
        vec, clf = joblib.load(path)
        ck = torch.load(pt, map_location='cpu', weights_only=True)
        hp = ck['hp']
        m = BiLSTM(len(ck['vocab']), hp['emb'], hp['hid'], hp['drop'])
        m.load_state_dict(ck['state'])
        m.eval()
        config = base / f'ensemble_{task}.json'
        cfg = json.loads(config.read_text(encoding='utf8')) if config.exists() and key != 'toxic' else None
        bundles[key] = vec, clf, m, ck['vocab'], hp['maxlen'], cfg
    return bundles


@torch.inference_mode()
def predict(bundle, texts, key, batch_size=256):
    """Đầu vào đã chuẩn hóa. Ghép các chuỗi cùng độ dài, trả về đúng thứ tự gốc."""
    vec, clf, m, vocab, maxlen, cfg = bundle
    scores = clf.decision_function(vec.transform(texts))
    svm = (scores > 0).astype(int)
    groups = defaultdict(list)
    logits = torch.empty((len(texts), 2))
    for i, text in enumerate(texts):
        ids = [vocab.get(w, 1) for w in text.split()[:maxlen]]
        if not ids:
            raise ValueError("Bình luận trống.")
        groups[len(ids)].append((i, ids))
    # BiLSTM đọc theo hai chiều. Không để phần đệm của câu dài tác động đến câu ngắn.
    for group in groups.values():
        for start in range(0, len(group), batch_size):
            indices, ids = zip(*group[start:start+batch_size])
            logits[list(indices)] = m(torch.tensor(ids, dtype=torch.long))
    prob = logits.softmax(1)[:, 1].numpy()
    net = (prob >= .5).astype(int)
    if cfg is not None:
        ld = (logits[:, 1] - logits[:, 0]).numpy().astype(float)
        zs = (scores - cfg['mu_svm']) / (cfg['sd_svm'] or 1)
        zl = (ld - cfg['mu_lstm']) / (cfg['sd_lstm'] or 1)
        combined = cfg['w_svm'] * zs + (1 - cfg['w_svm']) * zl
        verdict = (combined >= cfg['threshold']).astype(int)
        method = 'SVM + BiLSTM'
    else:
        verdict, method = (net, 'BiLSTM') if key == 'spam' else (svm, 'SVM')
    return dict(svm=svm, net=net, prob=prob, verdict=verdict, method=method)


def verdict_text(tox, spam):
    if tox and spam:
        return 'Độc hại và spam'
    if tox:
        return 'Có dấu hiệu độc hại'
    if spam:
        return 'Có dấu hiệu spam'
    if spam is None:
        return 'Chưa thấy dấu hiệu độc hại'
    if tox is None:
        return 'Chưa thấy dấu hiệu spam'
    return 'Chưa thấy dấu hiệu vi phạm'


def evaluate(models, raw, keys):
    cleaned = [clean(v) if not pd.isna(v) else '' for v in raw]
    rows = [dict(doc_hai=None, spam=None, ket_luan='Không đủ dữ liệu') for _ in cleaned]
    ix = [i for i, text in enumerate(cleaned) if valid(text)]
    details = {}
    if ix:
        texts = [cleaned[i] for i in ix]
        for key in keys:
            decision = predict(models[key], texts, key)
            details[key] = decision
            if key == "spam" and len(keys) > 1:
                signals = [promo_signal(s) for s in texts]
                decision["signals"] = signals
                decision["ungated"] = decision["verdict"]
                decision["verdict"] = decision["ungated"] & np.asarray(signals, dtype=bool)
                decision["method"] += " và dấu hiệu quảng cáo"
            field = 'spam' if key == 'spam' else 'doc_hai'
            for i, bit in zip(ix, details[key]['verdict']):
                rows[i][field] = int(bit)
        for i in ix:
            r = rows[i]
            r['ket_luan'] = verdict_text(r['doc_hai'], r['spam'])
    return rows, details


def analyze_frame(df, col, keys, models):
    rows, _ = evaluate(models, df[col].tolist(), keys)
    out = df.copy()
    for field in ['doc_hai', 'spam', 'ket_luan']:
        if field in out.columns:
            orig = field + '_goc'
            while orig in out.columns:
                orig += '_goc'
            out = out.rename(columns={field: orig})
        values = [r[field] for r in rows]
        out[field] = pd.array(values, dtype='Int64') if field != 'ket_luan' else values
    return out
