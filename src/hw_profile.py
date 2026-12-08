"""Đo máy của bạn rồi ước lượng bộ train lớn nhất mà vẫn chạy kịp trong thời gian bạn chấp nhận.

    python src/hw_profile.py                          # đo TextCNN + BiLSTM (mặc định 20 phút / lần train)
    python src/hw_profile.py --budget-min 45          # chấp nhận mỗi lần train tối đa 45 phút
    python src/hw_profile.py --probe-phobert          # thêm: thử batch PhoBERT + LoRA lớn nhất không tràn VRAM

Kết quả ghi vào data/hw_profile.json, build_more_data.py --max-train auto sẽ đọc file này.

Cách ước lượng: đo số mẫu/giây khi train với cấu hình NẶNG NHẤT trong lưới run_tuning.py
(emb 256, hid 128, batch 64, độ dài 128 token = trường hợp xấu nhất), trừ ~15% cho bước đánh giá
val mỗi epoch, rồi:  số mẫu tối đa = mẫu/giây x ngân sách (giây) / số epoch.
"""
import argparse, json, os, platform, time

ap = argparse.ArgumentParser()
ap.add_argument("--budget-min", type=float, default=20, help="phút tối đa cho MỘT lần train")
ap.add_argument("--epochs", type=int, default=15, help="số epoch của train_scratch.py (mặc định 15)")
ap.add_argument("--phobert-epochs", type=int, default=3)
ap.add_argument("--maxlen", type=int, default=128)
ap.add_argument("--probe-phobert", action="store_true")
a = ap.parse_args()

info = {"os": platform.platform(), "cpu_threads": os.cpu_count()}
try:
    import psutil
    info["ram_gb"] = round(psutil.virtual_memory().total / 1024 ** 3, 1)
    info["ram_free_gb"] = round(psutil.virtual_memory().available / 1024 ** 3, 1)
except ImportError:
    print("(chưa cài psutil nên không đọc được RAM: pip install psutil)")

try:
    import torch
    import torch.nn as nn
except ImportError:
    print("Chưa cài torch, chỉ ghi được thông tin CPU/RAM.")
    torch = None

if torch is not None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    info["device"] = dev
    if dev == "cuda":
        pr = torch.cuda.get_device_properties(0)
        info["gpu"] = pr.name
        info["vram_gb"] = round(pr.total_memory / 1024 ** 3, 1)
    else:
        print("Không thấy GPU CUDA: sẽ đo trên CPU (số mẫu tối đa sẽ nhỏ hơn nhiều).")


# --- cùng kiến trúc với train_scratch.py ---
if torch is not None:
    class TextCNN(nn.Module):
        def __init__(self, V, d, nf, drop, ks=(2, 3, 4, 5)):
            super().__init__()
            self.emb = nn.Embedding(V, d, padding_idx=0)
            self.convs = nn.ModuleList([nn.Conv1d(d, nf, k) for k in ks])
            self.drop = nn.Dropout(drop)
            self.fc = nn.Linear(nf * len(ks), 2)

        def forward(self, x):
            e = self.emb(x).transpose(1, 2)
            h = torch.cat([torch.relu(c(e)).max(dim=2).values for c in self.convs], dim=1)
            return self.fc(self.drop(h))

    class BiLSTM(nn.Module):
        def __init__(self, V, d, h, drop):
            super().__init__()
            self.emb = nn.Embedding(V, d, padding_idx=0)
            self.lstm = nn.LSTM(d, h, batch_first=True, bidirectional=True)
            self.drop = nn.Dropout(drop)
            self.fc = nn.Linear(2 * h, 2)

        def forward(self, x):
            o, _ = self.lstm(self.emb(x))
            o = o.masked_fill((x == 0).unsqueeze(-1), -1e9)
            return self.fc(self.drop(o.max(dim=1).values))

    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()

    def bench(kind, V=40000, emb=256, hid=128, batch=64, steps=30, warm=5):
        """Số mẫu/giây khi train (forward + backward + Adam)."""
        model = (TextCNN(V, emb, hid, 0.3) if kind == "cnn" else BiLSTM(V, emb, hid, 0.5)).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        lossf = nn.CrossEntropyLoss()
        x = torch.randint(2, V, (batch, a.maxlen), device=dev)
        y = torch.randint(0, 2, (batch,), device=dev)

        def step():
            opt.zero_grad()
            lossf(model(x), y).backward()
            opt.step()

        for _ in range(warm):
            step()
        sync()
        t = time.time()
        for _ in range(steps):
            step()
        sync()
        return batch * steps / (time.time() - t)

    def probe_phobert():
        """Tìm batch lớn nhất không tràn VRAM (độ dài tối đa, fp16, LoRA r=16) và đo mẫu/giây."""
        from transformers import AutoModelForSequenceClassification
        from peft import LoraConfig, get_peft_model, TaskType
        model = AutoModelForSequenceClassification.from_pretrained("vinai/phobert-base", num_labels=2)
        model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32,
                                                 lora_dropout=0.1, target_modules=["query", "value"]))
        model.to(dev).train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        V = model.config.vocab_size
        best, best_sps, peak = 0, 0.0, 0.0
        for bs in [8, 16, 24, 32, 48, 64]:
            try:
                x = torch.randint(5, V, (bs, a.maxlen), device=dev)
                y = torch.randint(0, 2, (bs,), device=dev)
                torch.cuda.reset_peak_memory_stats()

                def step():
                    opt.zero_grad()
                    with torch.autocast("cuda", dtype=torch.float16):
                        out = model(input_ids=x, attention_mask=torch.ones_like(x), labels=y)
                    out.loss.backward()
                    opt.step()

                step(); sync()
                t = time.time()
                for _ in range(5):
                    step()
                sync()
                best, best_sps = bs, bs * 5 / (time.time() - t)
                peak = torch.cuda.max_memory_allocated() / 1024 ** 3
                del x, y
            except torch.cuda.OutOfMemoryError:
                break
            finally:
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
        return best, best_sps, peak

    sps, caps = {}, {}
    budget = a.budget_min * 60
    for kind in ["cnn", "bilstm"]:
        print(f"Đang đo {kind} ...")
        sps[kind] = bench(kind)
        eff = sps[kind] / 1.15                              # trừ thời gian đánh giá val mỗi epoch
        caps[kind] = int(eff * budget / a.epochs)
    info["samples_per_sec"] = {k: round(v) for k, v in sps.items()}

    if a.probe_phobert:
        if dev != "cuda":
            print("Bỏ qua PhoBERT: cần GPU CUDA.")
        else:
            print("Đang thử PhoBERT (cần tải mô hình lần đầu) ...")
            bs, p_sps, peak = probe_phobert()
            if bs == 0:
                print("PhoBERT không chạy nổi dù batch 8 trên GPU này.")
            else:
                info["phobert_max_batch"] = bs
                info["phobert_peak_vram_gb"] = round(peak, 1)
                info["samples_per_sec"]["phobert"] = round(p_sps)
                caps["phobert"] = int(p_sps / 1.15 * budget / a.phobert_epochs)

    info["budget_min"] = a.budget_min
    info["epochs"] = a.epochs
    info["max_train_rows"] = caps

os.makedirs("data", exist_ok=True)
with open("data/hw_profile.json", "w", encoding="utf-8") as f:
    json.dump(info, f, ensure_ascii=False, indent=2)

print("\n=== Cấu hình máy và ước lượng ===")
print(json.dumps(info, ensure_ascii=False, indent=2))
if "max_train_rows" in info:
    print(f"\nVới ngân sách {a.budget_min:g} phút / lần train, bộ train tối đa khoảng:")
    for k, v in info["max_train_rows"].items():
        print(f"  {k:8s}: {v:,} mẫu")
    print("Lưu ý: run_tuning.py chạy nhiều lần (mặc định 12 tổ hợp) nên tổng thời gian tinh chỉnh = 12 x ngân sách.")
    print("Đã ghi data/hw_profile.json. Tiếp theo: python src/build_more_data.py --max-train auto")
