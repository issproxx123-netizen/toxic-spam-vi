# Phân loại bình luận độc hại / spam tiếng Việt
Đồ án chuyên ngành Máy học và ứng dụng, HUTECH.

Hai bài toán nhị phân trên dữ liệu công khai tiếng Việt: bình luận độc hại (`ViCTSD`) và đánh giá spam trên sàn TMĐT (`ViSpamReviews`), kèm nhánh thử nghiệm mở rộng dữ liệu mạng xã hội (`ViHSD` + bình luận YouTube).
Các mô hình tự huấn luyện từ đầu: TF-IDF + SVM, TextCNN, BiLSTM và ghép mô hình (SVM + BiLSTM). `PhoBERT + LoRA` dùng làm mốc tham khảo.

## Cài đặt
```
python -m venv venv
venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Chuẩn bị dữ liệu
```
python src/download_data.py
python src/download_spam.py
python src/prepare_data.py
python src/eda.py
```

## Baseline, mô hình tự train và ghép mô hình
```
python src/baseline.py toxic
python src/baseline.py spam
python src/tune_svm.py toxic
python src/tune_svm.py spam
python src/save_svm.py

python src/run_tuning.py toxic bilstm
python src/run_tuning.py toxic cnn
python src/run_tuning.py spam bilstm
python src/run_tuning.py spam cnn
python src/best_config.py

python src/train_scratch.py toxic bilstm --emb 256 --hid 64 --drop 0.3 --lr 0.001 --w1 3 --seed 1 --final
python src/train_scratch.py toxic bilstm --emb 256 --hid 64 --drop 0.3 --lr 0.001 --w1 3 --seed 1 --save
python src/train_scratch.py spam bilstm --emb 256 --hid 128 --drop 0.5 --lr 0.001 --w1 1 --seed 1 --save
python src/summarize_scratch.py

python src/ensemble.py toxic
python src/ensemble.py spam
```

## Mô hình tham khảo (PhoBERT + LoRA) và phân tích lỗi
```
python src/train_phobert.py toxic 1 3 3
python src/train_phobert.py spam 1 1 3
python src/summarize.py

python src/error_analysis.py results/pred_toxic_s1_w3_e3.csv
python src/error_stats.py results/pred_toxic_s1_w3_e3.csv
python src/label_errors.py results/errors_toxic_s1_w3_e3.csv
```

## Mở rộng dữ liệu mạng xã hội (`VARIANT=social` và `VARIANT=plus`)
1. Đánh giá trực tiếp trên bình luận mạng xã hội (`ViHSD`, 29.798 mẫu sau làm sạch):
```
python src/download_vihsd.py
python src/prepare_social.py
```
Đặt `$env:VARIANT = "social"` (hoặc `set VARIANT=social`) rồi chạy `baseline.py toxic`, `tune_svm.py toxic`, `save_svm.py`, `run_tuning.py`, `train_scratch.py`, `ensemble.py toxic`; kết quả lưu tại `results_social/`.

2. Thử nghiệm gộp dữ liệu mạng xã hội (`ViHSD` + bình luận YouTube) vào tập train `ViCTSD`:
```
python src/hw_profile.py --probe-phobert
python src/build_more_data.py --tasks toxic,spam --vihsd both --crawled-toxic data/raw/youtube_comments.csv --max-train auto
```
Đặt `$env:VARIANT = "plus"` rồi chạy lại các script huấn luyện; kết quả lưu tại `results_plus/`.

## Demo Streamlit
Ứng dụng gồm 2 tab: kiểm tra 1 bình luận (hỗ trợ chọn mô hình độc hại **Tin tức ViCTSD** hoặc **Mạng xã hội ViHSD**, tô màu từ khóa ảnh hưởng) và kiểm tra hàng loạt file CSV (`youtube_comments.csv` hoặc file tải lên).
```
python src/check_saved.py
streamlit run src/app.py
```

## Kết quả (macro F1 trên tập test)

### 1. Tập dữ liệu chuẩn (`ViCTSD` — báo điện tử; `ViSpamReviews` — sàn TMĐT)
| Mô hình | Độc hại (ViCTSD) | Spam (ViSpamReviews) |
|---|---|---|
| TF-IDF + SVM (đã tinh chỉnh) | **0,7216** | 0,7661 |
| TextCNN (tự train, 5 seeds) | 0,6836 ± 0,0276 | 0,7798 ± 0,0077 |
| BiLSTM (tự train, 5 seeds) | 0,6797 ± 0,0182 | 0,7932 ± 0,0076 |
| Ghép SVM + BiLSTM (seed 1, ngưỡng chọn trên val) | 0,7116 (`w_svm=1.0`) | **0,7992** (`w_svm=0.3`) |
| PhoBERT + LoRA (tham khảo, 3 seeds) | 0,7284 ± 0,0110 | 0,8426 ± 0,0054 |

*Ghi chú: ở bài toán spam, ghép `0.3 * SVM + 0.7 * BiLSTM` vượt cả BiLSTM (`0,7871`) và SVM (`0,7613`) trên cùng cách chỉnh ngưỡng val. Ở bài toán độc hại trên `ViCTSD`, SVM đơn lẻ mặc định (`0,7216`) đạt hiệu quả tốt nhất trong nhóm tự train.*

### 2. Đánh giá trực tiếp trên bình luận mạng xã hội (`ViHSD`, `VARIANT=social`)
| Mô hình | Test macro F1 |
|---|---|
| TF-IDF + SVM (mặc định / tinh chỉnh) | 0,7831 / 0,7948 |
| TextCNN (tự train, 5 seeds) | 0,7787 ± 0,0033 |
| BiLSTM (tự train, 5 seeds) | 0,7785 ± 0,0059 |
| Ghép SVM + BiLSTM (`w_svm=0.8`, ngưỡng val) | **0,8073** |

### 3. Thử nghiệm gộp dữ liệu mạng xã hội vào tập train `ViCTSD` (giữ nguyên val/test `ViCTSD`)
| Biến thể dữ liệu train | Mô hình | Test macro F1 |
|---|---|---|
| Gốc `ViCTSD` (6.963 mẫu) | TF-IDF + SVM | **0,7216** |
| `plus`: `ViCTSD` + `ViHSD (both)` + YouTube (36.979 mẫu) | TF-IDF + SVM | 0,6752 |
| `plus`: `ViCTSD` + `ViHSD (both)` + YouTube | BiLSTM (`w1=1` / `w1=3`, seed 1) | 0,6563 / 0,6514 |
| `plus`: `ViCTSD` + `ViHSD (both)` + YouTube | TextCNN (`w1=1` / `w1=3`, seed 1) | 0,6406 / 0,6494 |
| `plus_hate`: `ViCTSD` + `ViHSD (chỉ HATE)` + YouTube (35.012 mẫu) | TF-IDF + SVM | 0,6720 |

*Nhận xét: trộn thêm lượng lớn dữ liệu mạng xã hội (`ViHSD`, chiếm ~80% tập train) gây lệch miền (domain shift) và lệch tiêu chuẩn gán nhãn (`OFFENSIVE`/`HATE` so với `Toxicity` trên báo điện tử), làm giảm macro F1 khi đánh giá trên test `ViCTSD`.*

Dữ liệu và mô hình không được đưa lên repo, chạy các lệnh trên để tạo lại.
