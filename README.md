# Phân loại bình luận độc hại / spam tiếng Việt
Đồ án chuyên ngành Máy học và ứng dụng, HUTECH.

Hai bài toán nhị phân trên dữ liệu công khai: bình luận độc hại (ViCTSD) và đánh giá spam trên sàn TMĐT (ViSpamReviews).
Các mô hình tự huấn luyện từ đầu: TF-IDF + SVM, TextCNN, BiLSTM. PhoBERT + LoRA chỉ dùng để so sánh tham khảo.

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

## Baseline và mô hình tham khảo
```
python src/baseline.py toxic
python src/baseline.py spam
python src/tune_svm.py toxic
python src/tune_svm.py spam
python src/train_phobert.py toxic 1 3 3
python src/train_phobert.py spam 1 1 3
```

## Mô hình tự train (TextCNN, BiLSTM)
Tinh chỉnh thông số trên tập validation, sau đó đo trên tập test:
```
python src/run_tuning.py toxic bilstm
python src/run_tuning.py toxic cnn
python src/run_tuning.py spam bilstm
python src/run_tuning.py spam cnn
python src/best_config.py
python src/train_scratch.py toxic bilstm --emb 256 --hid 64 --drop 0.3 --lr 0.001 --w1 3 --seed 1 --final
python src/summarize_scratch.py
```

## Kết quả (macro F1 trên tập test)
| Mô hình | Độc hại | Spam |
|---|---|---|
| TF-IDF + SVM | 0,7216 | 0,7661 |
| TextCNN (tự train) | 0,6653 ± 0,014 | 0,7808 ± 0,010 |
| BiLSTM (tự train) | 0,6822 ± 0,021 | 0,7957 ± 0,009 |
| PhoBERT + LoRA (tham khảo) | 0,7284 ± 0,011 | 0,8426 ± 0,005 |

*SVM đã tinh chỉnh trên tập validation.*

Dữ liệu và mô hình không được đưa lên repo, chạy các lệnh trên để tạo lại.