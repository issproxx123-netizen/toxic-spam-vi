# Phân loại bình luận độc hại / spam tiếng Việt
Đồ án chuyên ngành Máy học và ứng dụng, HUTECH.

## Cài đặt
```
python -m venv venv
venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Chạy theo thứ tự
```
python src/download_data.py
python src/download_spam.py
python src/prepare_data.py
python src/eda.py
python src/baseline.py toxic
python src/baseline.py spam
python src/phobert_lora.py toxic
python src/phobert_lora.py spam
```