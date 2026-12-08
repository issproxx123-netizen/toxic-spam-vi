"""Đường dẫn dùng chung. Đặt biến môi trường VARIANT để chạy trên bộ dữ liệu khác
mà không đụng vào kết quả cũ.

    VARIANT không đặt  -> data/processed        results        models        (bản gốc)
    VARIANT=plus       -> data/processed_plus   results_plus   models_plus   (bản mở rộng)

Windows cmd:         set VARIANT=plus
Windows PowerShell:  $env:VARIANT = "plus"
"""
import os

VARIANT = os.environ.get("VARIANT", "").strip()
_s = f"_{VARIANT}" if VARIANT else ""
DATA = f"data/processed{_s}"
RES = f"results{_s}"
MODELS = f"models{_s}"
