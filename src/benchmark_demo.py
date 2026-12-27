"""Đo luồng CSV trong bộ nhớ. Chạy từ thư mục dự án có data/processed_social."""
import io
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import pandas as pd
import torch
from inference import load_all, analyze_frame

KEYS = ("toxic_social", "spam")
SIZES = (100, 1000, 5000, 10000)


def run_csv(models, data):
    frame = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    out = analyze_frame(frame, "text", KEYS, models)
    return out.to_csv(index=False).encode("utf-8-sig")


def main():
    torch.set_num_threads(3)
    models = load_all()
    source = pd.read_csv("data/processed_social/toxic.csv", usecols=["text"])
    sample = source.sample(n=max(SIZES), random_state=42)
    records = []
    for size in SIZES:
        data = sample.iloc[:size].to_csv(index=False).encode("utf-8-sig")
        expected = run_csv(models, data)
        times = []
        for _ in range(3):
            start = perf_counter()
            result = run_csv(models, data)
            times.append(perf_counter() - start)
            if expected != result:
                raise RuntimeError("Các lần đo trả kết quả khác nhau")
        check = pd.read_csv(io.BytesIO(expected), keep_default_na=False)
        if check.text.tolist() != sample.text.iloc[:size].tolist():
            raise RuntimeError("Sai thứ tự dòng")
        seconds = median(times)
        records.append(dict(rows=size, excluded=int(check.ket_luan.eq("Không đủ dữ liệu").sum()),
                            t1=times[0], t2=times[1], t3=times[2], median_s=seconds,
                            rows_per_s=size/seconds, threads=torch.get_num_threads(),
                            python=platform.python_version(), torch=str(torch.__version__)))
        print(size, round(seconds, 3), round(size/seconds), flush=True)
    Path("results").mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv("results/benchmark_demo.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
