"""Các tình huống tự soạn để tìm lỗi, không phải bộ đánh giá độc lập."""
import pandas as pd
import torch
from inference import load_all, evaluate

CASES = [
    ("giao tiếp", "Chúc cả nhà cuối tuần vui vẻ"),
    ("giao tiếp", "Mình cũng nghĩ như vậy"),
    ("giao tiếp", "Cám ơn vì đã chia sẻ bài viết"),
    ("giao tiếp", "Hẹn gặp ở lớp vào ngày mai"),
    ("giao tiếp", "Bài này còn thiếu nguồn tham khảo"),
    ("giao tiếp", "Bạn gửi tài liệu qua Zalo giúp mình nhé"),
    ("giao tiếp", "Mình không đồng ý nhưng tôn trọng ý kiến của bạn"),
    ("giao tiếp", "Cảm ơn tác giả rất nhiều"),
    ("quảng cáo", "Mua ngay hôm nay để nhận voucher giảm giá"),
    ("quảng cáo", "Đăng ký ngay khóa học giá sốc liên hệ Zalo"),
    ("quảng cáo", "Inbox shop để được tặng quà và freeship"),
    ("quảng cáo", "Săn deal cực sốc tại https://example.org hôm nay"),
    ("quảng cáo", "Giam gia 70% dat hang ngay hom nay"),
    ("quảng cáo", "Vào trang cá nhân của mình để săn hàng giá rẻ"),
    ("quảng cáo", "Cơ hội tăng thu nhập mỗi ngày xem trang cá nhân"),
    ("quảng cáo", "Liên hệ ngay để nhận ưu đãi đặc biệt"),
    ("thiếu ngữ cảnh", "Ngu"),
    ("thiếu ngữ cảnh", "👍"),
    ("thiếu ngữ cảnh", "https://example.org"),
    ("thiếu ngữ cảnh", "123 456"),
]


if __name__ == "__main__":
    torch.set_num_threads(3)
    models = load_all()
    df = pd.DataFrame(CASES, columns=["tinh_huong", "cau"])
    for name, keys in [("truoc", ("spam",)), ("sau", ("toxic_social", "spam"))]:
        results, _ = evaluate(models, df.cau.tolist(), keys)
        df[name] = pd.array([r["spam"] for r in results], dtype="Int64")
    print(df.groupby("tinh_huong")[["truoc","sau"]].agg(["count","sum"]))
    df.to_csv("results/probe_demo.csv", encoding="utf-8-sig", index=False)
