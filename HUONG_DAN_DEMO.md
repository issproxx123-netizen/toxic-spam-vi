# CommentLens • Trình diễn ngày 28/12

## Trước khi vào phòng

- Dùng máy Windows có Python 3.12 x64 và giải nén toàn bộ gói. Chạy Chay_demo.cmd trước buổi báo cáo, kết nối Internet lần đầu để cài thư viện. Chờ giao diện có đủ Tin tức, Mạng xã hội và Đánh giá sản phẩm. Giữ cửa sổ lệnh mở.
- Mở http://127.0.0.1:8502 và http://127.0.0.1:8502/?view=research ở hai tab. Nếu đang chạy bản cũ ở cổng 8502, dừng bản cũ bằng Ctrl+C trong cửa sổ chạy ứng dụng trước khi mở lại.
- Nếu trình duyệt gặp sự cố, dùng hình ở chương 5 của báo cáo và các slide 8–9. Dữ liệu huấn luyện không đi kèm gói trình diễn.

## Kịch bản 90 giây

1. **20 giây.** Chọn Tin tức, bấm mẫu Xúc phạm. Mở Xem cách kiểm tra. Giải thích rằng các cụm từ hiển thị làm tăng điểm SVM. Mở Ghi nhận đánh giá của bạn, chọn nhãn và lưu thử. Phản hồi chỉ có trong phiên, có thể tải về CSV.
2. **30 giây.** Chọn Nhiều bình luận, Mạng xã hội, Kiểm tra thêm tin rác, Dùng 7 bình luận mẫu và chạy. Chuyển sang Thống kê kết quả. Hai câu cần xem lại, ba câu chưa thấy dấu hiệu, hai dòng quá ngắn. Tìm “Cảm ơn” và đối chiếu với câu mời mua hàng.
3. **25 giây.** Mở tab thực nghiệm. Trong 1.013 câu mạng xã hội có nhãn dương, SVM cùng nguồn tìm đúng 744 câu. SVM học từ tin tức chỉ tìm được 141. Đổi lại, số báo nhầm tăng từ 248 lên 484.
4. **15 giây.** Mở bảng thời gian. Trên máy thử nghiệm, 10.000 dòng mất khoảng 1,83 giây sau khi nạp mô hình. Số đo gồm đọc, phân tích và xuất CSV trong bộ nhớ. Trên máy khác kết quả có thể khác.

## Câu hỏi phản biện

**Tại sao có cả 5.559 và 5.560?** Tập gốc có 5.560 dòng. Kiểm tra chéo phải loại một câu trùng với tập học của nguồn kia.

**Tại sao dùng mô hình ghép trên mạng xã hội dù Macro-F1 thấp hơn SVM?** Mô hình ghép phát hiện thêm 178 câu dương nhưng tăng 308 cảnh báo nhầm. Phù hợp khi ưu tiên phát hiện để con người duyệt tiếp. Nếu nguồn lực ít, SVM riêng là phương án đáng cân nhắc.

**Thêm quy tắc quảng cáo có làm mô hình tốt hơn?** Chưa có bằng chứng cho toàn bộ mạng xã hội. Trong nhóm 8 câu giao tiếp tự soạn, cảnh báo giảm từ 7 xuống 1. Với 8 câu quảng cáo, số phát hiện giảm từ 8 xuống 5. Quy tắc chỉ áp dụng khi bật thêm tin rác ngoài nguồn sản phẩm.

**Tại sao không chấm câu một từ?** Mô hình học trên câu có ít nhất hai phần. Giao diện yêu cầu hai phần chứa chữ cái và tách câu quá ngắn để người duyệt xem lại. Câu chưa chấm không được tính là bình thường.

**Mức khớp 100% có nghĩa là đúng hết?** Không. Đó là cùng một câu cho cùng nhãn khi xử lý riêng, theo lô và khi đảo thứ tự. Chất lượng dự đoán đo riêng bằng Macro-F1, Precision và Recall.

**Phần nào kế thừa?** Nêu rõ mã nền toxic-spam-vi, các bộ dữ liệu công khai và mô hình có sẵn. Phần ứng dụng mở rộng gồm kiểm tra theo nguồn, so sánh chuyển nguồn, thống nhất cách dự đoán, thống kê, phản hồi và đo tốc độ.
