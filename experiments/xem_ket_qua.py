"""Xuất hướng dẫn và các bảng so sánh cục bộ. Không dùng dịch vụ bên ngoài."""
from html import escape


def write_html(dest, rows, choices, priority):
    def num(x):
        return f"{x:,}".replace(",", ".")
    def score(x):
        return f"{x:.4f}".replace(".", ",")
    def change(x):
        return f"{x:+.4f}".replace(".", ",")
    def table(headers, lines):
        return ('<div class="scroll"><table><thead><tr>' + ''.join('<th>'+escape(h)+'</th>' for h in headers)
                + '</tr></thead><tbody>' + ''.join('<tr>'+''.join('<td>'+escape(str(c))+'</td>' for c in line)+'</tr>' for line in lines)
                + '</tbody></table></div>')
    parts = ['''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>CommentLens · Thực nghiệm độc lập</title>
<style>body{margin:0 auto;max-width:970px;padding:30px 5%;font:17px/1.55 "Segoe UI",sans-serif;color:#153744}h1{line-height:1.15;margin:12px 0 20px}h2{font-size:22px;margin-top:34px}strong,b,h2{color:#006955}hr{border:0;border-top:2px solid #00745e;margin:32px 0}p,li{max-width:84ch}code{font-size:15px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:right;white-space:nowrap;padding:10px;border-bottom:1px solid #d5e2df}td:first-child,th:first-child{text-align:left}th{background:#eaf5f0}summary{cursor:pointer;font-weight:650}details{padding:16px 0}.scroll{overflow:auto}@media print{table{font-size:12px}th,td{padding:5px}h2{break-after:avoid}table{break-inside:avoid}}</style>
<body><strong>CommentLens · Thử nghiệm độc lập</strong>
<h1>Khi người dùng bỏ dấu, mô hình còn nhận ra vi phạm không?</h1>
<p>Mỗi câu kiểm thử có hai phiên bản. Phiên bản gốc giữ cách viết trong dữ liệu. Phiên bản thứ hai bỏ dấu tiếng Việt và chuyển “đ” thành “d”. Cả hai dùng nhãn gốc để đo. Bỏ dấu có thể đổi nghĩa nên đây là phép thử độ ổn định, chưa đại diện cho cách người dùng thực sự viết.</p>
<p><b>Cách đọc</b> · Macro-F1 càng cao càng tốt. Hai cột lỗi ghi số câu của bản web trước, bản thử sau. Một bộ lọc có thể báo nhầm ít hơn nhưng bỏ sót nhiều hơn. Chọn theo mục tiêu của người kiểm duyệt.</p>''']
    for title,kind in [('Văn bản gốc','Gốc'),('Văn bản bỏ dấu tự động','Bỏ dấu')]:
        lines = []
        for ch in choices:
            a,b = [r for r in rows if r['Nguon']==ch['Nguon'] and r['Kieu']==kind]
            lines.append([a['Nguon'],num(a['So_cau']),score(a['Macro_F1']),score(b['Macro_F1']),
                          change(b['Macro_F1']-a['Macro_F1']),num(a['Bao_nham'])+' → '+num(b['Bao_nham']),
                          num(a['Bo_sot'])+' → '+num(b['Bo_sot'])])
        parts.append('<h2>'+title+'</h2>'+table(['Nguồn','Số câu','Web','Thử nghiệm','Chênh lệch','Báo nhầm','Bỏ sót'],lines))
    parts.append('''<hr><h2>Tự làm lại trên máy</h2>
<ol><li>Từ thư mục gốc của dự án, chạy <code>python experiments/chay_thu.py</code>. Trình chạy dùng Python và dữ liệu đã có trên máy. Gói demo thu gọn thiếu dữ liệu huấn luyện.</li>
<li>Trong <code>chay_thu.py</code>, xem <code>khong_dau</code> để biết cách tạo biến thể. Thử nghiệm giữ SVM từ vựng của dự án, huấn luyện thêm SVM đọc nhóm 3–5 ký tự trên văn bản bỏ dấu của tập học. Mô hình thử kết hợp hai SVM. Web dùng cấu hình gốc của từng nguồn.</li>
<li>Hàm <code>chon_cau_hinh</code> chỉ dùng tập xác thực để chọn tỷ trọng và ngưỡng theo trung bình Macro-F1 ở hai cách viết. Sau khi chốt, chương trình chấm toàn bộ tập kiểm thử trước bước loại câu quá ngắn của giao diện.</li>
<li>Mở thư mục kết quả mới nhất trong experiments/runs. Xem <b>So_sanh.csv</b> cho từng cách viết, <b>Cau_hinh.csv</b> cho thông số và <b>Uu_tien.csv</b> cho phương án sắp thứ tự duyệt. Không có tệp mô hình nào bị ghi đè.</li></ol>
<p>Nếu tự thử một cấu hình mới, hãy tạo bản sao mã nguồn thử nghiệm, thay một yếu tố mỗi lần và so sánh trên tập xác thực. Tập kiểm thử hiện tại từng được xem trong đồ án. Nên dùng dữ liệu mới có nhãn để xác nhận trước khi thay mô hình web.</p>''')
    parts.append(table(['Nguồn','Trọng số từ','Trọng số ký tự','Ngưỡng','Macro-F1 xác thực trung bình'],
                       [[r['Nguon'],score(r['Trong_so_tu']),score(r['Trong_so_ky_tu']),score(r['Nguong']),score(r['Trung_binh'])] for r in choices]))
    parts.append('''<details><summary>Nên đọc những câu nào trước?</summary>
<p>Phép thử riêng dùng các nhánh SVM và BiLSTM sẵn có trên văn bản gốc. Nếu cả hai cùng cảnh báo, đưa câu vào nhóm ưu tiên. Nếu chỉ một nhánh hoặc quyết định cuối cảnh báo, đưa vào nhóm xem lại. Tách riêng các câu quá ngắn. Cột tỷ lệ cho biết tỷ lệ câu mang nhãn dương thực tế trong nhóm, không phải xác suất của một câu.</p>''')
    parts.append(table(['Nguồn','Nhóm','Số câu','Dương thực tế','Tỷ lệ'],[[r['Nguon'],r['Nhom'],num(r['So_cau']),num(r['Duong_thuc']),f"{r['Ty_le_duong']:.1%}".replace('.',',') if r['So_cau'] else '—'] for r in priority]))
    parts.append('</details><p>Thử nghiệm giữ nguyên mô hình web. Kết quả dùng dữ liệu cục bộ ViCTSD, ViHSD và ViSpamReviews.</p></body></html>')
    (dest/'Xem_ket_qua.html').write_text(''.join(parts),encoding='utf-8')
