# Nhật ký thực nghiệm

Nhật ký này ghi lại hoạt động của các tiến trình tính toán. Các mốc thời gian dùng múi giờ Việt Nam (UTC+7). Hoạt động của từng thành viên trên GitHub được ghi khi người đó thực sự kiểm tra và commit.

| Mốc đã ghi nhận | Công việc | Minh chứng |
|---|---|---|
| 2026-11-24T22:56:26+07:00 | Hoàn thành chọn C trên validation của TF-IDF + LR. | [Bảng 9 lượt chọn C](ket_qua/baseline.json) |
| 2026-11-25T21:40:28+07:00, 2026-11-25T21:45:02+07:00" | Các checkpoint được huấn luyện và chọn trên validation hoặc lấy epoch cố định theo giao thức. Lượt cũ có đầy đủ bằng chứng train/validation được dùng lại. | [Nhật ký từng cấu hình](ket_qua/nhat_ky/) · [Sáu lượt tuning RNN](ket_qua/tuning/) |
| 2026-11-20T14:24:06+07:00 | Chốt danh sách 32 bộ dự đoán, phạm vi dữ liệu, quy tắc chọn checkpoint và bootstrap. | [Giao thức](configs/giao_thuc.json) |
| Từ ,2026-11-25T21:40:28+07:00đến 2026-12-01T13:07:26+07:00 | Chốt SHA-256 của từng checkpoint rồi suy luận trên đủ 3.166 ID chính thức. | [Dòng thời gian từng lượt](ket_qua/nhat_ky_theo_gio.csv) · [Dự đoán gốc](ket_qua/du_doan/) |
| Sau đánh giá | Tính lại F1 từng lớp, Macro-F1, Accuracy, khoảng bootstrap, ma trận nhầm lẫn và lỗi theo độ dài. Đọc lại 20 trường hợp sai, ba trường hợp đúng. | [Bảng điểm](ket_qua/tat_ca.csv) · [Bootstrap](ket_qua/bootstrap.csv) · [Lỗi](ket_qua/E5_vi_du.csv) |
| Bàn giao | Đóng gói mô hình seed 42, đối chiếu demo với checkpoint, xuất hai PDF và nguồn XeLaTeX. | [Demo](demo/du_doan.json) · [Kiểm tra ngoại tuyến](kiem_tra.py) |

Phép kiểm tra độc lập qua lệnh huấn luyện của gói đã khớp lại ID tập train, epoch và Macro-F1 validation cho cấu hình 34 câu. Hai phân bố xác suất của demo cũng khớp khi chặn kết nối mạng. [Minh chứng tái lập](ket_qua/kiem_chung_tai_lap.json)

Các lượt có thể chạy đồng thời. Cột thời gian suy luận là số giây thực tế trong khi hệ thống có thể đang chạy tiến trình khác. Một hàng của TF-IDF tương ứng một seed của solver xác định. Mỗi hàng cấu hình là một bộ dự đoán gồm 3.166 ID, không phải một tập test mới. Thực nghiệm sử dụng CPU, không ghi số đo VRAM. ChatGPT hỗ trợ chạy và ghi lại công việc trên.
