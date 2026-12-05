# Phân loại cảm xúc phản hồi sinh viên tiếng Việt trên UIT-VSFC

**Đồ án cuối kỳ môn Học sâu · DL11 · Nhóm 08 · Trường Đại học Sài Gòn**

Từ một phản hồi bằng tiếng Việt, mô hình dự đoán một trong ba nhãn **tiêu cực**, **trung tính** hoặc **tích cực**. Nhóm so sánh bốn mô hình: TF-IDF + hồi quy logistic, BiLSTM, BiLSTM + attention + fastText và PhoBERT-base-v2.

Đồ án khảo sát ba câu hỏi: lượng dữ liệu gán nhãn ảnh hưởng thế nào đến kết quả, tách từ có giúp cải thiện phân loại hay không và cần tinh chỉnh bao nhiêu tầng của PhoBERT.

## Dữ liệu

Nhóm giữ cách chia tập gốc của UIT-VSFC. Khi lọc các câu trùng giữa các tập, nhóm ưu tiên giữ câu ở tập test.

| Tập dữ liệu sau lọc | Số câu | Tiêu cực | Trung tính | Tích cực |
|---|---:|---:|---:|---:|
| Huấn luyện | 11.346 | 5.322 | 455 | 5.569 |
| Validation | 1.576 | 705 | 73 | 798 |
| Test | 3.166 | 1.409 | 167 | 1.590 |

[Bảng thống kê dữ liệu](ket_qua/EDA/theo_tap.csv) · [Mã tiền xử lý](src/du_lieu.py)

## Thành viên

| Thành viên | MSSV | Phần phụ trách |
|---|---|---|
| Nguyễn Trí Sự | 3123580041 | Dữ liệu, tiền xử lý, PhoBERT và tích hợp bản nộp. |
| Huỳnh Nhật Thành | 3123580044 | Baseline, BiLSTM và thí nghiệm thay đổi lượng dữ liệu huấn luyện. |
| Nguyễn Quốc Thuận | 3123580048 | Đánh giá, phân tích lỗi, demo, báo cáo và slide. |

## Baseline và BiLSTM

**TF-IDF + hồi quy logistic (PyTorch).** Nhóm dùng `TfidfVectorizer` để biểu diễn câu bằng đặc trưng unigram và bigram. Bộ phân loại được triển khai bằng `torch.nn.Linear` và huấn luyện với `torch.optim.LBFGS`, điều chuẩn L2 và trọng số lớp.

Nhóm thử `C` bằng `0.1`, `1.0` và `10.0` trên ba seed 42, 43, 44. Cấu hình `C = 10` đạt **Macro-F1 validation trung bình 0,7965** trên 1.576 câu và được chọn để chấm test. [Mã baseline](src/baseline.py) · [Kết quả validation](ket_qua/baseline.json)

**BiLSTM.** Nhóm huấn luyện hai biến thể: BiLSTM cơ bản và BiLSTM kết hợp attention với vector từ tiếng Việt fastText. [Mã BiLSTM](src/bilstm.py) · [Kết quả chọn cấu hình](ket_qua/tuning/)


## PhoBERT

Nhóm tinh chỉnh toàn bộ encoder của **PhoBERT-base-v2** để phân loại phản hồi sinh viên thành ba nhãn cảm xúc. Mô hình được huấn luyện trên GPU với 11.346 câu đã tách từ, seed 42, batch size 32 và learning rate `2e-5`.

Sau 3 epoch, nhóm chọn **checkpoint ở epoch 3** vì đạt **Macro-F1 cao nhất là 0,8645 trên 1.576 câu validation**.

[Mã huấn luyện](src/pho_toan_bo.py) · [Nhật ký 3 epoch](mo_hinh/pho_42/run.json) · [Checkpoint PhoBERT](mo_hinh/pho_42/) · [Nguồn mô hình và giấy phép](NGUON.md)
## Kết quả trên tập test

Bốn mô hình đều dùng **seed 42** và được chấm trên cùng **3.166 câu test**. Macro-F1 là trung bình F1 của ba lớp, mỗi lớp có trọng số bằng nhau. Cột cuối ghi F1 riêng của lớp trung tính, gồm 167 câu test.

| Mô hình | Macro-F1 | Accuracy | F1 trung tính |
|---|---:|---:|---:|
| TF-IDF + hồi quy logistic (PyTorch) | 0,7514 | 0,8939 | 0,4164 |
| BiLSTM | 0,7697 | 0,8945 | 0,4703 |
| BiLSTM + attention + fastText | 0,7650 | 0,8907 | 0,4642 |
| **PhoBERT-base-v2** | **0,8391** | **0,9371** | **0,6090** |

PhoBERT đạt điểm cao nhất ở cả ba chỉ số. So với BiLSTM cơ bản, PhoBERT cao hơn **0,0694 Macro-F1**. Có thể đối chiếu từng dòng trong bảng bằng bốn mã `lr_42`, `bi_42`, `att_42` và `pho_42`. [Kết quả từng lượt chạy](ket_qua/tat_ca.csv)

## Các thí nghiệm

| Mã | Nội dung |
|---|---|
| E1 | So sánh bốn mô hình trên toàn bộ tập train. Baseline và hai biến thể BiLSTM dùng ba seed 42, 43, 44. PhoBERT dùng seed 42. |
| E2 | So sánh đầu vào âm tiết với đầu vào đã tách từ. Với BiLSTM + attention + fastText, lần lượt bỏ attention, fastText hoặc bước tách từ. |
| E3 | So sánh ba mức tinh chỉnh PhoBERT: chỉ học đầu phân loại, mở bốn tầng encoder cuối và tinh chỉnh toàn bộ encoder. Nhóm cũng thử bỏ trọng số lớp trong hàm mất mát. |
| E4 | So sánh BiLSTM và PhoBERT khi dùng 10%, 25%, 50% và 100% của tập huấn luyện. |
| E5 | Phân tích 20 trường hợp dự đoán sai và 3 trường hợp dự đoán đúng, kết hợp ma trận nhầm lẫn và thống kê lỗi theo độ dài phản hồi. |

Phép so sánh tách từ giữa hai họ mô hình và các lượt E3 dùng cùng mẫu 341 câu train và 316 câu validation. Các lượt này vẫn được chấm trên đủ 3.166 câu test.

[Kết quả E1 theo seed](ket_qua/E1_nhieu_seed.csv) · [Khoảng tin cậy bootstrap](ket_qua/bootstrap.csv) · [Ví dụ E5](ket_qua/E5_vi_du.csv) · [Nhật ký thực nghiệm](NHAT_KY.md)

## Tái lập một lượt huấn luyện

Nhóm thực hiện thí nghiệm với Python 3.13.9 và PyTorch CPU (Và GPU-T4 trên Colab). Ví dụ dưới đây tái lập lượt BiLSTM ở seed 42 từ thư mục gốc của dự án:

```bash
python -m pip install -r requirements.txt
python chay.py du-lieu
python chay.py huan-luyen bi_42
python chay.py cham-test bi_42
```

Dữ liệu tải về được lưu trong `cache/`, kết quả chạy mới được lưu trong `tai_lap/`. Dùng `python chay.py danh-sach` để xem các mã cấu hình. [Giao thức thực nghiệm](configs/giao_thuc.json)

