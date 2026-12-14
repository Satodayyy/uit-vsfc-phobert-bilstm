# Nhật ký thực nghiệm · UIT-VSFC

**Nhóm 08 · Học sâu · DL11 · Trường Đại học Sài Gòn**

Nhóm đánh giá 32 lượt chạy trên cùng **3.166 câu kiểm tra** của UIT-VSFC. Mỗi lượt có một mã riêng để tra cứu cấu hình, thời điểm huấn luyện, dự đoán và kết quả. Các mốc dưới đây dùng giờ Việt Nam (UTC+7) và được lấy từ nhật ký thực nghiệm. Lịch sử commit trên GitHub ghi thời điểm cập nhật kho mã nguồn.

## 1. Tiến trình thực nghiệm

| Ngày | Giờ | Công việc và kết quả | Minh chứng |
|---|---|---|---|
| 20/11/2026 | 14:24:06 | Chốt danh sách 32 lượt, quy tắc chọn mô hình, cách lấy mẫu bootstrap và ngưỡng 0,01 Macro-F1 cho đối chứng tinh chỉnh PhoBERT. | [Giao thức](configs/giao_thuc.json) |
| 24/11/2026 | 22:56:26 | Hoàn thành 9 lượt thử hồi quy logistic với ba giá trị C và ba hạt giống. Chọn C = 10 theo Macro-F1 kiểm định trung bình 0,7965. | [Kết quả chọn C](ket_qua/baseline.json) |
| 25/11/2026 | 21:38:49–21:51:19 | Sáu lượt thử BiLSTM lần lượt hoàn tất trên CPU. Mỗi biến thể có ba cấu hình ở hạt giống 42. BiLSTM cơ bản đạt Macro-F1 kiểm định cao nhất ở epoch 11 (0,8082). BiLSTM có chú ý và fastText đạt mức cao nhất ở epoch 6 (0,7960). | [BiLSTM](ket_qua/tuning/bilstm/c01.json) · [BiLSTM mở rộng](ket_qua/tuning/attention/c00.json) · [Cả sáu lượt](ket_qua/tuning/) |
| 28/11/2026 | 14:05:03–14:07:39 | Tinh chỉnh toàn bộ PhoBERT-base-v2 trên GPU qua CUDA với BF16, hạt giống 42, kích thước lô 32 và tốc độ học 0,00002. Chọn epoch 3 với Macro-F1 kiểm định 0,8645. | [Nhật ký ba epoch](mo_hinh/pho_42/run.json) · [Chỉ mục trọng số](mo_hinh/pho_42/chi_muc.json) |
| 01/12/2026 | 12:52:09–12:56:12 | Chấm 10 lượt E1. Hồi quy logistic và hai biến thể BiLSTM dùng hạt giống 42, 43 và 44. PhoBERT dùng hạt giống 42. | [Kết quả theo hạt giống](ket_qua/E1_nhieu_seed.csv) |
| 01/12/2026 | 12:56:24–12:58:29 | Chấm ba đối chứng E2 trên toàn bộ tập huấn luyện sau lọc. Từ BiLSTM mở rộng, nhóm lần lượt bỏ cơ chế chú ý, khởi tạo fastText hoặc bước tách từ. | [Bỏ chú ý](ket_qua/nhat_ky/e2_bo_attention.json) · [Bỏ fastText](ket_qua/nhat_ky/e2_bo_fasttext.json) · [Bỏ tách từ](ket_qua/nhat_ky/e2_bo_tach_tu.json) |
| 01/12/2026 | 12:58:30–13:02:37 | Chấm sáu lượt E4 của BiLSTM và PhoBERT ở mức 10%, 25% và 50% dữ liệu huấn luyện. Mức 100% dùng lại hai kết quả E1 ở hạt giống 42. | [Đường cong học](ket_qua/E4_ty_le_train.csv) |
| 01/12/2026 | 13:02:37–13:05:26 | Chấm tám lượt thăm dò trên các tập con gồm 34, 86, 171 và 341 câu huấn luyện. Hai mô hình cùng dùng 316 câu kiểm định và lấy trọng số ở cuối epoch 3. | [BiLSTM với 341 câu](ket_qua/nhat_ky/it_bi_100.json) · [PhoBERT với 341 câu](ket_qua/nhat_ky/it_pho_100.json) |
| 01/12/2026 | 13:05:27–13:05:46 | Chấm hai lượt E2 với đầu vào ở mức âm tiết. Đối chiếu với hai lượt đã tách từ trên cùng 341 câu huấn luyện. | [BiLSTM](ket_qua/nhat_ky/e2_bi_am.json) · [PhoBERT](ket_qua/nhat_ky/e2_pho_am.json) |
| 01/12/2026 | 13:06:42–13:07:17 | Chấm ba biến thể E3 của PhoBERT trên mẫu 341 câu. Nhóm so sánh từng biến thể với cấu hình tinh chỉnh toàn bộ có trọng số lớp. | [Bốn tầng cuối](ket_qua/nhat_ky/e3_4_tang.json) · [Chỉ đầu phân loại](ket_qua/nhat_ky/e3_chi_head.json) · [Bỏ trọng số lớp](ket_qua/nhat_ky/e3_khong_trong_so.json) |
| 01/12/2026 | 13:07:20 | Hoàn tất kiểm tra tái lập lượt BiLSTM dùng 34 câu huấn luyện. Macro-F1 kiểm định của hai lần chạy trùng nhau ở mức 0,4884. | [Kết quả tái lập](ket_qua/kiem_chung_tai_lap.json) |

Các khoảng giờ chấm ngày 01/12 tính từ lúc ghi SHA-256 của checkpoint đầu tiên đến lúc chấm xong lượt cuối trong từng nhóm. Thời điểm kết thúc huấn luyện được ghi riêng tại [bảng thời gian từng lượt](ket_qua/nhat_ky_theo_gio.csv). Ba dòng hồi quy logistic để trống cột kết thúc huấn luyện vì tệp chọn C chỉ ghi một mốc chung.

## 2. Dữ liệu và kết quả

Nhóm giữ cách chia tập gốc, ưu tiên giữ câu kiểm tra khi lọc trùng giữa các tập. Sau lọc, tập huấn luyện có 11.346 câu, tập kiểm định có 1.576 câu và tập kiểm tra có 3.166 câu, trong đó 167 câu mang nhãn trung tính. Nhóm dùng [Macro-F1 làm thước đo chính](configs/giao_thuc.json) và theo dõi riêng F1 trung tính do lớp này có ít mẫu nhất.

### E1 · Kết quả trên tập kiểm tra ở hạt giống 42

| Mã lượt | Mô hình | Macro-F1 | Độ chính xác | F1 trung tính |
|---|---|---:|---:|---:|
| [lr_42](ket_qua/nhat_ky/lr_42.json) | TF-IDF và hồi quy logistic | 0,7514 | 0,8939 | 0,4164 |
| [bi_42](ket_qua/nhat_ky/bi_42.json) | BiLSTM | 0,7697 | 0,8945 | 0,4703 |
| [att_42](ket_qua/nhat_ky/att_42.json) | BiLSTM có chú ý và fastText | 0,7650 | 0,8907 | 0,4642 |
| [pho_42](ket_qua/nhat_ky/pho_42.json) | PhoBERT-base-v2 | **0,8385** | **0,9378** | **0,6059** |

### E2–E5 · Kết quả đối chứng và phân tích lỗi

- **E2 — Tách từ.** Trên mẫu 341 câu huấn luyện, tách từ bằng Underthesea làm Macro-F1 tăng 0,0437 ở PhoBERT và 0,0100 ở BiLSTM. Chênh lệch giữa hai mức tăng là 0,0337 với khoảng tin cậy 95% từ 0,0044 đến 0,0628.
- **E3 — Phạm vi tinh chỉnh.** Trên cùng mẫu 341 câu, chỉ cập nhật bốn tầng cuối và đầu phân loại làm Macro-F1 giảm 0,0477 so với tinh chỉnh toàn bộ. Khoảng tin cậy 95% từ 0,0297 đến 0,0678 nằm hoàn toàn trên ngưỡng 0,01 đã chốt.
- **E4 — Lượng dữ liệu.** Chênh lệch Macro-F1 giữa PhoBERT và BiLSTM giảm từ 0,1285 ở mức 10% xuống 0,0688 ở mức 100% của tập huấn luyện sau lọc.
- **E5 — Phân tích lỗi.** Nhóm xem lại [20 trường hợp sai và 3 trường hợp đúng](ket_qua/E5_vi_du.csv), đối chiếu [ma trận nhầm lẫn](ket_qua/ma_tran_nham_lan.json) và [kết quả theo độ dài](ket_qua/E5_do_dai.csv). Trong 167 câu trung tính, hồi quy logistic nhận đúng 66 câu, BiLSTM cơ bản nhận đúng 83 câu và PhoBERT nhận đúng 93 câu.

Nhóm ước lượng [16 khoảng tin cậy](ket_qua/bootstrap.csv) bằng 1.000 lần lấy mẫu có hoàn lại với hạt giống 2026. Trong mỗi lần lấy mẫu, các mô hình dùng chung danh sách mã câu kiểm tra. Các khoảng này phản ánh biến động do lấy mẫu câu khi giữ cố định mô hình đã học.

## 3. Thiết bị và cách đọc số đo

| Thiết bị ghi trong nhật ký huấn luyện | Số lượt | Phạm vi |
|---|---:|---|
| CPU | 5 | Ba lượt hồi quy logistic và hai biến thể BiLSTM ở hạt giống 42 trong E1. |
| Tesla T4 | 23 | Hai biến thể BiLSTM ở hạt giống 43 và 44, các đối chứng BiLSTM trên toàn tập, BiLSTM ở ba tỷ lệ dữ liệu E4 và các lượt trên mẫu tối đa 341 câu. |
| GPU ghi là `cuda` | 4 | PhoBERT toàn tập ở hạt giống 42 và ba lượt PhoBERT ở các mức 10%, 25%, 50% của E4. Nhật ký các lượt này không nêu tên GPU. |

Trong [32 nhật ký](ket_qua/nhat_ky/), 23 lượt trên Tesla T4 có giá trị `gpu_mib`. [Mã huấn luyện](src/hoc_sau.py) ghi mức bộ nhớ GPU cao nhất mà PyTorch cấp phát cho tensor, tính bằng MiB. Những lượt thiếu số đo được để trống khi tổng hợp. Không quy giá trị thiếu về 0.

Với hai biến thể BiLSTM trong E1, thiết bị thay đổi cùng hạt giống. Độ lệch chuẩn giữa ba lượt vì vậy có thể chịu ảnh hưởng của cả hai yếu tố. Thời gian huấn luyện và suy luận chỉ mô tả từng lượt trong môi trường đã ghi nhận.

## 4. Đối chiếu kết quả

Có thể tra một mã lượt trong [bảng tổng hợp](ket_qua/tat_ca.csv), mở [nhật ký tương ứng](ket_qua/nhat_ky/) và kiểm tra từng câu trong [tệp dự đoán](ket_qua/du_doan/). Mỗi tệp sử dụng cùng 3.166 mã dòng từ 0 đến 3.165.

Khi đã có `SHA256SUMS.txt` ở thư mục gốc, chạy lệnh sau bằng Python 3.11 trở lên để kiểm tra các mã câu, ma trận nhầm lẫn, năm chỉ số của từng lượt và mã băm của các tệp phát hành.

```bash
python kiem_tra.py
```

[Thống kê dữ liệu](ket_qua/thong_ke_du_lieu.json) · [Mã đánh giá](src/danh_gia.py) · [Mã tổng hợp](src/tong_hop.py) · [Mã kiểm tra](kiem_tra.py) · [Nguồn và giấy phép](NGUON.md)

ChatGPT hỗ trợ triển khai mã, chạy thực nghiệm, đối chiếu kết quả và soạn nhật ký.
