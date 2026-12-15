# Phân loại cảm xúc phản hồi sinh viên tiếng Việt trên UIT-VSFC

**Đồ án cuối kỳ môn Học sâu · DL11 · Nhóm 08**  
Trường Đại học Sài Gòn · Khoa Toán - Ứng dụng · Giảng viên hướng dẫn TS. Đỗ Như Tài

[Báo cáo PDF](BÁO_CÁO_HỌC_SÂU.pdf) · [Slide PDF](SLIDE_HỌC_SÂU.pdf) · [Poster PDF](Poster_Nhom08.pdf) · [Nhật ký thực nghiệm](NHAT_KY.md) · [Nguồn và giấy phép](NGUON.md)

Đồ án so sánh bốn mô hình phân loại phản hồi của sinh viên thành **tiêu cực**, **trung tính** hoặc **tích cực**. Nhóm khảo sát ba yếu tố ảnh hưởng đến kết quả gồm lượng dữ liệu gán nhãn, cách tách từ tiếng Việt và số tầng PhoBERT được tinh chỉnh.

Trên 3.166 câu kiểm tra, **PhoBERT-base-v2 đạt Macro-F1 cao nhất, 0,8385**. Mô hình nhận đúng 93 trong 167 câu trung tính. Đây vẫn là lớp khó nhận diện nhất dù độ chính xác chung đạt 93,78%.

[Chạy demo](#demo) · [Kiểm tra kết quả](#kiem-tra) · [Tái lập thí nghiệm](#tai-lap) · [Thành viên](#thanh-vien)

## Kết quả chính

Bốn cấu hình dưới đây sử dụng cùng 11.346 câu huấn luyện sau lọc, hạt giống ngẫu nhiên 42 và tập kiểm tra chính thức. Nhóm chọn cấu hình và điểm dừng trên tập kiểm định trước khi chấm tập kiểm tra.

| Mô hình | Mã lượt | Macro-F1 | Độ chính xác | F1 trung tính |
|---|---|---:|---:|---:|
| TF-IDF + hồi quy logistic | [lr_42](ket_qua/nhat_ky/lr_42.json) | 0,7514 | 0,8939 | 0,4164 |
| BiLSTM | [bi_42](ket_qua/nhat_ky/bi_42.json) | 0,7697 | 0,8945 | 0,4703 |
| BiLSTM + attention + fastText | [att_42](ket_qua/nhat_ky/att_42.json) | 0,7650 | 0,8907 | 0,4642 |
| **PhoBERT-base-v2** | [pho_42](ket_qua/nhat_ky/pho_42.json) | **0,8385** | **0,9378** | **0,6059** |

Macro-F1 là trung bình F1 của ba lớp với trọng số bằng nhau. Hồi quy logistic dự đoán đúng 2.830 trong 3.166 câu, nhưng chỉ nhận ra 66 trong 167 câu trung tính. Vì vậy, nhóm theo dõi thêm F1 trung tính để đánh giá khả năng nhận diện lớp ít gặp nhất.

Trong [bảng kết quả 32 lượt](ket_qua/tat_ca.csv), cột `val_macro_f1` dùng để theo dõi kết quả trên tập kiểm định. Các cột `macro_f1`, `accuracy` và `f1_trung_tinh` là điểm trên tập kiểm tra. Chẳng hạn, lượt `pho_42` đạt **0,8645 trên tập kiểm định** và **0,8385 trên tập kiểm tra**.

![Ma trận nhầm lẫn của BiLSTM và PhoBERT với hàng là nhãn thật và cột là nhãn dự đoán](ket_qua/hinh/nham_lan.png)

## Ba câu hỏi nghiên cứu

### 1. Lượng dữ liệu gán nhãn ảnh hưởng thế nào đến lợi thế của PhoBERT?

| Tỷ lệ tập huấn luyện | Số câu | Macro-F1 BiLSTM | Macro-F1 PhoBERT | Chênh lệch |
|---|---:|---:|---:|---:|
| 10% | 1.135 | 0,6196 | 0,7481 | 0,1285 |
| 25% | 2.836 | 0,6944 | 0,7966 | 0,1022 |
| 50% | 5.673 | 0,7278 | 0,8029 | 0,0751 |
| 100% | 11.346 | 0,7697 | 0,8385 | 0,0688 |

Trong bốn mức khảo sát, chênh lệch lớn nhất ở mức 10% và thu hẹp dần khi tăng dữ liệu. Mỗi mức dùng cùng hạt giống 42 cho hai mô hình. [Bảng E4](ket_qua/E4_ty_le_train.csv) · [Đường cong học](ket_qua/hinh/luong_nhan.png)

### 2. Mô hình nào hưởng lợi nhiều hơn từ tách từ?

Trên cùng mẫu 341 câu huấn luyện và 316 câu kiểm định, tách từ bằng Underthesea làm Macro-F1 tăng 0,0437 ở PhoBERT và 0,0100 ở BiLSTM. Hiệu giữa hai mức tăng là **0,0337**, với khoảng tin cậy 95% từ 0,0044 đến 0,0628.

### 3. Chỉ tinh chỉnh bốn tầng cuối có giữ được chất lượng không?

Trên cùng mẫu 341 câu, tinh chỉnh toàn bộ PhoBERT đạt Macro-F1 0,5825. Khi chỉ cập nhật bốn tầng cuối và đầu phân loại, điểm giảm còn 0,5348. Mức giảm **0,0477** có khoảng tin cậy 95% từ 0,0297 đến 0,0678, vượt ngưỡng 0,01 đã đặt trước.

Hai đối chứng trên mẫu 341 câu dùng trọng số cuối epoch 3 và chấm đủ 3.166 câu kiểm tra. Kết luận chỉ áp dụng cho mẫu và hạt giống đã khảo sát. Nhóm tính [16 khoảng tin cậy](ket_qua/bootstrap.csv) bằng 1.000 lần lấy mẫu bootstrap theo cặp với hạt giống 2026. Các khoảng này phản ánh biến động do lấy mẫu câu kiểm tra khi giữ cố định mô hình đã học.

## Dữ liệu và phương pháp

[Bộ dữ liệu UIT-VSFC trên Hugging Face](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback/tree/2d76906157232f87e9883fa37ebfc91ffdee1f83) · [Bài báo gốc trên Semantic Scholar](https://www.semanticscholar.org/paper/UIT-VSFC%3A-Vietnamese-Students%E2%80%99-Feedback-Corpus-for-Nguyen-Nguyen/2bac8a94090719bc3d94b02711b7999d4b91db57?utm_source=direct_link) · [Thống kê dữ liệu](ket_qua/thong_ke_du_lieu.json)

Nhóm giữ cách chia tập gốc của UIT-VSFC, sử dụng văn bản `sentence` và nhãn `sentiment`. Khi phát hiện câu trùng giữa các tập, nhóm ưu tiên giữ câu kiểm tra, tiếp theo là câu kiểm định và cuối cùng là câu huấn luyện.

| Tập | Ban đầu | Sau lọc | Tiêu cực (0) | Trung tính (1) | Tích cực (2) |
|---|---:|---:|---:|---:|---:|
| Huấn luyện | 11.426 | 11.346 | 5.322 | 455 | 5.569 |
| Kiểm định | 1.583 | 1.576 | 705 | 73 | 798 |
| Kiểm tra | 3.166 | 3.166 | 1.409 | 167 | 1.590 |

[Mã tiền xử lý](src/du_lieu.py) chuẩn hóa Unicode NFC, chuyển chữ thường, thu gọn khoảng trắng, xử lý chữ cái lặp và thay mã ẩn danh dạng `wzjwz` kèm chữ số bằng một ký hiệu chung. Nhóm giữ cả phiên bản trước và sau tách từ để so sánh trong E2. [Phân bố nhãn và độ dài câu](ket_qua/EDA/phan_bo_train.png)

- **TF-IDF + hồi quy logistic.** `TfidfVectorizer` của scikit-learn tạo 39.031 đặc trưng từ đơn và cặp từ. PyTorch huấn luyện lớp `torch.nn.Linear` bằng L-BFGS với điều chuẩn L2 và trọng số lớp. Nhóm chọn `C = 10` theo Macro-F1 kiểm định trung bình 0,7965 trên ba hạt giống. [Mã nguồn](src/baseline.py) · [Kết quả chọn C](ket_qua/baseline.json)
- **BiLSTM.** Mô hình cơ bản học vector nhúng từ đầu và lấy cực đại theo thời gian. Biến thể mở rộng dùng cơ chế chú ý và khởi tạo các vector khớp từ vựng bằng fastText tiếng Việt 300 chiều. [Kiến trúc](src/bilstm.py) · [Sáu lượt chọn cấu hình](ket_qua/tuning/)
- **PhoBERT-base-v2.** Nhóm tinh chỉnh toàn bộ mô hình trên GPU qua CUDA với BF16, AdamW, tốc độ học `2e-5`, kích thước lô 32 và độ dài tối đa 64 token ở lượt toàn tập. Epoch 3 đạt Macro-F1 kiểm định cao nhất. [Mã huấn luyện](src/pho_toan_bo.py) · [Nhật ký](mo_hinh/pho_42/run.json) · [Biểu đồ huấn luyện](ket_qua/hinh/qua_trinh_hoc.png)

## Tra cứu thí nghiệm E1–E5

| Mã | Nội dung | Minh chứng |
|---|---|---|
| E1 | So sánh bốn cấu hình. Hồi quy logistic và hai biến thể BiLSTM chạy với hạt giống 42, 43, 44. PhoBERT chạy với hạt giống 42. | [Kết quả theo hạt giống](ket_qua/E1_nhieu_seed.csv) |
| E2 | Đối chứng tách từ trên mẫu nhỏ. Trên toàn tập, lần lượt bỏ chú ý, fastText hoặc tách từ khỏi BiLSTM mở rộng. | [Các lượt đối chứng](ket_qua/tat_ca.csv) |
| E3 | So sánh tinh chỉnh toàn bộ, bốn tầng cuối kèm đầu phân loại, chỉ đầu phân loại và bỏ trọng số lớp. | [Khoảng tin cậy](ket_qua/bootstrap.csv) |
| E4 | Thay đổi lượng dữ liệu ở bốn mức. Mức 100% dùng lại kết quả E1. | [Điểm theo tỷ lệ](ket_qua/E4_ty_le_train.csv) |
| E5 | Đọc lại 20 trường hợp sai và 3 trường hợp đúng, đối chiếu ma trận nhầm lẫn và độ dài câu. | [Ví dụ](ket_qua/E5_vi_du.csv) · [Độ dài](ket_qua/E5_do_dai.csv) · [Ma trận](ket_qua/ma_tran_nham_lan.json) |

[Quy tắc chọn mô hình](configs/giao_thuc.json) · [Cấu hình](configs/e1_e5.json) · [Dự đoán theo mã câu](ket_qua/du_doan/) · [Nhật ký từng lượt](ket_qua/nhat_ky/) · [Thời gian thực nghiệm](ket_qua/nhat_ky_theo_gio.csv)

<a id="kiem-tra"></a>
## Kiểm tra kết quả đã công bố

Mở thư mục dự án trong VS Code, chọn **Terminal → New Terminal** và dùng **Git Bash** trên Windows hoặc **Bash** trên Linux. Chạy các lệnh từ thư mục chứa `chay.py` và `kiem_tra.py`.

Nếu chưa tải dự án, chạy hai lệnh sau trong thư mục muốn lưu dự án.

```bash
git -c core.autocrlf=false clone https://github.com/Satodayyy/uit-vsfc-phobert-bilstm.git
cd uit-vsfc-phobert-bilstm
```

Với Python 3.11 trở lên, có thể kiểm tra bản nộp ngay bằng thư viện chuẩn, không cần tải dữ liệu gốc hay huấn luyện lại.

```bash
python kiem_tra.py
```

[Mã kiểm tra](kiem_tra.py) đối chiếu 32 bộ dự đoán, mỗi bộ gồm 3.166 mã câu, tính lại F1 của ba lớp, Macro-F1 và độ chính xác, sau đó kiểm tra ma trận nhầm lẫn, các bảng E4–E5 và [SHA-256 của các tệp phát hành](SHA256SUMS.txt). Việc thay đổi nội dung hoặc kiểu xuống dòng của tệp có thể làm mã băm thay đổi.

<a id="demo"></a>
## Chạy demo BiLSTM và PhoBERT

Dùng môi trường ảo riêng cho dự án. Các lệnh dưới đây giả định `python` trỏ đến Python 3.12 hoặc 3.13. Trên Linux, nếu máy chỉ có lệnh `python3`, dùng `python3 -m venv .venv` ở bước tạo môi trường.

```bash
python -m venv .venv
if [ -f .venv/Scripts/activate ]; then
    source .venv/Scripts/activate
else
    source .venv/bin/activate
fi
python -m pip install -r requirements-demo.txt
python demo.py
```

Mở [http://127.0.0.1:7860](http://127.0.0.1:7860), nhập một phản hồi tiếng Việt hoặc chọn câu mẫu rồi nhấn **Phân loại**. Giao diện hiển thị nhãn và ba xác suất của mỗi mô hình. Có thể dừng máy chủ bằng `Ctrl+C`.

Ứng dụng [demo.py](demo.py) dùng [BiLSTM](mo_hinh/bi_42/), [PhoBERT](mo_hinh/pho_42/) và [tài nguyên mã hóa](mo_hinh/tai_nguyen/) đi kèm. Lần đầu dự đoán, chương trình kiểm tra và ghép 15 phần trọng số PhoBERT vào `cache/suy_luan_phobert/`. Giữ nguyên tên và vị trí các phần `trong_so.001` đến `trong_so.015`.

Để thử một câu trực tiếp trong terminal sau khi cài thư viện, chạy lệnh sau.

```bash
python demo.py --cau "Thầy giải thích rõ, nhưng phần thực hành hơi ngắn."
```

Ứng dụng nhận tối đa 5.000 ký tự mỗi lần. Xác suất softmax chưa được hiệu chỉnh và mỗi mô hình chỉ chọn một nhãn. Với câu vừa khen vừa góp ý, người đọc cần xem lại cả hai vế.

<a id="tai-lap"></a>
## Tái lập thí nghiệm

Kích hoạt môi trường ảo như ở phần demo. Nếu đã cài `requirements-demo.txt`, các thư viện trong `requirements.txt` đã được cài kèm. Lần đầu huấn luyện cần kết nối mạng để tải dữ liệu và các tài nguyên tương ứng với mô hình được chọn.

### Chạy thử một lượt BiLSTM

```bash
python -m pip install -r requirements.txt
python chay.py du-lieu
python chay.py danh-sach
python chay.py huan-luyen bi_42
python chay.py cham-test bi_42
```

Kết quả mới của lượt này nằm trong `tai_lap/ket_qua/du_doan/bi_42.csv` và `tai_lap/ket_qua/nhat_ky/bi_42.json`. Có thể thay `bi_42` bằng một mã khác từ lệnh `danh-sach` ở cả hai bước huấn luyện và chấm điểm.

### Chạy toàn bộ và tổng hợp

Lệnh `tuning` chạy sáu lượt thử cấu hình BiLSTM. Có thể bỏ qua bước này khi dùng cấu hình đã chốt. Chỉ chạy bước tổng hợp sau khi có đủ 32 bộ dự đoán và nhật ký tương ứng.

```bash
python chay.py tuning
python chay.py huan-luyen tat-ca
python chay.py cham-test tat-ca
python -m src.tong_hop --ket-qua tai_lap/ket_qua
```

Chương trình lưu dữ liệu tải về trong `cache/` và các lượt tái lập trong `tai_lap/`. Thư mục `ket_qua/` ở gốc chứa số liệu tham chiếu của báo cáo. Lệnh tổng hợp đọc thêm [độ dài câu kiểm tra](ket_qua/do_dai_test.csv) để phân tích lỗi.

Các mô hình học sâu dùng CUDA khi PyTorch nhận GPU và dùng CPU nếu CUDA không khả dụng. Trong E1, hai biến thể BiLSTM chạy trên CPU ở hạt giống 42 và Tesla T4 ở hạt giống 43, 44. Độ lệch chuẩn giữa các lượt có thể chịu ảnh hưởng của cả thiết bị và hạt giống. Khi tái lập, phần cứng và độ chính xác số học có thể làm thay đổi điểm số.

<a id="thanh-vien"></a>
## Thành viên và phân công

| Thành viên | MSSV | Phụ trách |
|---|---|---|
| Nguyễn Trí Sự (nhóm trưởng) | 3123580041 | Dữ liệu, tiền xử lý, PhoBERT và tích hợp bản nộp |
| Huỳnh Nhật Thành | 3123580044 | Mô hình cơ sở, BiLSTM và thí nghiệm thay đổi lượng dữ liệu huấn luyện |
| Nguyễn Quốc Thuận | 3123580048 | Đánh giá, phân tích lỗi, demo, báo cáo và slide |

Giảng viên hướng dẫn: TS. Đỗ Như Tài

Thông tin về dữ liệu, trọng số, thư viện và giấy phép được tổng hợp trong [NGUON.md](NGUON.md).
