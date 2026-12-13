# OncoCare AI – Mô hình SVM chẩn đoán ung thư vú

Ứng dụng web hỗ trợ **phân loại khối u vú lành tính / ác tính** bằng Máy vectơ hỗ trợ (SVM) trên bộ dữ liệu
Wisconsin Diagnostic Breast Cancer (569 mẫu, 30 đặc trưng). Backend FastAPI, giao diện web nhúng sẵn, triển khai trên Render.

> ⚠️ **Tuyên bố miễn trừ:** đây là sản phẩm học thuật / công cụ hỗ trợ ra quyết định, **không thay thế chẩn đoán của bác sĩ**.

Môn: Học máy nâng cao – Khoa Toán - Tin, Trường Đại học Sư phạm – Đại học Đà Nẵng.
Sinh viên: Nguyễn Thị Lan Hương (24CKDL) · Giảng viên: Phan Trần Đức Minh.

## Kết quả mô hình

SVM nhân RBF (C = 10, γ = 0,01) + StandardScaler, tập kiểm tra 114 mẫu (chia 80/20 phân tầng, `random_state=42`):

| Chỉ số | Giá trị |
|---|---|
| Độ chính xác | 98,25 % |
| Độ nhạy (lớp ác tính) | 97,62 % |
| Độ đặc hiệu | 98,61 % |
| ROC AUC | 0,9977 |

Báo cáo đầy đủ (lý thuyết SVM, so sánh nhân, triển khai): [`docs/BaoCao_OncoCare_AI.pdf`](docs/BaoCao_OncoCare_AI.pdf).

## Giao diện

| Nhập chỉ số | Kết quả |
|---|---|
| ![nhập](docs/ui_filled.png) | ![kết quả](docs/ui_result_m.png) |

Ảnh trong `docs/` được chụp từ giao diện thật chạy với máy chủ mô phỏng, nên con số có thể lệch chút so với bản trên Render.

## Cấu trúc thư mục

```
main.py                    # FastAPI: API + giao diện HTML nhúng
breast_cancer_svm.joblib   # Pipeline(StandardScaler + SVC) đã huấn luyện
metadata.json              # tên 30 đặc trưng, ánh xạ nhãn, phiên bản mô hình
requirements.txt           # thư viện cần cài
train_model.py             # huấn luyện lại mô hình, sinh joblib + metadata
tests/test_model.py        # kiểm thử mô hình và metadata (pytest)
render.yaml                # cấu hình triển khai Render
docs/                      # báo cáo PDF và ảnh giao diện
```

## Chạy trên máy

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Mở http://127.0.0.1:8000. Tài liệu API tự sinh tại `/docs`.

## Huấn luyện lại / kiểm thử

```bash
python train_model.py --out out   # ghi vào thư mục out, không đè mô hình đang dùng
python train_model.py             # ghi đè file ở thư mục hiện tại
pip install pytest && pytest -q
```

Nên dùng cùng phiên bản scikit-learn với lúc huấn luyện khi nạp file `.joblib` (báo cáo dùng 1.9.1).

## Các endpoint chính

| Phương thức | Đường dẫn | Mô tả |
|---|---|---|
| GET | `/` | Giao diện web |
| GET | `/health` | Kiểm tra sống |
| GET | `/metadata` | Thông tin mô hình, danh sách đặc trưng |
| GET | `/kernels` | Các nhân SVM và chỉ số kiểm định chéo |
| POST | `/predict` | Dự đoán một mẫu: `{"features": {...30 đặc trưng...}, "kernel": "rbf"}` |
| POST | `/predict_batch` | Dự đoán nhiều mẫu |
| POST | `/auth/register`, `/auth/login`, `/auth/logout`, GET `/auth/me` | Tài khoản |

## Triển khai trên Render

Tạo Web Service từ repo này (hoặc dùng `render.yaml`):

- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

**Lưu ý:** gói miễn phí dùng ổ đĩa tạm, nên tài khoản và lịch sử dự đoán (SQLite) **mất khi dịch vụ khởi động lại**.
Muốn giữ dữ liệu: gắn Render Disk (gói trả phí) và đặt biến môi trường `DATA_DIR` trỏ tới thư mục mount, hoặc chuyển sang cơ sở dữ liệu ngoài (PostgreSQL).

## Giấy phép

Dự án học tập. Dữ liệu WDBC thuộc UCI Machine Learning Repository.
