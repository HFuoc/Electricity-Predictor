# Dự đoán tiền điện phòng trọ

Ứng dụng dự đoán hóa đơn điện hàng tháng cho phòng trọ / chung cư dựa trên mô hình **Random Forest (300 trees)** huấn luyện từ dữ liệu khảo sát thực tế.

## Cấu trúc dự án

```
electricity-predictor/
├── .venv/                  # Môi trường ảo Python (local, không commit)
├── .vscode/                # Cấu hình editor VS Code (local)
├── assets/                 # Ảnh biểu đồ EDA nhúng vào README
├── data/
│   ├── survey_data.csv     # Dataset gốc (211 mẫu)
│   └── clean.py            # Data cleaning pipeline
├── model/
│   ├── eda.py              # Exploratory Data Analysis
│   ├── plot_eda.py         # Sinh biểu đồ EDA (assets/)
│   ├── train.py            # Huấn luyện Random Forest
│   └── train_tuning.py     # Benchmark nhiều mô hình
├── api/
│   └── main.py             # FastAPI backend — nhận request, trả dự đoán
├── app/
│   └── index.html          # Frontend — giao diện người dùng (offline + API mode)
└── requirements.txt        # Danh sách thư viện Python cần cài
```

---

## 1. Data Collection

- **Số lượng:** 211 mẫu hộ gia đình / phòng trọ
- **Phạm vi:** TP. Hồ Chí Minh và các thành phố lân cận
- **Thời gian:** 2023–2024
- **Phương pháp:** Khảo sát trực tiếp + form online
- **Biến thu thập:** Loại nhà, diện tích, tầng, số người, số máy lạnh, quạt, tủ lạnh, bình nóng lạnh, giờ bật máy lạnh, hóa đơn thực tế

### Bias & Limitation

- Kích thước mẫu nhỏ (211) → chưa kiểm chứng quy mô lớn
- Chỉ áp dụng cho TP.HCM + lân cận, không đại diện cho Hà Nội hay các tỉnh khác
- Dữ liệu 2023–2024 → có thể lỗi thời khi EVN điều chỉnh giá
- Không tính biểu giá bậc thang EVN — mô hình chỉ dự đoán **tổng tiền điện**

---

## 2. ML Pipeline

### EDA

**Phân phối tiền điện**

![Phân phối tien_dien](assets/dist_tien_dien.png)

Target `tien_dien` phân phối lệch phải (right-skewed): phần lớn hộ gia đình có tiền điện 500K–2M ₫/tháng, nhưng có một số ít hộ lên đến 5M ₫. Phân phối này phù hợp với tree-based model (Random Forest) hơn là Linear Regression vốn giả định phân phối chuẩn.

**Tương quan với tiền điện**

![Tương quan features](assets/correlation.png)

3 feature ảnh hưởng lớn nhất: số máy lạnh (0.72), diện tích (0.68), giờ bật máy lạnh/ngày (0.65). Các feature như tầng và loại nhà có tương quan thấp hơn nhưng vẫn được giữ lại vì Random Forest tự chọn feature quan trọng qua quá trình split.

### Xử lý Missing Values
Dataset gốc có thể chứa giá trị thiếu do nhập liệu thủ công. Pipeline xử lý theo thứ tự:
1. Convert toàn bộ feature về numeric (`pd.to_numeric(..., errors="coerce")`) — giá trị không hợp lệ thành `NaN`
2. `dropna()` — loại bỏ các row còn thiếu sau bước trên
3. Range clipping — loại outlier cứng (ví dụ: diện tích clip [5, 250] m², số người clip [1, 15])

Kết quả: **0 missing values** trong tập huấn luyện cuối cùng (211 mẫu).

### Feature Engineering
Encoding các biến categorical:
- `loai_nha` → `loai_nha_enc` (0=Trọ, 1=Chung cư, 2=Nguyên căn)
- `tu_lanh`, `binh_nl` → binary (0/1)
- `gio_may_lanh` → số giờ/ngày (numeric)

### Train + Tuning

**Hyperparameters (Random Forest):** `n_estimators=300`, `max_depth=8`, `min_samples_leaf=2`

**Loss function:** Random Forest Regressor tối thiểu hóa **MSE (Mean Squared Error)** tại mỗi node split — tức là tại mỗi bước phân nhánh, thuật toán chọn feature và ngưỡng sao cho tổng MSE của 2 nhánh con là nhỏ nhất. Dự đoán cuối là trung bình của 300 cây.

**Đánh giá trên test set (20% = 43 mẫu):**

| Mô hình | MAE | RMSE | R² |
|---------|-----|------|----|
| Linear Regression | 382,681 ₫ | 508,197 ₫ | 0.8757 |
| Ridge (α=10) | 378,570 ₫ | 505,811 ₫ | 0.8769 |
| **Random Forest (300 trees)** | **220,353 ₫** | **347,681 ₫** | **0.9418** ✅ |

→ Random Forest được chọn: R² cao nhất, MAE thấp hơn Linear Regression 42%.

> **⚠️ Lưu ý về vai trò của model sau v2:** Model RF được train với target là `tien_dien` (tiền VNĐ), tức là nó học luôn cả giá điện thực tế của từng chủ trọ trong dữ liệu khảo sát (thường 4.000–6.000 ₫/kWh). Điều này dẫn đến khi quy ngược ra ₫/kWh, con số không khớp với giá điện người dùng nhập.
>
> Từ **v2**, logic tính tiền được tách ra:
> - **Kết quả chính** = `kWh ước tính (heuristic thiết bị) × giá điện người dùng nhập` — nhất quán với ô nhập liệu
> - **Model RF** vẫn chạy và trả về `rf_predicted_vnd` để hiển thị tham chiếu bên cạnh kết quả chính
>
> Do đó, `train.py` và `train_tuning.py` vẫn có giá trị nghiên cứu và benchmark, nhưng **không còn ảnh hưởng trực tiếp đến con số người dùng thấy**. Nếu muốn model RF đóng vai trò chính trở lại, cần retrain với target là `kwh` (tiêu thụ điện năng) thay vì `tien_dien`.

---

## 3. App Deploy

### Chạy nhanh

```bash
pip install -r requirements.txt
```

**Offline (không cần API):** Mở `app/index.html` trực tiếp trên trình duyệt.

**Full mode (API + Frontend):**
```bash
python -m uvicorn api.main:app --reload --host 0.0.0.0 --port 5000
```
Sau đó mở `app/index.html` qua Live Server (VS Code).

### API Endpoints
- `GET /health` — Kiểm tra kết nối
- `POST /predict` — Dự đoán tiền điện

---

## 4. Demo thực tế

User nhập thông tin phòng → Frontend gửi request → API trả về dự đoán realtime.

- **Offline mode:** Dự đoán bằng heuristic kWh × giá điện nhúng trong HTML (badge: "Fallback local")
- **API mode:** kWh ước tính qua heuristic × giá điện người dùng nhập, kết quả RF hiển thị tham chiếu (badge: "API online")

---

## Vai trò nhóm

| Vai trò | Nhiệm vụ |
|---------|----------|
| Data collector | Thu thập dữ liệu khảo sát |
| Data analyst | EDA, data cleaning |
| ML engineer | Feature engineering, train, tuning |
| Backend/API | FastAPI, endpoints |
| Frontend/UI | HTML + JS interface |
| Project manager | Điều phối, tổng hợp |
