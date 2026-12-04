# Deep Learning Project 2 — Dự báo năng lượng và nhận diện mã container

Project triển khai hai bài toán sequence-to-sequence có attention:

| Task | Đầu vào | Đầu ra | Mô hình |
|---|---|---|---|
| **Task 2 — Energy forecasting** | 24 giờ lịch sử, mỗi giờ 5 feature | Production của 5 giờ tiếp theo | LSTM encoder–decoder + attention; có các phiên bản của Khoi Nguyen |
| **Task 3 — Container OCR** | Ảnh RGB vùng mã container 64 × 512 | Chuỗi 11 ký tự | CNN + BiLSTM encoder + LSTM decoder + attention |

[Repo gốc](https://github.com/Phamlong2675/Deep-Learning-Project-2) · [Fork Khoi Nguyen](https://github.com/NguyenKhoi1003/Deep-Learning-Project-2)

Đây là **repo gốc Phamlong2675**. Ba source Task 2 của Khoi Nguyen được thêm với tên `task2_khoiv1.py`, `task2_khoiv2.py`, `preprocesstask2_khoi.py`; các checkpoint/kết quả Khoi đã train được lưu ở fork, không nằm trong ba source này.

## 1. Các file chính

| File/thư mục | Vai trò |
|---|---|
| [task2_preprocessing.ipynb](task2_preprocessing.ipynb) | EDA và pipeline Task 2 ban đầu, xuất `Data/train.csv`, `validation.csv`, `test.csv` |
| [task2_model.py](task2_model.py) | Task 2 TensorFlow: LSTM 200 units, train từ ba CSV đã scale |
| [preprocesstask2_khoi.py](preprocesstask2_khoi.py) | Preprocessing Task 2 của Khoi: UTC, audit DST, cửa sổ 24 → 5 và scaler train |
| [task2_khoiv1.py](task2_khoiv1.py) | Task 2 Khoi v1: LSTM 64 units + decoder + attention |
| [task2_khoiv2.py](task2_khoiv2.py) | Task 2 Khoi v2: stacked encoder, lịch tương lai và residual forecast không âm |
| [task3_preprocessing.ipynb](task3_preprocessing.ipynb) | Đọc XML, tạo manifest, chia theo mã container, crop/rotate/resize/pad |
| [task3_model.py](task3_model.py) | Task 3 TensorFlow, train và giải mã 11 ký tự |
| [outputs/task2/model_attention/](outputs/task2/model_attention/) | Trọng số, log và metric của Task 2 TensorFlow |
| [outputs/task3/](outputs/task3/) | Crop ảnh, manifest, vocabulary, báo cáo và kết quả OCR |

`preprocesstask2_khoi.py` còn chứa các hàm metric/baseline dùng chung để `task2_khoiv2.py` không cần module metric riêng. V1 chạy độc lập từ CSV.

## 2. Cài môi trường

Chạy các lệnh tại **root repo**. Dùng môi trường riêng cho TensorFlow và Keras–PyTorch vì các phiên bản model chọn backend khác nhau. Các lệnh dưới đây viết cho PowerShell; trên Linux/macOS thay `Scripts/python.exe` bằng `bin/python`.

### TensorFlow — `task2_model.py` và `task3_model.py`

```powershell
python -m venv .venv_tf
.\.venv_tf\Scripts\python.exe -m pip install --upgrade pip
.\.venv_tf\Scripts\python.exe -m pip install tensorflow pandas scikit-learn matplotlib Pillow jupyterlab ipykernel
.\.venv_tf\Scripts\python.exe -m ipykernel install --prefix .venv_tf --name project2-tf --display-name "Project 2 TensorFlow"
.\.venv_tf\Scripts\python.exe -m jupyterlab
```

Chọn kernel **Project 2 TensorFlow** trong notebook. `requirements.txt` hiện tại có torch/torchvision và các thư viện ảnh nhưng thiếu TensorFlow, pandas, scikit-learn và Jupyter; cài riêng các import cần thiết bằng lệnh trên. Đây là hướng dẫn thiết lập theo code, chưa phải một lockfile tái lập môi trường TensorFlow của checkpoint cũ.

### Keras 3 với backend PyTorch — các bản Task 2 của Khoi

Môi trường Task 2 đã dùng Python 3.12. Backend được đặt bằng `KERAS_BACKEND="torch"` trước khi import Keras.

```powershell
python -m venv .venv_task2
.\.venv_task2\Scripts\python.exe -m pip install "numpy>=2.1,<3" "pandas>=2.2,<3" "scikit-learn>=1.5,<2" "keras>=3.12,<4" joblib matplotlib tzdata
.\.venv_task2\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
```

Lệnh trên chọn PyTorch CPU. Môi trường đã train của Khoi dùng PyTorch `2.9.1+cu128`; nếu dùng CUDA, cần wheel và driver phù hợp. Khi chuyển backend trong notebook, restart kernel trước khi Run All.

## 3. Chuẩn bị dữ liệu

```text
<repo>/
├── Energy Production Dataset.csv       # Các model Khoi đọc trực tiếp ở root
├── Data/
│   ├── Energy Production Dataset.csv   # Notebook Task 2 ban đầu đọc tại đây
│   └── acclr_dataset/
│       ├── localization/
│       │   ├── images/*.jpg
│       │   └── labels/*.xml
│       └── recognition/images_with_labels/*.jpg
└── outputs/
```

Repo gốc chưa kèm CSV năng lượng thô hoặc ảnh/XML ACCLR gốc. Chuẩn bị các dữ liệu này trước khi chạy preprocessing. Repo đã có crop và manifest Task 3 trong `outputs/task3/`.

Nếu chạy notebook Task 2 ban đầu, tạo thư mục `Data/` và đặt CSV vào đó, hoặc sửa `DATA_PATH` của notebook về CSV ở root. Các model Khoi v1/v2 hiện đều có bước đọc CSV trực tiếp từ root, nên đặt file ở root khi chạy chúng. Preprocessing CLI của Khoi có thêm tùy chọn `--data` cho đường dẫn khác.

Task 3 lấy **ảnh + XML localization** để tạo crop; thư mục recognition được thống kê trong EDA. Khi đã có `processed_manifest.csv`, vocabulary và đủ crop đi kèm thì có thể train model trực tiếp. Kiểm tra các đường dẫn `crop_path` còn tồn tại nếu di chuyển repo.

## 4. Task 2 — Dự báo Production trong 5 giờ

### Bài toán và đặc trưng

CSV được notebook ghi nhận có **51.864 dòng**, từ 01/01/2020 đến 30/11/2025. Target là `Production`; các feature theo đúng thứ tự:

```text
[Production, hour_sin, hour_cos, doy_sin, doy_cos]
Input:  (N, 24, 5)
Target: (N,  5, 1)
```

Nếu `t` là giờ cuối đã quan sát, model dự báo `t+1 … t+5`. Không đưa Production hoặc Source tương lai vào encoder. V2 của Khoi nhận thêm lịch đã biết của năm giờ tương lai, shape `(N,5,4)`. Notebook gốc mô tả đơn vị MWh và dữ liệu Pháp; CSV không có tài liệu nguồn đi kèm để xác nhận các mô tả này. Trong bản Khoi, `Europe/Paris` được ghi rõ là giả định múi giờ.

### Hai cách preprocessing đang có

| Nội dung | Notebook/model TensorFlow ban đầu | Các bản Khoi v1/v2 |
|---|---|---|
| Trục thời gian | Giờ địa phương không có timezone | Chuyển về UTC; calendar tính theo giờ địa phương |
| DST mùa thu/mùa xuân | Gộp giờ trùng bằng trung bình, nội suy giờ thiếu | Audit 12 dòng giờ trùng không xác định được thứ tự; giữ slot thiếu, loại cửa sổ đi qua NaN |
| Scale | Fit MinMaxScaler trên 5 feature của train | Chỉ fit scaler Production trên train; sin/cos giữ nguyên |
| Chia dữ liệu | Theo thời gian 70/15/15; tạo sequence riêng trong mỗi split | Theo thời gian 70/15/15; cả 5 target ở cùng split, lịch sử được lấy từ split trước khi đã quan sát |
| Cửa sổ train / val / test | 36.276 / 7.752 / 7.752 theo độ dài split trong notebook | 36.156 / 7.746 / 7.746 trên CSV đã dùng |
| File để train | Ba CSV trong `Data/` | Model đọc CSV gốc và tự preprocessing; CLI còn xuất NPZ, scaler, metadata |

Không thay các CSV của pipeline ban đầu bằng CSV audit của Khoi: CSV audit có thể còn NaN và dùng quy ước feature/cửa sổ khác.

### Model và cấu hình

| Phiên bản | Kiến trúc chính | Max epochs / batch | Chọn checkpoint |
|---|---|---|---|
| `task2_model.py` | LSTM encoder 200 → RepeatVector(5) → LSTM decoder 200 → Attention → Dense 64 → Dense 1 | 100 / 32 | Early stopping theo val loss, patience 15; giảm LR patience 4 |
| `task2_khoiv1.py` | LSTM encoder 64 → RepeatVector(5) → decoder 64 khởi tạo từ encoder → Attention → Dense 1 | 20 / 128 | Early stopping patience 5, khôi phục trọng số tốt nhất |
| `task2_khoiv2.py` | Hai LSTM encoder 64, dropout 0,1 → decoder với lịch tương lai → Attention → Dense 32 → residual forecast | 40 / 128 | Lưu best model theo val loss; early stopping patience 8, giảm LR patience 3 |

V2 cộng phần thay đổi học được vào Production gần nhất và chặn dưới ở **0 theo đơn vị gốc**. Các model dùng MSE khi train. Validation dùng để chọn epoch; metric cuối được tính sau inverse scaling.

### Cách chạy

**Pipeline TensorFlow:** mở `task2_preprocessing.ipynb`, chọn kernel TensorFlow và Run All để tạo ba CSV; sau đó chạy:

```powershell
.\.venv_tf\Scripts\python.exe -u task2_model.py
```

**Pipeline Khoi:** không cần chạy notebook trước khi train:

```powershell
# Tùy chọn: xuất dữ liệu preprocessing để kiểm tra
.\.venv_task2\Scripts\python.exe preprocesstask2_khoi.py --timezone Europe/Paris --lookback 24 --horizon 5

# Chọn model cần chạy
.\.venv_task2\Scripts\python.exe -u task2_khoiv1.py
.\.venv_task2\Scripts\python.exe -u task2_khoiv2.py
```

Preprocessing xuất vào `outputs/preprocesstask2_khoi/`. V1 Python mặc định in metric; khối lưu cuối file đang nằm trong chuỗi ba dấu nháy kép. Xóa **hai dòng có chú thích `///`** để bật lưu vào `outputs/task2_khoiv1/`. V2 tự tạo mỗi lượt chạy tại `outputs/task2_khoiv2/YYYYMMDD_HHMMSS/`, gồm checkpoint `.keras`, scaler, configuration, log, dự báo/metric validation-test, baseline và biểu đồ.

### Kết quả đã lưu và cách đọc metric

Nguồn: [evaluation_results.json của Task 2 TensorFlow](outputs/task2/model_attention/evaluation_results.json).

| Split | R2 trong file (Pearson correlation²) | NSE | MAE | RMSE |
|---|---:|---:|---:|---:|
| Validation — All | 0,9106 | 0,9099 | 859,89 | 1.320,97 |
| Test — All | 0,8512 | 0,8482 | 1.029,74 | 1.583,49 |

[Training log](outputs/task2/model_attention/training_log.csv) có 39 epoch, val loss thấp nhất ở epoch 24 (đếm từ 1). File code ban đầu tính `R2 = corr(y, ŷ)²`; bản Khoi tính predictive `R² = 1 − SSE/SST`, bằng NSE với cùng cách tổng hợp. Do cách xử lý DST, tập cửa sổ và định nghĩa R² khác nhau, không dùng các bảng khác pipeline để kết luận trực tiếp model nào tốt hơn.

Checkpoint và bảng kết quả Khoi v1/v2 đã train nằm ở [fork — README Task 2](https://github.com/NguyenKhoi1003/Deep-Learning-Project-2/blob/main/README_task2_khoinguyen.md), trong các thư mục `outputs/task2*_khoinguyen/`. Các thư mục output của ba source mới trong repo gốc sẽ được tạo khi chạy; không gán kết quả `outputs/task2/model_attention/` cho hai model Khoi.

## 5. Task 3 — Nhận diện mã container

### Preprocessing ảnh và nhãn

[task3_preprocessing.ipynb](task3_preprocessing.ipynb) thực hiện:

1. Đọc ảnh localization và XML Pascal VOC; nối ảnh, nhãn, bounding box thành manifest.
2. Kiểm tra ảnh tồn tại, nhãn theo mẫu `4 chữ + 7 số`, bbox hợp lệ; loại record trùng.
3. Chia **danh sách mã container** theo tỷ lệ 70/15/15, seed 42. Mọi ảnh của cùng mã thuộc một split.
4. Crop bbox, xoay crop dọc 90° ngược chiều kim đồng hồ, resize giữ tỷ lệ, padding trắng thành RGB **64 × 512**.
5. Tạo vocabulary từ train, lưu PNG crop, manifest, bảng split và báo cáo.

Vocabulary đang lưu có **35 ký tự thực** và ID `0` dành cho blank, tổng **36 lớp**. Phần kiểm tra CTC trong notebook là một phần chuẩn bị dữ liệu; `task3_model.py` hiện dùng sparse categorical cross-entropy cho 11 vị trí cố định.

### Mô hình

```mermaid
flowchart LR
    A["RGB 64 × 512"] --> B["Rescaling + augmentation khi train"]
    B --> C["4 block CNN → feature map 4 × 64"]
    C --> D["Chuỗi 64 cột → Dense → BiLSTM encoder"]
    D --> E["RepeatVector 11 → LSTM decoder"]
    D --> F["Attention"]
    E --> F
    F --> G["Ghép decoder + context → softmax 11 vị trí"]
```

CNN dùng Conv2D, BatchNormalization, ReLU và pooling; có dropout và augmentation translation/rotation/contrast. Encoder BiLSTM có 128 units mỗi chiều; decoder có 256 units. Cấu hình train: Adam, tối đa **80 epoch**, batch **32**, early stopping patience **15**, giảm learning rate patience **6**, đều dựa trên validation loss.

Giải mã giới hạn ký tự theo vị trí: ba chữ đầu, ký tự thứ tư thuộc U/J/Z, phần còn lại là số. Nếu checksum chưa hợp lệ, code thử thay một vị trí bằng lựa chọn thứ hai/ba rồi chọn ứng viên hợp checksum có tích xác suất cao nhất. Nếu không tìm được ứng viên, code trả dự báo ban đầu; hậu xử lý không bảo đảm mọi mã trả về đều hợp checksum.

### Chạy lại

Chạy Run All `task3_preprocessing.ipynb` bằng môi trường TensorFlow/Jupyter để tạo dữ liệu từ ảnh gốc, rồi:

```powershell
.\.venv_tf\Scripts\python.exe -u task3_model.py
```

Model tải toàn bộ crop của từng split vào RAM. Nếu dùng crop đã có sẵn trong repo, kiểm tra `outputs/task3/processed_manifest.csv` và `character_vocabulary.json` đi cùng các ảnh. Mỗi lần chạy model ghi lại `outputs/task3/model_attention/`.

### Kết quả và phiên bản dữ liệu

Nguồn: [evaluation_results.json của model_attention](outputs/task3/model_attention/evaluation_results.json).

| Split của lượt đánh giá đã lưu | Số ảnh | Exact match toàn mã | Tỷ lệ vị trí ký tự sai (`CER` trong code) |
|---|---:|---:|---:|
| Validation | 731 | 89,47% | 2,76% |
| Test | 760 | 90,79% | 2,08% |

[Training log](outputs/task3/model_attention/training_log.csv) có 76 epoch; val loss thấp nhất ở epoch 61. Các metric trên được tính sau bước giải mã có ràng buộc/checksum. `CER` hiện là `1 − tỷ lệ ký tự đúng theo vị trí`, chưa phải Levenshtein CER tổng quát. Các trường MAE/RMSE/R2/NSE trong JSON được tính trên ID ký tự, phụ thuộc cách đánh số vocabulary; nên ưu tiên exact match và sai ký tự khi đọc chất lượng OCR.

Các artifact hiện không hoàn toàn đồng bộ về phiên bản dữ liệu:

| Nguồn | Tổng ảnh hợp lệ | Train / val / test |
|---|---:|---|
| Output và kết luận của notebook đang commit | 4.783 | 3.292 / 731 / 760 |
| [Manifest hiện tại](outputs/task3/processed_manifest.csv) và [báo cáo hiện tại](outputs/task3/reports/final_data_summary.csv) | 4.791 | 3.296 / 732 / 763 |
| JSON đánh giá `model_attention` | Không ghi số ảnh train | Validation 731 / test 760 |

Manifest hiện tại có **1.319 mã**: train 923, val 198, test 198; các tập mã không giao nhau. [crop_count_summary.csv](outputs/task3/reports/crop_count_summary.csv) ghi 4.791 crop và 0 lỗi xử lý; notebook cũ ghi 4.783 ảnh sau khi loại 68 nhãn sai và 8 bbox sai. Vì số mẫu khác nhau, chạy lại model với manifest hiện tại không phải tái lập chính xác tập đánh giá 731/760 ảnh của checkpoint đã lưu. Cần dùng đúng phiên bản manifest/vocabulary của lượt train khi đối chiếu kết quả.

Thư mục [model_v3](outputs/task3/model_v3/) lưu một lượt OCR trước đó, với coverage test khoảng 96,72% và 738/763 mẫu hợp lệ trong JSON. Repo hiện không có source model riêng tương ứng; không gộp hoặc xếp hạng trực tiếp kết quả này với `model_attention` đang đánh giá 760 ảnh.

## 6. Checkpoint, báo cáo và tái lập

| Artifact | Cách sử dụng |
|---|---|
| `outputs/task2/model_attention/best.weights.h5` | Trọng số Task 2 TensorFlow; dựng đúng kiến trúc rồi `load_weights()` |
| `outputs/task3/model_attention/best.weights.h5` | Trọng số OCR; cần đúng kiến trúc, kích thước input và vocabulary |
| `training_log.csv` | Theo dõi loss/metric train-val, xác định epoch tốt nhất |
| `evaluation_results.json` | Metric từng split; Task 2 còn có từng horizon và All |
| `outputs/task3/reports/` | Thống kê file, trạng thái XML, nhãn lỗi, crop và tổng hợp dữ liệu |
| `outputs/task2_khoiv2/<run>/best_model.keras` khi chạy V2 | Model Keras đầy đủ; tải cùng scaler và configuration của đúng lượt chạy |

File `.weights.h5` chỉ chứa trọng số; không dùng như một model đầy đủ với `load_model()`. Các file TensorFlow và v1 Python có lệnh train ở cấp module, nên import trực tiếp sẽ bắt đầu pipeline train. V2 có `build_model()` và khối `if __name__ == "__main__"` riêng.

Ba source Khoi đã được kiểm tra bằng bộ 10 regression tests từ workspace trước khi push; bộ test đó không được kèm trong repo gốc. Fork có test và các artifact để đối chiếu. Với hai model TensorFlow, cần bổ sung lockfile và phiên bản manifest tương ứng nếu muốn tái lập đúng các checkpoint lịch sử.

Các con số trong README được đọc từ source, notebook và báo cáo đã commit; việc cập nhật tài liệu không tạo một lượt train mới. Khi so sánh thí nghiệm, giữ cùng dữ liệu, split, scaler, cửa sổ đánh giá và cách tính metric; lưu checkpoint cùng cấu hình và vocabulary/scaler của lượt đó.
