# Bộ mô hình Landmark SVM (ASL 36 lớp `0–9, A–Z`) — Diệp

Bộ mô hình nhận diện ngôn ngữ ký hiệu ASL tĩnh (36 lớp `0–9, A–Z`, tách chuyên biệt `A–Z` 26 lớp và `0–9` 10 lớp) sử dụng **MediaPipe 21 Hand Landmarks (86 đặc trưng hình học `mediapipe_21_xy_geom_v2`)** kết hợp bộ phân loại **SVM (`StandardScaler + SVC(kernel='rbf')`)** — giữ nguyên lõi thuật toán SVM, không dùng `RandomForestClassifier`.

---

## 1. Cấu trúc thư mục

| Đường dẫn | Vai trò | Số lớp | Đặc trưng |
| :--- | :--- | :---: | :--- |
| `landmark/svm_landmark_asl_v2.joblib` | Landmark SVM tổng quát (`all_36`) | `36` (`0–9, A–Z`) | `86D` (`mediapipe_21_xy_geom_v2`) |
| `landmark/svm_landmark_asl_v2_metadata.json` | Metadata & siêu tham số `all_36` | `36` | `SVC(rbf, C=1.0, gamma=0.005)` |
| `landmark/svm_landmark_az_v3.joblib` | Landmark SVM chuyên biệt Chữ cái (`letters_az`) | `26` (`A–Z`) | `86D` (`mediapipe_21_xy_geom_v2`) |
| `landmark/svm_landmark_az_v3_metadata.json` | Metadata & siêu tham số `letters_az` | `26` | `SVC(rbf, C=10.0, gamma=0.005)` |
| `landmark/svm_landmark_09_v3.joblib` | Landmark SVM chuyên biệt Chữ số (`digits_09`) | `10` (`0–9`) | `86D` (`mediapipe_21_xy_geom_v2`) |
| `landmark/svm_landmark_09_v3_metadata.json` | Metadata & siêu tham số `digits_09` | `10` | `SVC(rbf, C=10.0, gamma=0.01)` |
| `baseline/svm_final_c0_01.joblib` | Mốc đối chiếu HOG Baseline (`LinearSVC, C=0.01`) | `36` (`0–9, A–Z`) | `1764D` HOG `64×64` grayscale |
| `features.py` | Hàm chuẩn hóa độc lập `normalize_hand_landmarks_geom_v2` | — | `21 (x, y) + (W, H) → 86 float32` |
| `predict.py` | Wrapper suy luận độc lập (`LandmarkV2SignPredictor`, `LandmarkV2ScopeRegistry`) | `36 / 26 / 10` | Khớp bit-for-bit với `experiment/svm` |
| `requirements.txt` | Thư viện tối thiểu để nạp & suy luận (`numpy`, `scikit-learn`, `joblib`) | — | — |

---

## 2. Kiến trúc & Nguồn dữ liệu

- **Nguồn dữ liệu huấn luyện:** **ASL-HG** (`DOI: 10.17632/j4y5w2c8w9.1`, `36.000` ảnh = `36` lớp × `1.000` ảnh/lớp; MediaPipe phát hiện được `34.477` ảnh = `95.77%`).
- **Chia tập chống rò rỉ (`connected_component_prefix_group_split`):**
  - Gộp cặp trùng SHA-256 liên nhóm `{P5, P6}` vào `train`, tách hoàn toàn theo nhóm người ký hiệu:
    - `train`: `P1, P3, P4, P5, P6, P9` (`21.600` ảnh; `20.803` ảnh phát hiện tay)
    - `validation`: `P8, P10` (`7.200` ảnh; `6.932` ảnh phát hiện tay)
    - `test`: `P2, P7` (`7.200` ảnh; `6.742` ảnh phát hiện tay)
  - Kiểm toán rò rỉ sau chia lại: **`0`** trùng `prefix-group`, **`0`** trùng byte SHA-256 giữa `train / validation / test`.
  - Tăng cường lật ngang (`horizontal flip`) **chỉ áp dụng trên `train`** để khắc phục lệch tay phải/trái (`99.68%` tay phải trên dữ liệu gốc).
- **Pipeline suy luận (`mediapipe_21_xy_geom_v2`, 86 chiều):**
  1. Nhân tọa độ chuẩn hóa MediaPipe `(x_i, y_i)` với `(image_width, image_height)` để giữ đúng tỷ lệ khung hình, dời gốc về cổ tay (landmark `0`), chia cho bán kính cực đại từ cổ tay (`42` tọa độ).
  2. Bổ sung `44` đặc trưng hình học bất biến tịnh tiến/tỷ lệ/xoay phẳng/lật ngang: `10` khoảng cách cặp đầu ngón, `5` khoảng cách đầu ngón–cổ tay, `5` khoảng cách đầu ngón–khớp MCP, `5` khoảng cách đầu ngón cái–khớp ngón, `15` cosin góc gập khớp ngón, `4` cosin góc xòe giữa các ngón kề nhau.
  3. Phân loại bằng `Pipeline([('scaler', StandardScaler()), ('clf', SVC(kernel='rbf', decision_function_shape='ovr'))])`.
- *Lưu ý:* tệp MediaPipe `hand_landmarker.task` dùng chung của nhóm đã có sẵn tại `models/hand_landmarker.task` trên `main` nên không sao chép trùng trong `models/Diep/`.

---

## 3. Kết quả thực nghiệm đã kiểm chứng

Toàn bộ số liệu dưới đây trích nguyên văn từ các báo cáo thực nghiệm trên nhánh `experiment/svm` (`LANDMARK_SVM_SUMMARY_REPORT.md` và `webcam_eval_36_report.json`).

### 3.1. Tập `asl_processed` tách nhóm chống rò rỉ (`0` rò rỉ)

| Mô hình / Phạm vi | Cấu hình (`86D + flip train`) | Validation (`P8, P10`) Cond Acc / Macro-F1 / E2E | Test (`P2, P7`) Cond Acc / Macro-F1 / E2E | Suy luận (ms/mẫu) |
| :--- | :--- | :---: | :---: | :---: |
| **`all_36`** (`svm_landmark_asl_v2.joblib`, 36 lớp) | `SVC(rbf, C=1.0, gamma=0.005)` | `88.21%` / `0.8715` / `84.93%` | `83.48%` / `0.8205` / `78.17%` | `6.97` |
| **`letters_az`** (`svm_landmark_az_v3.joblib`, 26 lớp) | `SVC(rbf, C=10.0, gamma=0.005)` | `91.38%` / `0.8993` / `88.85%` | `87.88%` / `0.8813` / `82.79%` | `1.16` |
| **`digits_09`** (`svm_landmark_09_v3.joblib`, 10 lớp) | `SVC(rbf, C=10.0, gamma=0.01)` | `99.41%` / `0.9899` / `93.25%` | `99.84%` / `0.9974` / `92.00%` | `0.12` |

- `Test Mirrored Cond Acc` của `all_36` trên `P2, P7` đạt `83.48%` (cân bằng hai tay).
- Tách phạm vi `letters_az` & `digits_09` loại bỏ `404` lỗi lọt ngoài tập con ở `A–Z` (riêng `V → 2`: `101` → `0`) và `57` lỗi ở `0–9` trên `test (P2, P7)`.

### 3.2. Tập kiểm thử webcam thật độc lập đủ 36 lớp (`77` mẫu đã xác nhận nhãn)

Tập kiểm thử phủ đủ `36/36` lớp (`2–4` mẫu/lớp, tỷ lệ phát hiện MediaPipe `76/77` = `98.70%`):

| Phạm vi đánh giá | Mẫu (`det/total`) | HOG Cách 3B (`svm_final_c0_01.joblib`) E2E / Cond / Macro-F1 | Landmark `all_36` E2E / Cond / Macro-F1 | Landmark chuyên biệt `A–Z` / `0–9` E2E / Cond / Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Tổng 36 lớp (`0–9, A–Z`)** | `76 / 77` (`98.70%`) | `32.47%` / `32.89%` / `0.2954` | `61.04%` / `61.84%` / `0.5827` | **`63.64%` / `64.47%` / `0.5958`** |
| **Chữ cái `A–Z` (26 lớp)** | `52 / 52` (`100.00%`) | `30.77%` / `30.77%` / `0.2876` | `61.54%` / `61.54%` / `0.6231` | **`63.46%` / `63.46%` / `0.5987`** |
| **Chữ số `0–9` (10 lớp)** | `24 / 25` (`96.00%`) | `36.00%` / `37.50%` / `0.4105` | `60.00%` / `62.50%` / `0.5690` | **`64.00%` / `66.67%` / `0.5882`** |

---

## 4. Giới hạn đã ghi nhận

1. **Quy mô người chụp webcam:** tập đánh giá webcam độc lập 36 lớp (`77` mẫu) hiện mới thu từ **`1` người chụp (`P01 / S01`)** (gồm `1` mẫu chạm mép và `4` cặp gần trùng `MAE ≤ 8`), chưa đủ để khẳng định độ tổng quát nhiều người.
2. **Hai ký hiệu động `J` và `Z`:** mô hình phân loại 1 khung hình tĩnh nên không bắt được quỹ đạo chuyển động của `J` (nhầm với `I` ở `2/2` mẫu webcam) và `Z` (`0/2` mẫu webcam); cần bổ sung bộ đệm chuỗi khung hình nếu triển khai nhận diện ký hiệu động.
3. **Domain shift góc bàn tay 3D:** vẫn có khoảng cách giữa `test (P2, P7)` và webcam thật ở các lớp hình học gần nhau (`6, 7, 8, G, M, N, S, X`), nơi thiếu thông tin chiều sâu `z` hoặc biến thiên góc cổ tay ngoài tập huấn luyện.

---

## 5. Cách nạp & suy luận nhanh (tương thích `backend/app/main.py`)

Có thể nạp trực tiếp `predict.py` bằng `importlib.util.spec_from_file_location` mà không cần sửa `sys.path`:

```python
import importlib.util
from pathlib import Path

pred_file = Path("models/Diep/predict.py")
spec = importlib.util.spec_from_file_location("diep_predict", pred_file)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

registry = mod.LandmarkV2ScopeRegistry()
predictor = registry.get_predictor("letters_az")  # "all_36" | "letters_az" | "digits_09"

# landmarks: list 21 dict {"x": float, "y": float} từ MediaPipe (toạ độ chuẩn hoá theo ảnh)
result = predictor.predict_from_landmarks(
    landmarks,
    image_width=640,
    image_height=480,
    top_k=3,
)
print(result["label"], result["confidence"], result["top_k"])
```
