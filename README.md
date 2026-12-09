# 🔬 CAD-Malaria AI — Nhóm 04, Topic 05

Nghiên cứu phân loại tế bào máu trong bộ **NIH Malaria Dataset** với bốn phương pháp
HOG + k-NN, HOG + SVM, Custom 3-Block CNN và MobileNetV2. Ứng dụng Streamlit
trình diễn dự đoán trên ảnh và Grad-CAM. **Đây là nguyên mẫu học thuật,
chưa được kiểm định để sử dụng chẩn đoán lâm sàng.**

Nhóm 04 (ICTU) — Dương Lê Thưởng, Nguyễn Thành Trung. GVHD — TS. Ngô Hữu Huy.

## 1. Chạy demo trên Windows PowerShell

**Luồng làm việc của nhóm:** huấn luyện và quan sát từng epoch trong notebook
`CAD_Malaria.ipynb` trên **Google Colab (GPU)** (hoặc môi trường tương thích), tải checkpoint/kết quả về máy,
sau đó chạy **Streamlit trên VS Code/PowerShell** để tương tác với ảnh.
Không cần Anaconda. Nên dùng Python **3.11** cho môi trường `.venv`.

Mở PowerShell ở thư mục dự án, chạy một lần khi chưa có `.venv`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Các lần sau, **chỉ cần một lệnh** để khởi động giao diện:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Nếu máy có nhiều bản Python, tạo `.venv` bằng đường dẫn đến `python.exe`
3.11. `.venv` đã có thì bỏ qua bước tạo và cài lại. Có thể dừng Streamlit
bằng `Ctrl+C` trong PowerShell.

Giao diện mặc định dùng nền sáng, cấu hình tại `.streamlit/config.toml`.
Chọn **Ngôn ngữ / Language** ở đầu thanh bên để chuyển giữa tiếng Việt và
tiếng Anh; ảnh đang chọn và các bộ lọc được giữ nguyên. Tab **Phân tích ảnh**
cho phép so sánh hai mô hình và bật Grad-CAM khi cần. Tab **Kết quả thực nghiệm**
hiển thị chỉ số đã xác minh, cho phép tải bảng CSV và chọn biểu đồ để xem.
Chữ bên trong các biểu đồ PNG được giữ theo lần chạy thí nghiệm gốc.
Các icon SVG tự vẽ nằm trong `assets/icons/`; phần trình bày nằm trong `ui.py`.

### Tải ảnh chứa nhiều tế bào

Chọn **Tải ảnh lên → Ảnh nhiều tế bào**, sau đó tải ảnh. Mặc định mục tải lên
là **Ảnh đơn bào**, phân loại trực tiếp mà không chạy bước cắt ảnh. Hai chế độ
có ô tải ảnh riêng. Ở chế độ nhiều tế bào, ứng dụng tự tạo các vùng
gợi ý bằng tách màu, phát hiện vùng tròn và watershed; không cần huấn luyện lại.
Điều chỉnh đường kính tế bào (pixel trên ảnh gốc) và độ nhạy nếu các vùng bị
gộp hoặc cắt vụn. Với hai ảnh PA171747/PA172019, có thể bắt đầu ở khoảng 64 px.
Xem mã vùng trên ảnh, chọn **Xem kỹ vùng cắt**, bỏ chọn các vùng không phù hợp,
rồi bấm **Phân tích các vùng đã chọn**. Tối đa 200 vùng mỗi ảnh, suy luận theo
batch 32 với đúng preprocessing và ngưỡng của từng checkpoint. Kết quả gồm
khung màu theo từng mô hình, bảng điểm và CSV. Grad-CAM áp dụng cho vùng
đang xem khi bật tùy chọn tương ứng. Chế độ **Một tế bào đã cắt sẵn** vẫn dùng
cho ảnh NIH hoặc ảnh crop thủ công.

Đây là bộ tách vùng thử nghiệm: có thể bỏ sót, cắt thiếu, gộp tế bào hoặc lấy
nhầm bạch cầu/mảnh vụn. Cần xem lại vùng cắt trước khi phân loại. Số vùng dự
đoán nhiễm không phải tỷ lệ nhiễm toàn tiêu bản; chỉ số test NIH không đại diện
cho ảnh ngoài. Đổi ảnh, cấu hình tách, vùng chọn hoặc checkpoint sẽ làm kết
quả cũ hết hiệu lực và cần bấm phân tích lại.

## 2. Huấn luyện và cập nhật checkpoint từ Google Colab

> **Lưu ý cho thành viên nhóm:** Thư mục `artifacts/` (chứa mô hình `.keras`, kết quả đánh giá và biểu đồ sinh ra) được bỏ qua trong `.gitignore` và **không đẩy lên GitHub**. Để có đầy đủ `artifacts/` chạy ứng dụng, các thành viên cần tải lên và chạy file `CAD_Malaria.ipynb` trên **Google Colab (chọn GPU)** hoặc môi trường hỗ trợ TensorFlow/Keras tương đương.

1. Mở `CAD_Malaria.ipynb` trên Colab, chọn GPU và chạy các cell theo thứ tự.
   Notebook trực tiếp hiển thị quá trình huấn luyện Custom 3-Block CNN,
   MobileNetV2 hai giai đoạn, learning curves, confusion matrix và ROC/PR.
2. Cell cuối xuất và tải về `CAD_Malaria_Colab_Artifacts.zip`.
3. Giải nén ZIP **vào thư mục gốc dự án**, ghi đè các `artifacts/` và hình
   kết quả tương ứng. Ví dụ, khi ZIP nằm ngay thư mục dự án:

```powershell
Expand-Archive -LiteralPath .\CAD_Malaria_Colab_Artifacts.zip -DestinationPath . -Force
.\.venv\Scripts\python.exe research_report.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Checkpoint sử dụng cho demo là `artifacts/models/custom_cnn.keras` và
`artifacts/models/mobilenetv2.keras`, kèm metadata và các file dự đoán
trong `artifacts/evaluation/`. Notebook **Group_4_Original.ipynb** được giữ
làm tài liệu lịch sử. Có thể xóa bản ZIP **sau khi đã kiểm tra giải nén đầy đủ**
để tiết kiệm dung lượng. Mỗi lần có huấn luyện mới, tải ZIP mới từ Colab.

Quy trình bằng các script Python bên dưới dùng cho việc tái lập và kiểm tra
trong môi trường thích hợp có GPU. Nhóm vẫn có thể tiếp tục dùng notebook
Colab làm nơi huấn luyện chính.

## 3. Quy trình thí nghiệm có thể tái lập bằng script

```powershell
# Tải (nếu thiếu cache) và tạo split NIH 70/15/15 lần đầu, seed=42.
.\.venv\Scripts\python.exe prepare_data.py --download --check-hashes

# Kiểm tra manifest ở những lần chạy tiếp theo.
.\.venv\Scripts\python.exe prepare_data.py --check-hashes

# Có thể kiểm kê dataset TFRecord trên máy không cài TensorFlow.
.\.venv\Scripts\python.exe audit_cached_data.py

# Huấn luyện CNN và MobileNetV2, ba seed (có thể dùng --seeds 42 để chạy thử).
.\.venv\Scripts\python.exe train_models.py --model both --seeds 42 43 44

# Huấn luyện baseline HOG từ tối đa 6000 ảnh train và đánh giá cả 4 model.
.\.venv\Scripts\python.exe evaluate_models.py --train-hog

# Mở demo (khởi động sau khi đã có đầy đủ checkpoint).
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Các script có thể chạy độc lập như `python train_custom_cnn.py --seeds 42`
hoặc `python train_mobilenet_local.py --seeds 42`. Script
`module2_hog_baseline.py` dùng quy trình HOG mới, còn
`module3_deep_learning.py` sử dụng `train_models.py`.

**Không xóa / sửa `artifacts/split_manifest.json` sau khi huấn luyện.**
Để chủ động tái tạo split, chạy `python prepare_data.py --force` rồi
**huấn luyện và đánh giá lại toàn bộ**. Mã băm manifest được đưa vào
metadata của từng checkpoint, pipeline đánh giá sẽ từ chối checkpoint
không khớp split.

## 4. Dữ liệu, tính độc lập và giới hạn

- Nguồn là TensorFlow Datasets `malaria`. Dự kiến 27.558 ảnh.
  Quy ước nội bộ **0 = Uninfected**, **1 = Parasitized** (ngược nhãn TFDS).
- Chia có phân tầng, mục tiêu train 70%, validation 15%, test 15%, seed 42.
  Với 27.558 ảnh và không có ảnh trùng, số lượng mục tiêu là
  **19.290 / 4.133 / 4.135**. Nếu có nhóm ảnh trùng, thuật toán giữ
  nhóm trong một tập và ghi lại số lượng thực tế trong manifest.
- Manifest ghi index theo thứ tự shard TFRecord tăng dần, từng bản ghi liên
  tiếp, nhãn, SHA-256 của ảnh giải mã, TFDS version, seed,
  phân bố nhãn. `--check-hashes` kiểm tra lại toàn bộ dữ liệu trên đĩa.
  Mọi lần chạy bắt buộc đối chiếu version và số lượng ảnh. Khi huấn luyện,
  đầu đọc TensorFlow cũng dùng đúng thứ tự các shard/bản ghi này.
- `audit_cached_data.py` kiểm kê trực tiếp shard TFRecord đã tải, phân bố
  nhãn và nhóm ảnh trùng tuyệt đối bằng SHA-256 trên pixel RGB. Kết quả nằm
  trong `artifacts/dataset_cache_audit.json`. Công cụ đọc ảnh và kiểm tra
  khung dữ liệu, chưa xác thực CRC32C và chưa thay thế manifest TFDS.
- Chưa có ID bệnh nhân đã xác thực trong TFDS workflow này. Không thể
  tuyên bố đã chống rò rỉ theo bệnh nhân hoặc ảnh *gần* trùng bằng
  kiểm tra trùng SHA-256.
- HOG dùng ảnh grayscale 64×64, 9 hướng HOG, ô 8×8, block 2×2.
  Tập train HOG tối đa 6.000 mẫu *chọn từ tập train cố định*.
  **Test của cả bốn mô hình là một danh sách index giống hệt nhau.**
- Custom CNN xử lý RGB 128×128 chia 255. MobileNetV2 xử lý RGB
  128×128 chuẩn hóa về [-1,1]. Cả training, đánh giá và Streamlit
  dùng phép resize bilinear của TensorFlow.

## 5. Huấn luyện và chọn mô hình

Custom CNN có augmentation theo hướng lật/xoay, Batch Normalization,
dropout, ModelCheckpoint, ReduceLROnPlateau và EarlyStopping theo
validation loss. MobileNetV2 có hai giai đoạn: train classification head
với backbone đóng băng, rồi fine-tune ~30 lớp cuối với learning rate nhỏ,
Batch Normalization ở chế độ inference. Chọn checkpoint tốt nhất theo
**validation loss**, chọn ngưỡng xác suất theo **validation F1**.
Tập test chỉ dùng để tạo báo cáo sau lựa chọn. Mỗi seed được lưu riêng,
checkpoint cuối `artifacts/models/<model>.keras` được lựa chọn từ
các seed theo validation loss.

Không ghi đè checkpoint gốc trong root `custom_cnn_malaria.keras` và
`mobilenetv2_malaria.keras`. Hai file này được Streamlit hỗ trợ
trình diễn nếu chưa có checkpoint mới, với nhãn **chưa xác minh provenance**.
`artifacts/legacy_checkpoint_audit.json` là bản kiểm kê SHA-256 và
cấu trúc mô hình lưu trong ZIP, không phải kết quả xác nhận thực nghiệm.

## 6. Đánh giá và kết quả

`evaluate_models.py` đọc metadata kèm checkpoint và yêu cầu
manifest SHA-256 khớp. Mỗi mô hình xuất
`artifacts/evaluation/<model>_test_predictions.csv` gồm index ảnh,
nhãn thật, điểm sigmoid hoặc xác suất từ HOG, nhãn dự đoán và ngưỡng.
Điểm ROC, PR, Confusion Matrix và bảng số liệu được tính từ **các hàng thực**.

Trong `artifacts/evaluation/` sau khi chạy có các file
`summary.json`, `research_report.md`, `roc_curves.png`,
`precision_recall_curves.png`, `confusion_matrices.png`. Biểu đồ
`learning_curves.png` chỉ được tạo khi có file lịch sử train thực tế
tương ứng. Chỉ số gồm Accuracy, Precision, Recall, Specificity, F1,
ROC-AUC, PR-AUC, FP/FN, latency trung bình ảnh, kích thước mô hình
và bootstrap CI 95% với seed cố định. Thời gian HOG bao gồm bước trích
xuất đặc trưng và dự đoán, tính từ ảnh RGB đã giải mã. Thời gian của các
mô hình được đo trên phần cứng đang chạy thử nghiệm.

Nếu chưa huấn luyện đủ bốn mô hình, `summary.json` ghi
`complete: false` và tên checkpoint còn thiếu. **Không tự gán số cũ
vào báo cáo hoặc biểu đồ mới.**

Accuracy **91,90%** Custom CNN và **95,14%** MobileNetV2 là
**kết quả lịch sử** được báo cáo trong `Group_4.ipynb`, được tạo với
quy trình chia dữ liệu khác. Các hình `Fig4_Learning_Curves.png`,
`Fig5_Confusion_Matrices.png`, `Fig6_ROC_Curves.png` ở root cũng là
minh họa lịch sử. Chưa thể so sánh các số đó trực tiếp với pipeline mới.

Lần đánh giá được lưu trong `artifacts/evaluation/summary.json` hiện tại
ghi nhận **4.135 ảnh test** chung. Custom CNN đạt Accuracy **96,59%**,
Recall **95,74%**, F1 **96,56%**. MobileNetV2 đạt Accuracy **95,70%**,
Recall **95,60%**, F1 **95,69%**. Đây là kết quả của checkpoint cụ thể,
và sẽ thay đổi sau những lần huấn luyện mới. Đọc
`artifacts/evaluation/research_report.md` để xem đủ chỉ số, bootstrap CI,
đối chiếu lỗi của hai mô hình và các sample ID cần thảo luận.

## 7. Streamlit, Grad-CAM và kho ảnh mẫu

Giao diện hỗ trợ **toàn bộ 27.558 ảnh NIH** trong manifest, gồm
**19.290 train**, **4.133 validation**, **4.135 test** và sáu ảnh demo gốc.
Có bộ lọc theo tập dữ liệu, theo nhãn **Parasitized/Uninfected**,
tìm kiếm trên toàn bộ thư mục theo tên/mã ảnh NIH và phân trang 200 ảnh
để chọn ảnh nhanh. Mỗi ảnh NIH đi kèm
`samples/catalog.csv` ghi nhãn, index, split và SHA-256 pixel, đối chiếu với
`artifacts/split_manifest.json`. Ảnh test dùng cho minh họa kết quả đã đánh
giá. Ảnh validation đã tham gia chọn checkpoint và ngưỡng.
**Cả hai không phải bộ dữ liệu kiểm định độc lập mới.** Ảnh train đã dùng
để học trọng số nên cũng chỉ nên dùng để minh họa dự đoán. Bộ lọc các tình huống
hai mô hình dự đoán đúng/sai chỉ áp dụng cho ảnh **test**.

Ứng dụng vẫn nhận ảnh PNG/JPEG do người dùng tải lên (tối đa 12 MiB,
kích thước 16–4096 pixel). Có chế độ so sánh song song hai checkpoint.
Ứng dụng hiển thị điểm sigmoid, ngưỡng được chọn trên validation,
metadata checkpoint và chỉ số đã đánh giá tương ứng khi có.
Không cho tải file trọng số bất kỳ qua giao diện để ghi đè checkpoint.

Kho ảnh được xuất từ TFDS đã tải về, không cần tải NIH lần nữa nếu máy
có cache `tensorflow_datasets/malaria/1.0.0`. Để xác minh/xuất lại toàn
bộ ảnh test, validation hoặc bổ sung mẫu có chọn lọc, chạy:

```powershell
.\.venv\Scripts\python.exe export_samples.py --all
.\.venv\Scripts\python.exe export_samples.py --split validation --all
.\.venv\Scripts\python.exe export_samples.py --split train --all
.\.venv\Scripts\python.exe export_samples.py --per-class 500
```

Các lần xuất sẽ **cộng dồn danh mục** nếu ảnh và mã băm cũ còn khớp manifest.
Lệnh `--per-class 500` chỉ xác minh/xuất thêm 500 ảnh mỗi nhãn,
không bỏ metadata của ảnh trước. Có thể chọn `--split train --all` để xuất
thêm ảnh phục vụ minh họa. Ảnh train đã tham gia học trọng số nên không
thích hợp làm bằng chứng đánh giá khả năng khái quát hóa của mô hình.

Grad-CAM hỗ trợ CNN phẳng và backbone MobileNetV2 lồng nhau.
Vùng nóng thể hiện **mức ảnh hưởng đến dự đoán**, không xác nhận vị
trí ký sinh trùng. Điểm sigmoid chưa được hiệu chuẩn thành xác suất
lâm sàng. Các giới hạn này cần nêu rõ khi bảo vệ đề tài.

## 8. Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q tests
```

Kiểm thử độc lập kiểm tra manifest, chống trùng giữa split, tiền xử lý
ảnh không hợp lệ, provenance checkpoint, số liệu và plot từ CSV.
Các bài kiểm thử TensorFlow được bỏ qua nếu môi trường chưa cài TensorFlow.
Để nghiệm thu đầy đủ, cần cài TensorFlow, kiểm tra split và kết quả
đánh giá rồi thử Grad-CAM trên checkpoint Colab của cả hai mô hình.

## 9. Tệp chính

| Thành phần | Ý nghĩa |
| --- | --- |
| `Group_4.ipynb` | Notebook chính huấn luyện và đánh giá trên Google Colab |
| `Group_4_Original.ipynb` | Bản notebook lịch sử của nhóm |
| `prepare_data.py`, `data_loader.py` | Chuẩn bị và kiểm tra split |
| `audit_cached_data.py` | Kiểm kê cache dataset không cần TensorFlow |
| `train_models.py`, `custom_cnn_model.py` | Huấn luyện DL |
| `evaluate_models.py`, `evaluation_metrics.py` | HOG và thống nhất đánh giá |
| `model_registry.py`, `inference.py` | Provenance, tiền xử lý và suy luận |
| `module4_visualization.py`, `research_report.py` | Biểu đồ và báo cáo từ CSV |
| `app.py`, `explainability_gradcam.py` | Web demo và XAI |
| `export_samples.py`, `samples/catalog.csv` | Xuất ảnh NIH kèm nhãn và provenance |
| `samples/`, `artifacts/` | Ảnh mẫu và kết quả được sinh |

## 10. Hướng nghiên cứu tiếp

Sau khi kiểm định toàn bộ test chung, nhóm có thể đánh giá độ bền theo
độ phân giải, loại máy kính hiển vi và chuẩn nhuộm, cải thiện **Custom
3-Block CNN và MobileNetV2** qua thí nghiệm validation, so sánh giải thích
Grad-CAM với chú thích chuyên gia và mở rộng demo
cho nhiều ảnh. Việc triển khai thực tế cần bộ dữ liệu đa cơ sở, chia
theo bệnh nhân và quy trình kiểm định lâm sàng riêng.
