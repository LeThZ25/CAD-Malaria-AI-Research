import sys
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='backslashreplace')
except Exception:
    pass
import matplotlib
matplotlib.use('Agg')
# ==============================================================================
# MODULE 1: THU THẬP DỮ LIỆU NIH, PHÂN TÍCH KHÁM PHÁ (EDA) & TIỀN XỬ LÝ
# Nhóm 04: Dương Lê Thưởng (Leader) & Nguyễn Thành Trung
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_datasets as tfds

# 1. Tải trực tiếp bộ dữ liệu NIH Malaria (27,558 ảnh)
print("⏳ [1/4] Đang tải bộ dữ liệu NIH Malaria từ TensorFlow Datasets...")
raw_ds, ds_info = tfds.load('malaria', split='train', with_info=True, as_supervised=True)
total_samples = ds_info.splits['train'].num_examples
class_names = ds_info.features['label'].names # 0: 'parasitized', 1: 'uninfected'
print(f"✅ Đã tải thành công {total_samples} ảnh! Nhãn lớp: {class_names}")

# 2. Khảo sát kích thước ảnh gốc & phân bố kênh màu RGB (trên 1,000 mẫu đại diện)
print("⏳ [2/4] Đang phân tích kích thước ảnh gốc và phổ màu RGB (EDA)...")
heights, widths = [], []
rgb_parasitized, rgb_uninfected = [], []
samples_p, samples_u = [], []

for img, label in tfds.as_numpy(raw_ds.take(1000)):
    h, w, _ = img.shape
    heights.append(h)
    widths.append(w)

    # Chuẩn hóa ảnh về 128x128 và [0, 1] để lấy mẫu và tính trung bình màu
    img_128 = tf.image.resize(img, (128, 128)).numpy() / 255.0
    mean_rgb = img_128.mean(axis=(0, 1))

    if label == 0: # Parasitized
        rgb_parasitized.append(mean_rgb)
        if len(samples_p) < 5: samples_p.append(img_128)
    else:          # Uninfected
        rgb_uninfected.append(mean_rgb)
        if len(samples_u) < 5: samples_u.append(img_128)

rgb_parasitized = np.array(rgb_parasitized)
rgb_uninfected = np.array(rgb_uninfected)

print(f"📊 Kích thước ảnh gốc: Chiều cao từ {min(heights)}px đến {max(heights)}px (TB: {np.mean(heights):.1f}px)")
print(f"📊 Kích thước ảnh gốc: Chiều rộng từ {min(widths)}px đến {max(widths)}px (TB: {np.mean(widths):.1f}px)")

# 3. Vẽ biểu đồ EDA (Phân bố kích thước & So sánh kênh màu RGB)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=150)

axes[0].scatter(widths, heights, alpha=0.35, color='royalblue', edgecolors='none')
axes[0].axvline(128, color='red', linestyle='--', label='Standardized CNN Size (128x128)')
axes[0].axhline(128, color='red', linestyle='--')
axes[0].set_title("Spatial Dimension Distribution of Raw Cell Images", fontweight='bold')
axes[0].set_xlabel("Width (pixels)")
axes[0].set_ylabel("Height (pixels)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

channels = ['Red Channel', 'Green Channel', 'Blue Channel']
x_pos = np.arange(len(channels))
axes[1].bar(x_pos - 0.18, rgb_parasitized.mean(axis=0), width=0.35, label='Parasitized (Infected)', color='crimson', alpha=0.85)
axes[1].bar(x_pos + 0.18, rgb_uninfected.mean(axis=0), width=0.35, label='Uninfected (Healthy)', color='seagreen', alpha=0.85)
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(channels)
axes[1].set_ylabel("Mean Normalized Intensity [0, 1]")
axes[1].set_title("Chromatic Intensity Comparison (Giemsa Stain Effect)", fontweight='bold')
axes[1].legend()
axes[1].grid(True, axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig("Fig1_EDA_Resolution_Color.png", bbox_inches='tight')
plt.show()

# 4. Hiển thị lưới ảnh sau khi đã Tiền xử lý (Resize 128x128 & Normalize [0, 1])
plt.figure(figsize=(12, 4.8), dpi=150)
for i in range(5):
    plt.subplot(2, 5, i + 1)
    plt.imshow(samples_p[i])
    plt.title(f"Parasitized #{i+1}\n(128x128 RGB)", fontsize=9, color='darkred', fontweight='bold')
    plt.axis('off')

    plt.subplot(2, 5, i + 6)
    plt.imshow(samples_u[i])
    plt.title(f"Uninfected #{i+1}\n(128x128 RGB)", fontsize=9, color='darkgreen', fontweight='bold')
    plt.axis('off')

plt.suptitle("Preprocessed Erythrocyte Patches (Resized 128x128, Pixel Normalized [0.0, 1.0])", fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig("Fig2_Preprocessed_Cells.png", bbox_inches='tight')
plt.show()