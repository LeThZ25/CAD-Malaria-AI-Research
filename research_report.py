"""Derive a research-results Markdown report from audited prediction files."""

from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from config import EVALUATION
from module4_visualization import verified_predictions


def paired_deep_learning_errors(predictions):
    """Summarize paired CNN/MobileNetV2 errors on the identical test images."""
    if not {"custom_cnn", "mobilenetv2"}.issubset(predictions):
        return None
    cnn = predictions["custom_cnn"]
    mobile = predictions["mobilenetv2"]
    if cnn["ids"] != mobile["ids"] or not np.array_equal(cnn["truth"], mobile["truth"]):
        raise ValueError("CNN and MobileNetV2 must share the same test images")

    truth = cnn["truth"]
    cnn_right = cnn["predicted"] == truth
    mobile_right = mobile["predicted"] == truth
    neither_right = ~cnn_right & ~mobile_right
    sample_ids = np.asarray(cnn["ids"])
    cnn_only = int(np.count_nonzero(cnn_right & ~mobile_right))
    mobile_only = int(np.count_nonzero(~cnn_right & mobile_right))
    discordant = cnn_only + mobile_only
    return {
        "both_correct": int(np.count_nonzero(cnn_right & mobile_right)),
        "cnn_only_correct": cnn_only,
        "mobilenet_only_correct": mobile_only,
        "both_wrong": int(np.count_nonzero(neither_right)),
        "shared_false_negative": int(np.count_nonzero(neither_right & (truth == 1))),
        "shared_false_positive": int(np.count_nonzero(neither_right & (truth == 0))),
        "example_shared_fn_ids": sample_ids[neither_right & (truth == 1)][:12].tolist(),
        "mcnemar_exact_p": float(binomtest(cnn_only, discordant, .5).pvalue)
        if discordant else 1.0,
    }


def write_report(directory=EVALUATION):
    directory = Path(directory)
    summary, predictions = verified_predictions(directory)
    lines = [
        "# CAD-Malaria — Báo cáo thực nghiệm tái lập",
        "",
        "## Phương pháp",
        "",
        "Dữ liệu NIH Malaria từ TensorFlow Datasets, nhãn 0 = Uninfected, "
        f"1 = Parasitized. Manifest cố định với seed {summary.get('seed', 'không rõ')}, chia phân tầng "
        "train/validation/test theo tỷ lệ mục tiêu 70/15/15 và gom ảnh trùng "
        "theo SHA-256 để hạn chế rò rỉ ảnh giống hệt.",
        "",
        f"Phiên bản TFDS — {summary['dataset_version']}. "
        f"SHA-256 manifest — `{summary['manifest_digest']}`. "
        f"Số mẫu test chung — {summary['test_count']}.",
        "",
        "Các checkpoint được chọn bằng validation loss và ngưỡng xác suất "
        "được chọn bằng validation F1. Test chỉ được sử dụng khi báo cáo cuối. "
        "Các chỉ số dưới đây tính từ từng bản ghi dự đoán test và kiểm tra lại "
        "trước khi vẽ biểu đồ.",
        "",
        "## Kết quả trên test chung",
        "",
        "| Model | N | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC | FP | FN | ms/ảnh | MB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, info in summary["models"].items():
        m = info["metrics"]
        def fmt(key):
            return f"{m[key]:.4f}" if m[key] is not None else "N/A"
        lines.append(
            f"| {name} | {m['n']} | {fmt('accuracy')} | {fmt('precision')} | "
            f"{fmt('recall')} | {fmt('specificity')} | {fmt('f1')} | "
            f"{fmt('roc_auc')} | {fmt('pr_auc')} | {m['fp']} | {m['fn']} | "
            f"{info['latency_ms_per_image']:.2f} | "
            f"{info['model_size_bytes'] / 1024**2:.2f} |"
        )
    lines += ["", "## Khoảng tin cậy bootstrap 95%", "",
              f"{summary.get('bootstrap_draws', 'Không rõ số')} lần lấy mẫu lại "
              "(percentile, seed cố định).", ""]
    for name, info in summary["models"].items():
        intervals = info["bootstrap_95_ci"]
        lines.append(
            f"- {name} — " + ", ".join(
                f"{key} [{bounds[0]:.4f}, {bounds[1]:.4f}]"
                for key, bounds in intervals.items() if bounds is not None
            )
        )
    paired = paired_deep_learning_errors(predictions)
    if paired is not None:
        lines += [
            "", "## So sánh lỗi theo từng ảnh giữa hai mô hình Deep Learning", "",
            "Hai checkpoint Custom CNN và MobileNetV2 được đối chiếu theo đúng "
            "sample_id của cùng tập test, với ngưỡng đã chọn trên validation.",
            "",
            "| Kết quả trên từng ảnh | Số ảnh |",
            "| --- | ---: |",
            f"| Cả hai dự đoán đúng | {paired['both_correct']} |",
            f"| Chỉ Custom CNN đúng | {paired['cnn_only_correct']} |",
            f"| Chỉ MobileNetV2 đúng | {paired['mobilenet_only_correct']} |",
            f"| Cả hai dự đoán sai | {paired['both_wrong']} |",
            "",
            f"Hai mô hình cùng bỏ sót {paired['shared_false_negative']} ảnh nhiễm (FN), "
            f"và cùng báo nhầm {paired['shared_false_positive']} ảnh không nhiễm (FP).",
            f"McNemar exact hai phía trên số lần bất đồng đúng/sai: "
            f"p = {paired['mcnemar_exact_p']:.4g}. "
            "Đây là phép so sánh ghép cặp trên tập test đã ghi nhận, "
            "không thay thế đánh giá đa seed hoặc dữ liệu ngoài nguồn.",
            "",
            "Một số sample_id thuộc nhóm cả hai cùng bỏ sót (tối đa 12): "
            + ", ".join(map(str, paired["example_shared_fn_ids"])) + ".",
            "",
            "Phân tích lỗi test phục vụ giải thích kết quả. Mọi lựa chọn về "
            "ngưỡng, checkpoint hoặc siêu tham số cho lần huấn luyện tiếp theo "
            "phải được thực hiện bằng validation để tránh điều chỉnh theo test.",
        ]
    lines += [
        "", "## Phân tích sai số và giới hạn", "",
        "FP là ảnh Uninfected được dự đoán Parasitized. FN là ảnh Parasitized "
        "được dự đoán Uninfected. Xem các hàng tương ứng trong các file "
        "`*_test_predictions.csv` để đối chiếu chỉ số ảnh TFDS.",
        "",
        "TFDS malaria không cung cấp ID bệnh nhân có thể xác minh trong workflow "
        "này. Việc chia theo bệnh nhân, mức độ khái quát hóa giữa bệnh viện, "
        "thiết bị và đợt nhuộm chưa được kiểm định. Kiểm tra ảnh trùng theo hash "
        "chỉ phát hiện trùng nội dung byte sau giải mã, chưa phát hiện ảnh gần "
        "trùng hoặc các mẫu từ cùng người bệnh.",
        "",
        "Grad-CAM phản ánh mức ảnh hưởng đến dự đoán của mô hình, chưa xác nhận "
        "vị trí ký sinh trùng. Điểm sigmoid chưa được hiệu chuẩn xác suất "
        "theo quần thể sử dụng. Đây là demo học thuật, chưa được kiểm định lâm sàng.",
        "",
        "## Nguồn và mốc lịch sử", "",
        "Group_4.ipynb ghi nhận accuracy 91,90% của Custom CNN và 95,14% "
        "của MobileNetV2 trong thực nghiệm cũ. Các số này chưa được xác minh "
        "trên manifest hiện tại và không được nhập vào bảng kết quả phía trên.",
        "",
    ]
    if summary["pending"]:
        lines += ["## Hạng mục đánh giá còn thiếu", "",
                  "Chưa có checkpoint hợp lệ trên split mới cho " +
                  ", ".join(summary["pending"]) + ".", ""]
    path = directory / "research_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    print(write_report())
