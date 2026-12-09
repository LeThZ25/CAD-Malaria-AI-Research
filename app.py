"""Bilingual CAD-Malaria research workspace on Streamlit."""

import csv
import json
import random
from time import perf_counter

import streamlit as st

from config import EVALUATION, IMAGE_MAX_BYTES, MANIFEST, MODELS, ROOT
from data_loader import load_manifest
from explainability_gradcam import make_gradcam_heatmap, overlay_gradcam
from inference import load_keras_model, predict_probability, preprocess_rgb, read_image
from model_registry import discover_model, sha256_file, verify_checkpoint
from module4_visualization import verified_predictions
from ui import ASSETS, empty_state, hero, prediction_card, section, styles, text as T

SAMPLE_PAGE_SIZE = 200
FRIENDLY = {"custom_cnn": "Custom 3-Block CNN", "mobilenetv2": "MobileNetV2",
            "hog_knn": "HOG + k-NN", "hog_svm": "HOG + SVM"}
st.set_page_config(page_title="CAD-Malaria AI · ICTU", page_icon=str(ASSETS / "cell.svg"),
                   layout="wide")
st.sidebar.selectbox("Ngôn ngữ / Language", ("vi", "en"),
                     format_func=lambda code: {"vi": "Tiếng Việt", "en": "English"}[code],
                     key="language")
styles()
hero()
st.caption(T("Không gian nghiên cứu ảnh tế bào · Phân tích, so sánh và giải thích dự đoán",
             "Cell image research workspace · Analyze, compare and explain predictions"))
st.info(T("Bản demo phục vụ nghiên cứu. Dự đoán chưa được kiểm định để chẩn đoán hoặc quyết định điều trị.",
          "Research demonstration. Predictions have not been validated for diagnosis or treatment decisions."))


@st.cache_resource(show_spinner=False)
def cached_model(filename, checksum):
    return load_keras_model(filename)


def evaluation_fingerprint():
    """Invalidate the verified UI cache when Colab artifacts are replaced."""
    relevant = [MANIFEST, EVALUATION / "summary.json"]
    relevant += sorted(EVALUATION.glob("*_test_predictions.csv"))
    if MODELS.is_dir():
        relevant += sorted(path for path in MODELS.iterdir()
                           if path.is_file() and path.suffix in (".json", ".keras", ".joblib"))
    return tuple((str(path), path.stat().st_size, path.stat().st_mtime_ns)
                 for path in relevant if path.is_file())


@st.cache_data(show_spinner=False)
def audited_evaluation(fingerprint):
    summary_file = EVALUATION / "summary.json"
    if not summary_file.exists():
        return None, {}, None
    try:
        manifest = load_manifest()
        summary, data = verified_predictions(EVALUATION, manifest=manifest,
                                             check_checkpoints=True)
        return summary, data, None
    except (OSError, ValueError, KeyError, TypeError) as error:
        return None, {}, str(error)


verified_summary, verified_data, evaluation_error = audited_evaluation(evaluation_fingerprint())


def verified_metrics(name, checksum, metadata):
    if metadata is None or verified_summary is None:
        return None
    summary = verified_summary
    row = summary.get("models", {}).get(name)
    if (row is None
            or summary.get("manifest_digest") != metadata.get("manifest_digest")
            or row.get("checkpoint_sha256") != checksum):
        return None
    return row


def results_csv(rows):
    from io import StringIO
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")


def show_model(name, image, explain=False):
    path, legacy = discover_model(name)
    friendly = FRIENDLY[name]
    st.subheader(friendly)
    if path is None:
        st.warning(T(f"Thiếu checkpoint cho {friendly}. Xem README để huấn luyện.",
                     f"Checkpoint missing for {friendly}. See README for training instructions."))
        return
    try:
        checksum = sha256_file(path)
        manifest = load_manifest() if MANIFEST.exists() and not legacy else None
        metadata = None if legacy else verify_checkpoint(path, manifest)
        if metadata is not None and metadata["name"] != name:
            raise ValueError("Checkpoint metadata does not match the selected model")
        with st.spinner(T("Đang phân tích ảnh…", "Analyzing image…")):
            model = cached_model(str(path), checksum)
            batch, view = preprocess_rgb(image, name)
            start = perf_counter()
            score = float(predict_probability(model, batch)[0])
            elapsed = (perf_counter() - start) * 1000
        cutoff = float(metadata["threshold"]) if metadata else .5
        if legacy:
            st.warning(T("Checkpoint lịch sử chưa xác minh dữ liệu train/test. Ngưỡng 0,50 là mặc định demo.",
                         "Historical checkpoint with unverified training/test provenance. 0.50 is a demo threshold."))
        prediction_card(score >= cutoff, score)
        st.progress(score, text=T("Điểm sigmoid cho lớp nhiễm", "Sigmoid score for the parasitized class"))
        st.caption(T(f"Ngưỡng validation: {cutoff:.4f} · Suy luận: {elapsed:.1f} ms",
                     f"Validation threshold: {cutoff:.4f} · Inference: {elapsed:.1f} ms"))
        st.caption(T("Điểm sigmoid chưa được hiệu chuẩn thành xác suất lâm sàng.",
                     "The sigmoid score is not calibrated as a clinical probability."))
        metrics = verified_metrics(name, checksum, metadata)
        if metrics:
            m = metrics["metrics"]
            st.caption(T(f"Đã xác minh trên {m['n']:,} ảnh test", f"Verified on {m['n']:,} test images"))
            a, b = st.columns(2)
            a.metric(T("Độ nhạy (Recall)", "Recall"), f"{m['recall']:.2%}")
            b.metric("F1", f"{m['f1']:.2%}")
        else:
            st.caption(T("Chưa có đánh giá đã xác minh cho checkpoint này.",
                         "No verified evaluation is available for this checkpoint."))
        with st.expander(T("Nguồn gốc mô hình", "Model provenance")):
            st.caption(f"SHA-256: {checksum}")
            st.caption(T("Ngưỡng được chọn từ validation." if metadata else "Ngưỡng mặc định demo.",
                         "Threshold selected on validation." if metadata else "Default demo threshold."))
        if explain:
            with st.expander(T("Grad-CAM · Vùng ảnh ảnh hưởng", "Grad-CAM · Image attribution"), expanded=True):
                try:
                    with st.spinner(T("Đang tạo Grad-CAM…", "Generating Grad-CAM…")):
                        heatmap = make_gradcam_heatmap(batch, model, pred_index=int(score >= cutoff))
                        overlay, colored = overlay_gradcam(view, heatmap)
                    first, second = st.columns(2)
                    first.image(colored, caption=T("Bản đồ ảnh hưởng", "Attribution map"), width="stretch")
                    second.image(overlay, caption=T("Chồng ảnh gốc", "Overlay on original"), width="stretch")
                    st.caption(T("Vùng sáng góp phần vào dự đoán; chưa xác nhận vị trí ký sinh trùng.",
                                 "Highlighted regions contribute to the prediction; they do not confirm parasite locations."))
                except Exception as error:
                    st.warning(T("Grad-CAM chưa khả dụng cho checkpoint này.", "Grad-CAM is unavailable for this checkpoint."))
                    st.code(str(error))
    except ModuleNotFoundError as error:
        st.warning(T("Thiếu thư viện chạy mô hình. Cài đặt theo README.",
                     "A model dependency is missing. Follow the README setup instructions."))
        st.code(str(error))
    except Exception as error:
        st.error(T(f"Không thể phân tích với {friendly}.", f"Analysis failed for {friendly}."))
        with st.expander(T("Chi tiết kỹ thuật", "Technical details")):
            st.code(str(error))


with st.sidebar:
    section("model", T("Cấu hình phân tích", "Analysis settings"))
    choice = st.selectbox(T("Mô hình AI", "AI model"), ("both", "custom_cnn", "mobilenetv2"),
                          format_func={"both": T("So sánh cả hai", "Compare both"), **FRIENDLY}.get,
                          key="model_choice")
    explain = st.toggle(T("Hiển thị Grad-CAM", "Show Grad-CAM"), key="show_gradcam",
                        help=T("Tạo bản đồ giải thích khi bạn cần; có thể mất thêm thời gian.",
                               "Generate attribution maps when needed; this may take extra time."))
    st.divider()
    section("cell", T("Chọn ảnh tế bào", "Choose a cell image"))
    source = st.radio(T("Nguồn ảnh", "Image source"), ("samples", "upload"),
                      format_func={"samples": T("Ảnh mẫu", "Samples"),
                                   "upload": T("Tải ảnh lên", "Upload")}.get,
                      horizontal=True, key="image_source")
selected = None
upload_mode = 'single'
caption = ""
sample_details = None
if source == "samples":
    catalog_file = ROOT / "samples" / "catalog.csv"
    catalog = {}
    if catalog_file.is_file():
        with catalog_file.open(encoding="utf-8", newline="") as handle:
            catalog = {record["filename"]: record for record in csv.DictReader(handle)}
    samples = sorted((ROOT / "samples").glob("*.png"))
    if samples:
        split_filter = st.sidebar.selectbox(T("Tập dữ liệu", "Dataset split"),
            ("all", "test", "validation", "train"), key="split_filter",
            format_func={"all": T("Tất cả", "All"), "test": T("Kiểm thử (test)", "Test"),
                                   "validation": T("Xác thực (validation)", "Validation"),
                                   "train": T("Huấn luyện (train)", "Train")}.get)
        if split_filter != "all":
            samples = [path for path in samples if catalog.get(path.name, {}).get("split") == split_filter]
        category = st.sidebar.selectbox(T("Nhãn bộ dữ liệu", "Dataset label"),
            ("all", "Parasitized", "Uninfected"), key="category_filter",
            format_func={"all": T("Tất cả", "All"),
                                   "Parasitized": T("Nhiễm ký sinh trùng", "Parasitized"),
                                   "Uninfected": T("Không nhiễm", "Uninfected")}.get)
        if category != "all":
            samples = [path for path in samples
                       if catalog.get(path.name, {}).get("label", "").lower() == category.lower()
                       or path.name.lower().startswith(category.lower() + "_sample_")]
        if {"custom_cnn", "mobilenetv2"}.issubset(verified_data):
            outcome_labels = {
                "all": T("Tất cả", "All"), "both_right": T("Cả hai đúng", "Both correct"),
                "both_wrong": T("Cả hai sai", "Both incorrect"),
                "cnn_right": T("Chỉ Custom CNN đúng", "Only Custom CNN correct"),
                "mobile_right": T("Chỉ MobileNetV2 đúng", "Only MobileNetV2 correct"),
                "both_fn": T("Cả hai bỏ sót ảnh nhiễm", "Both miss a parasitized cell")}
            outcomes = st.sidebar.selectbox(T("Tình huống trên tập test", "Test prediction outcome"),
                tuple(outcome_labels), format_func=outcome_labels.get, key="outcome_filter")
            if outcomes != "all":
                cnn, mobile = verified_data["custom_cnn"], verified_data["mobilenetv2"]
                chosen_ids = set()
                for sample_id, truth, cnn_pred, mobile_pred in zip(
                        cnn["ids"], cnn["truth"], cnn["predicted"], mobile["predicted"]):
                    cnn_right, mobile_right = cnn_pred == truth, mobile_pred == truth
                    if ((outcomes == "both_right" and cnn_right and mobile_right)
                            or (outcomes == "both_wrong" and not cnn_right and not mobile_right)
                            or (outcomes == "cnn_right" and cnn_right and not mobile_right)
                            or (outcomes == "mobile_right" and mobile_right and not cnn_right)
                            or (outcomes == "both_fn" and truth == 1 and not cnn_right and not mobile_right)):
                        chosen_ids.add(int(sample_id))
                samples = [path for path in samples if path.name in catalog
                           and int(catalog[path.name]["sample_id"]) in chosen_ids]
        search = st.sidebar.text_input(T("Tìm tên ảnh hoặc mã NIH", "Search filename or NIH ID"), key="sample_search").strip().lower()
        if search:
            samples = [path for path in samples if search in path.name.lower()
                       or search == catalog.get(path.name, {}).get("sample_id", "")]
        st.sidebar.caption(T(f"{len(samples):,} ảnh phù hợp", f"{len(samples):,} matching images"))
        if samples:
            if st.sidebar.button(T("Chọn ảnh ngẫu nhiên", "Choose a random image"), key="random_sample", width="stretch"):
                picked = random.randrange(len(samples))
                st.session_state["sample_page"] = picked // SAMPLE_PAGE_SIZE + 1
                st.session_state["selected_sample"] = samples[picked]
            page_count = (len(samples) + SAMPLE_PAGE_SIZE - 1) // SAMPLE_PAGE_SIZE
            if not 1 <= st.session_state.get("sample_page", 1) <= page_count:
                st.session_state["sample_page"] = 1
            page = st.sidebar.number_input(T("Trang ảnh", "Sample page"), min_value=1, max_value=page_count,
                key="sample_page", help=T("Tối đa 200 ảnh mỗi trang.", "Up to 200 images per page."))
            page_samples = samples[(page - 1) * SAMPLE_PAGE_SIZE:page * SAMPLE_PAGE_SIZE]
            if st.session_state.get("selected_sample") not in page_samples:
                st.session_state["selected_sample"] = None
            file = st.sidebar.selectbox(T("Chọn ảnh", "Select image"), page_samples,
                format_func=lambda p: p.name, index=None,
                placeholder=T("Tìm hoặc chọn một ảnh", "Search or select an image"), key="selected_sample")
            if file is not None:
                selected, caption = file.read_bytes(), file.name
                sample_details = catalog.get(file.name)
        else:
            st.sidebar.info(T("Không có ảnh phù hợp. Hãy đổi bộ lọc hoặc từ khóa.",
                              "No matches. Try another filter or search term."))
    else:
        st.sidebar.warning(T("Chưa có ảnh mẫu trong thư mục samples.", "No sample images found in the samples folder."))
else:
    upload_mode = st.sidebar.radio(T('Chế độ phân tích ảnh', 'Image analysis mode'),
        ('single', 'multiple'), key='upload_analysis_mode',
        format_func={'single': T('Ảnh đơn bào', 'Single-cell image'),
                     'multiple': T('Ảnh nhiều tế bào', 'Multiple-cell image')}.get)
    st.sidebar.caption(T('Phân loại trực tiếp ảnh một tế bào, không tự động cắt.' if upload_mode == 'single'
                         else 'Tự động cắt các vùng tế bào, xem lại và phân tích các vùng đã chọn.',
                         'Classify one cell directly, without automatic cropping.' if upload_mode == 'single'
                         else 'Automatically crop cell regions, review them and analyze selected regions.'))
    st.sidebar.caption(T("PNG hoặc JPEG · Tối đa 12 MiB · 16–4096 px mỗi chiều",
                         "PNG or JPEG · Up to 12 MiB · 16–4096 px per dimension"))
    st.caption(T('Kéo và thả ảnh từ thư mục trên máy vào vùng bên dưới hoặc bấm Upload để chọn ảnh. '
                 'PNG/JPEG · Tối đa 12 MiB · 16–4096 px mỗi chiều.',
                 'Drag an image from a folder on your computer into the area below, or click Upload. '
                 'PNG/JPEG · Up to 12 MiB · 16–4096 px per dimension.'))
    upload = st.file_uploader(
        T('Tải ảnh đơn bào' if upload_mode == 'single' else 'Tải ảnh nhiều tế bào',
          'Upload a single-cell image' if upload_mode == 'single' else 'Upload a multiple-cell image'),
        type=['png', 'jpg', 'jpeg'], key=f'uploaded_image_{upload_mode}')
    if upload:
        selected, caption = upload.getvalue(), upload.name

analysis_tab, evaluation_tab = st.tabs([T("Phân tích ảnh", "Image analysis"), T("Kết quả thực nghiệm", "Evaluation")])
with analysis_tab:
    if selected is None:
        empty_state()
    else:
        try:
            if len(selected) > IMAGE_MAX_BYTES:
                raise ValueError("Image exceeds the 12 MiB limit")
            rgb = read_image(selected)
            if source == 'upload' and upload_mode == 'multiple':
                from multicell_ui import render_multicell
                names = ('custom_cnn', 'mobilenetv2') if choice == 'both' else (choice,)
                render_multicell(rgb, selected, names, cached_model, show_model, results_csv, explain)
            if upload_mode == 'single':
                left, right = st.columns([1, 2], gap="large")
                with left:
                    with st.container(border=True):
                        section("scan", T("Ảnh đầu vào", "Input image"))
                        st.image(rgb, caption=caption, width="stretch")
                        st.caption(T(f"Kích thước gốc: {rgb.width} × {rgb.height} px",
                                     f"Original size: {rgb.width} × {rgb.height} px"))
                        if sample_details:
                            label = sample_details["label"]
                            translated_label = {"Parasitized": T("Nhiễm ký sinh trùng", "Parasitized"),
                                                "Uninfected": T("Không nhiễm", "Uninfected")}.get(label, label)
                            st.caption(T(f"Nhãn dữ liệu: {translated_label}", f"Dataset label: {translated_label}"))
                            st.caption(T(f"Tập: {sample_details['split']} · Mã NIH: {sample_details['sample_id']}",
                                         f"Split: {sample_details['split']} · NIH ID: {sample_details['sample_id']}"))
                            if sample_details["split"] == "test":
                                st.caption(T("Ảnh thuộc tập test đã đánh giá; không phải dữ liệu kiểm định độc lập mới.",
                                             "This image is from the evaluated test set, not a new independent validation set."))
                            elif sample_details["split"] == "train":
                                st.caption(T("Ảnh đã dùng để huấn luyện. Kết quả này chỉ phục vụ trình diễn.",
                                             "This image was used for training. This result is for demonstration only."))
                with right:
                    section("model", T("Kết quả phân tích", "Analysis results"))
                    names = ("custom_cnn", "mobilenetv2") if choice == "both" else (choice,)
                    columns = st.columns(len(names), gap="medium")
                    for column, name in zip(columns, names):
                        with column:
                            with st.container(border=True):
                                show_model(name, rgb, explain)
        except ValueError as error:
            st.error(T("Ảnh không hợp lệ. Vui lòng chọn PNG/JPEG hợp lệ, tối đa 12 MiB, kích thước 16–4096 px mỗi chiều.",
                       "Invalid image. Choose a valid PNG/JPEG up to 12 MiB and 16–4096 px per dimension."))
            with st.expander(T("Chi tiết kỹ thuật", "Technical details")):
                st.code(str(error))

with evaluation_tab:
    section("chart", T("Đánh giá thực nghiệm", "Experimental evaluation"),
            T("Chỉ hiển thị chỉ số đã đối chiếu với manifest, checkpoint và dự đoán từng ảnh.",
              "Metrics are checked against the split manifest, checkpoints and per-image predictions."))
    if evaluation_error:
        st.warning(T("Không thể xác minh bảng hiệu năng hiện có.", "The evaluation results could not be verified."))
        with st.expander(T("Chi tiết kỹ thuật", "Technical details")):
            st.code(evaluation_error)
    if verified_summary is not None and verified_summary.get("models"):
        summary = verified_summary
        a, b, c = st.columns(3)
        a.metric(T("Ảnh kiểm thử", "Test images"), f"{summary['test_count']:,}")
        b.metric(T("Mô hình đã xác minh", "Verified models"), len(summary["models"]))
        c.metric(T("Seed thí nghiệm", "Experiment seed"), summary.get("seed", 42))
        rows = []
        for name, item in summary["models"].items():
            m = item["metrics"]
            rows.append({T("Mô hình", "Model"): FRIENDLY.get(name, name),
                T("Ảnh test", "Test N"): m["n"],
                T("Độ chính xác", "Accuracy"): m["accuracy"],
                "Precision": m["precision"], T("Độ nhạy", "Recall"): m["recall"],
                T("Độ đặc hiệu", "Specificity"): m["specificity"], "F1": m["f1"],
                "ROC-AUC": m["roc_auc"], "PR-AUC (AP)": m["pr_auc"],
                T("Dương tính giả", "FP"): m["fp"], T("Âm tính giả", "FN"): m["fn"]})
        percentage_columns = [T("Độ chính xác", "Accuracy"), "Precision", T("Độ nhạy", "Recall"),
                              T("Độ đặc hiệu", "Specificity"), "F1", "ROC-AUC", "PR-AUC (AP)"]
        st.dataframe(rows, hide_index=True, width="stretch",
                     column_config={key: st.column_config.NumberColumn(key, format="%.4f") for key in percentage_columns})
        st.caption(T("FN: ảnh nhiễm bị bỏ sót · FP: ảnh không nhiễm bị dự đoán nhầm thành nhiễm.",
                     "FN: missed parasitized cells · FP: uninfected cells predicted as parasitized."))
        st.download_button(T("Tải bảng kết quả CSV", "Download results CSV"),
                           data=results_csv(rows), file_name="cad-malaria-evaluation.csv", mime="text/csv", key="download_metrics")
        if summary.get("pending"):
            st.warning(T("Chưa đủ bốn mô hình: ", "Models still pending: ") + ", ".join(summary["pending"]))
        chart_names = {"confusion_matrices.png": T("Ma trận nhầm lẫn", "Confusion matrices"),
                       "roc_curves.png": T("Đường cong ROC", "ROC curves"),
                       "precision_recall_curves.png": T("Đường cong Precision–Recall", "Precision–recall curves"),
                       "learning_curves.png": T("Diễn biến huấn luyện", "Learning curves")}
        available = [name for name in chart_names if (EVALUATION / name).is_file()]
        if available:
            chart = st.selectbox(T("Biểu đồ thực nghiệm", "Evaluation chart"), available,
                                 format_func=chart_names.get, key="evaluation_chart")
            st.image(str(EVALUATION / chart), caption=chart_names[chart], width="stretch")
            st.caption(T("Chữ trong biểu đồ là nội dung gốc của lần chạy thí nghiệm.",
                         "Text inside the chart is preserved from the original experiment."))
    else:
        st.info(T("Chưa có kết quả đã xác minh. Xem README để tạo hoặc nhập artifacts từ Colab.",
                  "No verified results available. See README to generate or import Colab artifacts."))
st.divider()
st.caption(T("CAD-Malaria AI · Nhóm 04 · ICTU · Nghiên cứu ảnh tế bào",
             "CAD-Malaria AI · Group 04 · ICTU · Cell image research"))
