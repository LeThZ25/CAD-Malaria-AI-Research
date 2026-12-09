"""Native Streamlit workflow for reviewed, heuristic cell crops."""

import hashlib
import json
from time import perf_counter

import numpy as np
import streamlit as st

from cell_segmentation import annotated_cells, crop_cells, detect_cells
from config import MANIFEST
from data_loader import load_manifest
from inference import predict_probability, preprocess_rgb, read_image
from model_registry import discover_model, sha256_file, verify_checkpoint
from ui import text as T

FRIENDLY = {'custom_cnn': 'Custom 3-Block CNN', 'mobilenetv2': 'MobileNetV2'}


@st.cache_data(show_spinner=False, max_entries=4)
def extracted_cells(payload, diameter, sensitivity, exclude_border):
    return detect_cells(read_image(payload), diameter, sensitivity, exclude_border)


def batch_scores(model, images, name):
    """Bounded batches use exactly the existing per-model preprocessing."""
    scores = []
    for start in range(0, len(images), 32):
        batch = np.concatenate([preprocess_rgb(im, name)[0] for im in images[start:start+32]])
        values = predict_probability(model, batch)
        if len(values) != len(batch):
            raise ValueError('Model returned an unexpected number of predictions')
        scores.extend(map(float, values))
    return scores


def render_multicell(image, payload, names, cached_model, show_model, results_csv, explain):
    st.subheader(T('Tự động cắt tế bào', 'Automatic cell crops'))
    st.info(T('Bản thử nghiệm: vùng cắt là gợi ý từ xử lý ảnh, có thể chứa bạch cầu, mảnh vụn hoặc nhiều tế bào. '
              'Hãy kiểm tra và loại vùng không phù hợp trước khi phân tích.',
              'Experimental: image-processing proposals may contain leukocytes, debris or multiple cells. '
              'Review and exclude unsuitable crops before analysis.'))
    digest = hashlib.sha256(payload).hexdigest()[:16]
    with st.expander(T('Điều chỉnh tách tế bào', 'Adjust cell extraction'), expanded=True):
        diameter = st.slider(T('Đường kính tế bào ước tính (pixel ảnh gốc)', 'Estimated cell diameter (original pixels)'),
                             12, 600, max(12, min(600, round(image.width/20))), key=f'diameter_{digest}')
        sensitivity = st.slider(T('Độ nhạy tách nền', 'Foreground sensitivity'), -30, 30, 0,
                                key=f'sensitivity_{digest}')
        exclude = st.checkbox(T('Bỏ vùng chạm mép ảnh', 'Exclude regions touching image edges'),
                              value=True, key=f'border_{digest}')
        st.caption(T('Tăng đường kính nếu một tế bào bị tách thành nhiều vùng; giảm nếu nhiều tế bào bị gộp. '
                     'Độ nhạy cao hơn lấy thêm vùng nền. Tối đa 200 vùng mỗi ảnh.',
                     'Increase diameter if one cell splits into several regions; decrease if cells merge. '
                     'Higher sensitivity includes more foreground. Up to 200 regions per image.'))
    with st.spinner(T('Đang tìm vùng tế bào…', 'Finding cell regions…')):
        result = extracted_cells(payload, diameter, sensitivity, exclude)
    cells = result['cells']
    if not cells:
        st.warning(T('Chưa tìm được vùng phù hợp. Điều chỉnh đường kính/độ nhạy hoặc chuyển sang chế độ một tế bào.',
                     'No suitable regions found. Adjust diameter/sensitivity or switch to single-cell mode.'))
        return
    if result['truncated']:
        st.warning(T(f"Có {result['total_candidates']} vùng phù hợp; chỉ hiển thị 200 vùng đầu theo vị trí.",
                     f"Found {result['total_candidates']} proposals; showing the first 200 in spatial order."))
    token = hashlib.sha256(json.dumps([digest, diameter, sensitivity, exclude, cells], sort_keys=True).encode()).hexdigest()[:16]
    st.image(annotated_cells(image, cells), caption=T('Vùng gợi ý và mã vùng — chưa phải kết quả AI',
                                                    'Proposed regions and IDs — not AI results'), width='stretch')
    ids = [c['id'] for c in cells]
    selected = st.multiselect(T('Vùng đưa vào phân tích (bỏ chọn các vùng cắt sai)',
                               'Regions to analyze (deselect unsuitable crops)'),
                              ids, default=ids, key=f'cells_{token}')
    chosen = [c for c in cells if c['id'] in selected]
    st.caption(T(f'{len(chosen)} / {len(cells)} vùng được chọn', f'{len(chosen)} / {len(cells)} regions selected'))
    preview_id = st.selectbox(T('Xem kỹ vùng cắt', 'Inspect a crop'), ids, key=f'preview_{token}')
    cell = next(c for c in cells if c['id'] == preview_id)
    st.image(image.crop(tuple(cell['crop_box'])), caption=f'ID {preview_id}', width=200)
    # File fingerprints invalidate predictions when checkpoints/metadata change.
    files = []
    for name in names:
        path, _ = discover_model(name)
        for f in ([path, path.with_suffix(path.suffix+'.json')] if path else []):
            if f.exists(): files.append((str(f), f.stat().st_size, f.stat().st_mtime_ns))
    if MANIFEST.exists(): files.append((str(MANIFEST), MANIFEST.stat().st_mtime_ns))
    signature = (token, tuple(c['id'] for c in chosen), tuple(names), tuple(files))
    if st.button(T('Phân tích các vùng đã chọn', 'Analyze selected regions'),
                 disabled=not chosen, type='primary', key='analyze_cells'):
        output = {'signature': signature, 'models': {}, 'errors': {}}
        crops = crop_cells(image, chosen)
        for name in names:
            try:
                path, legacy = discover_model(name)
                if path is None: raise ValueError(T('Chưa có checkpoint.', 'Checkpoint is missing.'))
                checksum = sha256_file(path)
                manifest = load_manifest() if MANIFEST.exists() and not legacy else None
                metadata = None if legacy else verify_checkpoint(path, manifest)
                if metadata and metadata['name'] != name: raise ValueError('Checkpoint metadata/model mismatch')
                cutoff = float(metadata['threshold']) if metadata else .5
                with st.spinner(T(f'Đang phân tích bằng {FRIENDLY[name]}…', f'Analyzing with {FRIENDLY[name]}…')):
                    model = cached_model(str(path), checksum)
                    start = perf_counter()
                    scores = batch_scores(model, crops, name)
                rows = []
                for c, score in zip(chosen, scores):
                    x0, y0, x1, y1 = c['bbox']
                    rows.append({'region_id': c['id'], 'model': name, 'score': score, 'threshold': cutoff,
                                 'prediction': int(score >= cutoff), 'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1})
                output['models'][name] = {'rows': rows, 'legacy': legacy,
                                          'elapsed_ms': (perf_counter()-start)*1000}
            except Exception as error:
                output['errors'][name] = str(error)
        st.session_state['multicell_output'] = output
    output = st.session_state.get('multicell_output')
    if output and output['signature'] == signature:
        all_rows = []
        for name, error in output['errors'].items():
            st.error(T(f'Không thể chạy {FRIENDLY[name]}: {error}', f'Could not run {FRIENDLY[name]}: {error}'))
        for name, model_result in output['models'].items():
            rows = model_result['rows'];all_rows.extend(rows)
            st.subheader(FRIENDLY[name])
            count = sum(r['prediction'] for r in rows)
            st.write(T(f'{count} / {len(rows)} vùng được dự đoán nhiễm.',
                       f'{count} / {len(rows)} regions predicted parasitized.'))
            if model_result['legacy']:
                st.warning(T('Checkpoint lịch sử; ngưỡng demo 0,50.', 'Historical checkpoint; demo threshold 0.50.'))
            st.image(annotated_cells(image, chosen, {r['region_id']: r['prediction'] for r in rows}),
                     caption=T('Đỏ: dự đoán nhiễm · Xanh: dự đoán không nhiễm',
                               'Red: predicted parasitized · Teal: predicted uninfected'), width='stretch')
            display = [{T('Vùng', 'Region'): r['region_id'], T('Điểm lớp nhiễm', 'Parasitized score'): round(r['score'], 4),
                        T('Ngưỡng', 'Threshold'): r['threshold'],
                        T('Dự đoán', 'Prediction'): T('Nhiễm', 'Parasitized') if r['prediction'] else T('Không nhiễm', 'Uninfected')}
                       for r in rows]
            st.dataframe(display, hide_index=True, width='stretch')
        if all_rows:
            st.download_button(T('Tải kết quả từng vùng CSV', 'Download region results CSV'),
                               results_csv(all_rows), 'cell-region-predictions.csv', 'text/csv', key='download_cells')
        st.caption(T('Kết quả chỉ áp dụng cho vùng đã chọn. Không phải tỷ lệ nhiễm toàn tiêu bản; '
                     'vùng bị bỏ sót chưa được phân tích. Chỉ số NIH không đại diện cho ảnh ngoài này.',
                     'Results cover selected regions only, not whole-smear parasitemia. Missed regions were not analyzed. '
                     'NIH metrics do not establish performance on this external image.'))
        if explain and output['models']:
            with st.expander(T('Grad-CAM cho vùng đang xem', 'Grad-CAM for the inspected region')):
                for name in output['models']:
                    show_model(name, image.crop(tuple(cell['crop_box'])), explain=True)
    elif output:
        st.caption(T('Cấu hình hoặc vùng chọn đã thay đổi. Bấm phân tích để tạo kết quả mới.',
                     'Settings or selected regions changed. Analyze again for updated results.'))
