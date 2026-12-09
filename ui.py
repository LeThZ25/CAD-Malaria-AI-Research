"""Presentation helpers: bilingual copy and original, decorative SVG artwork."""

from base64 import b64encode
from html import escape
from pathlib import Path

import streamlit as st


ASSETS = Path(__file__).resolve().parent / "assets" / "icons"


def text(vi, en):
    return vi if st.session_state.get("language", "vi") == "vi" else en


def icon(name):
    # Only application-owned names are passed here; never uploaded SVG content.
    payload = b64encode((ASSETS / f"{name}.svg").read_bytes()).decode("ascii")
    return f'<img class="custom-icon" src="data:image/svg+xml;base64,{payload}" alt="" aria-hidden="true">'


def section(name, title, description=""):
    lang = st.session_state.get("language", "vi")
    st.html(f'<div class="section-title" lang="{lang}">{icon(name)}'
            f'<h2>{escape(title)}</h2></div>'
            + (f'<p class="section-description" lang="{lang}">{escape(description)}</p>'
               if description else ""))


def hero():
    lang = st.session_state.get("language", "vi")
    st.html(f'''<header class="hero" lang="{lang}">
      <div class="hero-copy"><p class="eyebrow">ICTU / {text('NHÓM 04', 'GROUP 04')} / TOPIC 05</p>
      <h1>CAD-Malaria <span>AI</span></h1>
      <p>{text('Khám phá ảnh tế bào. Hiểu dự đoán của AI.', 'Explore cell images. Understand AI predictions.')}</p>
      <div class="hero-tags"><span>NIH Malaria</span><span>Custom CNN + MobileNetV2</span><span>Grad-CAM</span></div></div>
      <div class="hero-art">{icon('cells')}</div>
    </header>''')


def empty_state():
    lang = st.session_state.get("language", "vi")
    st.html(f'''<div class="empty-state" lang="{lang}">{icon('scan')}
      <h3>{text('Sẵn sàng khám phá một tế bào?', 'Ready to explore a cell?')}</h3>
      <p>{text('Chọn ảnh mẫu hoặc tải ảnh PNG/JPEG ở thanh bên để bắt đầu.', 'Choose a sample or upload a PNG/JPEG in the sidebar to begin.')}</p>
      <ol class="steps"><li>{text('Chọn ảnh', 'Choose an image')}</li><li>{text('So sánh dự đoán', 'Compare predictions')}</li><li>{text('Khám phá Grad-CAM', 'Explore Grad-CAM')}</li></ol>
    </div>''')


def prediction_card(infected, score):
    lang = st.session_state.get("language", "vi")
    label = (text('Nhiễm ký sinh trùng', 'Parasitized') if infected
             else text('Không nhiễm', 'Uninfected'))
    kind = "infected" if infected else "uninfected"
    st.html(f'''<div class="prediction {kind}" lang="{lang}">
      <p class="eyebrow">{text('DỰ ĐOÁN CỦA MÔ HÌNH', 'MODEL PREDICTION')}</p>
      <h3>{escape(label)}</h3><p>{text('Điểm cho lớp nhiễm', 'Parasitized class score')}
      <strong>{score:.2%}</strong></p></div>''')


def styles():
    upload_svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" fill="none" '
                  'stroke="#177b70" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">'
                  '<rect x="8" y="15" width="43" height="37" rx="6"/>'
                  '<path d="m10 45 13-14 10 10 6-6 10 10"/><circle cx="39" cy="25" r="3"/>'
                  '<path d="M53 6v19m-7-13 7-7 7 7"/></svg>')
    svg_url = 'data:image/svg+xml;base64,' + b64encode(upload_svg.encode()).decode('ascii')
    drop_copy = text('Kéo và thả ảnh vào đây', 'Drag and drop an image here')
    st.html(f'''<style>
    [data-testid="stFileUploaderDropzone"] {{
      min-height: 300px; width: 100%; display: flex; flex-direction: column;
      justify-content: center; align-items: center; gap: 1rem;
      border: 2px dashed #7ca9a3; border-radius: 1rem; padding: 2rem 1rem;
      background: #ffffff; text-align: center;
    }}
    [data-testid="stFileUploaderDropzone"]::before {{
      content: "{drop_copy}"; display: block; padding-top: 72px;
      background: url("{svg_url}") no-repeat center top / 56px 56px;
      color: #18313e; font-size: 1.2rem; font-weight: 600; pointer-events: none;
    }}
    [data-testid="stFileUploaderDropzone"]:hover,
    [data-testid="stFileUploaderDropzone"]:focus-within {{
      border-color: #177b70; background-color: #edf7f5;
    }}
    [data-testid="stFileUploaderDropzoneInstructions"] {{ text-align: center; }}
    </style>''')
    st.html('''<style>
    .stApp { background: #f3f7f8; }
    .stMainBlockContainer { max-width: 1440px; padding-top: 2rem; padding-bottom: 2rem; }
    [data-testid="stSidebar"] { border-right: 1px solid #8497a42b; }
    .hero { display: flex; align-items: center; justify-content: space-between;
      gap: 2rem; padding: clamp(1.4rem, 3vw, 2.6rem); border-radius: 1.5rem;
      background: linear-gradient(115deg,#102e3c,#164b55); color: #f4fafb; margin-bottom: 1.25rem; }
    .hero h1 { font-size: clamp(2rem,1.4rem + 2vw,3.5rem); line-height: 1.15; color: #fff; margin: .5rem 0 1rem; }
    .hero h1 span { color: #8ce0cb; }
    .hero p { color: #d5e7ec; margin-bottom: 1rem; }
    .eyebrow { font-size: .75rem; font-weight: 650; letter-spacing: .12em; }
    .hero-tags { display: flex; gap: .5rem; flex-wrap: wrap; }
    .hero-tags span { padding: .35rem .65rem; border: 1px solid #77b6bb66; border-radius: 2rem; font-size: .75rem; color: #e3f4f3; }
    .hero-art { flex: 0 0 190px; }
    .hero-art img { width: 100%; height: auto; }
    .section-title { display: flex; align-items: center; gap: .65rem; margin: .65rem 0; }
    .section-title img { width: 1.5rem; height: 1.5rem; flex-shrink: 0; }
    .section-title h2 { font-size: 1.2rem; padding: 0; margin: 0; }
    .section-description { opacity: .8; font-size: .9rem; margin: 0 0 1rem; }
    [data-testid="stVerticalBlockBorderWrapper"] { border-radius: 1rem; }
    .empty-state { text-align: center; padding: clamp(1.5rem,4vw,3.5rem) 1rem;
      border: 1px dashed #8497a477; border-radius: 1.25rem; margin: 1rem 0; }
    .empty-state > img { width: 4rem; height: 4rem; margin-bottom: 1rem; }
    .empty-state h3 { font-size: 1.35rem; }
    .empty-state p { max-width: 34rem; margin-inline: auto; opacity: .8; }
    .steps { display: flex; gap: 2rem; justify-content: center; flex-wrap: wrap; padding: 1rem 1rem 0 2rem; font-size: .85rem; }
    .prediction { padding: 1rem 1.15rem; border-radius: .85rem; margin-bottom: .8rem; }
    .prediction.infected { background: #fff1ec; color: #843d23; border-left: 4px solid #b6512d; }
    .prediction.uninfected { background: #e8f6f0; color: #195c48; border-left: 4px solid #278365; }
    .prediction h3 { color: inherit; font-size: 1.35rem; margin: .4rem 0; padding: 0; }
    .prediction p { margin: 0; font-size: .85rem; }
    .prediction strong { display: block; font-size: 1.65rem; margin-top: .2rem; }
    button:focus-visible, a:focus-visible, input:focus-visible, [tabindex="0"]:focus-visible {
      outline: 3px solid #268bca; outline-offset: 3px; }
    button { min-height: 2.5rem; }
    @media (max-width: 640px) {
      .stMainBlockContainer { padding: 1rem; }
      .hero { gap: .75rem; } .hero-art { flex-basis: 65px; }
      .hero-tags { gap: .35rem; } .steps { gap: .75rem 2rem; }
    }
    @media (pointer: coarse) { button { min-height: 2.75rem; } }
    @media (forced-colors: active) { .hero,.prediction,.empty-state { border: 1px solid CanvasText; } }
    </style>''')
