"""Demo aplikasi: Klasifikasi Kematangan Tomat (Matang / Belum Matang) dengan CNN.
Jalankan:  streamlit run app.py
"""
import os

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

import tomat_utils as tu

st.set_page_config(page_title="Klasifikasi Kematangan Tomat", page_icon="🍅", layout="wide")


@st.cache_resource(show_spinner="Memuat model...")
def get_model(path):
    return tu.load_model(path)


st.title("🍅 Klasifikasi Kematangan Tomat")
st.caption("UAS Pengolahan Citra Digital · Convolutional Neural Network (CNN) · Dataset: Ripe and Unripe Tomatoes (Kaggle)")

# ---------- Sidebar ----------
model_files = tu.list_models("model")
if not model_files:
    st.error("Tidak ada file model di folder `model/`. Salin `model_tomat_cnn.keras` ke folder tersebut (lihat README).")
    st.stop()

st.sidebar.header("Pengaturan")
model_path = st.sidebar.selectbox("Model", model_files, format_func=lambda p: os.path.basename(p))
st.sidebar.markdown("**Potong area tomat** (opsional)")
st.sidebar.caption("Model dilatih pada foto **satu buah tomat**. Jika foto berisi banyak tomat, "
                   "potong area satu tomat dengan slider di bawah.")
left, right = st.sidebar.slider("Kiri - Kanan (%)", 0, 100, (0, 100))
top, bottom = st.sidebar.slider("Atas - Bawah (%)", 0, 100, (0, 100))
show_stages = st.sidebar.checkbox("Tampilkan tahapan pengolahan citra", value=True)

# ---------- Input ----------
uploaded = st.file_uploader("Unggah foto tomat (JPG/PNG)", type=["jpg", "jpeg", "png"])
if uploaded is None:
    st.info("Unggah foto tomat untuk memulai. Contoh: foto satu tomat dengan latar yang tidak terlalu ramai.")
    st.stop()

img = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
rgb = np.array(img)
area = tu.crop_percent(rgb, left, top, right, bottom)

model = get_model(model_path)
label, probs = tu.predict(model, area)
conf = probs[label]

# ---------- Output ----------
c1, c2 = st.columns([1, 1])
with c1:
    st.subheader("Citra masukan")
    preview = rgb.copy()
    H, W = rgb.shape[:2]
    if (left, top, right, bottom) != (0, 0, 100, 100):
        cv2.rectangle(preview, (int(W * left / 100), int(H * top / 100)),
                      (int(W * right / 100), int(H * bottom / 100)), (0, 120, 255), max(2, W // 150))
    st.image(preview, caption="Foto asli (kotak oranye = area yang dianalisis)", width="stretch")
    if area.shape != rgb.shape:
        st.image(area, caption="Area yang dianalisis", width="stretch")
with c2:
    st.subheader("Hasil prediksi")
    teks = f"**{tu.LABEL_ID[label]}** ({label}) · keyakinan {conf*100:.1f}%"
    (st.success if label == "riped" else st.warning)(teks)
    for c in tu.CLASS_NAMES:
        st.write(f"{tu.LABEL_ID[c]} ({c})")
        st.progress(probs[c])
    if conf < 0.75:
        st.caption("⚠️ Keyakinan rendah. Coba potong area satu tomat saja atau gunakan foto dengan cahaya lebih baik.")

if show_stages:
    st.subheader("Tahapan pengolahan citra")
    stages, red_ratio, green_ratio = tu.pipeline_stages(area)
    cols = st.columns(len(stages))
    for col, (title, im) in zip(cols, stages):
        col.image(im, caption=title, width="stretch", clamp=True)
    m1, m2 = st.columns(2)
    m1.metric("Rasio piksel merah", f"{red_ratio*100:.1f}%")
    m2.metric("Rasio piksel hijau", f"{green_ratio*100:.1f}%")
    st.caption("Mask merah/hijau diperoleh dari thresholding ruang warna HSV dan hanya sebagai ilustrasi tahap pengolahan citra. "
               "Prediksi dihasilkan oleh model CNN, bukan oleh mask ini.")
