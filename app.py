import time
from collections import Counter

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Coffee Bean Detection", page_icon="☕", layout="wide")

CLASS_INFO = {
    "premium": {
        "icon": "🏆",
        "desc": "Biji berbentuk utuh dan proporsional, tanpa cacat fisik. Kualitas terbaik dan paling bernilai jual tinggi.",
    },
    "longberry": {
        "icon": "🌰",
        "desc": "Biji berbentuk pipih memanjang dengan alur di tengah — bentuk biji kopi normal yang paling umum ditemukan.",
    },
    "peaberry": {
        "icon": "🔵",
        "desc": "Biji tunggal berbentuk bulat/oval, terjadi saat hanya satu biji tumbuh dalam satu buah ceri kopi. Sering dianggap unik dan istimewa.",
    },
    "defect": {
        "icon": "⚠️",
        "desc": "Biji cacat — pecah, berlubang bekas serangga, busuk, atau warnanya tidak normal. Biasanya dipisahkan sebelum proses roasting.",
    },
}


@st.cache_resource
def load_model():
    # Pastikan file best.pt ada di folder yang sama dengan app.py ini
    return YOLO("best.pt")


model = load_model()

with st.sidebar:
    st.header("ℹ️ Kelas Biji Kopi")
    st.write("Model ini mengenali 4 kategori biji kopi Arabika hijau:")
    for cls_name, info in CLASS_INFO.items():
        with st.expander(f"{info['icon']} {cls_name.capitalize()}"):
            st.write(info["desc"])

st.title("☕ Coffee Bean Detection System")
st.write("Upload gambar biji kopi untuk mendeteksi dan mengklasifikasikan kualitasnya (defect, longberry, peaberry, premium).")

uploaded_file = st.file_uploader("Upload gambar biji kopi", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Gambar yang diupload", use_container_width=True)

    if st.button("🔍 Detect Coffee Beans", type="primary"):
        with st.spinner("Mendeteksi biji kopi..."):
            start = time.time()
            results = model.predict(np.array(image), conf=0.5)
            proc_time = time.time() - start

            # Gambar hasil deteksi lengkap dengan bounding box (BGR -> RGB)
            annotated_bgr = results[0].plot()
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        st.divider()
        st.subheader("Detection Results")

        col1, col2 = st.columns([3, 2])

        with col1:
            st.image(annotated_rgb, caption="Annotated Image", use_container_width=True)

        with col2:
            boxes = results[0].boxes
            total = len(boxes)
            class_names = [model.names[int(c)] for c in boxes.cls]
            confidences = [float(c) for c in boxes.conf]

            st.markdown("### Statistics")
            m1, m2 = st.columns(2)
            m1.metric("Total Detections", total)
            m2.metric(
                "Avg Confidence",
                f"{np.mean(confidences) * 100:.2f}%" if confidences else "-",
            )
            m3, m4 = st.columns(2)
            m3.metric("Unique Classes", len(set(class_names)))
            m4.metric("Processing Time", f"{proc_time:.2f}s")

            st.markdown("### Detected Classes")
            class_counts = Counter(class_names)
            if class_counts:
                for cls_name, count in class_counts.most_common():
                    info = CLASS_INFO.get(cls_name, {"icon": "☕", "desc": ""})
                    st.markdown(f"**{info['icon']} {cls_name.capitalize()}** — {count} biji")
                    st.caption(info["desc"])
            else:
                st.write("Tidak ada biji kopi terdeteksi. Coba turunkan confidence threshold atau gunakan gambar lain.")

        # Tombol download hasil gambar yang sudah dianotasi
        _, buf = cv2.imencode(".jpg", annotated_bgr)
        st.download_button(
            label="📥 Download Hasil Deteksi",
            data=buf.tobytes(),
            file_name="hasil_deteksi_biji_kopi.jpg",
            mime="image/jpeg",
        )