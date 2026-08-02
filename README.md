# ☕ Coffee Bean Detection System

Aplikasi web untuk mendeteksi dan mengklasifikasikan kualitas biji kopi Arabika hijau menggunakan model deep learning YOLOv8, dibangun dengan Streamlit.

## Fitur

- Upload gambar biji kopi (JPG/JPEG/PNG)
- Deteksi otomatis posisi setiap biji kopi dalam gambar (bounding box)
- Klasifikasi tiap biji ke dalam 4 kategori kualitas
- Statistik hasil deteksi (total deteksi, rata-rata confidence, waktu proses)
- Penjelasan tiap kategori kelas langsung di aplikasi
- Download hasil gambar yang sudah dianotasi

## Kategori Kelas

| Kelas        | Keterangan                                                    |
| ------------ | ------------------------------------------------------------- |
| 🏆 Premium   | Biji berbentuk utuh dan proporsional, kualitas terbaik        |
| 🌰 Longberry | Biji berbentuk pipih memanjang, bentuk biji normal            |
| 🔵 Peaberry  | Biji tunggal berbentuk bulat/oval                             |
| ⚠️ Defect    | Biji cacat — pecah, berlubang, busuk, atau warna tidak normal |

## Tech Stack

- **Model**: YOLOv8s (Ultralytics)
- **Dataset**: USK-Coffee — Universitas Syiah Kuala
- **Web Framework**: Streamlit
- **Bahasa**: Python

## Instalasi & Menjalankan Lokal

1. Clone repository ini

```bash
   git clone https://github.com/lzidandz/Coffee-Bean-Detection-APPs.git
   cd Coffee-Bean-Detection-APPs
```

2. Install dependencies

```bash
   pip install -r requirements.txt
```

3. Jalankan aplikasi

```bash
   streamlit run app.py
```

4. Buka browser ke `http://localhost:8501`

5. Deploy https://coffee-bean-detection-apps.streamlit.app/
## Struktur Project
