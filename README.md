# Klasifikasi Kematangan Tomat (Matang dan Belum Matang) Menggunakan CNN

UAS Pengolahan Citra Digital. Proyek ini mengklasifikasikan citra tomat menjadi dua kelas, **matang (riped)** dan **belum matang (unriped)**, menggunakan Convolutional Neural Network (CNN), dengan pembanding baseline fitur warna HSV + SVM dan transfer learning MobileNetV2.

## Isi repositori

```
├── Klasifikasi_Kematangan_Tomat.ipynb   # notebook pelatihan dan evaluasi (Google Colab)
├── app.py                               # aplikasi demo Streamlit
├── tomat_utils.py                       # fungsi praproses dan prediksi
├── requirements.txt                     # daftar library
├── model/
│   ├── model_tomat_cnn.keras            # CNN buatan sendiri (model utama demo)
│   └── model_tomat_mobilenetv2.keras    # MobileNetV2 (pembanding)
└── README.md
```

## Dataset

Ripe and Unripe Tomatoes Dataset (Suman Kunwar, Kaggle), lisensi CC BY-SA 4.0:
https://www.kaggle.com/datasets/sumn2u/riped-and-unriped-tomato-dataset

177 gambar (97 matang, 80 belum matang) dengan anotasi bounding box dan polygon (format YOLO). Kelas: `0 = unriped`, `1 = riped`. Dataset **tidak disertakan** di repositori ini, silakan unduh dari tautan di atas.

## Cara menjalankan aplikasi demo (lokal)

Kebutuhan: Python 3.10 sampai 3.12.

```bash
# 1. (opsional) buat virtual environment
python -m venv venv
venv\Scripts\activate          # Windows

# 2. pasang library
pip install -r requirements.txt

# 3. jalankan aplikasi
streamlit run app.py
```

Browser akan terbuka di `http://localhost:8501`. Langkah penggunaan:

1. Pilih model di sidebar (CNN atau MobileNetV2).
2. Unggah foto tomat (JPG/PNG).
3. Jika foto berisi banyak tomat atau banyak latar, **potong area satu tomat** dengan slider di sidebar. Kotak oranye pada foto menunjukkan area yang dianalisis.
4. Lihat hasil prediksi, tingkat keyakinan, dan tahapan pengolahan citra (resize, Gaussian blur, kanal Hue, mask merah dan hijau).

> **Batasan penting:** model dilatih pada potongan (crop) **satu buah tomat**. Pada foto utuh yang didominasi latar (daun, tanah), prediksi bisa keliru. Potong area tomat agar hasilnya akurat.

## Cara melatih ulang model (Google Colab)

1. Unduh dataset dari Kaggle (file `.zip`).
2. Di Google Drive buat folder `MyDrive/UAS_PCD_Tomat` dan unggah file zip dataset ke folder itu (jangan diekstrak).
3. Buka `Klasifikasi_Kematangan_Tomat.ipynb` di Google Colab, ubah runtime ke GPU (Runtime > Change runtime type).
4. Sesuaikan `ZIP_NAME` pada sel nomor 2 dengan nama file zip Anda.
5. Jalankan semua sel dari atas ke bawah (Runtime > Run all).
6. Hasil (model `.keras`, tabel akurasi, gambar) tersimpan di `MyDrive/UAS_PCD_Tomat/hasil/`.

## Pipeline

Akuisisi data > crop objek dari bounding box dan split per gambar asli (70/15/15) > praproses (resize 128x128, Gaussian blur, HSV) > augmentasi (flip, rotasi, zoom, brightness) > pelatihan CNN dan MobileNetV2 > evaluasi pada data test > analisis kegagalan.

## Hasil (data test: 134 crop)

| Model                           | Akurasi | Precision | Recall | F1-score |
| ------------------------------- | ------- | --------- | ------ | -------- |
| HSV + SVM (baseline)            | 0,9403  | 0,9422    | 0,9422 | 0,9403   |
| CNN (buatan sendiri)            | 0,9925  | 0,9923    | 0,9929 | 0,9925   |
| MobileNetV2 (transfer learning) | 0,9925  | 0,9930    | 0,9922 | 0,9925   |

## Troubleshooting

- **`Could not deserialize` / error saat memuat model:** pastikan `tensorflow>=2.16` (Keras 3). Model disimpan dengan Keras 3 dan tidak bisa dibuka oleh TensorFlow lama.
- **Instalasi TensorFlow gagal:** gunakan Python 3.10 sampai 3.12 (TensorFlow belum mendukung semua versi Python terbaru).
- **Prediksi tampak salah pada foto utuh:** potong area tomat dengan slider (lihat batasan di atas).

### Kelompok 13

| Nama | NIM |
| :--- | :--- |
| Abd. Based | 230441100055 |
| Aditya | 230441100138 |
| Muhammad Alvinas Zidan | 230441100158 |
