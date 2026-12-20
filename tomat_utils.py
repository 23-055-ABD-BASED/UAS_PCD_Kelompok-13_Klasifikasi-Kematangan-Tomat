"""Fungsi inti aplikasi: memuat model, praproses citra, prediksi, dan visualisasi tahapan PCD."""
import glob
import os
import re

import cv2
import numpy as np

IMG_SIZE = 128
CLASS_NAMES = ["unriped", "riped"]                       # indeks 0 = unriped, 1 = riped (sama dengan pelatihan)
LABEL_ID = {"unriped": "Belum matang", "riped": "Matang"}


def list_models(model_dir="model"):
    """Daftar file model .keras di folder model."""
    return sorted(glob.glob(os.path.join(model_dir, "*.keras")))


def _strip_keys(obj, keys):
    """Hapus parameter konfigurasi baru yang tidak dikenal Keras versi lama."""
    if isinstance(obj, dict):
        return {k: _strip_keys(v, keys) for k, v in obj.items() if k not in keys}
    if isinstance(obj, list):
        return [_strip_keys(v, keys) for v in obj]
    return obj


def _unknown_keys(message):
    """Ambil nama parameter yang ditolak Keras dari pesan error."""
    keys = set(re.findall(r"unexpected keyword argument '(\w+)'", message))
    for block in re.findall(r"Unrecognized keyword arguments[^{]*\{([^}]*)\}", message):
        keys |= set(re.findall(r"'(\w+)':", block))
    return keys


def _load_compat(path, max_rounds=12):
    """Muat model .keras yang disimpan dengan Keras lebih baru ke Keras lebih lama.
    Parameter baru yang ditolak dibuang dari konfigurasi (bobot tidak diubah),
    lalu model dimuat tanpa optimizer (cukup untuk prediksi)."""
    import json
    import tempfile
    import zipfile

    import keras
    with zipfile.ZipFile(path) as z:
        config = json.loads(z.read("config.json"))
    removed = set()
    last_error = None
    for _ in range(max_rounds):
        out = os.path.join(tempfile.mkdtemp(), os.path.basename(path))
        cfg = json.dumps(_strip_keys(config, removed)).encode("utf-8")
        with zipfile.ZipFile(path) as zin, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                zout.writestr(item, cfg if item.filename == "config.json" else zin.read(item.filename))
        try:
            return keras.models.load_model(out, compile=False)
        except (TypeError, ValueError) as e:
            last_error = e
            new_keys = _unknown_keys(str(e)) - removed
            if not new_keys:
                break
            removed |= new_keys
    raise last_error


def load_model(path):
    import keras                                          # impor di sini agar aplikasi cepat terbuka
    try:
        return keras.models.load_model(path)
    except (TypeError, ValueError):                       # model dari Keras yang lebih baru
        return _load_compat(path)


def crop_percent(rgb, left=0, top=0, right=100, bottom=100):
    """Potong citra RGB berdasarkan persentase (0-100) dari tiap sisi."""
    h, w = rgb.shape[:2]
    x1, x2 = int(w * left / 100), int(w * right / 100)
    y1, y2 = int(h * top / 100), int(h * bottom / 100)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return rgb
    return rgb[y1:y2, x1:x2]


def preprocess(rgb):
    """Resize ke 128x128 dan ubah ke tensor (1, 128, 128, 3) skala 0-255.
    Normalisasi (Rescaling / preprocess_input) sudah ada DI DALAM model."""
    resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    return resized, resized.astype("float32")[None, ...]


def predict(model, rgb):
    """Kembalikan (nama_kelas, probabilitas_per_kelas dict)."""
    _, x = preprocess(rgb)
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    return CLASS_NAMES[idx], {c: float(p) for c, p in zip(CLASS_NAMES, probs)}


def pipeline_stages(rgb):
    """Tahapan pengolahan citra untuk ditampilkan: list of (judul, gambar), serta rasio piksel merah/hijau."""
    resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    blur = cv2.GaussianBlur(resized, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    valid = (s > 50) & (v > 40)
    red = ((h <= 10) | (h >= 170)) & valid
    green = ((h >= 35) & (h <= 85)) & valid
    n = max(int(valid.sum()), 1)
    stages = [
        ("1. Citra asli (area terpilih)", rgb),
        (f"2. Resize {IMG_SIZE}x{IMG_SIZE}", resized),
        ("3. Gaussian blur", blur),
        ("4. Kanal Hue (HSV)", h),
        ("5. Mask merah", red.astype(np.uint8) * 255),
        ("6. Mask hijau", green.astype(np.uint8) * 255),
    ]
    return stages, float(red.sum()) / n, float(green.sum()) / n
