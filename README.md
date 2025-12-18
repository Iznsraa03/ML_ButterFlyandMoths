# Klasifikasi Gambar Kupu-Kupu & Ngengat (Butterflies and Moths)

Proyek ini membangun model klasifikasi gambar untuk spesies kupu-kupu dan ngengat menggunakan fitur sederhana berbasis warna, lalu melatih tiga algoritma klasik: Decision Tree, K-Nearest Neighbors (KNN), dan Random Forest.

Dataset disusun dalam folder `train/`, `valid/`, dan `test/` yang masing-masing berisi subfolder per-kelas. Setiap skrip akan membaca sebuah CSV bernama `butterflies and moths.csv` yang memetakan jalur file gambar ke label kelas.


## Ringkasan Arsitektur
- Ekstraksi fitur:
  - Resize gambar ke 128×128
  - Fitur warna: rata-rata kanal R, G, B (3 fitur)
  - Histogram intensitas per kanal (12 bin × 3 kanal = 36 fitur)
  - Total dimensi fitur: 39
- Pra-pemrosesan label: LabelEncoder (sklearn)
- Pembagian data: train/test (test_size=0.2, stratify, random_state=42)
- Model:
  - `decision_tree.py`: DecisionTreeClassifier
  - `knn.py`: KNeighborsClassifier (k=5)
  - `random_forest.py`: RandomForestClassifier (n_estimators=100)
- Evaluasi: accuracy dan classification report (precision/recall/f1 per kelas)


## Persiapan Lingkungan
- Persyaratan:
  - Python 3.8+
  - Pip
- Instalasi dependensi (tanpa `requirements.txt`):
  ```bash
  pip install opencv-python numpy pandas scikit-learn tqdm
  ```
- (Opsional) Buat virtual environment:
  ```bash
  python -m venv venv
  # Windows
  venv\Scripts\activate
  # macOS/Linux
  source venv/bin/activate
  ```


## Struktur Dataset
Pastikan dataset mengikuti struktur direktori berikut (contoh sebagian):
```
train/
  ADONIS/
    img1.jpg
    img2.jpg
  MONARCH/
    imgA.jpg
    imgB.jpg
valid/
  ADONIS/
    img3.jpg
  MONARCH/
    imgC.jpg
test/
  ADONIS/
    img4.jpg
  MONARCH/
    imgD.jpg
```

Setiap subfolder mewakili satu kelas. Nama subfolder akan menjadi label kelas pada CSV.


## Menyiapkan File CSV: `butterflies and moths.csv`
Seluruh skrip Python di repo ini membaca daftar file dari CSV `butterflies and moths.csv` dengan kolom minimal:
- `filepaths`: jalur relatif ke file gambar (mis. `train/ADONIS/img1.jpg`)
- `labels`: nama kelas (mis. `ADONIS`)

Jika file CSV belum ada, Anda dapat membuatnya dari struktur folder di atas menggunakan snippet berikut.

Simpan sebagai `make_csv.py` atau jalankan langsung di Python shell:
```python
import os
import pandas as pd

roots = ["train", "valid", "test"]  # bisa ubah sesuai kebutuhan
rows = []
for root in roots:
    if not os.path.isdir(root):
        continue
    for label in sorted(os.listdir(root)):
        class_dir = os.path.join(root, label)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                rows.append({
                    "filepaths": os.path.join(class_dir, fname),
                    "labels": label,
                })

df = pd.DataFrame(rows)
print("Total baris:", len(df))

df.to_csv("butterflies and moths.csv", index=False)
print("CSV disimpan ke butterflies and moths.csv")
```

Catatan:
- Skrip model akan menggabungkan `os.getcwd()` dengan nilai `filepaths` di CSV. Pastikan jalurnya relatif dari root proyek.
- Jika gambar tidak terbaca (`cv2.imread` mengembalikan `None`), skrip akan mengganti fitur dengan vektor nol (39 dimensi). Pastikan path benar untuk mencegah akurasi salah.


## Menjalankan Model
Setelah `butterflies and moths.csv` tersedia dan dependensi terpasang, jalankan salah satu skrip berikut:

- Decision Tree
  ```bash
  python decision_tree.py
  ```

- K-Nearest Neighbors (KNN, k=5)
  ```bash
  python knn.py
  ```

- Random Forest (100 trees)
  ```bash
  python random_forest.py
  ```

Output yang akan ditampilkan mencakup:
- Jumlah data yang dibaca dari CSV
- Akurasi pada set uji
- Classification report per kelas (precision/recall/f1)


## Kustomisasi & Tips
- Mengubah hyperparameter:
  - `knn.py`: `KNeighborsClassifier(n_neighbors=5)` → ubah `n_neighbors`
  - `random_forest.py`: `RandomForestClassifier(n_estimators=100)` → ubah jumlah pohon atau parameter lain
  - `decision_tree.py`: tambah parameter seperti `max_depth`, `min_samples_split`, dll.
- Mengubah ukuran gambar/histogram:
  - Semua skrip menggunakan `cv2.resize(img, (128, 128))` dan histogram 12 bin per kanal.
  - Mengubah dimensi atau jumlah bin akan mengubah dimensi fitur. Pastikan konsisten di seluruh skrip.
- Stratified split memastikan distribusi kelas seimbang antara train/test.
- Reproducibility: `random_state=42` digunakan pada `train_test_split`.


## Pemecahan Masalah
- Gambar tidak terbaca (`img is None`):
  - Cek apakah jalur di CSV benar relatif terhadap root proyek.
  - Periksa izin akses file dan ekstensi gambar.
- Modul tidak ditemukan:
  - Pastikan paket telah di-install (`opencv-python`, `numpy`, `pandas`, `scikit-learn`, `tqdm`).
- Akurasi sangat rendah:
  - Pastikan CSV benar dan kelas seimbang.
  - Fitur yang digunakan sederhana; pertimbangkan menambah fitur tekstur (LBP/HOG) atau beralih ke CNN untuk peningkatan signifikan.


## Roadmap (Ide Pengembangan)
- Tambah normalisasi/standarisasi fitur (mis. `StandardScaler`) terutama untuk KNN.
- Tambah pipeline evaluasi menggunakan `valid/` sebagai validation set terpisah dari `train/` dan `test/`.
- Simpan model terlatih (pickle/joblib) dan sediakan skrip inferensi untuk satu gambar.
- Tambah `requirements.txt` dan skrip pembuat CSV otomatis.
- Eksperimen fitur tekstur (HOG, LBP) atau model CNN (transfer learning) untuk akurasi lebih tinggi.


## Lisensi
Silakan tambahkan lisensi sesuai kebutuhan proyek Anda.
