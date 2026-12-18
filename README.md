# Prediksi Bike Sharing Demand — Streamlit ML App (Kelompok 12)

Aplikasi web interaktif untuk EDA, diagnostik 10 masalah kritis data, PCA fitur cuaca, perbandingan model regresi & klasterisasi (adaptasi Bab 3–7 buku *Implementasi Algoritma Machine Learning Berbasis Web dengan Framework Streamlit*), serta prediksi penyewaan sepeda per jam.

## Anggota Kelompok 12 (05TPLE013 — Universitas Pamulang)
- Muhamad Viktor (241011400941)
- Sayid Abdullah (241011401766)
- Muhamad Fikri (241011403011)

## Cara Menjalankan Lokal
1. Aktifkan virtual environment dan instal dependensi: `pip install -r requirements.txt`
2. Pastikan `train.csv` dari Kaggle berada di `data/train.csv`.
3. Latih dan simpan artefak model: `python train_model.py`
4. Jalankan aplikasi: `streamlit run app.py`