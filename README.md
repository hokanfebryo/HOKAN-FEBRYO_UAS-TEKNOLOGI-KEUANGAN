# 🥇 Dashboard Analisis & Prediksi Arah Harga Emas

Proyek Lab Fintech: dashboard keuangan interaktif berbasis **Gradio** untuk memantau kinerja dan risiko harga emas
(futures **GC=F**, Yahoo Finance, 4 Nov 2021 – 4 Nov 2026), sekaligus membandingkan **Logistic Regression**, **KNN**,
dan **Random Forest** untuk memprediksi apakah harga emas **besok naik atau turun**.

> Hanya untuk tugas kuliah, bukan saran investasi.

## Isi repository

| File | Keterangan |
|---|---|
| `dashboard_emas.ipynb` | Notebook utama untuk Google Colab (analisis + dashboard) |
| `app.py` | Versi skrip untuk dijalankan di VS Code / komputer lokal |
| `requirements.txt` | Daftar library yang dibutuhkan |
| `harga_emas_5tahun.csv` | Data harga harian emas GC=F dari Yahoo Finance (1.258 hari bursa) |

## Fitur dashboard (9 tab)

- **Ringkasan**: kartu KPI, grafik harga, prediksi hari bursa berikutnya dari 3 model
- **Data**: deskripsi variabel, langkah pra-pemrosesan, cek kualitas data, ekspor CSV
- **Pasar**: candlestick + MA/Bollinger/RSI, return, volatilitas, drawdown, Sharpe, VaR, heatmap bulanan
- **Kalkulator**: simulasi investasi emas dalam Rupiah per gram (sekali beli vs rutin bulanan)
- **Fitur**: uji beda fitur hari naik vs turun, korelasi
- **Model**: akurasi, presisi, recall, F1, ROC-AUC, confusion matrix, time-series CV, tuning
- **Backtest**: strategi berbasis prediksi vs buy & hold, dengan biaya transaksi
- **Prediksi**: prediksi per tanggal, simulasi Monte Carlo, prediksi dari file CSV
- **Validasi**: perhitungan ulang manual fitur, metrik, dan KPI

## Cara menjalankan

**Google Colab**
1. Buka [colab.research.google.com](https://colab.research.google.com) → File → Upload notebook → pilih `dashboard_emas.ipynb`.
2. Upload `harga_emas_5tahun.csv` ke panel **Files** (opsional; tanpa file, data diunduh otomatis lewat `yfinance`).
3. Runtime → Run all, lalu buka tautan `https://….gradio.live` di sel terakhir.

**VS Code / lokal**
```bash
pip install -r requirements.txt
python app.py
```
Dashboard terbuka di http://127.0.0.1:7860.

## Hasil utama

| Model | Akurasi data uji | Akurasi CV waktu (5-fold) |
|---|---|---|
| Logistic Regression | 48,79% | 54,66% |
| KNN (k = 5) | **55,24%** | 51,26% |
| Random Forest | 48,79% | 50,68% |
| *Baseline: selalu tebak Naik* | *51,21%* | |

KNN paling akurat pada data uji, tetapi keunggulannya atas baseline belum signifikan secara statistik (p = 0,11).
Arah harga emas harian sulit diprediksi hanya dari data harga dan volume.

## Teknologi

Python · Gradio · Plotly · pandas · NumPy · scikit-learn · SciPy · yfinance

## Anggota kelompok

- Nama – NIM
- Nama – NIM
- Nama – NIM
