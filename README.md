# Speaker Recognition — Streamlit

Aplikasi speaker recognition berbasis **MFCC + Dynamic Time Warping (DTW)**, diadaptasi dari notebook analisis yang disediakan.  
Dataset : https://www.kaggle.com/datasets/vjcalling/speaker-recognition-audio-dataset

## Fitur

- Upload dataset audio dalam format ZIP.
- Membaca file WAV dari folder speaker.
- Metadata dan exploratory data analysis (EDA).
- Ekstraksi MFCC.
- Pembagian train/test per speaker.
- Klasifikasi DTW dengan template per speaker.
- Accuracy, balanced accuracy, precision, recall, F1-score, classification report, dan confusion matrix.
- Analisis kesalahan dan unduhan hasil dalam ZIP.

## Menjalankan secara lokal

Disarankan menggunakan Python 3.10 atau 3.11.

```bash
git clone Faruq871/Speaker_Recognition-with-Streamlit
cd Faruq871/Speaker_Recognition-with-Streamlit
python -m venv .venv
```

Aktifkan environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies dan jalankan:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi akan terbuka di `http://localhost:8501`.

## Parameter default

| Parameter | Default |
|---|---:|
| Target sample rate | 16,000 Hz |
| Durasi maksimum | 8 detik |
| MFCC | 13 |
| N_FFT | 1,024 |
| Hop length | 1,024 |
| Test size | 20% |
| Template per speaker | 2 |
| DTW band radius | 0.15 |
| Random state | 42 |

Parameter default mengikuti notebook sumber.

## Catatan komputasi dan metodologi

- Semua file WAV berlabel speaker dipakai untuk metadata dan ekstraksi MFCC.
- Pembagian train/test dilakukan di dalam setiap speaker.
- Dua template training dipilih per speaker secara default; semua file test dibandingkan dengan template tersebut.
- DTW menggunakan Sakoe-Chiba band.
- Evaluasi berbasis file. Jika beberapa potongan audio berasal dari rekaman sumber yang sama, kemiripan sumber dapat memengaruhi hasil.
- Proses DTW dapat memerlukan waktu dan memori cukup besar, terutama ketika jumlah file dan speaker meningkat.
- Batas ukuran upload dan kapasitas runtime mengikuti konfigurasi platform deployment. Untuk dataset besar, gunakan server dengan RAM dan ruang penyimpanan memadai.
