# Speaker Recognition — Streamlit

Aplikasi speaker recognition berbasis **MFCC + Dynamic Time Warping (DTW)**, diadaptasi dari notebook analisis yang disediakan.

## Fitur

- Upload dataset audio dalam format ZIP.
- Membaca file WAV dari folder speaker.
- Metadata dan exploratory data analysis (EDA).
- Ekstraksi MFCC.
- Pembagian train/test per speaker.
- Klasifikasi DTW dengan template per speaker.
- Accuracy, balanced accuracy, precision, recall, F1-score, classification report, dan confusion matrix.
- Analisis kesalahan dan unduhan hasil dalam ZIP.

## Struktur dataset

Nama folder speaker harus sesuai pola `Speaker0026` atau `Speaker_0001`.

```text
audio_dataset.zip
└── audio_8s_50_speakers/
    ├── Speaker0001/
    │   ├── audio_001.wav
    │   └── audio_002.wav
    ├── Speaker0002/
    │   ├── audio_001.wav
    │   └── audio_002.wav
    └── ...
```

Folder dataset boleh berada di dalam satu folder induk di dalam ZIP. Aplikasi akan mencari folder speaker secara rekursif.

## Menjalankan secara lokal

Disarankan menggunakan Python 3.10 atau 3.11.

```bash
git clone <URL_REPOSITORY>
cd <NAMA_REPOSITORY>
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

## Deploy ke Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, dan file README ini ke GitHub.
2. Buka https://share.streamlit.io/ dan login dengan GitHub.
3. Pilih **Create app**, lalu pilih repository dan branch.
4. Isi **Main file path** dengan `app.py`.
5. Klik **Deploy**.
6. Setelah aplikasi aktif, unggah dataset ZIP melalui aplikasi.

Dataset tidak perlu dimasukkan ke repository GitHub.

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

## Struktur repository

```text
.
├── app.py
├── requirements.txt
└── README.md
```
