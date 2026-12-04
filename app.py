from __future__ import annotations

import io
import re
import zipfile
import tempfile
import warnings
from pathlib import Path
from collections import defaultdict

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import soundfile as sf
import streamlit as st
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, classification_report, confusion_matrix
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

st.set_page_config(
    page_title="Speaker Recognition | MFCC + DTW",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

SPEAKER_PATTERN = re.compile(r"^speaker_?\d+$", re.IGNORECASE)


def speaker_from_path(path: Path) -> str | None:
    for parent in path.parents:
        if SPEAKER_PATTERN.fullmatch(parent.name):
            return parent.name
    return None


def extract_zip(uploaded_file) -> Path:
    """Extract an uploaded ZIP safely into a temporary directory."""
    temp_dir = Path(tempfile.mkdtemp(prefix="speaker_recognition_"))
    root = temp_dir.resolve()

    with zipfile.ZipFile(io.BytesIO(uploaded_file.getvalue())) as archive:
        for member in archive.infolist():
            target = (temp_dir / member.filename).resolve()
            if root not in target.parents and target != root:
                raise ValueError("ZIP berisi path yang tidak aman.")
        archive.extractall(temp_dir)

    return temp_dir


def load_dataset(dataset_dir: Path):
    wav_paths = sorted(
        (p for p in dataset_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".wav"),
        key=lambda p: str(p).lower(),
    )
    files_by_speaker = defaultdict(list)
    unmatched = []

    for path in wav_paths:
        speaker = speaker_from_path(path)
        if speaker is None:
            unmatched.append(str(path.relative_to(dataset_dir)))
        else:
            files_by_speaker[speaker].append(path)

    files_by_speaker = {
        speaker: sorted(paths, key=lambda p: str(p).lower())
        for speaker, paths in sorted(files_by_speaker.items())
    }

    records, failures = [], []
    for path in wav_paths:
        speaker = speaker_from_path(path)
        if speaker is None:
            continue
        try:
            info = sf.info(str(path))
            records.append({
                "path": str(path),
                "speaker": speaker,
                "file_name": path.name,
                "duration_sec": info.frames / info.samplerate if info.samplerate else 0,
                "sample_rate": info.samplerate,
                "channels": info.channels,
                "frames": info.frames,
                "size_MB": path.stat().st_size / (1024 ** 2),
            })
        except Exception as exc:
            failures.append({"path": str(path), "error": repr(exc)})

    return wav_paths, files_by_speaker, pd.DataFrame(records), pd.DataFrame(failures), unmatched


def extract_features(meta: pd.DataFrame, target_sr: int, seconds: float,
                     n_mfcc: int, n_fft: int, hop_length: int, progress):
    features, records, failures = {}, [], []
    rows = meta.to_dict("records")

    for i, row in enumerate(rows):
        try:
            signal, sr = librosa.load(
                row["path"], sr=target_sr, mono=True, duration=seconds
            )
            if len(signal) == 0:
                raise ValueError("Audio kosong.")
            if len(signal) < n_fft:
                signal = np.pad(signal, (0, n_fft - len(signal)))

            mfcc = librosa.feature.mfcc(
                y=signal, sr=sr, n_mfcc=n_mfcc,
                n_fft=n_fft, hop_length=hop_length
            ).astype(np.float32)
            features[row["path"]] = mfcc
            records.append(row)
        except Exception as exc:
            failures.append({
                "path": row["path"], "speaker": row["speaker"], "error": repr(exc)
            })
        progress.progress((i + 1) / max(len(rows), 1), text=f"Ekstraksi MFCC: {i+1}/{len(rows)}")

    return features, pd.DataFrame(records), pd.DataFrame(failures)


def dtw_distance(mfcc_a, mfcc_b, band_rad: float) -> float:
    accumulated_cost, path = librosa.sequence.dtw(
        X=mfcc_a, Y=mfcc_b, metric="euclidean",
        global_constraints=True, band_rad=band_rad
    )
    return float(accumulated_cost[-1, -1] / max(len(path), 1))


def run_classification(feature_meta, features, test_size, templates_per_speaker,
                       band_rad, random_state, progress):
    rng = np.random.default_rng(random_state)
    train_indices, test_indices = [], []

    for speaker, group in feature_meta.groupby("speaker"):
        indices = group.index.to_numpy().copy()
        rng.shuffle(indices)
        n_test = max(1, int(round(len(indices) * test_size)))
        n_train = len(indices) - n_test
        if n_train < templates_per_speaker:
            raise ValueError(
                f"{speaker} hanya memiliki {len(indices)} audio MFCC. "
                f"Minimal perlu {templates_per_speaker + 1} file."
            )
        test_indices.extend(indices[:n_test])
        train_indices.extend(indices[n_test:])

    train_meta = feature_meta.loc[train_indices].copy().reset_index(drop=True)
    test_meta = feature_meta.loc[test_indices].copy().reset_index(drop=True)

    reference_records = []
    for speaker, group in train_meta.groupby("speaker"):
        chosen = group.sample(n=templates_per_speaker, random_state=random_state)
        reference_records.extend(chosen.to_dict("records"))
    reference_meta = pd.DataFrame(reference_records).reset_index(drop=True)

    if test_meta.empty or reference_meta.empty:
        raise ValueError("Data train/test tidak mencukupi.")

    reference_items = reference_meta.to_dict("records")
    test_items = test_meta.to_dict("records")
    predictions, distance_rows = [], []
    total = len(test_items)

    for i, test_row in enumerate(test_items):
        test_feature = features[test_row["path"]]
        best_by_speaker = defaultdict(lambda: np.inf)

        for ref_row in reference_items:
            dist = dtw_distance(
                test_feature, features[ref_row["path"]], band_rad
            )
            speaker = ref_row["speaker"]
            if dist < best_by_speaker[speaker]:
                best_by_speaker[speaker] = dist

        predicted = min(best_by_speaker, key=best_by_speaker.get)
        predictions.append({
            "path": test_row["path"],
            "actual": test_row["speaker"],
            "predicted": predicted,
            "best_distance": best_by_speaker[predicted],
        })
        distance_rows.append({
            "path": test_row["path"],
            "actual": test_row["speaker"],
            **best_by_speaker,
        })
        progress.progress((i + 1) / total, text=f"Klasifikasi DTW: {i+1}/{total}")

    return (
        train_meta, reference_meta, test_meta,
        pd.DataFrame(predictions), pd.DataFrame(distance_rows)
    )


def fig_to_png(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return buffer.getvalue()


def build_outputs(data: dict) -> bytes:
    """Create downloadable ZIP containing tables, plots and summary."""
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, frame in data["tables"].items():
            archive.writestr(f"hasil/{name}", frame.to_csv(index=False).encode("utf-8-sig"))
        for name, content in data["figures"].items():
            archive.writestr(f"hasil/{name}", content)
        archive.writestr("hasil/executive_summary.txt", data["summary"].encode("utf-8"))
    output.seek(0)
    return output.getvalue()


def analyze(dataset_dir: Path, settings: dict):
    wav_paths, files_by_speaker, meta, failed_meta, unmatched = load_dataset(dataset_dir)
    if meta.empty:
        raise ValueError("Tidak ada file WAV berlabel speaker yang berhasil dibaca.")
    expected = settings["expected_speakers"]
    if expected > 0 and len(files_by_speaker) != expected:
        raise ValueError(
            f"Diharapkan {expected} speaker, tetapi terdeteksi {len(files_by_speaker)}. "
            "Ubah pengaturan jumlah speaker atau periksa struktur folder."
        )
    if len(files_by_speaker) < 2:
        raise ValueError("Dataset harus memiliki minimal dua folder speaker.")

    progress = st.progress(0, text="Memulai ekstraksi fitur...")
    features, feature_meta, feature_failures = extract_features(
        meta, settings["target_sr"], settings["audio_seconds"],
        settings["n_mfcc"], settings["n_fft"], settings["hop_length"], progress
    )
    progress.empty()

    if feature_meta.empty:
        raise ValueError("Tidak ada audio yang berhasil diekstraksi MFCC.")
    if feature_meta["speaker"].nunique() != len(files_by_speaker):
        missing = sorted(set(files_by_speaker) - set(feature_meta["speaker"].unique()))
        raise ValueError(f"MFCC gagal diproses untuk speaker: {missing}")

    progress = st.progress(0, text="Menyiapkan klasifikasi DTW...")
    train_meta, reference_meta, test_meta, results, distance_results = run_classification(
        feature_meta, features, settings["test_size"],
        settings["templates_per_speaker"], settings["band_rad"],
        settings["random_state"], progress
    )
    progress.empty()

    labels = sorted(feature_meta["speaker"].unique())
    y_true, y_pred = results["actual"], results["predicted"]
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision (Macro)": precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "Recall (Macro)": recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "F1-Score (Macro)": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "Precision (Weighted)": precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "Recall (Weighted)": recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "F1-Score (Weighted)": f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
    }
    metrics_df = pd.DataFrame({"Metrik": metrics.keys(), "Nilai": metrics.values()})
    report_df = pd.DataFrame(classification_report(
        y_true, y_pred, labels=labels, zero_division=0, output_dict=True
    )).T
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels).rename_axis("actual")
    cm_norm = np.divide(cm, cm.sum(axis=1, keepdims=True),
                        out=np.zeros_like(cm, dtype=float),
                        where=cm.sum(axis=1, keepdims=True) != 0) * 100
    cm_percent_df = pd.DataFrame(cm_norm, index=labels, columns=labels).rename_axis("actual")
    wrong = results[results["actual"] != results["predicted"]].copy()
    confusion_pairs = (
        wrong.groupby(["actual", "predicted"]).size().reset_index(name="jumlah")
        .sort_values("jumlah", ascending=False)
    )
    per_speaker = report_df.reindex(labels)[
        ["precision", "recall", "f1-score", "support"]
    ].sort_values("recall")

    speaker_summary = meta.groupby("speaker").agg(
        jumlah_file=("path", "count"),
        rata_rata_durasi=("duration_sec", "mean"),
        median_durasi=("duration_sec", "median"),
        total_durasi=("duration_sec", "sum"),
        ukuran_total_MB=("size_MB", "sum"),
        sample_rate_unik=("sample_rate", "nunique"),
    ).sort_index()

    best_speaker = per_speaker["recall"].idxmax()
    worst_speaker = per_speaker["recall"].idxmin()
    summary = f"""EXECUTIVE SUMMARY — SPEAKER RECOGNITION MFCC + DTW

DATA
- File WAV ditemukan: {len(wav_paths):,}
- File metadata berhasil dibaca: {len(meta):,}
- Speaker terdeteksi: {meta['speaker'].nunique()}
- Total durasi: {meta['duration_sec'].sum()/3600:.2f} jam
- Audio diproses mono pada {settings['target_sr']} Hz, maksimal {settings['audio_seconds']} detik.

METODE
- MFCC: {settings['n_mfcc']} koefisien
- Train/test: {1-settings['test_size']:.0%}/{settings['test_size']:.0%} per speaker
- Template DTW per speaker: {settings['templates_per_speaker']}
- Sakoe-Chiba band radius: {settings['band_rad']}
- File MFCC berhasil: {len(feature_meta):,}
- Training pool: {len(train_meta):,}; template: {len(reference_meta):,}; testing: {len(test_meta):,}

HASIL
""" + "\n".join(f"- {key}: {value:.4f}" for key, value in metrics.items()) + f"""

- Prediksi benar: {len(results)-len(wrong):,}
- Prediksi salah: {len(wrong):,}
- Recall tertinggi: {best_speaker} ({per_speaker.loc[best_speaker, 'recall']:.4f})
- Recall terendah: {worst_speaker} ({per_speaker.loc[worst_speaker, 'recall']:.4f})

KETERBATASAN
Evaluasi menggunakan pembagian berbasis file. Jika beberapa potongan berasal dari rekaman
asli yang sama, kemiripan sumber dapat memengaruhi hasil. Performa ini belum membuktikan
kemampuan pada seluruh kondisi perekaman atau sebagai sistem autentikasi.
"""
    figures = {}

    fig, ax = plt.subplots(figsize=(12, max(6, len(speaker_summary) * 0.22)))
    sns.barplot(data=speaker_summary.reset_index(), y="speaker", x="jumlah_file", ax=ax, color="steelblue")
    ax.set(title="Jumlah Rekaman Audio per Speaker", xlabel="Jumlah file WAV", ylabel="Speaker")
    figures["eda_jumlah_file_per_speaker.png"] = fig_to_png(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(meta["duration_sec"], bins=25, kde=True, ax=ax)
    ax.set(title="Distribusi Durasi Audio", xlabel="Durasi (detik)", ylabel="Jumlah file")
    figures["eda_distribusi_durasi.png"] = fig_to_png(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    meta["sample_rate"].value_counts().sort_index().plot(kind="bar", ax=ax)
    ax.set(title="Distribusi Sample Rate Audio", xlabel="Sample rate (Hz)", ylabel="Jumlah file")
    figures["eda_sample_rate.png"] = fig_to_png(fig)

    sample = meta.sample(1, random_state=settings["random_state"]).iloc[0]
    signal, sr = librosa.load(sample["path"], sr=settings["target_sr"], mono=True,
                              duration=settings["audio_seconds"])
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    librosa.display.waveshow(signal, sr=sr, ax=axes[0])
    axes[0].set_title(f"Waveform — {sample['speaker']}")
    mel = librosa.feature.melspectrogram(
        y=signal, sr=sr, n_fft=settings["n_fft"],
        hop_length=settings["hop_length"], n_mels=64
    )
    librosa.display.specshow(librosa.power_to_db(mel, ref=np.max), sr=sr,
                             hop_length=settings["hop_length"],
                             x_axis="time", y_axis="mel", ax=axes[1])
    axes[1].set_title("Mel Spectrogram")
    figures["contoh_waveform_mel_spectrogram.png"] = fig_to_png(fig)

    first_path = feature_meta.iloc[0]["path"]
    fig, ax = plt.subplots(figsize=(11, 4))
    librosa.display.specshow(features[first_path], x_axis="time",
                             sr=settings["target_sr"], hop_length=settings["hop_length"], ax=ax)
    fig.colorbar(ax.collections[0], ax=ax, format="%+2.0f")
    ax.set_title(f"MFCC — {feature_meta.iloc[0]['speaker']}")
    figures["contoh_visualisasi_mfcc.png"] = fig_to_png(fig)

    fig, axes = plt.subplots(1, 2, figsize=(22, 9))
    sns.heatmap(cm, ax=axes[0], cmap="Blues", annot=False,
                xticklabels=labels, yticklabels=labels)
    axes[0].set_title("Confusion Matrix — Counts")
    sns.heatmap(cm_norm, ax=axes[1], cmap="YlGnBu", annot=False,
                xticklabels=labels, yticklabels=labels, vmin=0, vmax=100)
    axes[1].set_title("Normalized Confusion Matrix (%)")
    for ax in axes:
        ax.set_xlabel("Predicted Speaker")
        ax.set_ylabel("Actual Speaker")
        ax.tick_params(axis="x", labelrotation=90, labelsize=5)
        ax.tick_params(axis="y", labelrotation=0, labelsize=5)
    figures["confusion_matrix_evaluasi.png"] = fig_to_png(fig)

    tables = {
        "metadata_seluruh_audio.csv": meta,
        "file_gagal_dibaca.csv": failed_meta,
        "ringkasan_per_speaker.csv": speaker_summary.reset_index(),
        "mfcc_file_gagal.csv": feature_failures,
        "data_train_pool.csv": train_meta,
        "template_referensi_dtw.csv": reference_meta,
        "data_test.csv": test_meta,
        "hasil_prediksi_dtw.csv": results,
        "jarak_dtw_per_speaker.csv": distance_results,
        "metrik_evaluasi.csv": metrics_df,
        "classification_report.csv": report_df.reset_index(names="speaker"),
        "confusion_matrix_counts.csv": cm_df.reset_index(),
        "confusion_matrix_percentage.csv": cm_percent_df.reset_index(),
        "performa_per_speaker.csv": per_speaker.reset_index(names="speaker"),
        "pasangan_speaker_tertukar.csv": confusion_pairs,
    }

    return {
        "meta": meta, "speaker_summary": speaker_summary,
        "feature_meta": feature_meta, "train_meta": train_meta,
        "reference_meta": reference_meta, "test_meta": test_meta,
        "results": results, "distance_results": distance_results,
        "metrics": metrics, "metrics_df": metrics_df,
        "report_df": report_df, "cm": cm, "cm_percent": cm_norm,
        "cm_df": cm_df, "cm_percent_df": cm_percent_df,
        "wrong": wrong, "confusion_pairs": confusion_pairs,
        "per_speaker": per_speaker, "figures": figures,
        "tables": tables, "summary": summary,
        "sample_audio_path": sample["path"],
        "sample_audio_speaker": sample["speaker"],
    }


st.title("🎙️ Speaker Recognition")
st.caption("Identifikasi speaker menggunakan Mel-Frequency Cepstral Coefficients (MFCC) dan Dynamic Time Warping (DTW).")

with st.sidebar:
    st.header("Pengaturan")
    st.markdown("**Parameter audio dan MFCC**")
    expected_speakers = st.number_input(
        "Jumlah speaker yang diharapkan (0 = otomatis)", min_value=0, max_value=500,
        value=50, step=1, help="Gunakan 0 jika jumlah speaker ingin dideteksi otomatis."
    )
    target_sr = st.selectbox("Target sample rate", [16000, 22050, 44100], index=0)
    audio_seconds = st.slider("Durasi maksimum audio (detik)", 1, 20, 8)
    n_mfcc = st.select_slider("Jumlah koefisien MFCC", options=[13, 20, 40], value=13)
    n_fft = st.selectbox("N_FFT", [512, 1024, 2048], index=1)
    hop_length = st.selectbox("Hop length", [256, 512, 1024], index=2)
    st.divider()
    st.markdown("**Pengaturan evaluasi**")
    test_size = st.slider("Proporsi data test", 0.10, 0.40, 0.20, 0.05)
    templates = st.number_input("Template per speaker", min_value=1, max_value=10, value=2)
    band_rad = st.slider("DTW Sakoe-Chiba band radius", 0.05, 0.50, 0.15, 0.05)
    random_state = st.number_input("Random state", min_value=0, max_value=99999, value=42)
    st.caption("Parameter default mengikuti konfigurasi notebook sumber.")

st.subheader("1. Unggah dataset")
st.write(
    "Unggah satu file ZIP yang berisi folder untuk setiap speaker. "
    "Nama folder harus mengikuti pola `Speaker0026` atau `Speaker_0001`, "
    "dan setiap folder berisi file audio WAV."
)
uploaded = st.file_uploader("Dataset audio (.zip)", type=["zip"])

with st.expander("Contoh struktur folder yang didukung"):
    st.code(
        "audio_dataset.zip\n"
        "└── audio_8s_50_speakers/\n"
        "    ├── Speaker0001/\n"
        "    │   ├── audio_001.wav\n"
        "    │   └── audio_002.wav\n"
        "    ├── Speaker0002/\n"
        "    │   ├── audio_001.wav\n"
        "    │   └── audio_002.wav\n"
        "    └── ...",
        language="text",
    )

if uploaded:
    st.info(f"File diterima: {uploaded.name} ({uploaded.size / (1024**2):.2f} MB)")

run = st.button("🚀 Jalankan analisis", type="primary", disabled=uploaded is None, use_container_width=True)

if run and uploaded:
    settings = {
        "expected_speakers": int(expected_speakers),
        "target_sr": int(target_sr),
        "audio_seconds": float(audio_seconds),
        "n_mfcc": int(n_mfcc),
        "n_fft": int(n_fft),
        "hop_length": int(hop_length),
        "test_size": float(test_size),
        "templates_per_speaker": int(templates),
        "band_rad": float(band_rad),
        "random_state": int(random_state),
    }
    try:
        with st.spinner("Mengekstrak dataset ZIP..."):
            dataset_dir = extract_zip(uploaded)
        with st.spinner("Menjalankan ekstraksi MFCC dan klasifikasi DTW. Waktu proses bergantung pada jumlah audio."):
            st.session_state["analysis_result"] = analyze(dataset_dir, settings)
            st.session_state["analysis_settings"] = settings
        st.success("Analisis selesai.")
    except Exception as exc:
        st.error(f"Analisis gagal: {exc}")
        st.exception(exc)

data = st.session_state.get("analysis_result")

if data:
    st.divider()
    st.subheader("2. Ringkasan hasil")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah speaker", f"{data['meta']['speaker'].nunique():,}")
    m2.metric("File audio", f"{len(data['meta']):,}")
    m3.metric("Accuracy", f"{data['metrics']['Accuracy']:.2%}")
    m4.metric("Macro F1-score", f"{data['metrics']['F1-Score (Macro)']:.4f}")

    tabs = st.tabs(["Overview", "EDA", "MFCC", "Evaluasi", "Analisis Kesalahan", "Prediksi"])
    with tabs[0]:
        st.markdown("#### Executive summary")
        st.text(data["summary"])
        st.markdown("#### Metrik evaluasi")
        st.dataframe(data["metrics_df"].style.format({"Nilai": "{:.4f}"}), use_container_width=True)
        st.markdown("#### Metadata audio")
        st.dataframe(data["meta"].drop(columns=["path"]), use_container_width=True, height=300)

    with tabs[1]:
        st.markdown("#### Ringkasan per speaker")
        st.dataframe(data["speaker_summary"], use_container_width=True)
        for title, filename in [
            ("Jumlah rekaman per speaker", "eda_jumlah_file_per_speaker.png"),
            ("Distribusi durasi audio", "eda_distribusi_durasi.png"),
            ("Distribusi sample rate", "eda_sample_rate.png"),
            ("Contoh waveform dan Mel spectrogram", "contoh_waveform_mel_spectrogram.png"),
        ]:
            st.markdown(f"#### {title}")
            st.image(data["figures"][filename], use_container_width=True)

    with tabs[2]:
        st.markdown("#### Contoh MFCC")
        st.image(data["figures"]["contoh_visualisasi_mfcc.png"], use_container_width=True)
        st.write(
            f"Contoh audio berasal dari **{data['sample_audio_speaker']}**. "
            "MFCC merepresentasikan karakteristik spektral suara dalam bentuk koefisien."
        )

    with tabs[3]:
        st.markdown("#### Confusion matrix")
        st.image(data["figures"]["confusion_matrix_evaluasi.png"], use_container_width=True)
        st.markdown("#### Classification report")
        st.dataframe(data["report_df"].round(4), use_container_width=True, height=450)
        st.markdown("#### Performa per speaker (recall terendah terlebih dahulu)")
        st.dataframe(data["per_speaker"].round(4), use_container_width=True)

    with tabs[4]:
        st.metric("Prediksi salah", f"{len(data['wrong']):,}")
        if data["wrong"].empty:
            st.success("Tidak ada kesalahan prediksi pada data testing.")
        else:
            st.markdown("#### Prediksi yang salah")
            st.dataframe(data["wrong"].drop(columns=["path"]), use_container_width=True)
            st.markdown("#### Pasangan speaker yang paling sering tertukar")
            st.dataframe(data["confusion_pairs"], use_container_width=True)

    with tabs[5]:
        st.markdown("#### Hasil prediksi data testing")
        st.dataframe(data["results"].drop(columns=["path"]), use_container_width=True, height=450)
        st.download_button(
            "⬇️ Unduh hasil prediksi CSV",
            data=data["results"].to_csv(index=False).encode("utf-8-sig"),
            file_name="hasil_prediksi_dtw.csv",
            mime="text/csv",
        )

    st.divider()
    st.subheader("3. Unduh seluruh hasil analisis")
    st.write("Paket ZIP berisi metadata, ringkasan speaker, hasil prediksi, metrik, classification report, confusion matrix, visualisasi, dan executive summary.")
    st.download_button(
        "⬇️ Download seluruh hasil (ZIP)",
        data=build_outputs(data),
        file_name="speaker_recognition_mfcc_dtw_results.zip",
        mime="application/zip",
        type="primary",
        use_container_width=True,
    )

st.divider()
st.caption("Metode: MFCC + DTW | Evaluasi berbasis file-level split | Hasil bukan sistem autentikasi biometrik.")
