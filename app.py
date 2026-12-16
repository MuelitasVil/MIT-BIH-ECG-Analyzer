"""Aplicación local para explorar registros MIT-BIH en formato WFDB."""
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import wfdb

from ecg import analyze, reference_beats, spectrum, wav_bytes


def load_segment(header, data, annotations, channel, start_s, duration_s):
    # Se admiten encabezados MIT-BIH de un único archivo de señal local.
    name = Path(header.name).stem
    if not re.fullmatch(r"[0-9]{3}", name) or data.name != f"{name}.dat":
        raise ValueError("El encabezado y los datos deben compartir un ID de tres dígitos.")
    if annotations and annotations.name != f"{name}.atr":
        raise ValueError("El archivo de anotaciones debe tener el mismo ID.")
    lines = [line.split("#", 1)[0].split() for line in header.getvalue().decode("ascii").splitlines()]
    lines = [line for line in lines if line]
    if not lines or lines[0][:2] != [name, "2"] or len(lines) != 3:
        raise ValueError("Se espera un encabezado MIT-BIH de dos canales.")
    if any(line[0] != data.name or len(line) < 9 or line[1] != "212" for line in lines[1:]):
        raise ValueError("Los dos canales deben usar el mismo archivo .dat en formato 212.")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for upload in (header, data, annotations):
            if upload is not None:
                (root / upload.name).write_bytes(upload.getvalue())
        base = str(root / name)
        meta = wfdb.rdheader(base)
        if meta.fs != 360:
            raise ValueError("Se espera la frecuencia de muestreo MIT-BIH de 360 Hz.")
        start = round(start_s * meta.fs)
        stop = min(start + round(duration_s * meta.fs), meta.sig_len)
        if stop - start < 5 * meta.fs:
            raise ValueError("El segmento debe contener al menos cinco segundos disponibles.")
        record = wfdb.rdrecord(base, channels=[channel], sampfrom=start, sampto=stop)
        ann = wfdb.rdann(base, "atr") if annotations else None
        ref = reference_beats(ann, start, stop) if ann is not None else None
        symbols = ({sample - start: symbol
                    for sample, symbol in zip(ann.sample, ann.symbol)
                    if start <= sample < stop} if ann is not None else {})
        return record, ref, symbols


st.set_page_config(page_title="MIT-BIH ECG Analyzer", layout="wide")
st.title("MIT-BIH ECG Analyzer")
st.write("Explora la señal, compara filtros y escucha una sonificación del segmento.")
st.caption("Prototipo académico. Las métricas describen el procesamiento y no constituyen un diagnóstico clínico.")

left, center, right = st.columns(3)
header = left.file_uploader("Encabezado (.hea)", type="hea")
data = center.file_uploader("Señal (.dat)", type="dat")
annotations = right.file_uploader("Anotaciones opcionales (.atr)", type="atr")
with st.sidebar:
    channel = st.selectbox("Canal", [0, 1], format_func=lambda i: f"Canal {i+1}")
    start = st.number_input("Inicio (s)", min_value=0, value=0)
    duration = st.slider("Duración (s)", 5, 120, 15)
    notch = st.selectbox("Frecuencia del notch (Hz)", [60, 30])
    speed = st.slider("Velocidad de sonificación", 1, 20, 8)

if not (header and data):
    st.info("Selecciona los archivos .hea y .dat de un mismo registro.")
    st.stop()

try:
    record, reference, reference_symbols = load_segment(header, data, annotations, channel, start, duration)
    ecg = record.p_signal[:, 0]
    results = analyze(ecg, record.fs, notch, reference)
except (OSError, ValueError, IndexError, TypeError, EOFError) as exc:
    st.error(str(exc))
    st.stop()

labels = {"original": "Original", "pasa_altas": "Pasa altas", "notch": "Notch"}
st.subheader(f"Canal {record.sig_name[0]}")
st.dataframe([row for row, _, _ in results], hide_index=True)
if reference is None:
    st.caption("Carga el archivo .atr para comparar las detecciones con las anotaciones de referencia.")
selected = st.selectbox("Señal para visualizar y escuchar", list(labels), format_func=labels.get)
_, filtered, peaks = next(item for item in results if item[0]["condicion"] == selected)

t = start + np.arange(len(ecg)) / record.fs
fig, ax = plt.subplots(figsize=(11, 3))
if selected != "original":
    ax.plot(t, ecg, linewidth=0.85, alpha=0.6, label="Original")
ax.plot(t, filtered, linewidth=0.85, label=labels[selected])
ax.scatter(t[peaks], filtered[peaks], label="Detectados", marker="x", color="darkorange")
if reference is not None:
    ax.scatter(t[reference], filtered[reference], facecolors="none",
               edgecolors="teal", label="Referencia")
ax.set(xlabel="Tiempo (s)", ylabel=f"Amplitud ({record.units[0]})")
ax.legend()
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 3))
for row, series, _ in results:
    frequency, power = spectrum(series, record.fs)
    ax.plot(frequency, 10 * np.log10(np.maximum(power, np.finfo(float).tiny)),
            label=labels[row["condicion"]])
ax.axvline(notch, linestyle="--", color="gray", linewidth=1)
ax.set(xlabel="Frecuencia (Hz)", ylabel="PSD (dB re 1 mV²/Hz)", xlim=(0, min(100, record.fs / 2)))
ax.legend()
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

audio = wav_bytes(filtered, record.fs, speed)
st.audio(audio, format="audio/wav")
st.download_button("Descargar WAV", audio, "ecg_sonificado.wav", "audio/wav")
st.caption(f"Reproducción a {speed}×. La velocidad cambia la duración y el tono de la señal audible.")


st.subheader("Clasificación experimental de latidos")
st.caption("Modelo CNN+MLP de Rinil Parmar. Las etiquetas corresponden a latidos individuales.")
if record.sig_name[0].strip().upper() != "MLII":
    st.info("Selecciona la derivación MLII para habilitar el clasificador.")
elif st.checkbox("Clasificar los latidos del segmento"):
    from classifier import DESCRIPTIONS, REFERENCE_GROUPS, classify_beats, load_model

    @st.cache_resource
    def cached_model():
        return load_model()

    use_annotations = reference is not None and st.checkbox("Centrar en los latidos anotados (.atr)")
    trials = (np.asarray([p for p in reference if reference_symbols.get(p) in REFERENCE_GROUPS])
              if use_annotations else peaks)
    # El modelo recibe la señal original. El filtro puede cambiar las posiciones detectadas.
    entries = classify_beats(cached_model(), ecg, trials)
    if not entries:
        st.info("El segmento no contiene latidos con una ventana completa y variable de 256 muestras.")
    else:
        st.write(f"Latidos clasificados: {len(entries)} de {len(trials)} posiciones disponibles.")
        counts = Counter(label for _, label, _ in entries)
        st.dataframe([
            {"Grupo": label, "Descripción": DESCRIPTIONS[label], "Latidos": n}
            for label, n in sorted(counts.items())
        ], hide_index=True)
        rows = []
        for sample, label, score in entries:
            row = {"Tiempo (s)": round(float(t[sample]), 3), "Grupo estimado": label,
                   "Puntuación del modelo": round(score, 3)}
            if use_annotations:
                row["Grupo .atr"] = REFERENCE_GROUPS[reference_symbols[sample]]
            rows.append(row)
        st.dataframe(rows, hide_index=True)
        if use_annotations:
            matches = sum(row["Grupo estimado"] == row["Grupo .atr"] for row in rows)
            st.write(f"Concordancia descriptiva: {matches}/{len(rows)} ({matches / len(rows):.1%}).")
        chart, axis = plt.subplots(figsize=(11, 3))
        axis.plot(t, ecg, color="0.45", linewidth=0.85)
        for label in counts:
            indices = [sample for sample, predicted, _ in entries if predicted == label]
            axis.scatter(t[indices], ecg[indices], s=20, label=label)
        axis.set(xlabel="Tiempo (s)", ylabel=f"Amplitud ({record.units[0]})")
        axis.legend(title="Grupo estimado")
        chart.tight_layout()
        st.pyplot(chart)
        plt.close(chart)
    st.caption("Uso académico. El registro puede haber formado parte del entrenamiento. "
               "El resumen por grupos no establece un diagnóstico clínico.")
