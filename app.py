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
    highpass_hz = st.number_input("Corte del pasa altas (Hz)", min_value=0.05,
                                 max_value=179.0, value=0.5, step=0.1, format="%.2f")
    speed = st.slider("Velocidad de sonificación", 1, 20, 8)
    audio_mode = st.selectbox("Modo de audio", ["Forma de onda ECG", "Pulsos QRS audibles"],
                              help="Para escuchar el ritmo a 1×, elige los pulsos QRS.")
    gain_db = st.slider("Ganancia del audio (dB)", 0, 24, 0, step=3,
                        help="Con ganancia positiva se comprimen los picos para evitar saturación.")

if not (header and data):
    st.info("Selecciona los archivos .hea y .dat de un mismo registro.")
    st.stop()

try:
    record, reference, reference_symbols = load_segment(header, data, annotations, channel, start, duration)
    ecg = record.p_signal[:, 0]
    results = analyze(ecg, record.fs, notch, reference,
                      highpass_hz=highpass_hz, include_combined=True)
except (OSError, ValueError, IndexError, TypeError, EOFError) as exc:
    st.error(str(exc))
    st.stop()

labels = {
    "original": "Original",
    "pasa_altas": f"Pasa altas · {highpass_hz:g} Hz",
    "notch": f"Notch · {notch} Hz",
    "pasa_altas_notch": f"Pasa altas + notch · {highpass_hz:g} Hz y {notch} Hz",
}
st.subheader(f"Canal {record.sig_name[0]}")
st.dataframe([row for row, _, _ in results], hide_index=True)
if reference is None:
    st.caption("Carga el archivo .atr para comparar las detecciones con las anotaciones de referencia.")
selected = st.selectbox("Señal para visualizar y escuchar", list(labels), format_func=labels.get)
_, filtered, peaks = next(item for item in results if item[0]["condicion"] == selected)

t = start + np.arange(len(ecg)) / record.fs
st.subheader("ECG en el tiempo")
view_modes = ["Segmento completo", "Rango personalizado"]
if len(peaks) >= 2:
    view_modes.append("Un intervalo R–R")
view = st.radio("Vista temporal", view_modes, horizontal=True)
first, stop = 0, len(t)
if view == "Rango personalizado":
    segment_end = round(start + len(t) / record.fs, 2)
    left_s, right_s = st.slider(
        "Rango a mostrar (s)", min_value=float(start), max_value=segment_end,
        value=(float(start), segment_end), step=0.01, format="%.2f",
        key=f"time_window_{record.record_name}_{start}_{len(t)}",
    )
    first = min(round((left_s - start) * record.fs), len(t) - 2)
    stop = min(len(t), max(first + 2, round((right_s - start) * record.fs) + 1))
elif view == "Un intervalo R–R":
    beat_pair = st.selectbox(
        "Selecciona dos latidos consecutivos", range(len(peaks) - 1),
        format_func=lambda i: f"Latidos {i+1} y {i+2} · {t[peaks[i]]:.3f} a {t[peaks[i+1]]:.3f} s",
    )
    first, stop = int(peaks[beat_pair]), int(peaks[beat_pair + 1]) + 1
    st.caption(f"Duración del intervalo R–R: {t[stop - 1] - t[first]:.3f} s.")

visible = slice(first, stop)
show_residual = selected != "original" and st.checkbox("Mostrar diferencia: original − filtrada")
if show_residual:
    fig, (ax, residual_ax) = plt.subplots(
        2, 1, figsize=(11, 5), sharex=True, gridspec_kw={"height_ratios": [2, 1]},
        layout="constrained",
    )
else:
    fig, ax = plt.subplots(figsize=(11, 3.2), layout="constrained")

if selected != "original":
    ax.plot(t[visible], ecg[visible], linewidth=1.15, label="Original")
ax.plot(t[visible], filtered[visible], linewidth=1.0,
        linestyle="--" if selected != "original" else "-",
        color="tab:orange" if selected != "original" else "tab:blue", label=labels[selected])
visible_peaks = peaks[(peaks >= first) & (peaks < stop)]
ax.scatter(t[visible_peaks], filtered[visible_peaks], label="Detectados", marker="x",
           color="darkorange", zorder=3)
if reference is not None:
    visible_ref = reference[(reference >= first) & (reference < stop)]
    ax.scatter(t[visible_ref], filtered[visible_ref], facecolors="none",
               edgecolors="teal", label="Referencia", zorder=3)
ax.set(ylabel=f"Amplitud ({record.units[0]})", xlim=(t[first], t[stop - 1]))
ax.grid(alpha=0.2)
ax.legend()
if show_residual:
    residual_ax.plot(t[visible], ecg[visible] - filtered[visible], color="tab:purple", linewidth=1)
    residual_ax.axhline(0, color="0.5", linewidth=0.7)
    residual_ax.set(xlabel="Tiempo (s)", ylabel=f"Diferencia ({record.units[0]})",
                    title="Original − filtrada")
    residual_ax.grid(alpha=0.2)
else:
    ax.set_xlabel("Tiempo (s)")
st.pyplot(fig)
plt.close(fig)
st.caption("El rango actúa como un acercamiento visual. El análisis y el audio usan el segmento cargado.")

st.subheader("Espectros por condición")
max_frequency = min(100, record.fs / 2)
zoom_low = st.checkbox("Ampliar frecuencias bajas",
                       help="Muestra el entorno del corte del pasa altas.")
limit = min(max_frequency, max(3.0, 2 * highpass_hz)) if zoom_low else max_frequency
fig, axes = plt.subplots(len(results), 1, figsize=(11, 2.6 * len(results)), sharex=True, sharey=True,
                         layout="constrained")
colors = {
    "original": "tab:blue",
    "pasa_altas": "tab:orange",
    "notch": "tab:green",
    "pasa_altas_notch": "tab:purple",
}
for ax, (row, series, _) in zip(axes, results):
    key = row["condicion"]
    frequency, power = spectrum(series, record.fs)
    visible = frequency <= limit
    power_db = 10 * np.log10(np.maximum(power[visible], np.finfo(float).tiny))
    ax.plot(frequency[visible], power_db, color=colors[key], linewidth=1.2)
    if notch <= limit:
        ax.axvline(notch, linestyle="--", color="0.45", linewidth=1)
    if highpass_hz <= limit:
        ax.axvline(highpass_hz, linestyle=":", color="tab:orange", linewidth=1)
    ax.set_title(labels[key], loc="left")
    ax.grid(alpha=0.2)
axes[-1].set(xlabel="Frecuencia (Hz)", xlim=(0, limit))
fig.supylabel("PSD (dB re 1 mV²/Hz)")
st.pyplot(fig)
plt.close(fig)
st.caption("Línea gris discontinua: frecuencia del notch. Línea naranja punteada: corte del pasa altas. "
           "Las referencias se muestran cuando están dentro del rango visible.")

use_pulses = audio_mode == "Pulsos QRS audibles"
if use_pulses and not len(peaks):
    st.info("No se detectaron QRS en este segmento para generar pulsos audibles.")
audio = wav_bytes(filtered, record.fs, speed, gain_db=gain_db,
                  beat_samples=peaks if use_pulses else None)
st.audio(audio, format="audio/wav")
st.download_button("Descargar WAV", audio, "ecg_sonificado.wav", "audio/wav")
if use_pulses:
    st.caption(f"A {speed}×, cada QRS detectado activa un tono de 180 Hz. A 1× se conserva el ritmo del ECG.")
else:
    st.caption(f"Forma de onda a {speed}×. La velocidad cambia la duración y el tono del audio.")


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
