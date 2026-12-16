"""Demostración introductoria de señales en tiempo y frecuencia."""
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from ecg import filter_conditions


FILTERS = {
    "Sin filtro": "original",
    "Pasa altas": "pasa_altas",
    "Notch": "notch",
    "Pasa altas + notch": "pasa_altas_notch",
}


def amplitude_spectrum(samples, fs):
    """FFT unilateral con ventana Hann y corrección de ganancia de la ventana."""
    window = np.hanning(len(samples))
    amplitude = np.abs(np.fft.rfft(samples * window)) / window.sum()
    amplitude[1:] *= 2
    if len(samples) % 2 == 0:
        amplitude[-1] /= 2
    return np.fft.rfftfreq(len(samples), d=1 / fs), amplitude


def read_csv(upload):
    if upload.size > 5_000_000:
        raise ValueError("Usa un CSV de hasta 5 MB.")
    samples = np.loadtxt(BytesIO(upload.getvalue()), delimiter=",", ndmin=2)
    if samples.shape[1] != 1 or not 16 <= len(samples) <= 200_000:
        raise ValueError("El CSV debe tener una columna y entre 16 y 200.000 muestras.")
    if not np.isfinite(samples).all():
        raise ValueError("Todas las muestras deben ser números finitos.")
    return samples[:, 0]


st.title("Laboratorio de señales")
st.write("Construye una señal, identifica sus frecuencias y observa qué cambia al filtrarla.")
st.markdown(
    "**Para empezar la exposición:** la señal de ejemplo combina una variación lenta de **0,2 Hz**, "
    "una componente de **5 Hz** y una interferencia de **60 Hz**. Localiza los tres picos en el "
    "espectro y luego cambia la opción de filtrado."
)

with st.sidebar:
    st.header("Señal de entrada")
    source = st.radio("Origen", ["Generar señal", "Cargar CSV"])
    fs = st.number_input("Frecuencia de muestreo (Hz)", min_value=10, max_value=4000, value=360)
    nyquist = fs / 2
    example_hz = 60.0 if nyquist > 60 else nyquist * 0.8
    if source == "Generar señal":
        duration = st.slider("Duración (s)", 5, 60, 20, step=5)
        offset = st.number_input("Nivel constante", value=0.0, step=0.1)
    st.header("Filtros")
    mode = st.selectbox("Condición de salida", list(FILTERS))
    highest_cutoff = float(nyquist - 0.01)
    highpass_hz = st.number_input(
        "Corte del pasa altas (Hz)", min_value=0.01, max_value=highest_cutoff,
        value=0.5, step=0.1, format="%.2f", key=f"lab_highpass_{fs}",
        disabled=mode not in ("Pasa altas", "Pasa altas + notch"),
    )
    notch_hz = st.number_input(
        "Frecuencia del notch (Hz)", min_value=0.51, max_value=highest_cutoff,
        value=example_hz, step=1.0, format="%.2f", key=f"lab_notch_{fs}",
        disabled=mode not in ("Notch", "Pasa altas + notch"),
        help="El notch del proyecto usa Q = 30, que define la estrechez de la banda de rechazo.",
    )
    st.caption(f"Las frecuencias deben quedar por debajo de Nyquist ({nyquist:g} Hz).")

if source == "Generar señal":
    st.subheader("Componentes de la señal")
    st.caption("Puedes agregar y borrar filas. Cada fila aporta una senoide con frecuencia, amplitud y fase propias.")
    components = st.data_editor(
        [{"Frecuencia (Hz)": 0.2, "Amplitud": 0.6, "Fase (°)": 0.0},
         {"Frecuencia (Hz)": min(5.0, nyquist * 0.5), "Amplitud": 1.0, "Fase (°)": 0.0},
         {"Frecuencia (Hz)": example_hz, "Amplitud": 0.35, "Fase (°)": 0.0}],
        num_rows="dynamic", hide_index=True, key=f"lab_components_{fs}",
        column_config={
            "Frecuencia (Hz)": st.column_config.NumberColumn(min_value=0.01, format="%.2f", required=True),
            "Amplitud": st.column_config.NumberColumn(min_value=0.0, format="%.3f", required=True),
            "Fase (°)": st.column_config.NumberColumn(format="%.1f", required=True),
        },
    )
    time_s = np.arange(round(duration * fs)) / fs
    original = np.full_like(time_s, offset)
    for row in components:
        frequency, amplitude, phase = (row.get(name) for name in ("Frecuencia (Hz)", "Amplitud", "Fase (°)"))
        if None in (frequency, amplitude, phase):
            st.info("Completa la frecuencia, amplitud y fase de cada fila.")
            st.stop()
        if not np.isfinite([frequency, amplitude, phase]).all() or not 0 < frequency < nyquist or amplitude < 0:
            st.error(f"Usa frecuencias mayores que 0 y menores que {nyquist:g} Hz, amplitudes no negativas y fases finitas.")
            st.stop()
        original += amplitude * np.sin(2 * np.pi * frequency * time_s + np.deg2rad(phase))
else:
    upload = st.file_uploader("CSV de una columna numérica, sin encabezado", type="csv")
    st.caption("Indica en la barra lateral la frecuencia de muestreo real del archivo.")
    if upload is None:
        st.stop()
    try:
        original = read_csv(upload)
    except (ValueError, UnicodeError) as error:
        st.error(f"No se pudo leer la señal. {error}")
        st.stop()
    time_s = np.arange(len(original)) / fs

try:
    if mode == "Sin filtro":
        filtered = original
    else:
        conditions = filter_conditions(original, fs, notch_hz, highpass_hz, include_combined=True)
        filtered = conditions[FILTERS[mode]]
except ValueError as error:
    st.error(str(error))
    st.stop()

if not np.isfinite(filtered).all():
    st.error("La señal procesada contiene amplitudes fuera del rango numérico.")
    st.stop()

st.subheader("Comparación antes y después")
st.caption("Las gráficas de cada columna comparten escalas. El zoom temporal muestra un tramo; la FFT usa la señal completa.")
left, right = st.columns(2)
time_limit = left.number_input(
    "Mostrar los primeros segundos", min_value=0.001, max_value=float(time_s[-1]),
    value=min(2.0, float(time_s[-1])), format="%.3f", step=0.1,
    key=f"lab_time_limit_{fs}_{len(original)}",
)
freq_limit = right.number_input(
    "Frecuencia máxima visible (Hz)", min_value=0.1, max_value=float(nyquist),
    value=min(100.0, float(nyquist)), step=1.0, key=f"lab_freq_limit_{fs}",
)
show_difference = st.checkbox("Mostrar la diferencia entre la entrada y la salida")

fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex="col", sharey="col", layout="constrained")
visible = time_s <= time_limit
for row, (samples, label, color) in enumerate([
    (original, "Entrada original", "tab:blue"),
    (filtered, f"Salida · {mode}", "tab:orange"),
]):
    time_ax, freq_ax = axes[row]
    time_ax.plot(time_s[visible], samples[visible], color=color, linewidth=1)
    time_ax.set(title=f"{label} en el tiempo", ylabel="Amplitud")
    frequency, amplitude = amplitude_spectrum(samples, fs)
    band = frequency <= freq_limit
    freq_ax.plot(frequency[band], amplitude[band], color=color, linewidth=1)
    freq_ax.set(title=f"{label} en frecuencia", ylabel="Amplitud FFT")
    if mode in ("Pasa altas", "Pasa altas + notch") and highpass_hz <= freq_limit:
        freq_ax.axvline(highpass_hz, color="tab:purple", linestyle=":", label=f"Corte {highpass_hz:g} Hz")
    if mode in ("Notch", "Pasa altas + notch") and notch_hz <= freq_limit:
        freq_ax.axvline(notch_hz, color="0.35", linestyle="--", label=f"Notch {notch_hz:g} Hz")
    handles, _ = freq_ax.get_legend_handles_labels()
    if handles:
        freq_ax.legend()
    time_ax.grid(alpha=0.22)
    freq_ax.grid(alpha=0.22)
axes[1, 0].set(xlabel="Tiempo (s)", xlim=(0, time_limit))
axes[1, 1].set(xlabel="Frecuencia (Hz)", xlim=(0, freq_limit), ylim=(0, None))
st.pyplot(fig)
plt.close(fig)

if show_difference:
    fig, ax = plt.subplots(figsize=(11, 2.5), layout="constrained")
    ax.plot(time_s[visible], (original - filtered)[visible], color="tab:purple")
    ax.set(xlabel="Tiempo (s)", ylabel="Diferencia", xlim=(0, time_limit), title="Entrada − salida")
    ax.grid(alpha=0.22)
    st.pyplot(fig)
    plt.close(fig)

with st.expander("Guion breve para pasar al ECG", expanded=True):
    st.markdown(
        "1. **Sin filtro.** En el tiempo se ven todas las oscilaciones juntas. "
        "En la FFT de la señal de ejemplo se distinguen las tres frecuencias.\n"
        "2. **Notch en 60 Hz.** Baja ese pico y se suaviza la oscilación rápida.\n"
        "3. **Pasa altas en 0,5 Hz.** Reduce la ondulación lenta de 0,2 Hz. "
        "Puedes limitar el eje del espectro a 3 Hz para verla mejor.\n"
        "4. **Ambos filtros.** Aplica primero el pasa altas y luego el notch. "
        "La componente de 5 Hz se conserva en gran medida.\n"
        "5. **Aplicación al ECG.** En la página ECG, compara qué frecuencias cambian "
        "y si el filtrado modifica la detección de QRS."
    )
