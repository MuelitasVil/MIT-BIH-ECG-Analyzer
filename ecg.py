"""Análisis ECG para el lote y la aplicación."""
from io import BytesIO

import numpy as np
from scipy import signal
from scipy.io import wavfile


# Etiquetas de latido que se evaluarán en MIT-BIH.
BEAT_LABELS = set("N L R B A a J S V r F e j n E / f Q".split())


def reference_beats(annotation, start, stop):
    return np.asarray(
        [sample - start for sample, label in zip(annotation.sample, annotation.symbol)
         if start <= sample < stop and label in BEAT_LABELS],
        dtype=int,
    )


def filter_conditions(ecg, fs, notch_hz, highpass_hz=0.5, *, include_combined=False):
    if not np.isfinite(ecg).all():
        raise ValueError("La señal contiene muestras no finitas.")
    if not 0.5 < notch_hz < fs / 2:
        raise ValueError("La frecuencia del notch debe quedar entre 0,5 Hz y Nyquist.")
    if not 0 < highpass_hz < fs / 2:
        raise ValueError("El corte del pasa altas debe estar entre 0 Hz y Nyquist.")
    highpass = signal.butter(2, highpass_hz, "highpass", fs=fs, output="sos")
    b, a = signal.iirnotch(notch_hz, 30, fs=fs)
    highpass_ecg = signal.sosfiltfilt(highpass, ecg)
    conditions = {
        "original": ecg,
        "pasa_altas": highpass_ecg,
        "notch": signal.filtfilt(b, a, ecg),
    }
    if include_combined:
        conditions["pasa_altas_notch"] = signal.filtfilt(b, a, highpass_ecg)
    return conditions


def detect_qrs(ecg, fs):
    """Detector exploratorio con energía de la pendiente y ajuste local."""
    slope = np.diff(ecg, prepend=ecg[0])
    width = max(1, round(0.10 * fs))
    energy = signal.fftconvolve(slope**2, np.ones(width) / width, mode="same")
    floor, peak_level = np.percentile(energy, [50, 95])
    if peak_level <= floor:
        return np.empty(0, dtype=int)
    peaks, _ = signal.find_peaks(
        energy, distance=max(1, round(0.25 * fs)),
        prominence=0.25 * (peak_level - floor),
    )
    radius = max(1, round(0.08 * fs))
    refined = []
    for peak in peaks:
        left = max(0, peak - radius)
        window = ecg[left:peak + radius + 1]
        refined.append(left + np.argmax(np.abs(window - np.median(window))))
    return np.unique(np.asarray(refined, dtype=int))


def rr_bpm(beats, fs):
    if len(beats) < 2:
        return None
    return float(60 * fs / np.diff(beats).mean())


def autocorr_bpm(ecg, fs):
    """Estima un período dominante entre 0,3 y 2 s."""
    centered = ecg - ecg.mean()
    acf = signal.correlate(centered, centered, mode="full", method="fft")[len(ecg)-1:]
    if acf[0] <= 0:
        return None
    acf /= acf[0]
    peaks, _ = signal.find_peaks(acf)
    peaks = peaks[(peaks >= 0.3 * fs) & (peaks <= 2 * fs)]
    if not len(peaks):
        return None
    lag = peaks[np.argmax(acf[peaks])]
    return float(60 * fs / lag) if acf[lag] >= 0.15 else None


def detection_metrics(reference, predicted, fs):
    """Emparejamiento cronológico uno a uno dentro de ±150 ms."""
    tolerance = round(0.15 * fs)
    i = j = tp = 0
    while i < len(reference) and j < len(predicted):
        delta = predicted[j] - reference[i]
        if delta < -tolerance:
            j += 1
        elif delta > tolerance:
            i += 1
        else:
            tp += 1
            i += 1
            j += 1
    fp, fn = len(predicted) - tp, len(reference) - tp
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "sensibilidad_pct": 100 * tp / (tp + fn) if tp + fn else None,
        "precision_pct": 100 * tp / (tp + fp) if tp + fp else None,
        "f1_pct": 200 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def spectrum(ecg, fs):
    return signal.welch(ecg, fs=fs, nperseg=min(len(ecg), round(4 * fs)))


def analyze(ecg, fs, notch_hz, reference=None, *, highpass_hz=0.5, include_combined=False):
    if len(ecg) < 5 * fs:
        raise ValueError("Selecciona un segmento de al menos cinco segundos.")
    reference_bpm = None if reference is None else rr_bpm(reference, fs)
    qrs_mask = np.zeros(len(ecg), dtype=bool)
    if reference is not None:
        radius = round(0.12 * fs)
        for beat in reference:
            qrs_mask[max(0, beat - radius):beat + radius + 1] = True
    results = []
    conditions = filter_conditions(ecg, fs, notch_hz, highpass_hz, include_combined=include_combined)
    for name, filtered in conditions.items():
        peaks = detect_qrs(filtered, fs)
        bpm_rr = rr_bpm(peaks, fs)
        bpm_acf = autocorr_bpm(filtered, fs)
        freq, psd = spectrum(filtered, fs)
        band = np.abs(freq - notch_hz) <= 1
        row = {
            "condicion": name, "detectados": len(peaks),
            "fc_rr_lpm": bpm_rr, "fc_autocorr_lpm": bpm_acf,
            "fc_referencia_lpm": reference_bpm,
            "error_rr_lpm": abs(bpm_rr - reference_bpm)
            if bpm_rr is not None and reference_bpm is not None else None,
            "error_autocorr_lpm": abs(bpm_acf - reference_bpm)
            if bpm_acf is not None and reference_bpm is not None else None,
            "rmse_cerca_qrs_mv": float(np.sqrt(np.mean((filtered[qrs_mask] - ecg[qrs_mask])**2)))
            if qrs_mask.any() else None,
            "potencia_banda_notch": float(psd[band].sum() * (freq[1] - freq[0])),
        }
        if reference is not None:
            row.update(detection_metrics(reference, peaks, fs))
        results.append((row, filtered, peaks))
    return results


def wav_bytes(ecg, fs, speed, *, gain_db=0.0, beat_samples=None):
    """Sonifica la forma de onda o los instantes detectados como pulsos tonales."""
    sample_rate = 16000
    n = max(1, round(len(ecg) * sample_rate / (fs * speed)))
    if beat_samples is None:
        audio = signal.resample(ecg - ecg.mean(), n)
    else:
        audio = np.zeros(n)
        pulse_time = np.arange(round(0.10 * sample_rate)) / sample_rate
        pulse = np.sin(2 * np.pi * 180 * pulse_time) * np.hanning(len(pulse_time))
        for sample in beat_samples:
            start = round(sample * sample_rate / (fs * speed))
            end = min(start + len(pulse), n)
            if start < end:
                audio[start:end] += pulse[:end - start]

    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = 0.9 * audio / peak
        audio *= 10 ** (gain_db / 20)
        if gain_db > 0:
            # Compresión suave para elevar niveles bajos sin recortar picos.
            magnitude = np.abs(audio)
            above_knee = np.maximum(magnitude - 0.90, 0.0)
            limited = np.minimum(magnitude, 0.90) + 0.09 * np.tanh(above_knee / 0.09)
            audio = np.copysign(limited, audio)
    result = BytesIO()
    wavfile.write(result, sample_rate, np.int16(np.round(32767 * audio)))
    return result.getvalue()
