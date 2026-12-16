"""Clasificación experimental de latidos MIT-BIH con el CNN+MLP de Rinil Parmar."""
from pathlib import Path

import numpy as np
import torch

from model.cnn import ECGCNN

LABELS = ("N", "S", "V", "F", "Q")
DESCRIPTIONS = {
    "N": "Grupo normal o no ectópico",
    "S": "Ectópico supraventricular",
    "V": "Ectópico ventricular",
    "F": "Latido de fusión",
    "Q": "No clasificable o estimulado",
}
REFERENCE_GROUPS = {
    symbol: group
    for group, symbols in {"N": "N L R e j", "S": "A a J S", "V": "V E",
                           "F": "F", "Q": "/ f Q"}.items()
    for symbol in symbols.split()
}
HALF_WINDOW = 128


def load_model():
    path = Path(__file__).resolve().parent / "model" / "cnn_mlp_weights.pth"
    model = ECGCNN(num_classes=len(LABELS))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def classify_beats(model, ecg, centers):
    samples, windows = [], []
    for center in centers:
        left, right = center - HALF_WINDOW, center + HALF_WINDOW
        if left < 0 or right > len(ecg):
            continue
        window = ecg[left:right]
        std = window.std()
        if not np.isfinite(window).all() or std <= 1e-8:
            continue
        samples.append(center)
        windows.append((window - window.mean()) / (std + 1e-8))
    if not windows:
        return []
    inputs = torch.from_numpy(np.asarray(windows, dtype=np.float32)[:, None, :])
    with torch.inference_mode():
        scores, classes = model(inputs).softmax(dim=1).max(dim=1)
    return [(sample, LABELS[index], score)
            for sample, index, score in zip(samples, classes.tolist(), scores.tolist())]
