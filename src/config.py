"""Configuración central, rutas, hiperparámetros de audio y reproducibilidad."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# Rutas del proyecto
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ESC50_DIR = DATA_DIR / "esc50"
ESC50_AUDIO_DIR = ESC50_DIR / "audio"
ESC50_META_CSV = ESC50_DIR / "meta" / "esc50.csv"
CUSTOM_AUDIO_DIR = DATA_DIR / "custom_test"

ASSETS_DIR = PROJECT_ROOT / "assets"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

# URL oficial de ESC-50
ESC50_ZIP_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"

# Reproducibilidad
SEED = 42

# Parámetros estándar de procesamiento de audio
ESC50_NATIVE_SR = 44_100
DURATION_SEC = 5.0

# Parámetros para espectrogramas Log-Mel (Exp 1-4)
SAMPLE_RATE_MEL = 22_050
N_SAMPLES_MEL = int(SAMPLE_RATE_MEL * DURATION_SEC)
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
FMIN = 20
FMAX = SAMPLE_RATE_MEL // 2

# Parámetros para AST (Exp 5)
SAMPLE_RATE_AST = 16_000
N_SAMPLES_AST = int(SAMPLE_RATE_AST * DURATION_SEC)
AST_MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"

# Referencia publicada del paper original (Piczak, 2015)
HUMAN_ACCURACY_BENCHMARK = 0.813

# 5 macro-categorías oficiales de ESC-50 (10 clases cada una)
MACRO_CATEGORIES: dict[str, list[str]] = {
    "Animales": [
        "dog",
        "rooster",
        "pig",
        "cow",
        "frog",
        "cat",
        "hen",
        "insects",
        "sheep",
        "crow",
    ],
    "Naturaleza y agua": [
        "rain",
        "sea_waves",
        "crackling_fire",
        "crickets",
        "chirping_birds",
        "water_drops",
        "wind",
        "pouring_water",
        "toilet_flush",
        "thunderstorm",
    ],
    "Humanos (no habla)": [
        "crying_baby",
        "sneezing",
        "clapping",
        "breathing",
        "coughing",
        "footsteps",
        "laughing",
        "brushing_teeth",
        "snoring",
        "drinking_sipping",
    ],
    "Interiores / Domésticos": [
        "door_wood_knock",
        "mouse_click",
        "keyboard_typing",
        "door_wood_creaks",
        "can_opening",
        "washing_machine",
        "vacuum_cleaner",
        "clock_alarm",
        "clock_tick",
        "glass_breaking",
    ],
    "Exteriores / Urbanos": [
        "helicopter",
        "chainsaw",
        "siren",
        "car_horn",
        "engine",
        "train",
        "church_bells",
        "airplane",
        "fireworks",
        "hand_saw",
    ],
}

MACRO_NAMES = list(MACRO_CATEGORIES.keys())
CATEGORY_TO_MACRO: dict[str, str] = {
    cat: macro for macro, cats in MACRO_CATEGORIES.items() for cat in cats
}
MACRO_TO_ID: dict[str, int] = {macro: idx for idx, macro in enumerate(MACRO_NAMES)}


def ensure_dirs() -> None:
    """Crea las carpetas de trabajo necesarias si no existen."""
    for path in (DATA_DIR, ASSETS_DIR, CHECKPOINTS_DIR, RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = SEED) -> None:
    """Fija semillas para reproducibilidad en Python, NumPy y PyTorch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
    except ImportError:
        pass


def get_device_summary() -> dict[str, object]:
    """Devuelve información del dispositivo CUDA/CPU disponible."""
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        info: dict[str, object] = {
            "torch_version": torch.__version__,
            "cuda_available": cuda_ok,
            "cuda_version": torch.version.cuda,
            "device": "cuda" if cuda_ok else "cpu",
        }
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["vram_gb"] = round(props.total_memory / (1024**3), 2)
            info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
        return info
    except ImportError:
        return {"torch_version": None, "cuda_available": False, "device": "cpu"}
