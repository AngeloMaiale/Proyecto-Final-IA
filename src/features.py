"""Utilidades de carga de audio y extracción de características (tabular y espectral)."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from src.config import (
    DURATION_SEC,
    FMAX,
    FMIN,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE_MEL,
)


def load_audio(
    path: str | Path,
    target_sr: int = SAMPLE_RATE_MEL,
    duration: float = DURATION_SEC,
) -> np.ndarray:
    """Carga un audio como vector mono float32 de longitud fija (padding/trim)."""
    waveform, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    if sr != target_sr:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr)

    target_len = int(round(target_sr * duration))
    if len(waveform) < target_len:
        waveform = np.pad(waveform, (0, target_len - len(waveform)), mode="constant")
    elif len(waveform) > target_len:
        waveform = waveform[:target_len]

    return waveform.astype(np.float32, copy=False)


def compute_log_mel(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE_MEL,
    n_mels: int = N_MELS,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    fmin: int = FMIN,
    fmax: int = FMAX,
) -> np.ndarray:
    """Calcula el espectrograma Log-Mel en dB con forma (n_mels, n_frames)."""
    mel = librosa.feature.melspectrogram(
        y=waveform,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel.astype(np.float32)


def compute_log_mel_3ch(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE_MEL,
    n_mels: int = N_MELS,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    fmin: int = FMIN,
    fmax: int = FMAX,
) -> np.ndarray:
    """Calcula un tensor 3 canales (Log-Mel, Delta, Delta-Delta) con forma (3, n_mels, T)."""
    log_mel = compute_log_mel(
        waveform,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        fmin=fmin,
        fmax=fmax,
    )
    delta = librosa.feature.delta(log_mel)
    delta2 = librosa.feature.delta(log_mel, order=2)
    return np.stack([log_mel, delta, delta2], axis=0).astype(np.float32)


def get_classical_feature_names(n_mfcc: int = 40) -> list[str]:
    """Devuelve los nombres ordenados de los 184 descriptores acústicos clásicos."""
    names: list[str] = []
    for stat in ("mean", "std"):
        names.extend([f"mfcc_{i:02d}_{stat}" for i in range(1, n_mfcc + 1)])
    for stat in ("mean", "std"):
        names.extend([f"delta_mfcc_{i:02d}_{stat}" for i in range(1, n_mfcc + 1)])
    for feat in ("spectral_centroid", "spectral_bandwidth", "spectral_rolloff", "zcr", "rms"):
        names.extend([f"{feat}_mean", f"{feat}_std"])
    for stat in ("mean", "std"):
        names.extend([f"spectral_contrast_{b}_{stat}" for b in range(1, 8)])
    return names


def extract_classical_features(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE_MEL,
    n_mfcc: int = 40,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """Extrae 184 descriptores acústicos tabulares (MFCC + deltas + espectrales)."""
    mfcc = librosa.feature.mfcc(
        y=waveform, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length
    )
    delta_mfcc = librosa.feature.delta(mfcc)

    centroid = librosa.feature.spectral_centroid(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length
    )
    bandwidth = librosa.feature.spectral_bandwidth(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length
    )
    rolloff = librosa.feature.spectral_rolloff(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length
    )
    contrast = librosa.feature.spectral_contrast(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length
    )
    zcr = librosa.feature.zero_crossing_rate(y=waveform, frame_length=n_fft, hop_length=hop_length)
    rms = librosa.feature.rms(y=waveform, frame_length=n_fft, hop_length=hop_length)

    parts = [
        mfcc.mean(axis=1),
        mfcc.std(axis=1),
        delta_mfcc.mean(axis=1),
        delta_mfcc.std(axis=1),
        np.array([centroid.mean(), centroid.std()], dtype=np.float32),
        np.array([bandwidth.mean(), bandwidth.std()], dtype=np.float32),
        np.array([rolloff.mean(), rolloff.std()], dtype=np.float32),
        np.array([zcr.mean(), zcr.std()], dtype=np.float32),
        np.array([rms.mean(), rms.std()], dtype=np.float32),
        contrast.mean(axis=1),
        contrast.std(axis=1),
    ]
    return np.concatenate(parts).astype(np.float32)


def _extract_single_row(path: str, sr: int, n_mfcc: int) -> tuple[np.ndarray, float]:
    """Extrae features clásicas y proporción de silencio para un clip individual."""
    y = load_audio(path, target_sr=sr)
    feats = extract_classical_features(y, sr=sr, n_mfcc=n_mfcc)
    peak = float(np.max(np.abs(y)))
    silence_ratio = float(np.mean(np.abs(y) < max(0.01, 0.05 * peak)))
    return feats, silence_ratio


def extract_or_load_classical_features(
    df,
    cache_path: Path | None = None,
    sr: int = SAMPLE_RATE_MEL,
    n_mfcc: int = 40,
    n_jobs: int = -1,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extrae (o carga desde caché) la matriz (N, 184) de descriptores acústicos por clip.

    La extracción es estrictamente por clip (sin estadísticas globales entre clips),
    garantizando cero fuga de datos antes de la partición por folds.
    """
    from joblib import Parallel, delayed

    from src.config import DATA_DIR

    if cache_path is None:
        cache_path = DATA_DIR / "cache" / f"esc50_classical_{n_mfcc}mfcc_sr{sr}.npz"

    feature_names = get_classical_feature_names(n_mfcc=n_mfcc)
    expected_filenames = df["filename"].to_numpy()

    if not force and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        if np.array_equal(cached["filenames"], expected_filenames):
            return (
                cached["X"].astype(np.float32),
                cached["silence_ratio"].astype(np.float32),
                feature_names,
            )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    paths = df["audio_path"].tolist()
    results = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_extract_single_row)(p, sr, n_mfcc) for p in paths
    )
    X = np.vstack([r[0] for r in results]).astype(np.float32)
    silence_ratio = np.array([r[1] for r in results], dtype=np.float32)

    np.savez_compressed(
        cache_path,
        X=X,
        silence_ratio=silence_ratio,
        filenames=expected_filenames,
    )
    return X, silence_ratio, feature_names
