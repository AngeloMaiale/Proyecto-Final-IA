"""Datasets PyTorch con caché de ondas y frontend GPU Log-Mel sin data leakage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio.functional as AF
import torchaudio.transforms as T
from torch.utils.data import Dataset

from src.augment import SpecAugment, augment_waveform
from src.config import (
    DATA_DIR,
    DURATION_SEC,
    FMAX,
    FMIN,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE_MEL,
    SEED,
)
from src.features import load_audio


def load_or_cache_waveforms(
    df: pd.DataFrame,
    target_sr: int = SAMPLE_RATE_MEL,
    duration: float = DURATION_SEC,
    cache_path: Path | None = None,
    force: bool = False,
) -> np.ndarray:
    """Carga (o cachea en disco) todos los clips de audio como matriz float32 (N, samples)."""
    if cache_path is None:
        cache_path = DATA_DIR / "cache" / f"esc50_waves_sr{target_sr}.npy"

    meta_path = cache_path.with_suffix(".filenames.npy")
    expected_fnames = df["filename"].to_numpy()

    if not force and cache_path.exists() and meta_path.exists():
        cached_fnames = np.load(meta_path, allow_pickle=True)
        if np.array_equal(cached_fnames, expected_fnames):
            return np.load(cache_path)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(round(target_sr * duration))
    waves = np.empty((len(df), n_samples), dtype=np.float32)
    for i, path in enumerate(df["audio_path"].tolist()):
        waves[i] = load_audio(path, target_sr=target_sr, duration=duration)

    np.save(cache_path, waves)
    np.save(meta_path, expected_fnames)
    return waves


class WaveformDataset(Dataset):
    """Dataset en memoria sobre formas de onda con aumentación opcional solo en Train."""

    def __init__(
        self,
        waveforms: np.ndarray,
        targets: np.ndarray,
        augment: bool = False,
        seed: int = SEED,
    ) -> None:
        self.waveforms = waveforms
        self.targets = targets.astype(np.int64)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        wave = self.waveforms[idx]
        if self.augment:
            wave = augment_waveform(wave, self.rng)
        return torch.from_numpy(wave.copy()), int(self.targets[idx])


class LogMelFrontend(nn.Module):
    """Convierte ondas (B, L) en tensores Log-Mel normalizados (B, C, n_mels, T) en GPU.

    Soporta 1 canal (Log-Mel) o 3 canales (Log-Mel, Delta, Delta-Delta).
    Las estadísticas de normalización (mean, std) se ajustan EXCLUSIVAMENTE sobre el fold
    de entrenamiento para evitar cualquier fuga de información.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE_MEL,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
        n_mels: int = N_MELS,
        f_min: float = FMIN,
        f_max: float = FMAX,
        n_channels: int = 1,
        use_spec_augment: bool = False,
        freq_mask_param: int = 16,
        time_mask_param: int = 24,
    ) -> None:
        super().__init__()
        if n_channels not in (1, 3):
            raise ValueError("n_channels debe ser 1 (Log-Mel) o 3 (Log-Mel + Delta + Delta2).")
        self.n_channels = n_channels
        self.mel = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            power=2.0,
        )
        self.to_db = T.AmplitudeToDB(stype="power", top_db=80.0)
        self.spec_aug = (
            SpecAugment(freq_mask_param=freq_mask_param, time_mask_param=time_mask_param)
            if use_spec_augment
            else None
        )
        self.register_buffer("spec_mean", torch.zeros(1, n_channels, 1, 1))
        self.register_buffer("spec_std", torch.ones(1, n_channels, 1, 1))

    def _raw_spec(self, waveforms: torch.Tensor) -> torch.Tensor:
        # Cálculo en float32 para estabilidad numérica en FFT y log-dB
        with torch.amp.autocast(device_type=waveforms.device.type, enabled=False):
            wav32 = waveforms.float()
            mel = self.mel(wav32)
            log_mel = self.to_db(mel)  # (B, n_mels, T)
            if self.n_channels == 1:
                return log_mel.unsqueeze(1)
            d1 = AF.compute_deltas(log_mel)
            d2 = AF.compute_deltas(d1)
            return torch.stack([log_mel, d1, d2], dim=1)  # (B, 3, n_mels, T)

    @torch.no_grad()
    def fit_normalization(
        self,
        train_waveforms: np.ndarray,
        device: torch.device,
        batch_size: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Calcula media y desviación estándar por canal solo en el conjunto de entrenamiento."""
        self.eval()
        n_total = 0
        sum_c = torch.zeros(self.n_channels, device=device, dtype=torch.float64)
        sum_sq_c = torch.zeros(self.n_channels, device=device, dtype=torch.float64)

        for start in range(0, len(train_waveforms), batch_size):
            batch = torch.from_numpy(train_waveforms[start : start + batch_size]).to(device)
            spec = self._raw_spec(batch)  # (B, C, F, T)
            b, c, f, t = spec.shape
            flat = spec.double().permute(1, 0, 2, 3).reshape(c, -1)
            sum_c += flat.sum(dim=1)
            sum_sq_c += (flat**2).sum(dim=1)
            n_total += b * f * t

        mean = (sum_c / n_total).float().view(1, self.n_channels, 1, 1)
        var = (sum_sq_c / n_total) - (sum_c / n_total) ** 2
        std = torch.sqrt(torch.clamp(var, min=1e-6)).float().view(1, self.n_channels, 1, 1)

        self.spec_mean.copy_(mean)
        self.spec_std.copy_(std)
        return mean, std

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        spec = self._raw_spec(waveforms)
        spec = (spec - self.spec_mean) / self.spec_std
        if self.training and self.spec_aug is not None:
            spec = self.spec_aug(spec)
        return spec
