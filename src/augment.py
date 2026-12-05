"""Aumentaciones de audio y espectrograma aplicadas exclusivamente en entrenamiento."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torchaudio.transforms as T


def augment_waveform(
    wave: np.ndarray,
    rng: np.random.Generator,
    max_shift_frac: float = 0.25,
    gain_db_range: tuple[float, float] = (-6.0, 6.0),
    noise_p: float = 0.5,
    noise_snr_range: tuple[float, float] = (15.0, 35.0),
) -> np.ndarray:
    """Aplica desplazamiento circular, ganancia aleatoria y ruido gaussiano calibrado por SNR."""
    y = wave.copy()

    # 1. Desplazamiento temporal circular (invarianza a la posición del evento en los 5 s)
    if max_shift_frac > 0:
        max_shift = int(len(y) * max_shift_frac)
        shift = int(rng.integers(-max_shift, max_shift + 1))
        if shift != 0:
            y = np.roll(y, shift)

    # 2. Escalado de ganancia en dB
    gain_db = float(rng.uniform(gain_db_range[0], gain_db_range[1]))
    y = y * float(10.0 ** (gain_db / 20.0))

    # 3. Ruido gaussiano aditivo calibrado según SNR objetivo
    if rng.random() < noise_p:
        sig_power = float(np.mean(y**2))
        if sig_power > 1e-10:
            snr_db = float(rng.uniform(noise_snr_range[0], noise_snr_range[1]))
            noise_power = sig_power / (10.0 ** (snr_db / 10.0))
            noise = rng.normal(0.0, np.sqrt(noise_power), size=y.shape).astype(np.float32)
            y = y + noise

    return np.clip(y, -1.0, 1.0).astype(np.float32, copy=False)


def gpu_augment_waveforms(
    waves: torch.Tensor,
    max_shift_frac: float = 0.25,
    gain_db_range: tuple[float, float] = (-6.0, 6.0),
    noise_p: float = 0.5,
    noise_snr_range: tuple[float, float] = (15.0, 35.0),
) -> torch.Tensor:
    """Aumentación vectorizada en GPU sobre un mini-batch de ondas (B, L) — solo Train."""
    bsz, length = waves.shape
    device = waves.device
    y = waves.clone()

    # 1. Desplazamiento temporal circular aleatorio por muestra
    if max_shift_frac > 0:
        max_shift = int(length * max_shift_frac)
        shifts = torch.randint(-max_shift, max_shift + 1, (bsz,), device=device)
        idx = (torch.arange(length, device=device).unsqueeze(0) - shifts.unsqueeze(1)) % length
        y = torch.gather(y, dim=1, index=idx)

    # 2. Ganancia aleatoria en dB por muestra
    gain_db = torch.empty((bsz, 1), device=device).uniform_(gain_db_range[0], gain_db_range[1])
    y = y * torch.pow(10.0, gain_db / 20.0)

    # 3. Ruido gaussiano aditivo calibrado por SNR (con probabilidad noise_p por muestra)
    apply_mask = (torch.rand((bsz, 1), device=device) < noise_p).float()
    sig_power = (y**2).mean(dim=1, keepdim=True).clamp(min=1e-10)
    snr_db = torch.empty((bsz, 1), device=device).uniform_(noise_snr_range[0], noise_snr_range[1])
    noise_std = torch.sqrt(sig_power / torch.pow(10.0, snr_db / 10.0))
    y = y + apply_mask * noise_std * torch.randn_like(y)

    return y.clamp(-1.0, 1.0)


class SpecAugment(nn.Module):
    """Enmascaramiento SpecAugment (frecuencia y tiempo) sobre tensores (B, C, F, T)."""

    def __init__(
        self,
        freq_mask_param: int = 16,
        time_mask_param: int = 24,
        n_freq_masks: int = 2,
        n_time_masks: int = 2,
    ) -> None:
        super().__init__()
        self.freq_masks = nn.ModuleList(
            [
                T.FrequencyMasking(freq_mask_param=freq_mask_param, iid_masks=True)
                for _ in range(n_freq_masks)
            ]
        )
        self.time_masks = nn.ModuleList(
            [
                T.TimeMasking(time_mask_param=time_mask_param, iid_masks=True)
                for _ in range(n_time_masks)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        # torchaudio masking opera sobre las dos últimas dimensiones (..., freq, time)
        out = x
        for fm in self.freq_masks:
            out = fm(out)
        for tm in self.time_masks:
            out = tm(out)
        return out


def apply_mixup(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 0.4,
    p: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Aplica Mixup en un mini-batch; devuelve (x_mix, y_a, y_b, lam)."""
    if alpha <= 0.0 or torch.rand(1).item() > p:
        return x, y, y, 1.0

    lam = float(np.random.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)
    perm = torch.randperm(x.size(0), device=x.device)
    x_mix = lam * x + (1.0 - lam) * x[perm]
    return x_mix, y, y[perm], lam


def mixup_criterion(
    criterion: nn.Module,
    logits: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    """Pérdida combinada para Mixup (compatible con label smoothing)."""
    if lam >= 1.0:
        return criterion(logits, y_a)
    return lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)
