"""Motor unificado de entrenamiento PyTorch en CUDA (AMP bf16, Mixup, Early Stopping y CV 3-1-1)."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.augment import apply_mixup, gpu_augment_waveforms, mixup_criterion
from src.config import CHECKPOINTS_DIR, RESULTS_DIR, SEED, seed_everything
from src.dataset import LogMelFrontend
from src.eval_utils import evaluate_oof_predictions, save_experiment_result
from src.models import count_parameters
from src.splits import get_311_folds


@dataclass
class TrainConfig:
    """Hiperparámetros de entrenamiento compartidos para modelos espectrales 2D."""

    exp_id: str
    model_name: str
    epochs: int = 70
    batch_size: int = 32
    lr: float = 1e-3
    lr_backbone: float | None = None
    weight_decay: float = 1e-2
    label_smoothing: float = 0.05
    patience: int = 18
    use_wave_aug: bool = False
    use_spec_aug: bool = False
    mixup_alpha: float = 0.0
    mixup_p: float = 0.5
    n_channels: int = 1
    seed: int = SEED


def _amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


@torch.no_grad()
def precompute_normalized_specs(
    frontend: LogMelFrontend,
    waveforms_subset: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> torch.Tensor:
    """Precalcula espectrogramas limpios normalizados (sin augmentation) una sola vez por fold."""
    frontend.eval()
    chunks = []
    for start in range(0, len(waveforms_subset), batch_size):
        batch = torch.from_numpy(waveforms_subset[start : start + batch_size]).to(device)
        spec = frontend(batch)
        chunks.append(spec.cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def predict_spec_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Evalúa un DataLoader de espectrogramas precalculados devolviendo (probs, targets, avg_loss)."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    all_probs = []
    all_targets = []
    loss_sum = 0.0
    n_items = 0
    amp_dt = _amp_dtype(device)

    for specs, targets in loader:
        specs = specs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=device.type == "cuda"):
            logits = model(specs)
            loss = criterion(logits, targets)
        probs = torch.softmax(logits.float(), dim=1)
        all_probs.append(probs.cpu().numpy())
        all_targets.append(targets.cpu().numpy())
        loss_sum += float(loss.item()) * len(targets)
        n_items += len(targets)

    return np.vstack(all_probs), np.concatenate(all_targets), loss_sum / max(n_items, 1)


def run_5fold_spectral_experiment(
    df: pd.DataFrame,
    waveforms: np.ndarray,
    model_builder: Callable[[], nn.Module],
    cfg: TrainConfig,
    device: torch.device | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Ejecuta CV 3-1-1 completo (5 folds sin leakage), guarda checkpoints e historial."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_dir = CHECKPOINTS_DIR / cfg.exp_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir = RESULTS_DIR / cfg.exp_id
    res_dir.mkdir(parents=True, exist_ok=True)

    fname_to_idx = {fn: i for i, fn in enumerate(df["filename"])}
    y_all = df["target"].to_numpy()

    oof_preds = np.zeros(len(df), dtype=int)
    oof_probs = np.zeros((len(df), 50), dtype=np.float32)
    all_histories: dict[str, list[dict[str, float]]] = {}
    best_epochs: list[int] = []
    infer_ms_list: list[float] = []
    peak_vram_mb = 0.0
    n_trainable = 0
    n_total = 0

    amp_dt = _amp_dtype(device)
    use_scaler = device.type == "cuda" and amp_dt == torch.float16

    t_exp_start = time.perf_counter()

    for split in get_311_folds(df):
        seed_everything(cfg.seed + split.test_fold)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        tr_idx = np.array([fname_to_idx[fn] for fn in split.train_df["filename"]])
        va_idx = np.array([fname_to_idx[fn] for fn in split.val_df["filename"]])
        te_idx = np.array([fname_to_idx[fn] for fn in split.test_df["filename"]])

        frontend = LogMelFrontend(
            n_channels=cfg.n_channels,
            use_spec_augment=cfg.use_spec_aug,
        ).to(device)
        # Normalización ajustada EXCLUSIVAMENTE en Train (cero fuga de datos)
        frontend.fit_normalization(waveforms[tr_idx], device=device)

        # Precalculamos espectrogramas limpios de Val y Test UNA vez por fold
        val_specs = precompute_normalized_specs(frontend, waveforms[va_idx], device=device)
        test_specs = precompute_normalized_specs(frontend, waveforms[te_idx], device=device)

        val_loader = DataLoader(
            TensorDataset(val_specs, torch.from_numpy(y_all[va_idx]).long()),
            batch_size=64,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
        )
        test_loader = DataLoader(
            TensorDataset(test_specs, torch.from_numpy(y_all[te_idx]).long()),
            batch_size=64,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
        )

        # Si no hay aumentación sobre onda, también precalculamos Train specs para máxima velocidad
        if cfg.use_wave_aug:
            train_tensor = torch.from_numpy(waveforms[tr_idx])
        else:
            train_tensor = precompute_normalized_specs(frontend, waveforms[tr_idx], device=device)

        train_loader = DataLoader(
            TensorDataset(train_tensor, torch.from_numpy(y_all[tr_idx]).long()),
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True,
        )

        model = model_builder().to(device)
        n_trainable, n_total = count_parameters(model)

        if hasattr(model, "param_groups") and cfg.lr_backbone is not None:
            params = model.param_groups(
                lr_backbone=cfg.lr_backbone, lr_head=cfg.lr, weight_decay=cfg.weight_decay
            )
        else:
            params = [p for p in model.parameters() if p.requires_grad]

        optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs, eta_min=1e-6
        )
        criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        best_val_f1 = -1.0
        best_epoch = 0
        no_improve = 0
        best_state = None
        fold_hist: list[dict[str, float]] = []

        t_fold0 = time.perf_counter()

        for epoch in range(1, cfg.epochs + 1):
            frontend.train()
            model.train()
            tr_loss_sum = 0.0
            tr_n = 0

            for xb, targets in train_loader:
                xb = xb.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                if cfg.use_wave_aug:
                    xb = gpu_augment_waveforms(xb)
                    specs = frontend(xb)
                else:
                    specs = frontend.spec_aug(xb) if frontend.spec_aug is not None else xb

                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dt, enabled=device.type == "cuda"
                ):
                    specs_in, y_a, y_b, lam = apply_mixup(
                        specs, targets, alpha=cfg.mixup_alpha, p=cfg.mixup_p
                    )
                    logits = model(specs_in)
                    loss = mixup_criterion(criterion, logits, y_a, y_b, lam)

                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

                tr_loss_sum += float(loss.item()) * len(targets)
                tr_n += len(targets)

            scheduler.step()
            tr_loss = tr_loss_sum / max(tr_n, 1)

            val_probs, val_y, val_loss = predict_spec_loader(model, val_loader, device)
            val_preds = np.argmax(val_probs, axis=1)
            val_acc = float(accuracy_score(val_y, val_preds))
            val_f1 = float(f1_score(val_y, val_preds, average="macro"))

            fold_hist.append(
                {
                    "epoch": epoch,
                    "train_loss": round(tr_loss, 4),
                    "val_loss": round(val_loss, 4),
                    "val_acc": round(val_acc, 4),
                    "val_f1": round(val_f1, 4),
                }
            )

            if val_f1 > best_val_f1 + 1e-4:
                best_val_f1 = val_f1
                best_epoch = epoch
                no_improve = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                no_improve += 1
                if no_improve >= cfg.patience:
                    break

        # Guardar mejor checkpoint según validación y evaluar en Test (nunca visto)
        assert best_state is not None
        model.load_state_dict(best_state)
        torch.save(
            {
                "model_state_dict": best_state,
                "spec_mean": frontend.spec_mean.detach().cpu(),
                "spec_std": frontend.spec_std.detach().cpu(),
                "best_epoch": best_epoch,
                "best_val_f1": best_val_f1,
                "config": asdict(cfg),
            },
            ckpt_dir / f"fold_{split.test_fold}.pt",
        )

        # Medición realista de latencia end-to-end (frontend + modelo) sobre el fold de test
        test_wave_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(waveforms[te_idx]),
                torch.from_numpy(y_all[te_idx]).long(),
            ),
            batch_size=64,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
        )
        frontend.eval()
        model.eval()
        te_probs_list = []
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_inf0 = time.perf_counter()
        with torch.no_grad():
            for wb, _ in test_wave_loader:
                wb = wb.to(device, non_blocking=True)
                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dt, enabled=device.type == "cuda"
                ):
                    logits = model(frontend(wb))
                te_probs_list.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_vram_mb = max(peak_vram_mb, torch.cuda.max_memory_allocated(device) / (1024**2))

        infer_ms = (time.perf_counter() - t_inf0) / len(te_idx) * 1000.0
        infer_ms_list.append(infer_ms)

        te_probs = np.vstack(te_probs_list)
        te_preds = np.argmax(te_probs, axis=1)
        te_y = y_all[te_idx]
        oof_preds[te_idx] = te_preds
        oof_probs[te_idx] = te_probs
        all_histories[f"fold_{split.test_fold}"] = fold_hist
        best_epochs.append(best_epoch)

        te_acc = float(accuracy_score(te_y, te_preds))
        te_f1 = float(f1_score(te_y, te_preds, average="macro"))
        fold_sec = time.perf_counter() - t_fold0
        print(
            f"[{cfg.exp_id}] Fold {split.test_fold} (Val={split.val_fold}) | "
            f"Best Ep={best_epoch:2d}/{len(fold_hist):2d} | Val F1={best_val_f1*100:.2f}% -> "
            f"Test Acc={te_acc*100:.2f}%, Test F1={te_f1*100:.2f}% ({fold_sec:.1f}s)"
        )

        del model, frontend, optimizer, scheduler, best_state, val_specs, test_specs, train_tensor
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    total_sec = time.perf_counter() - t_exp_start
    avg_infer_ms = float(np.mean(infer_ms_list))

    with open(res_dir / "history.json", "w", encoding="utf-8") as fh:
        json.dump(all_histories, fh, indent=2)

    payload = save_experiment_result(
        exp_id=cfg.exp_id,
        model_name=cfg.model_name,
        df=df,
        y_pred=oof_preds,
        y_proba=oof_probs,
        train_time_sec=total_sec,
        infer_ms_per_clip=avg_infer_ms,
        n_trainable_params=n_trainable,
        extra_info={
            "n_total_params": n_total,
            "best_epochs_per_fold": best_epochs,
            "peak_vram_mb": round(peak_vram_mb, 1),
            "config": asdict(cfg),
        },
    )

    _, summary = evaluate_oof_predictions(df, oof_preds, oof_probs)
    print(f"\n=== Resumen {cfg.exp_id} ({cfg.model_name}) — {total_sec:.1f}s | VRAM pico: {peak_vram_mb:.0f} MB ===")
    print(f"  Parámetros entren. : {n_trainable:,} / {n_total:,}")
    print(f"  Acc 50 clases      : {summary['acc_mean']*100:.2f}% ± {summary['acc_std']*100:.2f}%")
    print(f"  Macro-F1 50 clases : {summary['macro_f1_mean']*100:.2f}% ± {summary['macro_f1_std']*100:.2f}%")
    print(f"  Top-5 Accuracy     : {summary['top5_mean']*100:.2f}% ± {summary['top5_std']*100:.2f}%")
    print(f"  Acc 5 Macro-Cat    : {summary['macro_cat_acc_mean']*100:.2f}% ± {summary['macro_cat_acc_std']*100:.2f}%")
    print(f"  Errores intra-macro: {summary['intra_macro_error_rate']*100:.1f}% ({summary['intra_macro_errors']}/{summary['n_errors']})\n")

    return payload, all_histories
