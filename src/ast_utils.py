"""Utilidades y entrenamiento de AST (Audio Spectrogram Transformer) — Congelado vs. LoRA en 6 GB VRAM."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio.transforms as T
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import ASTFeatureExtractor, ASTForAudioClassification, ASTModel

from src.augment import apply_mixup, mixup_criterion
from src.config import (
    AST_MODEL_NAME,
    CHECKPOINTS_DIR,
    DATA_DIR,
    DURATION_SEC,
    RESULTS_DIR,
    SAMPLE_RATE_AST,
    SEED,
    seed_everything,
)
from src.eval_utils import evaluate_oof_predictions, save_experiment_result
from src.features import load_audio
from src.models import count_parameters
from src.splits import get_311_folds


def _amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def detect_ast_lora_targets(model: nn.Module) -> list[str]:
    """Detecta nombres de proyecciones de atención en AST (compatible con transformers v4 y v5)."""
    linear_names = {n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, nn.Linear)}
    if {"q_proj", "v_proj"}.issubset(linear_names):
        return ["q_proj", "v_proj"]
    if {"query", "value"}.issubset(linear_names):
        return ["query", "value"]
    raise RuntimeError(f"No se encontraron módulos de atención compatibles en AST: {sorted(linear_names)}")


def load_or_cache_ast_fbanks(
    df: pd.DataFrame,
    model_name: str = AST_MODEL_NAME,
    cache_path: Path | None = None,
    force: bool = False,
) -> np.ndarray:
    """Extrae o carga en caché los espectrogramas fbank (N, 1024, 128) float16 para AST.

    Usa los parámetros fijos preentrenados de AudioSet (sin estadísticas de ESC-50 -> cero leakage).
    """
    if cache_path is None:
        cache_path = DATA_DIR / "cache" / "esc50_ast_fbanks_fp16.npy"
    meta_path = cache_path.with_suffix(".filenames.npy")
    expected_fnames = df["filename"].to_numpy()

    if not force and cache_path.exists() and meta_path.exists():
        if np.array_equal(np.load(meta_path, allow_pickle=True), expected_fnames):
            return np.load(cache_path)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    extractor = ASTFeatureExtractor.from_pretrained(model_name)

    fbanks = np.empty((len(df), extractor.max_length, extractor.num_mel_bins), dtype=np.float16)
    for i, path in enumerate(df["audio_path"].tolist()):
        wav = load_audio(path, target_sr=SAMPLE_RATE_AST, duration=DURATION_SEC)
        feats = extractor(wav, sampling_rate=SAMPLE_RATE_AST, return_tensors="np")["input_values"][0]
        fbanks[i] = feats.astype(np.float16)

    np.save(cache_path, fbanks)
    np.save(meta_path, expected_fnames)
    return fbanks


@torch.no_grad()
def extract_or_cache_ast_embeddings(
    df: pd.DataFrame,
    fbanks: np.ndarray,
    model_name: str = AST_MODEL_NAME,
    device: torch.device | None = None,
    batch_size: int = 16,
    force: bool = False,
) -> tuple[np.ndarray, float, int]:
    """Extrae embeddings congelados (N, 768) del AST preentrenado en AudioSet."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache_path = DATA_DIR / "cache" / "esc50_ast_embeddings.npz"
    expected_fnames = df["filename"].to_numpy()

    if not force and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        if np.array_equal(cached["filenames"], expected_fnames):
            return (
                cached["embeddings"].astype(np.float32),
                float(cached["infer_ms_per_clip"]),
                int(cached["n_backbone_params"]),
            )

    backbone = ASTModel.from_pretrained(model_name).to(device)
    backbone.eval()
    _, n_backbone_params = count_parameters(backbone)
    amp_dt = _amp_dtype(device)

    all_embs = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for start in range(0, len(fbanks), batch_size):
        batch = torch.from_numpy(fbanks[start : start + batch_size]).to(device, dtype=torch.float32)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=device.type == "cuda"):
            out = backbone(input_values=batch)
            # pooler_output es el promedio CLS+DIST tras LayerNorm usado por la cabeza de AST
            emb = out.pooler_output
        all_embs.append(emb.float().cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    infer_ms = (time.perf_counter() - t0) / len(fbanks) * 1000.0
    embeddings = np.vstack(all_embs).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        embeddings=embeddings,
        filenames=expected_fnames,
        infer_ms_per_clip=infer_ms,
        n_backbone_params=n_backbone_params,
    )

    del backbone
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return embeddings, infer_ms, n_backbone_params


def run_exp5a_ast_frozen(
    df: pd.DataFrame,
    fbanks: np.ndarray,
    model_name: str = AST_MODEL_NAME,
    device: torch.device | None = None,
    epochs: int = 80,
    patience: int = 18,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exp 5a: AST preentrenado en AudioSet sin ajustar (Linear Probe sobre embeddings congelados)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exp_id = "exp5a_ast_frozen"
    ckpt_dir = CHECKPOINTS_DIR / exp_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir = RESULTS_DIR / exp_id
    res_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    embeddings, backbone_infer_ms, n_backbone_params = extract_or_cache_ast_embeddings(
        df, fbanks, model_name=model_name, device=device
    )

    fname_to_idx = {fn: i for i, fn in enumerate(df["filename"])}
    y_all = df["target"].to_numpy()
    oof_preds = np.zeros(len(df), dtype=int)
    oof_probs = np.zeros((len(df), 50), dtype=np.float32)
    histories: dict[str, list[dict[str, float]]] = {}
    best_epochs: list[int] = []
    n_trainable = 0

    for split in get_311_folds(df):
        seed_everything(SEED + split.test_fold)
        tr_idx = np.array([fname_to_idx[fn] for fn in split.train_df["filename"]])
        va_idx = np.array([fname_to_idx[fn] for fn in split.val_df["filename"]])
        te_idx = np.array([fname_to_idx[fn] for fn in split.test_df["filename"]])

        X_tr = torch.from_numpy(embeddings[tr_idx]).to(device)
        y_tr = torch.from_numpy(y_all[tr_idx]).long().to(device)
        X_va = torch.from_numpy(embeddings[va_idx]).to(device)
        y_va = y_all[va_idx]
        X_te = torch.from_numpy(embeddings[te_idx]).to(device)

        head = nn.Sequential(
            nn.LayerNorm(embeddings.shape[1]),
            nn.Dropout(0.25),
            nn.Linear(embeddings.shape[1], 50),
        ).to(device)
        n_trainable, _ = count_parameters(head)

        optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

        best_val_f1 = -1.0
        best_ep = 0
        no_imp = 0
        best_state = None
        fold_hist: list[dict[str, float]] = []

        for epoch in range(1, epochs + 1):
            head.train()
            perm = torch.randperm(len(X_tr), device=device)
            tr_loss_sum = 0.0
            for b0 in range(0, len(X_tr), 64):
                idx_b = perm[b0 : b0 + 64]
                optimizer.zero_grad(set_to_none=True)
                logits = head(X_tr[idx_b])
                loss = criterion(logits, y_tr[idx_b])
                loss.backward()
                optimizer.step()
                tr_loss_sum += float(loss.item()) * len(idx_b)
            scheduler.step()

            head.eval()
            with torch.no_grad():
                va_logits = head(X_va)
                va_loss = float(nn.CrossEntropyLoss()(va_logits, torch.from_numpy(y_va).long().to(device)).item())
                va_preds = va_logits.argmax(dim=1).cpu().numpy()
            va_acc = float(accuracy_score(y_va, va_preds))
            va_f1 = float(f1_score(y_va, va_preds, average="macro"))
            fold_hist.append(
                {
                    "epoch": epoch,
                    "train_loss": round(tr_loss_sum / len(X_tr), 4),
                    "val_loss": round(va_loss, 4),
                    "val_acc": round(va_acc, 4),
                    "val_f1": round(va_f1, 4),
                }
            )
            if va_f1 > best_val_f1 + 1e-4:
                best_val_f1 = va_f1
                best_ep = epoch
                no_imp = 0
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        assert best_state is not None
        head.load_state_dict(best_state)
        torch.save({"head_state_dict": best_state, "best_epoch": best_ep}, ckpt_dir / f"fold_{split.test_fold}.pt")

        head.eval()
        with torch.no_grad():
            te_probs = torch.softmax(head(X_te), dim=1).cpu().numpy()
        te_preds = np.argmax(te_probs, axis=1)
        oof_preds[te_idx] = te_preds
        oof_probs[te_idx] = te_probs
        histories[f"fold_{split.test_fold}"] = fold_hist
        best_epochs.append(best_ep)

        te_acc = float(accuracy_score(y_all[te_idx], te_preds))
        te_f1 = float(f1_score(y_all[te_idx], te_preds, average="macro"))
        print(
            f"[{exp_id}] Fold {split.test_fold} (Val={split.val_fold}) | "
            f"Best Ep={best_ep:2d} | Val F1={best_val_f1*100:.2f}% -> "
            f"Test Acc={te_acc*100:.2f}%, Test F1={te_f1*100:.2f}%"
        )

    total_sec = time.perf_counter() - t_start
    with open(res_dir / "history.json", "w", encoding="utf-8") as fh:
        json.dump(histories, fh, indent=2)

    payload = save_experiment_result(
        exp_id=exp_id,
        model_name="AST AudioSet (Congelado / Linear Probe)",
        df=df,
        y_pred=oof_preds,
        y_proba=oof_probs,
        train_time_sec=total_sec,
        infer_ms_per_clip=backbone_infer_ms,
        n_trainable_params=n_trainable,
        extra_info={
            "n_total_params": n_backbone_params + n_trainable,
            "best_epochs_per_fold": best_epochs,
            "model_name_hf": model_name,
        },
    )
    _, summary = evaluate_oof_predictions(df, oof_preds, oof_probs)
    print(f"\n=== Resumen {exp_id} — {total_sec:.1f}s ===")
    print(f"  Parámetros entren. : {n_trainable:,} / {n_backbone_params + n_trainable:,}")
    print(f"  Acc 50 clases      : {summary['acc_mean']*100:.2f}% ± {summary['acc_std']*100:.2f}%")
    print(f"  Macro-F1 50 clases : {summary['macro_f1_mean']*100:.2f}% ± {summary['macro_f1_std']*100:.2f}%")
    print(f"  Top-5 Accuracy     : {summary['top5_mean']*100:.2f}% ± {summary['top5_std']*100:.2f}%")
    print(f"  Acc 5 Macro-Cat    : {summary['macro_cat_acc_mean']*100:.2f}% ± {summary['macro_cat_acc_std']*100:.2f}%\n")
    return payload, histories


class _ASTSpecAugment(nn.Module):
    """SpecAugment sobre entrada AST (B, T=1024, F=128) aplicada solo en Train."""

    def __init__(self, freq_mask: int = 24, time_mask: int = 96) -> None:
        super().__init__()
        self.fm1 = T.FrequencyMasking(freq_mask_param=freq_mask, iid_masks=True)
        self.fm2 = T.FrequencyMasking(freq_mask_param=freq_mask, iid_masks=True)
        self.tm1 = T.TimeMasking(time_mask_param=time_mask, iid_masks=True)
        self.tm2 = T.TimeMasking(time_mask_param=time_mask, iid_masks=True)

    def forward(self, x_btf: torch.Tensor) -> torch.Tensor:
        # torchaudio espera (..., freq, time)
        x = x_btf.transpose(1, 2)  # (B, F, T)
        x = self.fm2(self.fm1(x))
        x = self.tm2(self.tm1(x))
        return x.transpose(1, 2)


def run_exp5b_ast_lora(
    df: pd.DataFrame,
    fbanks: np.ndarray,
    model_name: str = AST_MODEL_NAME,
    device: torch.device | None = None,
    epochs: int = 7,
    batch_size: int = 8,
    grad_accum: int = 4,
    lr: float = 3e-4,
    lora_r: int = 8,
    lora_alpha: int = 16,
    patience: int = 3,
    mixup_alpha: float = 0.2,
    mixup_p: float = 0.4,
    use_grad_checkpointing: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exp 5b: Fine-tuning eficiente de AST AudioSet con LoRA (optimizado para 6 GB VRAM)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exp_id = "exp5b_ast_lora"
    ckpt_dir = CHECKPOINTS_DIR / exp_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir = RESULTS_DIR / exp_id
    res_dir.mkdir(parents=True, exist_ok=True)

    fname_to_idx = {fn: i for i, fn in enumerate(df["filename"])}
    y_all = df["target"].to_numpy()
    oof_preds = np.zeros(len(df), dtype=int)
    oof_probs = np.zeros((len(df), 50), dtype=np.float32)
    histories: dict[str, list[dict[str, float]]] = {}
    best_epochs: list[int] = []
    infer_ms_list: list[float] = []
    peak_vram_mb = 0.0
    n_trainable = 0
    n_total = 0

    amp_dt = _amp_dtype(device)
    use_scaler = device.type == "cuda" and amp_dt == torch.float16
    spec_aug = _ASTSpecAugment(freq_mask=16, time_mask=64).to(device)

    t_start = time.perf_counter()

    for split in get_311_folds(df):
        seed_everything(SEED + split.test_fold)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        tr_idx = np.array([fname_to_idx[fn] for fn in split.train_df["filename"]])
        va_idx = np.array([fname_to_idx[fn] for fn in split.val_df["filename"]])
        te_idx = np.array([fname_to_idx[fn] for fn in split.test_df["filename"]])

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(fbanks[tr_idx]), torch.from_numpy(y_all[tr_idx]).long()),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True,
        )
        val_loader = DataLoader(
            TensorDataset(torch.from_numpy(fbanks[va_idx]), torch.from_numpy(y_all[va_idx]).long()),
            batch_size=16,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
        )
        test_loader = DataLoader(
            TensorDataset(torch.from_numpy(fbanks[te_idx]), torch.from_numpy(y_all[te_idx]).long()),
            batch_size=16,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
        )

        base_model = ASTForAudioClassification.from_pretrained(
            model_name,
            num_labels=50,
            ignore_mismatched_sizes=True,
            attn_implementation="sdpa",
        )
        if use_grad_checkpointing and base_model.supports_gradient_checkpointing:
            if hasattr(base_model, "activation_checkpointing_enable"):
                base_model.activation_checkpointing_enable(
                    activation_checkpointing_kwargs={"use_reentrant": False}
                )
            else:
                base_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            base_model.enable_input_require_grads()

        targets = detect_ast_lora_targets(base_model)
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.1,
            bias="none",
            target_modules=targets,
            modules_to_save=["classifier"],
        )
        model = get_peft_model(base_model, lora_cfg).to(device)
        n_trainable, n_total = count_parameters(model)

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2
        )
        warmup_epochs = 1

        def lr_lambda(ep: int) -> float:
            if ep < warmup_epochs:
                return float(ep + 1) / float(warmup_epochs)
            progress = (ep - warmup_epochs) / max(1, epochs - warmup_epochs)
            return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        best_val_f1 = -1.0
        best_ep = 0
        no_imp = 0
        best_trainable_state: dict[str, torch.Tensor] | None = None
        fold_hist: list[dict[str, float]] = []

        t_fold0 = time.perf_counter()

        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            tr_loss_sum = 0.0
            tr_n = 0

            for step, (xb, yb) in enumerate(train_loader, start=1):
                xb = xb.to(device, dtype=torch.float32, non_blocking=True)
                yb = yb.to(device, non_blocking=True)

                # SpecAugment + Mixup únicamente en entrenamiento
                xb = spec_aug(xb)
                xb, y_a, y_b, lam = apply_mixup(xb, yb, alpha=mixup_alpha, p=mixup_p)

                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dt, enabled=device.type == "cuda"
                ):
                    logits = model(input_values=xb).logits
                    loss = mixup_criterion(criterion, logits, y_a, y_b, lam) / grad_accum

                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                if step % grad_accum == 0 or step == len(train_loader):
                    if use_scaler:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                tr_loss_sum += float(loss.item() * grad_accum) * len(yb)
                tr_n += len(yb)

            scheduler.step()
            tr_loss = tr_loss_sum / max(tr_n, 1)

            # Validación
            model.eval()
            va_probs_list = []
            va_loss_sum = 0.0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(device, dtype=torch.float32, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    with torch.amp.autocast(
                        device_type=device.type, dtype=amp_dt, enabled=device.type == "cuda"
                    ):
                        logits = model(input_values=xb).logits
                        vloss = nn.CrossEntropyLoss()(logits, yb)
                    va_probs_list.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
                    va_loss_sum += float(vloss.item()) * len(yb)

            va_probs = np.vstack(va_probs_list)
            va_preds = np.argmax(va_probs, axis=1)
            va_acc = float(accuracy_score(y_all[va_idx], va_preds))
            va_f1 = float(f1_score(y_all[va_idx], va_preds, average="macro"))
            fold_hist.append(
                {
                    "epoch": epoch,
                    "train_loss": round(tr_loss, 4),
                    "val_loss": round(va_loss_sum / len(va_idx), 4),
                    "val_acc": round(va_acc, 4),
                    "val_f1": round(va_f1, 4),
                }
            )

            if va_f1 > best_val_f1 + 1e-4:
                best_val_f1 = va_f1
                best_ep = epoch
                no_imp = 0
                # Solo clonamos los parámetros entrenables (~0.4% del modelo -> <2 MB en RAM)
                best_trainable_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                    if any(tag in k for tag in ("lora_", "classifier"))
                }
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        assert best_trainable_state is not None
        model.load_state_dict(best_trainable_state, strict=False)
        model.save_pretrained(ckpt_dir / f"fold_{split.test_fold}")

        # Inferencia limpia en Test
        model.eval()
        te_probs_list = []
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_inf0 = time.perf_counter()
        with torch.no_grad():
            for xb, _ in test_loader:
                xb = xb.to(device, dtype=torch.float32, non_blocking=True)
                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dt, enabled=device.type == "cuda"
                ):
                    logits = model(input_values=xb).logits
                te_probs_list.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_vram_mb = max(peak_vram_mb, torch.cuda.max_memory_allocated(device) / (1024**2))

        infer_ms = (time.perf_counter() - t_inf0) / len(te_idx) * 1000.0
        infer_ms_list.append(infer_ms)

        te_probs = np.vstack(te_probs_list)
        te_preds = np.argmax(te_probs, axis=1)
        oof_preds[te_idx] = te_preds
        oof_probs[te_idx] = te_probs
        histories[f"fold_{split.test_fold}"] = fold_hist
        best_epochs.append(best_ep)

        te_acc = float(accuracy_score(y_all[te_idx], te_preds))
        te_f1 = float(f1_score(y_all[te_idx], te_preds, average="macro"))
        fold_sec = time.perf_counter() - t_fold0
        print(
            f"[{exp_id}] Fold {split.test_fold} (Val={split.val_fold}) | "
            f"Best Ep={best_ep:2d}/{len(fold_hist):2d} | Val F1={best_val_f1*100:.2f}% -> "
            f"Test Acc={te_acc*100:.2f}%, Test F1={te_f1*100:.2f}% ({fold_sec:.1f}s)"
        )

        del model, base_model, optimizer, scheduler, best_trainable_state
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    total_sec = time.perf_counter() - t_start
    avg_infer_ms = float(np.mean(infer_ms_list))

    with open(res_dir / "history.json", "w", encoding="utf-8") as fh:
        json.dump(histories, fh, indent=2)

    payload = save_experiment_result(
        exp_id=exp_id,
        model_name=f"AST AudioSet + LoRA (r={lora_r})",
        df=df,
        y_pred=oof_preds,
        y_proba=oof_probs,
        train_time_sec=total_sec,
        infer_ms_per_clip=avg_infer_ms,
        n_trainable_params=n_trainable,
        extra_info={
            "n_total_params": n_total,
            "trainable_pct": round(100.0 * n_trainable / max(n_total, 1), 3),
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "best_epochs_per_fold": best_epochs,
            "peak_vram_mb": round(peak_vram_mb, 1),
            "model_name_hf": model_name,
        },
    )
    _, summary = evaluate_oof_predictions(df, oof_preds, oof_probs)
    print(f"\n=== Resumen {exp_id} — {total_sec:.1f}s | VRAM pico: {peak_vram_mb:.0f} MB ===")
    print(f"  Parámetros entren. : {n_trainable:,} / {n_total:,} ({100.0*n_trainable/n_total:.2f}%)")
    print(f"  Acc 50 clases      : {summary['acc_mean']*100:.2f}% ± {summary['acc_std']*100:.2f}%")
    print(f"  Macro-F1 50 clases : {summary['macro_f1_mean']*100:.2f}% ± {summary['macro_f1_std']*100:.2f}%")
    print(f"  Top-5 Accuracy     : {summary['top5_mean']*100:.2f}% ± {summary['top5_std']*100:.2f}%")
    print(f"  Acc 5 Macro-Cat    : {summary['macro_cat_acc_mean']*100:.2f}% ± {summary['macro_cat_acc_std']*100:.2f}%\n")
    return payload, histories
