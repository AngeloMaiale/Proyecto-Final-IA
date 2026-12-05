"""Utilidades estandarizadas de evaluación, persistencia y visualización (Exp 1–5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, top_k_accuracy_score

from src.config import (
    CATEGORY_TO_MACRO,
    MACRO_NAMES,
    MACRO_TO_ID,
    RESULTS_DIR,
)


def build_target_mappings(df: pd.DataFrame) -> tuple[dict[int, str], dict[int, int]]:
    """Construye diccionarios target_id -> category y target_id -> macro_target."""
    pairs = df[["target", "category", "macro_target"]].drop_duplicates().sort_values("target")
    id_to_cat = dict(zip(pairs["target"], pairs["category"]))
    id_to_macro = dict(zip(pairs["target"], pairs["macro_target"]))
    return id_to_cat, id_to_macro


def evaluate_oof_predictions(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evalúa predicciones out-of-fold por fold y de forma global (50 clases + 5 macro)."""
    y_true = df["target"].to_numpy()
    y_pred = np.asarray(y_pred, dtype=int)
    folds = df["fold"].to_numpy()
    _, id_to_macro = build_target_mappings(df)

    macro_true = np.array([id_to_macro[t] for t in y_true])
    macro_pred = np.array([id_to_macro[p] for p in y_pred])

    fold_rows = []
    for f in sorted(np.unique(folds)):
        mask = folds == f
        acc = float(accuracy_score(y_true[mask], y_pred[mask]))
        macro_f1 = float(f1_score(y_true[mask], y_pred[mask], average="macro"))
        macro_cat_acc = float(accuracy_score(macro_true[mask], macro_pred[mask]))
        row: dict[str, Any] = {
            "fold": int(f),
            "accuracy": acc,
            "macro_f1": macro_f1,
            "macro_cat_accuracy": macro_cat_acc,
        }
        if y_proba is not None:
            row["top5_accuracy"] = float(
                top_k_accuracy_score(y_true[mask], y_proba[mask], k=5, labels=np.arange(50))
            )
        fold_rows.append(row)

    fold_df = pd.DataFrame(fold_rows)

    # Análisis jerárquico de errores: entre los errores finos, ¿qué % acierta la macro-categoría?
    wrong_mask = y_true != y_pred
    n_errors = int(wrong_mask.sum())
    intra_macro_errors = int((wrong_mask & (macro_true == macro_pred)).sum())
    intra_macro_error_rate = float(intra_macro_errors / n_errors) if n_errors > 0 else 0.0

    summary: dict[str, Any] = {
        "acc_mean": float(fold_df["accuracy"].mean()),
        "acc_std": float(fold_df["accuracy"].std(ddof=1)),
        "macro_f1_mean": float(fold_df["macro_f1"].mean()),
        "macro_f1_std": float(fold_df["macro_f1"].std(ddof=1)),
        "macro_cat_acc_mean": float(fold_df["macro_cat_accuracy"].mean()),
        "macro_cat_acc_std": float(fold_df["macro_cat_accuracy"].std(ddof=1)),
        "global_accuracy": float(accuracy_score(y_true, y_pred)),
        "global_macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "n_errors": n_errors,
        "intra_macro_errors": intra_macro_errors,
        "intra_macro_error_rate": intra_macro_error_rate,
    }
    if y_proba is not None:
        summary["top5_mean"] = float(fold_df["top5_accuracy"].mean())
        summary["top5_std"] = float(fold_df["top5_accuracy"].std(ddof=1))

    return fold_df, summary


def per_class_f1_dataframe(df: pd.DataFrame, y_pred: np.ndarray) -> pd.DataFrame:
    """Devuelve DataFrame con el F1-score individual de cada una de las 50 clases."""
    id_to_cat, _ = build_target_mappings(df)
    labels = sorted(id_to_cat.keys())
    f1s = f1_score(df["target"].to_numpy(), y_pred, labels=labels, average=None, zero_division=0)
    rows = [
        {
            "target": int(lbl),
            "category": id_to_cat[lbl],
            "macro_category": CATEGORY_TO_MACRO[id_to_cat[lbl]],
            "f1": float(score),
        }
        for lbl, score in zip(labels, f1s)
    ]
    return pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)


def top_confused_pairs(df: pd.DataFrame, y_pred: np.ndarray, top_n: int = 10) -> pd.DataFrame:
    """Lista los pares (clase real -> clase predicha) más confundidos."""
    id_to_cat, _ = build_target_mappings(df)
    tmp = pd.DataFrame(
        {
            "true_cat": [id_to_cat[t] for t in df["target"].to_numpy()],
            "pred_cat": [id_to_cat[p] for p in y_pred],
        }
    )
    errors = tmp[tmp["true_cat"] != tmp["pred_cat"]].copy()
    errors["same_macro"] = (
        errors["true_cat"].map(CATEGORY_TO_MACRO) == errors["pred_cat"].map(CATEGORY_TO_MACRO)
    )
    grouped = (
        errors.groupby(["true_cat", "pred_cat", "same_macro"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return grouped


def save_experiment_result(
    exp_id: str,
    model_name: str,
    df: pd.DataFrame,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    train_time_sec: float,
    infer_ms_per_clip: float,
    n_trainable_params: int | None = None,
    extra_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Guarda métricas, tabla de folds y predicciones OOF de forma uniforme en results/."""
    out_dir = RESULTS_DIR / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)

    fold_df, summary = evaluate_oof_predictions(df, y_pred, y_proba)
    id_to_cat, id_to_macro = build_target_mappings(df)

    payload: dict[str, Any] = {
        "exp_id": exp_id,
        "model_name": model_name,
        "train_time_sec": round(float(train_time_sec), 2),
        "infer_ms_per_clip": round(float(infer_ms_per_clip), 3),
        "n_trainable_params": n_trainable_params,
        "metrics": summary,
        "folds": fold_df.to_dict(orient="records"),
        "extra": extra_info or {},
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    oof_df = df[["filename", "fold", "target", "category", "macro_category"]].copy()
    oof_df["pred_target"] = np.asarray(y_pred, dtype=int)
    oof_df["pred_category"] = [id_to_cat[int(p)] for p in y_pred]
    oof_df["pred_macro_category"] = [MACRO_NAMES[id_to_macro[int(p)]] for p in y_pred]
    oof_df["correct"] = oof_df["target"] == oof_df["pred_target"]
    if y_proba is not None:
        oof_df["pred_confidence"] = y_proba[np.arange(len(y_pred)), y_pred]
        oof_df["true_class_prob"] = y_proba[np.arange(len(y_pred)), df["target"].to_numpy()]
        np.savez_compressed(out_dir / "oof_probs.npz", probs=y_proba.astype(np.float32))

    oof_df.to_csv(out_dir / "oof_predictions.csv", index=False)
    return payload


def plot_macro_confusion_matrix(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    ax: plt.Axes,
    title: str = "Matriz de Confusión (5 Macro-Categorías)",
) -> None:
    """Dibuja matriz de confusión normalizada por fila sobre las 5 macro-categorías."""
    _, id_to_macro = build_target_mappings(df)
    macro_true = np.array([id_to_macro[t] for t in df["target"].to_numpy()])
    macro_pred = np.array([id_to_macro[p] for p in y_pred])

    cm = confusion_matrix(macro_true, macro_pred, labels=list(range(len(MACRO_NAMES))))
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    short_labels = ["Animales", "Naturaleza", "Humanos", "Interiores", "Exteriores"]

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm_norm[i, j]*100:.1f}%\n({cm[i, j]})"

    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        xticklabels=short_labels,
        yticklabels=short_labels,
        cbar=False,
        ax=ax,
        annot_kws={"size": 8.5},
    )
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Macro-categoría predicha")
    ax.set_ylabel("Macro-categoría real")
    ax.tick_params(axis="x", rotation=20)
    ax.tick_params(axis="y", rotation=0)
