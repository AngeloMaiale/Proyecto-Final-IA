"""Carga de metadatos ESC-50 y generación de particiones libres de data leakage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pandas as pd

from src.config import (
    CATEGORY_TO_MACRO,
    ESC50_AUDIO_DIR,
    ESC50_META_CSV,
    MACRO_TO_ID,
)


@dataclass(frozen=True)
class FoldSplit:
    """Representa una iteración de validación cruzada 3-1-1 sin fuga de datos."""

    test_fold: int
    val_fold: int
    train_folds: tuple[int, ...]
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame


def load_esc50_metadata(
    meta_csv: Path = ESC50_META_CSV,
    audio_dir: Path = ESC50_AUDIO_DIR,
    verify_files: bool = True,
) -> pd.DataFrame:
    """Carga esc50.csv, enriquece con macro-categorías y verifica integridad."""
    if not meta_csv.exists():
        raise FileNotFoundError(
            f"No se encontró {meta_csv}. Ejecuta primero: python scripts/download_esc50.py"
        )

    df = pd.read_csv(meta_csv)
    required_cols = {"filename", "fold", "target", "category", "esc10", "src_file", "take"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Faltan columnas esperadas en esc50.csv: {missing_cols}")

    unknown_cats = set(df["category"].unique()) - set(CATEGORY_TO_MACRO.keys())
    if unknown_cats:
        raise ValueError(
            f"Categorías sin mapear a macro-categoría en config.py: {sorted(unknown_cats)}"
        )

    df = df.copy()
    df["macro_category"] = df["category"].map(CATEGORY_TO_MACRO)
    df["macro_target"] = df["macro_category"].map(MACRO_TO_ID)
    df["audio_path"] = df["filename"].apply(lambda f: str(audio_dir / f))

    if verify_files:
        missing_audio = [p for p in df["audio_path"] if not Path(p).exists()]
        if missing_audio:
            raise FileNotFoundError(
                f"Faltan {len(missing_audio)} archivos .wav (ejemplo: {missing_audio[0]})"
            )

    return df


def verify_no_src_file_leakage(df: pd.DataFrame) -> dict[str, int]:
    """Verifica la integridad de los folds oficiales de ESC-50 respecto a src_file.

    Comprueba dos niveles:
    1. Intra-clase (src_file, target): debe ser estrictamente 0 (ningún audio fuente
       de la misma clase se divide entre folds).
    2. Inter-clase (src_file global): reporta grabaciones de Freesound de las que
       ESC-50 extrajo dos clases distintas en folds distintos (ej. hen/rooster o
       clock_tick/clock_alarm).
    """
    folds_per_src_class = df.groupby(["src_file", "target"])["fold"].nunique()
    within_class_leaked = folds_per_src_class[folds_per_src_class > 1]
    if not within_class_leaked.empty:
        raise AssertionError(
            f"Se detectaron {len(within_class_leaked)} pares (src_file, target) "
            "compartidos entre folds."
        )

    folds_per_src_global = df.groupby("src_file")["fold"].nunique()
    cross_class_shared = folds_per_src_global[folds_per_src_global > 1]
    cross_class_clips = int(df["src_file"].isin(cross_class_shared.index).sum())

    return {
        "n_clips": int(len(df)),
        "n_classes": int(df["target"].nunique()),
        "n_folds": int(df["fold"].nunique()),
        "n_unique_src_files": int(df["src_file"].nunique()),
        "within_class_leaked_src_files": 0,
        "cross_class_shared_src_files": int(len(cross_class_shared)),
        "cross_class_shared_clips": cross_class_clips,
    }


def get_311_folds(df: pd.DataFrame) -> Iterator[FoldSplit]:
    """Genera 5 splits rotatorios 3-train / 1-val / 1-test respetando folds oficiales.

    Para cada fold de prueba k in {1..5}:
      - test_fold  = k
      - val_fold   = (k % 5) + 1
      - train_folds = los 3 folds restantes
    """
    all_folds = (1, 2, 3, 4, 5)
    for test_fold in all_folds:
        val_fold = (test_fold % 5) + 1
        train_folds = tuple(f for f in all_folds if f not in (test_fold, val_fold))

        train_df = df[df["fold"].isin(train_folds)].reset_index(drop=True)
        val_df = df[df["fold"] == val_fold].reset_index(drop=True)
        test_df = df[df["fold"] == test_fold].reset_index(drop=True)

        # Verificación defensiva de cero solapamiento de archivos y de (src_file, target)
        f_train = set(train_df["filename"])
        f_val = set(val_df["filename"])
        f_test = set(test_df["filename"])
        assert f_train.isdisjoint(f_val) and f_train.isdisjoint(f_test) and f_val.isdisjoint(f_test)

        s_train = set(zip(train_df["src_file"], train_df["target"]))
        s_val = set(zip(val_df["src_file"], val_df["target"]))
        s_test = set(zip(test_df["src_file"], test_df["target"]))
        assert s_train.isdisjoint(s_val), f"Fuga intra-clase Train/Val en fold {test_fold}"
        assert s_train.isdisjoint(s_test), f"Fuga intra-clase Train/Test en fold {test_fold}"
        assert s_val.isdisjoint(s_test), f"Fuga intra-clase Val/Test en fold {test_fold}"

        yield FoldSplit(
            test_fold=test_fold,
            val_fold=val_fold,
            train_folds=train_folds,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
        )


def get_41_folds(df: pd.DataFrame) -> Iterator[tuple[int, pd.DataFrame, pd.DataFrame]]:
    """Genera 5 splits estándar 4-train / 1-test (solo con hiperparámetros ya fijados)."""
    for test_fold in (1, 2, 3, 4, 5):
        train_df = df[df["fold"] != test_fold].reset_index(drop=True)
        test_df = df[df["fold"] == test_fold].reset_index(drop=True)
        s_train = set(zip(train_df["src_file"], train_df["target"]))
        s_test = set(zip(test_df["src_file"], test_df["target"]))
        assert s_train.isdisjoint(s_test)
        yield test_fold, train_df, test_df
