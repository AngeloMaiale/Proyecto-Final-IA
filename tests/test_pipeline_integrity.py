"""Suite de integridad del pipeline ESC-50 (metadatos, resultados OOF y assets del README).

Se ejecuta en CPU en < 1 s y NO requiere PyTorch, GPU ni los audios:

    pip install numpy pandas scikit-learn pytest
    pytest -v
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CATEGORY_TO_MACRO, MACRO_CATEGORIES  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "results"
README_PATH = PROJECT_ROOT / "README.md"

EXPECTED_EXPERIMENTS = [
    "exp1a_svm_rbf",
    "exp1b_lightgbm",
    "exp2_cnn_scratch_noaug",
    "exp3_cnn_scratch_aug",
    "exp4a_efficientnet_frozen",
    "exp4b_efficientnet_finetune",
    "exp5a_ast_frozen",
    "exp5b_ast_lora",
]
POSTHOC_EXPERIMENTS = ["exp6_ensemble_posthoc"]  # análisis derivados (sin oof_predictions.csv)
N_CLIPS, N_CLASSES, N_FOLDS = 2000, 50, 5


def _load(exp: str):
    d = RESULTS_DIR / exp
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    df = pd.read_csv(d / "oof_predictions.csv")
    probs = np.load(d / "oof_probs.npz")["probs"]
    return summary, df, probs


# --------------------------------------------------------------------------- #
# 1. Metadatos de clases / macro-categorías
# --------------------------------------------------------------------------- #
def test_macro_categories_structure():
    assert len(MACRO_CATEGORIES) == 5, "Deben existir exactamente 5 macro-categorías"
    for macro, classes in MACRO_CATEGORIES.items():
        assert len(classes) == 10, f"'{macro}' debe tener 10 clases, tiene {len(classes)}"
        assert len(set(classes)) == len(classes), f"'{macro}' tiene clases repetidas"


def test_fifty_unique_classes_without_overlap():
    all_classes = [c for cls in MACRO_CATEGORIES.values() for c in cls]
    assert len(all_classes) == N_CLASSES
    assert len(set(all_classes)) == N_CLASSES, "Hay clases duplicadas entre macro-categorías"
    assert set(CATEGORY_TO_MACRO) == set(all_classes)


# --------------------------------------------------------------------------- #
# 2. Integridad de resultados guardados
# --------------------------------------------------------------------------- #
def test_all_experiments_present():
    found = {p.name for p in RESULTS_DIR.glob("exp*/") if p.is_dir()}
    missing = set(EXPECTED_EXPERIMENTS) - found
    unexpected = found - set(EXPECTED_EXPERIMENTS) - set(POSTHOC_EXPERIMENTS)
    assert not missing, f"Faltan experimentos entrenados: {sorted(missing)}"
    assert not unexpected, f"Carpetas inesperadas en results/: {sorted(unexpected)}"


def test_posthoc_ensemble_summary():
    """El experimento post-hoc (notebook 07) debe existir y ser coherente con los OOF guardados."""
    path = RESULTS_DIR / "exp6_ensemble_posthoc" / "summary.json"
    if not path.is_file():
        pytest.skip("Aún no se ha ejecutado notebooks/07_ensemble_y_calibracion.ipynb")
    s = json.loads(path.read_text(encoding="utf-8"))
    assert len(s["per_fold"]) == N_FOLDS
    for row in s["per_fold"]:  # los pesos del ensemble forman una distribución de probabilidad
        total = row["w_AST_congelado"] + row["w_AST_LoRA"] + row["w_CNN_Aug"]
        assert total == pytest.approx(1.0, abs=1e-9)
        assert row["fold_val"] == row["fold_test"] % N_FOLDS + 1, "La validación debe ser el fold (k mod 5) + 1"
    ens = s["ensemble"]
    assert 0.0 <= ens["global_accuracy"] <= 1.0
    assert ens["global_accuracy"] == pytest.approx(sum(ens["fold_accuracies"]) / N_FOLDS, abs=1e-9)


def test_result_files_exist():
    for exp in EXPECTED_EXPERIMENTS:
        for fname in ("summary.json", "oof_predictions.csv", "oof_probs.npz"):
            assert (RESULTS_DIR / exp / fname).is_file(), f"Falta {exp}/{fname}"


def test_oof_predictions_integrity():
    reference_files = None
    for exp in EXPECTED_EXPERIMENTS:
        _, df, _ = _load(exp)
        assert len(df) == N_CLIPS, f"{exp}: {len(df)} filas (esperadas {N_CLIPS})"
        assert int(df.isna().sum().sum()) == 0, f"{exp}: contiene NaN"
        counts = df["fold"].value_counts().to_dict()
        assert counts == {f: 400 for f in range(1, N_FOLDS + 1)}, f"{exp}: folds {counts}"
        assert df["filename"].is_unique, f"{exp}: clips repetidos en OOF"
        # Todos los modelos deben haberse evaluado sobre los mismos clips y en el mismo orden
        files = df["filename"].tolist()
        reference_files = reference_files or files
        assert files == reference_files, f"{exp}: orden/clips distintos al resto de experimentos"
        # Cada clase tiene 40 clips (ESC-50 balanceado)
        assert (df["target"].value_counts() == 40).all() and df["target"].nunique() == N_CLASSES
        # Coherencia de etiquetas con config.py
        assert df["category"].map(CATEGORY_TO_MACRO).equals(df["macro_category"]), (
            f"{exp}: macro_category inconsistente con src/config.py"
        )
        assert (df["correct"] == (df["target"] == df["pred_target"])).all(), (
            f"{exp}: columna 'correct' incoherente"
        )


def test_oof_probs_shape_and_normalisation():
    for exp in EXPECTED_EXPERIMENTS:
        _, df, probs = _load(exp)
        assert probs.shape == (N_CLIPS, N_CLASSES), f"{exp}: forma {probs.shape}"
        assert np.isfinite(probs).all(), f"{exp}: probabilidades no finitas"
        assert probs.min() >= 0.0, f"{exp}: probabilidades negativas"
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-3), f"{exp}: filas no suman 1.0 ± 1e-3"
        # El mapeo prob -> predicción debe coincidir (SVM usa Platt scaling, que puede diferir
        # del argmax de la función de decisión; se exige coincidencia estricta en el resto).
        agreement = float((probs.argmax(axis=1) == df["pred_target"].to_numpy()).mean())
        if exp == "exp1a_svm_rbf":
            assert agreement > 0.80, f"{exp}: acuerdo argmax(probs)/pred = {agreement:.3f}"
        else:
            assert agreement == 1.0, f"{exp}: argmax(probs) != pred_target ({agreement:.4f})"


def test_recomputed_metrics_match_summary():
    for exp in EXPECTED_EXPERIMENTS:
        summary, df, _ = _load(exp)
        acc = accuracy_score(df["target"], df["pred_target"])
        f1 = f1_score(df["target"], df["pred_target"], average="macro")
        m = summary["metrics"]
        assert acc == pytest.approx(m["global_accuracy"], abs=1e-9), f"{exp}: accuracy"
        assert f1 == pytest.approx(m["global_macro_f1"], abs=1e-9), f"{exp}: macro-F1"
        assert int((~df["correct"]).sum()) == m["n_errors"], f"{exp}: n_errors"
        # La media de accuracies por fold coincide con acc_mean
        fold_acc = df.groupby("fold").apply(lambda g: (g["target"] == g["pred_target"]).mean())
        assert float(fold_acc.mean()) == pytest.approx(m["acc_mean"], abs=1e-9), f"{exp}: acc_mean"


# --------------------------------------------------------------------------- #
# 3. Assets enlazados en el README
# --------------------------------------------------------------------------- #
def test_readme_images_exist():
    text = README_PATH.read_text(encoding="utf-8")
    links = re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", text)
    assert links, "El README no enlaza ninguna imagen"
    missing = [
        link for link in links
        if not link.startswith(("http://", "https://")) and not (PROJECT_ROOT / link).is_file()
    ]
    assert not missing, f"Imágenes enlazadas en README que no existen: {missing}"


def test_readme_notebook_links_exist():
    text = README_PATH.read_text(encoding="utf-8")
    links = set(re.findall(r"\]\((notebooks/[^)\s]+\.ipynb)\)", text))
    missing = [link for link in links if not (PROJECT_ROOT / link).is_file()]
    assert not missing, f"Notebooks enlazados en README que no existen: {missing}"


# --------------------------------------------------------------------------- #
# 4. Higiene del repositorio (no subir audios)
# --------------------------------------------------------------------------- #
def test_no_audio_files_tracked_by_git():
    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git no disponible o el directorio no es un repositorio")
    audio = [f for f in out if f.lower().endswith((".wav", ".flac", ".mp3", ".ogg", ".m4a"))]
    assert not audio, f"Archivos de audio versionados en Git: {audio}"
