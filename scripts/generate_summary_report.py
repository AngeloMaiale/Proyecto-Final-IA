"""Regenera la tabla maestra comparativa a partir de results/*/summary.json.

Evita errores de transcripción al copiar cifras al README. Solo usa la librería estándar.

Ejemplos:
    python scripts/generate_summary_report.py                       # imprime la tabla Markdown
    python scripts/generate_summary_report.py -o docs/tabla_resultados.md
    python scripts/generate_summary_report.py --check-readme        # compara con README.md (exit 1 si hay diferencias)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
README_PATH = PROJECT_ROOT / "README.md"

# (carpeta, etiqueta usada en la tabla del README)
EXPERIMENTS: list[tuple[str, str]] = [
    ("exp1a_svm_rbf", "1a"),
    ("exp1b_lightgbm", "1b"),
    ("exp2_cnn_scratch_noaug", "2"),
    ("exp3_cnn_scratch_aug", "3"),
    ("exp4a_efficientnet_frozen", "4a"),
    ("exp4b_efficientnet_finetune", "4b"),
    ("exp5a_ast_frozen", "5a"),
    ("exp5b_ast_lora", "5b"),
]


def pct(mean: float, std: float | None = None) -> str:
    return f"{mean * 100:.2f}% ± {std * 100:.2f}%" if std is not None else f"{mean * 100:.2f}%"


def fmt_time(seconds: float) -> str:
    return f"{seconds:.1f} s" if seconds < 120 else f"{seconds / 60:.1f} min"


def load_rows() -> list[dict]:
    rows = []
    for folder, label in EXPERIMENTS:
        path = RESULTS_DIR / folder / "summary.json"
        if not path.is_file():
            raise FileNotFoundError(f"Falta {path}")
        s = json.loads(path.read_text(encoding="utf-8"))
        m = s["metrics"]
        params = s.get("n_trainable_params")
        rows.append({
            "label": label,
            "name": s["model_name"],
            "acc": pct(m["acc_mean"], m["acc_std"]),
            "f1": pct(m["macro_f1_mean"], m["macro_f1_std"]),
            "top5": pct(m["top5_mean"], m["top5_std"]),
            "macro": pct(m["macro_cat_acc_mean"], m["macro_cat_acc_std"]),
            "params": f"{params:,}" if params else "— (clásico)",
            "latency": f"{s['infer_ms_per_clip']:.2f} ms",
            "time": fmt_time(s["train_time_sec"]),
            "acc_value": m["acc_mean"],
        })
    return rows


def render_markdown(rows: list[dict]) -> str:
    head = (
        "| Exp | Modelo | Acc 50 clases (Media ± Std) | Macro-F1 (Media ± Std) | Top-5 Acc | "
        "Acc 5 Macro-Cat | Params entrenables | Latencia / clip | Tiempo (5 folds) |\n"
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
    )
    body = "".join(
        f"| {r['label']} | {r['name']} | `{r['acc']}` | `{r['f1']}` | `{r['top5']}` | `{r['macro']}` | "
        f"`{r['params']}` | `{r['latency']}` | `{r['time']}` |\n"
        for r in rows
    )
    return head + body


def check_readme(rows: list[dict]) -> int:
    """Compara accuracy, latencia y tiempo de cada fila de la tabla del README con los summary.json."""
    text = README_PATH.read_text(encoding="utf-8")
    problems = 0
    for r in rows:
        line = next(
            (ln for ln in text.splitlines()
             if re.match(rf"^\|\s*\**{re.escape(r['label'])}\**\s*\|", ln) and "±" in ln),  # fila de la tabla maestra
            None,
        )
        if line is None:
            print(f"[FALTA ] Exp {r['label']}: no hay fila en la tabla del README")
            problems += 1
            continue
        for key, value in (("acc", r["acc"]), ("f1", r["f1"]), ("latency", r["latency"]), ("time", r["time"])):
            if value not in line.replace("*", ""):
                print(f"[DIFIERE] Exp {r['label']} · {key}: summary.json = {value!r} no aparece en el README")
                problems += 1
    print("README coherente con results/*/summary.json" if not problems else f"{problems} diferencia(s) encontradas")
    return 1 if problems else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", type=Path, help="Guarda la tabla Markdown en este archivo")
    parser.add_argument("--check-readme", action="store_true", help="Verifica que el README coincida con los summary.json")
    args = parser.parse_args()

    rows = load_rows()
    if args.check_readme:
        return check_readme(rows)
    table = render_markdown(rows)
    best = max(rows, key=lambda r: r["acc_value"])
    report = f"# Tabla maestra comparativa (generada desde results/*/summary.json)\n\n{table}\nMejor modelo (Top-1): **{best['name']}** — `{best['acc']}`.\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"Guardado en {args.output}")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
