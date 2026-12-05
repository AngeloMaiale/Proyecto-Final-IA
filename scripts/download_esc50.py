"""Descarga reproducible y verificación de integridad del dataset ESC-50."""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

# Permite ejecutar el script directamente: python scripts/download_esc50.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DATA_DIR,
    ESC50_AUDIO_DIR,
    ESC50_DIR,
    ESC50_META_CSV,
    ESC50_ZIP_URL,
    ensure_dirs,
)
from src.splits import (  # noqa: E402
    get_311_folds,
    load_esc50_metadata,
    verify_no_src_file_leakage,
)


def _download_with_progress(url: str, dest: Path) -> None:
    """Descarga un archivo mostrando progreso en consola."""
    print(f"Descargando ESC-50 desde:\n  {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "ProyectoFinalIA-ESC50/1.0"})

    with urllib.request.urlopen(req, timeout=120) as response, open(dest, "wb") as out_file:
        total_header = response.headers.get("Content-Length")
        total_bytes = int(total_header) if total_header and total_header.isdigit() else None
        chunk_size = 1024 * 256
        downloaded = 0
        last_pct = -1

        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            out_file.write(chunk)
            downloaded += len(chunk)

            if total_bytes:
                pct = int(downloaded * 100 / total_bytes)
                if pct != last_pct and pct % 5 == 0:
                    mb_done = downloaded / (1024**2)
                    mb_tot = total_bytes / (1024**2)
                    print(f"  Progreso: {pct:3d}% ({mb_done:.1f} / {mb_tot:.1f} MB)", flush=True)
                    last_pct = pct
            elif downloaded % (50 * 1024 * 1024) < chunk_size:
                print(f"  Descargados: {downloaded / (1024**2):.1f} MB...", flush=True)

    print(f"Descarga completada: {dest} ({dest.stat().st_size / (1024**2):.1f} MB)")


def download_and_extract(force: bool = False) -> None:
    """Descarga y extrae ESC-50 en data/esc50/."""
    ensure_dirs()

    if not force and ESC50_META_CSV.exists() and ESC50_AUDIO_DIR.exists():
        wav_count = len(list(ESC50_AUDIO_DIR.glob("*.wav")))
        if wav_count == 2000:
            print(f"ESC-50 ya está disponible en {ESC50_DIR} ({wav_count} archivos .wav).")
            return

    zip_path = DATA_DIR / "ESC-50-master.zip"
    if force and ESC50_DIR.exists():
        shutil.rmtree(ESC50_DIR)

    try:
        _download_with_progress(ESC50_ZIP_URL, zip_path)

        print(f"Extrayendo archivos en {ESC50_DIR}...")
        temp_extract = DATA_DIR / "_esc50_extract_tmp"
        if temp_extract.exists():
            shutil.rmtree(temp_extract)

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(temp_extract)

        extracted_root = temp_extract / "ESC-50-master"
        if not extracted_root.exists():
            candidates = [p for p in temp_extract.iterdir() if p.is_dir()]
            if not candidates:
                raise RuntimeError("El archivo ZIP de ESC-50 no contiene un directorio raíz válido.")
            extracted_root = candidates[0]

        ESC50_DIR.mkdir(parents=True, exist_ok=True)
        for sub in ("audio", "meta"):
            src_sub = extracted_root / sub
            dst_sub = ESC50_DIR / sub
            if dst_sub.exists():
                shutil.rmtree(dst_sub)
            shutil.move(str(src_sub), str(dst_sub))

        shutil.rmtree(temp_extract)
    finally:
        if zip_path.exists():
            zip_path.unlink()

    print("Extracción completada.")


def verify_dataset() -> None:
    """Ejecuta comprobaciones completas de integridad y cero fuga de datos."""
    df = load_esc50_metadata(verify_files=True)
    stats = verify_no_src_file_leakage(df)

    print("\n=== Verificación de Integridad ESC-50 ===")
    print(f"  Clips totales                 : {stats['n_clips']} (esperado: 2000)")
    print(f"  Clases únicas                 : {stats['n_classes']} (esperado: 50)")
    print(f"  Folds oficiales               : {stats['n_folds']} (esperado: 5)")
    print(f"  Fuentes src_file únicas       : {stats['n_unique_src_files']}")
    print(f"  Fugas intra-clase (src,clase) : {stats['within_class_leaked_src_files']} (OK)")
    print(
        f"  Fuentes inter-clase en >1 fold: {stats['cross_class_shared_src_files']} "
        f"({stats['cross_class_shared_clips']} clips / 2000 — ej. hen/rooster, clock_tick/clock_alarm)"
    )

    print("\n  Clips por macro-categoría:")
    for macro, count in df["macro_category"].value_counts().items():
        print(f"    - {macro:25s}: {count}")

    print("\n  Validando esquema rotatorio 3-1-1 (5 folds):")
    for split in get_311_folds(df):
        print(
            f"    - Test fold {split.test_fold} | Val fold {split.val_fold} | "
            f"Train folds {split.train_folds} -> "
            f"{len(split.train_df)} / {len(split.val_df)} / {len(split.test_df)} clips (0 leakage)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Descarga y verifica el dataset ESC-50.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-descarga y sobrescribe data/esc50 incluso si ya existe.",
    )
    args = parser.parse_args()

    download_and_extract(force=args.force)
    verify_dataset()


if __name__ == "__main__":
    main()
