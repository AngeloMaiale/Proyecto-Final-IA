"""Inferencia en vivo y evaluación sobre grabaciones propias (.wav / .flac / .ogg) del equipo.

Ejemplos de uso:
  1) Predecir un archivo suelto con el mejor modelo (AST + LoRA o CNN + Aug):
       python scripts/run_custom_test.py ruta/a/mi_golpe.wav --model ast_lora

  2) Evaluar una carpeta estructurada `data/custom_test/<clase_esc50>/*.wav`:
       python scripts/run_custom_test.py --folder data/custom_test --model ast_lora
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.config import (  # noqa: E402
    AST_MODEL_NAME,
    CHECKPOINTS_DIR,
    DURATION_SEC,
    SAMPLE_RATE_AST,
    SAMPLE_RATE_MEL,
)
from src.dataset import LogMelFrontend  # noqa: E402
from src.eval_utils import build_target_mappings  # noqa: E402
from src.features import load_audio  # noqa: E402
from src.models import AudioCNN2D, EfficientNetAudio  # noqa: E402
from src.splits import load_esc50_metadata  # noqa: E402


def _predict_cnn_or_effnet(
    audio_paths: list[Path],
    model_key: str,
    fold: int,
    device: torch.device,
) -> np.ndarray:
    if model_key == "cnn_aug":
        ckpt_path = CHECKPOINTS_DIR / "exp3_cnn_scratch_aug" / f"fold_{fold}.pt"
        n_ch = 1
        model = AudioCNN2D(in_chans=1, num_classes=50).to(device)
    elif model_key == "effnet_ft":
        ckpt_path = CHECKPOINTS_DIR / "exp4b_efficientnet_finetune" / f"fold_{fold}.pt"
        n_ch = 3
        model = EfficientNetAudio(pretrained=False, freeze_backbone=False).to(device)
    else:
        raise ValueError(model_key)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    frontend = LogMelFrontend(n_channels=n_ch, use_spec_augment=False).to(device)
    frontend.spec_mean.copy_(ckpt["spec_mean"].to(device))
    frontend.spec_std.copy_(ckpt["spec_std"].to(device))
    frontend.eval()

    probs_all = []
    with torch.no_grad():
        for path in audio_paths:
            wav = load_audio(path, target_sr=SAMPLE_RATE_MEL, duration=DURATION_SEC)
            t_wav = torch.from_numpy(wav).unsqueeze(0).to(device)
            logits = model(frontend(t_wav))
            probs_all.append(torch.softmax(logits.float(), dim=1)[0].cpu().numpy())
    return np.vstack(probs_all)


def _predict_ast_lora(
    audio_paths: list[Path],
    fold: int,
    device: torch.device,
) -> np.ndarray:
    from peft import PeftModel
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    adapter_dir = CHECKPOINTS_DIR / "exp5b_ast_lora" / f"fold_{fold}"
    extractor = ASTFeatureExtractor.from_pretrained(AST_MODEL_NAME)
    base = ASTForAudioClassification.from_pretrained(
        AST_MODEL_NAME,
        num_labels=50,
        ignore_mismatched_sizes=True,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, adapter_dir).to(device)
    model.eval()

    probs_all = []
    with torch.no_grad():
        for path in audio_paths:
            wav = load_audio(path, target_sr=SAMPLE_RATE_AST, duration=DURATION_SEC)
            fbank = extractor(wav, sampling_rate=SAMPLE_RATE_AST, return_tensors="pt")[
                "input_values"
            ].to(device)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                enabled=device.type == "cuda",
            ):
                logits = model(input_values=fbank).logits
            probs_all.append(torch.softmax(logits.float(), dim=1)[0].cpu().numpy())
    return np.vstack(probs_all)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inferencia en audios propios usando modelos ESC-50.")
    parser.add_argument("audio", nargs="?", type=Path, help="Ruta a un archivo de audio individual.")
    parser.add_argument("--folder", type=Path, default=None, help="Carpeta con subcarpetas <clase_esc50>/*.wav.")
    parser.add_argument(
        "--model",
        choices=["cnn_aug", "effnet_ft", "ast_lora"],
        default="ast_lora",
        help="Modelo entrenado a utilizar.",
    )
    parser.add_argument("--fold", type=int, default=1, help="Fold del checkpoint a cargar (1..5).")
    parser.add_argument("--topk", type=int, default=5, help="Número de predicciones Top-K a mostrar.")
    args = parser.parse_args()

    df = load_esc50_metadata(verify_files=False)
    id_to_cat, _ = build_target_mappings(df)
    valid_cats = set(id_to_cat.values())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.folder is not None:
        audio_paths = sorted(
            p for p in args.folder.rglob("*") if p.suffix.lower() in {".wav", ".flac", ".ogg"}
        )
        if not audio_paths:
            raise FileNotFoundError(f"No se encontraron archivos de audio en {args.folder}")
    elif args.audio is not None:
        audio_paths = [args.audio]
    else:
        parser.error("Debes proporcionar un archivo de audio o --folder <carpeta>.")

    if args.model == "ast_lora":
        probs = _predict_ast_lora(audio_paths, fold=args.fold, device=device)
    else:
        probs = _predict_cnn_or_effnet(audio_paths, model_key=args.model, fold=args.fold, device=device)

    correct = 0
    evaluated = 0
    for path, p_vec in zip(audio_paths, probs):
        top_idx = np.argsort(p_vec)[::-1][: args.topk]
        top_str = ", ".join(f"{id_to_cat[int(i)]} ({p_vec[i]*100:.1f}%)" for i in top_idx)
        true_lbl = path.parent.name if path.parent.name in valid_cats else None
        if true_lbl is not None:
            evaluated += 1
            hit = id_to_cat[int(top_idx[0])] == true_lbl
            correct += int(hit)
            mark = "OK" if hit else "MISS"
            print(f"[{mark:4s}] {path.name:28s} | Real: {true_lbl:18s} | Top-{args.topk}: {top_str}")
        else:
            print(f"[PRED] {path.name:28s} | Top-{args.topk}: {top_str}")

    if evaluated > 0:
        print(f"\nAccuracy In-the-Wild ({args.model}, fold {args.fold}): {correct}/{evaluated} ({correct/evaluated*100:.1f}%)")


if __name__ == "__main__":
    main()
