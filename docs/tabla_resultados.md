# Tabla maestra comparativa (generada desde results/*/summary.json)

| Exp | Modelo | Acc 50 clases (Media ± Std) | Macro-F1 (Media ± Std) | Top-5 Acc | Acc 5 Macro-Cat | Params entrenables | Latencia / clip | Tiempo (5 folds) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1a | SVM (RBF) + 184 MFCC/Espectrales | `51.40% ± 4.18%` | `49.70% ± 4.31%` | `82.95% ± 1.88%` | `65.15% ± 2.80%` | `— (clásico)` | `0.51 ms` | `32.2 s` |
| 1b | LightGBM + 184 MFCC/Espectrales | `54.05% ± 2.46%` | `52.32% ± 2.67%` | `84.40% ± 0.76%` | `68.25% ± 2.50%` | `— (clásico)` | `0.32 ms` | `73.2 s` |
| 2 | CNN 2D desde cero (Sin Aug) | `77.05% ± 1.52%` | `76.24% ± 2.03%` | `96.60% ± 1.46%` | `85.30% ± 2.23%` | `1,198,290` | `0.81 ms` | `18.6 min` |
| 3 | CNN 2D desde cero (+ Aug) | `79.70% ± 2.79%` | `79.00% ± 2.86%` | `97.40% ± 1.42%` | `87.25% ± 1.74%` | `1,198,290` | `0.86 ms` | `31.3 min` |
| 4a | EfficientNet-B0 (ImageNet Congelado) | `47.15% ± 1.29%` | `45.78% ± 0.89%` | `81.60% ± 2.52%` | `62.85% ± 1.97%` | `64,050` | `0.68 ms` | `6.3 min` |
| 4b | EfficientNet-B0 (ImageNet Fine-Tuning) | `79.10% ± 3.63%` | `78.39% ± 3.76%` | `95.85% ± 1.23%` | `87.15% ± 1.91%` | `4,071,598` | `0.69 ms` | `14.3 min` |
| 5a | AST AudioSet (Congelado / Linear Probe) | `94.55% ± 1.28%` | `94.40% ± 1.39%` | `99.60% ± 0.38%` | `96.75% ± 1.31%` | `39,986` | `21.26 ms` | `10.9 s` |
| 5b | AST AudioSet + LoRA (r=8) | `94.35% ± 1.42%` | `94.20% ± 1.49%` | `99.80% ± 0.11%` | `96.90% ± 1.19%` | `334,898` | `24.03 ms` | `61.6 min` |

Mejor modelo (Top-1): **AST AudioSet (Congelado / Linear Probe)** — `94.55% ± 1.28%`.
