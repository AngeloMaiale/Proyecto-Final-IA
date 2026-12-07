# Guion de presentación — ESC-50 (12 min + 3 min de preguntas)

**Reparto:** Integrante A = quien presenta el bloque inicial y el de análisis (≈ 6 min) · Integrante B = quien presenta el bloque de Deep Learning/Transfer Learning (≈ 5.5 min) · cierre conjunto (0.75 min).
Todas las cifras salen de `results/*/summary.json`, de los notebooks 06–08 y del README.

| # | Min | Quién | Diapositiva | Mensaje clave (y cifras) |
| :-: | :---: | :---: | :--- | :--- |
| 1 | 0:00 – 0:45 | A | **Motivación y pregunta** | ¿Se pueden reconocer 50 sonidos (golpes, animales, entorno) solo con audio? Referencia humana: `81.3%` (Piczak, 2015). 4 familias, 8 configuraciones, un único protocolo. |
| 2 | 0:45 – 1:30 | A | **ESC-50 y el espectrograma Log-Mel** | 2,000 clips de 5 s, 50 clases, 5 macro-categorías (400 clips c/u). Comparar visualmente un golpe (impulso vertical) frente a un animal (armónicos). Eventos impulsivos: >85% de frames casi silenciosos. |
| 3 | 1:30 – 2:30 | A | **Protocolo 3-1-1 sin fuga de datos** | Folds oficiales, test nunca tocado, normalización solo en Train, augmentation solo *on-the-fly*. Auditoría de `src_file` (1,524 grabaciones, 0 fugas intra-clase). **11 tests de `pytest` en < 1 s** verifican OOF, métricas y assets. |
| 4 | 2:30 – 4:00 | A | **Exp 1 · Baseline clásico** | MFCC + SVM `51.40%` / LightGBM `54.05%`. Promediar MFCC borra *cuándo* ocurre un golpe y la cadencia de un helicóptero (`F1 0.08` en LightGBM). |
| 5 | 4:00 – 5:15 | B | **Exp 2–3 · CNN 2D desde cero** | Espectrograma 2D: `54.05% → 77.05%` (+23.0 pp); SpecAugment + Mixup: `79.70%`, `1.20M` params, `0.86 ms/clip`. |
| 6 | 5:15 – 6:15 | B | **Exp 4 · EfficientNet-B0 (ImageNet)** | Congelado `47.15%` (peor que LightGBM) → fine-tuning `79.10%`. Brecha de dominio: fotos RGB ≠ espectrogramas. |
| 7 | 6:15 – 7:30 | B | **Exp 5 · AST (AudioSet): congelado vs. LoRA** | AST congelado `94.55%` con `39,986` params entrenables; LoRA `94.35%` (Top-5 `99.80%`, macro-cat. `96.90%`). Preentrenar en el dominio correcto es el factor dominante. |
| 8 | 7:30 – 8:30 | B | **Grad-CAM** | La CNN mira los impulsos en `door_wood_knock` y `glass_breaking`, y los armónicos en `rooster` y `siren`: no hace trampa con el silencio. |
| 9 | 8:30 – 9:30 | B | **Robustez ante ruido (SNR)** | A 10 dB: AST + LoRA `85.2%` vs. LightGBM `18.2%`; a 0 dB LightGBM colapsa a `5.2%`. |
| 10 | 9:30 – 10:15 | A | **Autopsia de errores y mapa de 50 clases** | AST: 109 fallos (`5.45%`). Difíciles: `helicopter` `0.635`, `washing_machine` `0.753`, `wind` `0.825`; 8 clases con F1 = 1.00. Pares: `helicopter → washing_machine` (9), `footsteps → door_wood_knock` (5). 36 clips fallan en los 4 modelos profundos. |
| 11 | 10:15 – 11:15 | A | **Ensemble, calibración y Pareto** | Ensemble `95.40%` (+0.85 pp, McNemar `p = 0.009`; techo oracle `97.60%`). Modelos sub-confiados (ECE `0.10–0.16`). Con τ = 0.70: `78.1%` de cobertura y `99.6%` de precisión. Pareto: `CNN + Aug` (`0.86 ms`) vs. `AST` (`21.26 ms`): +14.85 pp por 24.7× latencia. |
| 12 | 11:15 – 12:00 | A + B | **Conclusiones honestas** | Funcionó: espectrograma 2D + augmentation; preentrenamiento de audio. Sorprendió: LoRA no mejora el Top-1 de AST congelado; ImageNet congelado rinde peor que LightGBM; el ensemble mejora la accuracy pero no la calibración. Futuro: destilación AST → CNN ligera, *temperature scaling*, grabaciones propias (*in-the-wild*) y audio polifónico. |

> **Nota de honestidad:** la prueba *in-the-wild* con grabaciones propias **no** se ha realizado todavía; si no se hace, presentarla solo como trabajo futuro (diapositiva 12).

---

## Preguntas probables y respuestas breves

1. **¿Por qué no un `train_test_split` aleatorio?** Varios clips de ESC-50 provienen de la misma grabación de Freesound (`src_file`); mezclarlos entre train y test filtraría información. Usamos los 5 folds oficiales en esquema rotatorio 3-1-1 (test nunca se toca ni para *early stopping*), normalizando solo con Train y aplicando augmentation solo en Train.
2. **¿Por qué Log-Mel supera a MFCC promediado?** Promediar MFCC en 5 s elimina el *cuándo* de un golpe breve (85–95% del clip es silencio) y la cadencia de un helicóptero. El espectrograma 2D conserva tiempo y frecuencia.
3. **¿Por qué EfficientNet congelado `47.15%` y AST congelado `94.55%`?** Brecha de dominio: EfficientNet aprendió sobre fotos RGB de ImageNet; AST se preentrenó con ~2 millones de audios de AudioSet, que comparten la física de los sonidos de ESC-50.
4. **¿Por qué LoRA (`94.35%`) no supera al AST congelado (`94.55%`)?** Con un backbone ya alineado al dominio y solo 24 clips de entrenamiento por clase y fold, una cabeza lineal regularizada ya separa casi óptimamente las clases. LoRA solo mejora Top-5 (`99.80%`) y macro-categoría (`96.90%`), con mucho más cómputo (`61.6 min` vs. `10.9 s`).
5. **¿Qué demostró Grad-CAM?** Que la CNN se apoya en las regiones tiempo-frecuencia correctas (impulsos verticales, bandas armónicas) y no en el silencio o artefactos; en los fallos la atención se dispersa sobre fondos estacionarios.
6. **¿Qué modelo pondrían en producción?** Con servidor/GPU y máxima precisión y robustez: AST congelado o el ensemble con umbral de confianza. En dispositivo embebido (< 1 ms): `AudioCNN2D + Aug` (`79.70%`, `0.86 ms`, `1.2M` params).
7. **¿El ensemble es una mejora real o ruido?** +0.85 pp sobre AST congelado, con IC95% bootstrap pareado `[+0.25, +1.45] pp` y McNemar exacto `p = 0.009` (corrige 28 clips y rompe 11). Pesos iguales (`95.55%`) y *leave-one-fold-out* (`95.70%`) dan lo mismo, así que no depende del ajuste de pesos. Es una mejora modesta; el techo oracle es `97.60%`.
8. **¿Eligieron los pesos mirando el test?** No: se eligen en el fold de validación `(k mod 5) + 1`. Limitación: solo se habían guardado las probabilidades del fold de test, así que se usan las predicciones OOF de ese fold (producidas por otra iteración) como proxy de validación.
9. **¿Qué significa que los modelos estén sub-confiados?** Que cuando dicen, p. ej., 70% de seguridad, aciertan más de lo que dicen (ECE `0.10–0.16`). La confianza sí ordena bien los aciertos (por eso la abstención funciona), pero habría que recalibrarla (*temperature scaling*) si se quisieran probabilidades fiables.
10. **¿Qué limitaciones tiene el estudio?** ESC-50 es limpio y de una sola etiqueta por clip de 5 s; no probamos audio polifónico ni grabaciones reales con otro micrófono (*domain shift*); las diferencias de ~1 pp entre variantes deben leerse con cautela.
