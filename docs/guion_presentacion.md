# Guion de Presentación con Láminas + Espacios en Notebook — ESC-50 (12 min + 3 min de preguntas)

Presentación híbrida diseñada para **12 diapositivas (16:9)** acompañadas de **4 momentos breves y planificados en los notebooks ejecutados** (15–20 s cada uno) para respaldar en vivo el código, la auditoría sin fuga y los outputs reales sin romper el ritmo de la exposición.

**Reparto (12:00 exactos):**
- **Laura (≈ 6:00 min):** Láminas 1–4 (`0:00–4:00`), Láminas 10–11 (`9:30–11:15`) y segunda mitad del cierre (`11:35–12:00`).
- **Angelo (≈ 6:00 min):** Láminas 5–9 (`4:00–9:30`) y primera mitad del cierre (`11:15–11:35`).

---

## Ventanas preabiertas (para alternar sin perder tiempo)

1. **Ventana principal:** Presentación de 12 diapositivas en pantalla completa.
2. **Pestañas listas de respaldo (VS Code / Jupyter / GitHub):**
   - `notebooks/01_eda_esc50.ipynb` *(celda de auditoría `src_file` y splits 3-1-1)*
   - `notebooks/03_cnn_desde_cero.ipynb` *(celda de ablación `TrainConfig` / `src/models.py` con `AvgPool + MaxPool`)*
   - `notebooks/06_analisis_errores_gradcam_robustez.ipynb` *(sección Grad-CAM y tabla de fallos concretos)*
   - `notebooks/07_ensemble_y_calibracion.ipynb` *(tabla de pesos por fold en validación, McNemar `p = 0.009` y umbrales $\tau$)*

---

## Estructura de las 12 Diapositivas y Espacios en Vivo

| # | Min | Quién | Diapositiva | Soporte Visual / Espacio en Notebook | Mensaje clave (y cifras verificadas) |
| :-: | :---: | :---: | :--- | :--- | :--- |
| **1** | 0:00 – 0:45 | **Laura** | **Portada, motivación y pregunta** | Solo lámina | ¿Se pueden reconocer 50 sonidos (golpes, animales, entorno) solo con audio? Referencia humana oficial: `81.3%` (*Piczak, 2015*). 4 familias, 8 configuraciones + ensemble post-hoc bajo un único protocolo. |
| **2** | 0:45 – 1:30 | **Laura** | **ESC-50 y el espectrograma Log-Mel** | Solo lámina (`eda_spectrogram_gallery`, `eda_audio_stats`) | 2,000 clips de 5 s (`44.1 kHz`), 50 clases, 5 macro-categorías (`400` clips c/u). Contraste visual: golpe (`door_wood_knock`, `glass_breaking`) = barra vertical breve (**>85% frames silenciosos**) vs. animal (`rooster`) = armónicos curvos vs. lluvia = textura continua. |
| **3** | 1:30 – 2:45 | **Laura** | **Protocolo 3-1-1 sin fuga de datos** | **Lámina + Espacio Notebook #1 (20 s):** mostrar `notebooks/01_eda_esc50.ipynb` (auditoría `src_file` y splits 3-1-1) | Folds oficiales en esquema rotatorio 3-1-1 (Test nunca tocado ni para *early stopping*), normalización y augmentation solo en Train. Auditoría real: `1,524` `src_file`, **0 fugas intra-clase** (y 4 pares inter-clase monitoreados) + **11 tests de `pytest`**. |
| **4** | 2:45 – 4:00 | **Laura** | **Exp 1 · Baseline clásico (MFCC)** | Solo lámina (`exp1_per_class_f1`) | 184 descriptores acústicos tabulares: **SVM `51.40%`** / **LightGBM `54.05%`** (~27 pp bajo humanos; `69.1%` de errores cruzan macro-categoría). Revisión honesta de hipótesis ($\rho = -0.14$, $p = 0.336$): promediar MFCC destruye golpes breves y el ritmo de `helicopter` (`F1 = 0.08`). |
| **5** | 4:00 – 5:15 | **Angelo** | **Exp 2–3 · CNN 2D desde cero + Ablación** | **Lámina + Espacio Notebook #2 (20 s):** mostrar `src/models.py` (`AudioCNN2D`: `avg_pool + max_pool`) y outputs de `notebooks/03_cnn_desde_cero.ipynb` | `AudioCNN2D` (`1.20M` params) con **Global Avg + Max Pooling** guiado por el EDA. Espectrograma 2D sin Aug: `54.05% → 77.05%` (+23.0 pp); con Wave + SpecAugment + Mixup: **`79.70%`** (+2.65 pp), Top-5 `97.4%`, `91.2%` en *Interiores/Golpes* y `0.86 ms/clip`. |
| **6** | 5:15 – 6:15 | **Angelo** | **Exp 4 · Transfer Learning desde Visión (`EfficientNet-B0`)** | Solo lámina (`exp4_efficientnet_comparison`) | Entrada 3 canales (`Log-Mel`, $\Delta$, $\Delta^2$). **Congelado cae a `47.15%`** (peor que LightGBM por brecha de dominio fotos RGB vs. espectrogramas); **Fine-Tuning** salta +31.95 pp a **`79.10%`** en `14.3 min` (`89.2%` Animales), pero no supera a la CNN propia de 3.4× menos parámetros. |
| **7** | 6:15 – 7:30 | **Angelo** | **Exp 5 · Transfer Learning en Audio (`AST`: Congelado vs. LoRA)** | Solo lámina (`exp5_master_comparison`) | Transformer `86.2M` preentrenado en ~2M audios de AudioSet (RTX 4050 6 GB, `bf16` + `SDPA`). **AST congelado** (`39,986` params entrenables, `10.9 s` sobre embeddings) dispara a **`94.55%`** (+13.25 pp sobre humanos). **AST + LoRA** (`r=8`, `0.39%` params, `3.2 GB` VRAM) empata en Top-1 (`94.35%`) y lidera en Top-5 (`99.80%`) y Macro-Cat (`96.90%`, `99.2%` Animales). |
| **8** | 7:30 – 8:30 | **Angelo** | **Explicabilidad visual con Grad-CAM** | **Lámina + Espacio Notebook #3 (20 s):** mostrar `notebooks/06_analisis_errores_gradcam_robustez.ipynb` (bloque Grad-CAM sobre Fold 1 Test) | La CNN enfoca los impactos verticales en `door_wood_knock` (`99.5%`) y `glass_breaking` (`99.3%`) ignorando el silencio, y los armónicos en `rooster` (`97.7%`) y `siren` (`97.9%`). En errores (`helicopter → engine`, `wind → sea_waves`) la atención se difumina en el fondo estacionario. |
| **9** | 8:30 – 9:30 | **Angelo** | **Robustez ante ruido blanco (SNR)** | Solo lámina (`exp6_noise_robustness_snr`) | Estrés en Fold 1 (`Limpio → 20 → 10 → 0 dB`): **LightGBM colapsa** (`55.0% → 18.2% → 5.2%`); CNN+Aug (`70.5%` a 10 dB) y EfficientNet FT (`74.8%`) resisten bien; **AST + LoRA mantiene `85.2%` a 10 dB** (aún encima del `81.3%` humano en limpio) y `62.5%` a 0 dB. |
| **10** | 9:30 – 10:15 | **Laura** | **Autopsia de errores y mapa de 50 clases** | Solo lámina (`exp6_error_autopsy_spectrograms`) | AST congelado: `109` fallos (`5.45%`), **`F1 = 1.00` en 8 clases**, `0` clases `<0.50`; `36` clips fallan en los 4 modelos profundos. Casos concretos: `helicopter → airplane` (`98.9%`), `footsteps → door_wood_knock` (`91.8%`, piso de madera), `washing_machine → engine` (`86.9%`), `wind → sea_waves` (`80.7%`). Auditoría cerrada: **9/9 aciertos** en `src_file` inter-clase. |
| **11** | 10:15 – 11:15 | **Laura** | **Ensemble, calibración y frontera de Pareto** | **Lámina + Espacio Notebook #4 (20 s):** mostrar `notebooks/07_ensemble_y_calibracion.ipynb` (pesos por fold, McNemar y tabla de umbrales $\tau$) | **Ensemble post-hoc `95.40% ± 1.65%`** (+0.85 pp, McNemar `p = 0.009`, techo oracle `97.60%`). Modelos profundos sub-confiados (`ECE 0.10–0.16`), pero abstención en $\tau = 0.70$ da **`99.6%` de precisión con `78.1%` de cobertura**. **Pareto:** `AST congelado` (`21.26 ms`) vs. `CNN + Aug` (`0.86 ms`): `+14.85 pp` a cambio de `24.7×` latencia. |
| **12** | 11:15 – 12:00 | **Angelo + Laura** | **Conclusiones honestas y trabajo futuro** | Solo lámina | **Funcionó:** espectrograma 2D + Aug; preentrenamiento nativo en audio. **Sorprendió:** ImageNet congelado `<` LightGBM; LoRA no superó en Top-1 a AST congelado; ensemble mejora accuracy pero no ECE. **Futuro:** destilación AST → CNN `<1 ms`, *temperature scaling*, audio polifónico y prueba *in-the-wild* con grabaciones propias. |

> **Nota de honestidad:** la prueba *in-the-wild* con grabaciones propias **no** se ha realizado todavía; presentarla únicamente como trabajo futuro en la diapositiva 12.

---

## Preguntas probables del profesor (3 min Q&A) y respuestas breves

1. **¿Por qué no un `train_test_split` aleatorio?** Varios clips de ESC-50 provienen de la misma grabación de Freesound (`src_file`); mezclarlos entre train y test filtraría información. Usamos los 5 folds oficiales en esquema rotatorio 3-1-1 (test nunca se toca ni para *early stopping*), normalizando solo con Train y aplicando augmentation solo en Train.
2. **¿Por qué Log-Mel supera a MFCC promediado?** Promediar MFCC en 5 s elimina el *cuándo* de un golpe breve (85–95% del clip es silencio) y la cadencia de un helicóptero. El espectrograma 2D conserva tiempo y frecuencia.
3. **¿Por qué EfficientNet congelado `47.15%` y AST congelado `94.55%`?** Brecha de dominio: EfficientNet aprendió sobre fotos RGB de ImageNet; AST se preentrenó con ~2 millones de audios de AudioSet, que comparten la física de los sonidos de ESC-50.
4. **¿Por qué LoRA (`94.35%`) no supera al AST congelado (`94.55%`)?** Con un backbone ya alineado al dominio y solo 24 clips de entrenamiento por clase y fold, una cabeza lineal regularizada ya separa casi óptimamente las clases. LoRA solo mejora Top-5 (`99.80%`) y macro-categoría (`96.90%`), con mucho más cómputo (`61.6 min` vs. `10.9 s` sobre embeddings).
5. **¿Qué demostró Grad-CAM?** Que la CNN se apoya en las regiones tiempo-frecuencia correctas (impulsos verticales, bandas armónicas) y no en el silencio o artefactos; en los fallos la atención se dispersa sobre fondos estacionarios.
6. **¿Qué modelo pondrían en producción?** Con servidor/GPU y máxima precisión y robustez: AST congelado o el ensemble con umbral de confianza. En dispositivo embebido (< 1 ms): `AudioCNN2D + Aug` (`79.70%`, `0.86 ms`, `1.2M` params).
7. **¿El ensemble es una mejora real o ruido?** +0.85 pp sobre AST congelado, con IC95% bootstrap pareado `[+0.25, +1.45] pp` y McNemar exacto `p = 0.009` (corrige 28 clips y rompe 11). Pesos iguales (`95.55%`) y *leave-one-fold-out* (`95.70%`) dan lo mismo, así que no depende del ajuste de pesos. Es una mejora modesta; el techo oracle es `97.60%`.
8. **¿Eligieron los pesos del ensemble mirando el test?** No: se eligen en el fold de validación `(k mod 5) + 1`. Limitación honesta: solo se habían guardado las probabilidades del fold de test, así que se usan las predicciones OOF de ese fold (producidas por otra iteración) como proxy de validación.
9. **¿Qué significa que los modelos estén sub-confiados?** Que cuando dicen, p. ej., 70% de seguridad, aciertan más de lo que dicen (`ECE 0.10–0.16`). La confianza sí ordena bien los aciertos (por eso la abstención funciona), pero habría que recalibrarla (*temperature scaling*) si se quisieran probabilidades fiables.
10. **¿Qué limitaciones tiene el estudio?** ESC-50 es limpio y de una sola etiqueta por clip de 5 s; no probamos audio polifónico ni grabaciones reales con otro micrófono (*domain shift*); las diferencias de ~1 pp entre variantes deben leerse con cautela.
