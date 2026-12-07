# Reconocimiento de Eventos Acústicos mediante Espectrogramas de Audio (ESC-50)

> **Proyecto Final — Inteligencia Artificial**
> **Autores:** Angelo Maiale · Laura Ruidiaz
> Informe técnico autocontenido del proyecto. Todas las tablas, curvas, matrices, visualizaciones **Grad-CAM**, análisis de errores, calibración, frontera de Pareto y conclusiones se presentan directamente en este documento y son 100% reproducibles desde el código y notebooks del repositorio.

---

## 1. Descripción del Problema y del Dataset

### Problema y pregunta de investigación
¿En qué medida es posible clasificar automáticamente **50 tipos de sonidos del mundo real** —incluyendo golpes e impactos domésticos (`door_wood_knock`, `glass_breaking`, `clapping`), vocalizaciones de animales (`dog`, `rooster`, `cat`, `frog`), paisajes naturales, sonidos humanos no verbales y ruido urbano— utilizando **únicamente representaciones tiempo-frecuencia (espectrogramas)**, y cuál es la ganancia real de pasar de modelos clásicos sobre MFCCs a CNNs 2D desde cero, Transfer Learning desde visión artificial (ImageNet) y Transfer Learning nativo de audio con **LoRA**?

Como referencia externa verificada, el artículo original de ESC-50 (*Piczak, 2015*) establece una **precisión humana de 81.3%** mediante *crowdsourcing*. Nuestro objetivo fue evaluar progresivamente **8 configuraciones entrenadas** (4 familias de modelos) más un **ensemble post-hoc** bajo un protocolo único sin fuga de datos, verificando:
1. Cuánto aporta conservar la estructura 2D del espectrograma y aplicar Data Augmentation (*SpecAugment* + *Mixup* + ruido/shift).
2. Si transferir pesos desde imágenes naturales (**ImageNet**) basta frente a transferir desde audio nativo (**AudioSet**), comparando siempre **modelo sin ajustar (congelado) vs. modelo ajustado (fine-tuning / LoRA)**.
3. Qué regiones tiempo-frecuencia explican las decisiones (**Grad-CAM**), por qué falla incluso el mejor modelo, qué tan bien calibradas están sus probabilidades (**ECE** y **curva riesgo-cobertura**) y cómo resisten las distintas arquitecturas ante ruido fuerte (**SNR 20 → 10 → 0 dB**).

### Dataset: ESC-50 (*Environmental Sound Classification*)
- **Fuente oficial y descarga:** [karolpiczak/ESC-50 (GitHub)](https://github.com/karolpiczak/ESC-50) (~616 MB comprimido; descargable automáticamente en `data/esc50/` con `python scripts/download_esc50.py`).
- **Composición:** **2,000 clips de audio** `.wav` mono de `5.0 s` exactos a `44,100 Hz`, perfectamente balanceados en **50 clases** (`40` clips por clase) agrupadas en **5 macro-categorías** (`400` clips cada una):
  1. **Animales:** `dog`, `rooster`, `pig`, `cow`, `frog`, `cat`, `hen`, `insects`, `sheep`, `crow`.
  2. **Naturaleza y agua:** `rain`, `sea_waves`, `crackling_fire`, `crickets`, `chirping_birds`, `water_drops`, `wind`, `pouring_water`, `toilet_flush`, `thunderstorm`.
  3. **Humanos (no habla):** `crying_baby`, `sneezing`, `clapping`, `breathing`, `coughing`, `footsteps`, `laughing`, `brushing_teeth`, `snoring`, `drinking_sipping`.
  4. **Interiores / Domésticos y golpes:** `door_wood_knock`, `mouse_click`, `keyboard_typing`, `door_wood_creaks`, `can_opening`, `washing_machine`, `vacuum_cleaner`, `clock_alarm`, `clock_tick`, `glass_breaking`.
  5. **Exteriores / Urbanos:** `helicopter`, `chainsaw`, `siren`, `car_horn`, `engine`, `train`, `church_bells`, `airplane`, `fireworks`, `hand_saw`.

### Exploración acústica inicial (EDA)
Hallazgos verificados en [01_eda_esc50.ipynb](notebooks/01_eda_esc50.ipynb):
- **Homogeneidad física:** Los 2,000 clips tienen exactamente `44,100 Hz`, `5.0 s` de duración y **0 clips corruptos o silenciosos** (`peak < 1e-4`).
- **Auditoría de `src_file` (anti-leakage):** Existen 1,524 grabaciones originales únicas (`src_file`), con **0 fugas intra-clase** entre folds. Como hallazgo fino de auditoría, detectamos **4 `src_file` compartidos entre dos clases distintas** (9 de 2,000 clips = `0.45%`: pares `hen`/`rooster` y `clock_tick`/`clock_alarm` extraídos de la misma grabación ambiente en Freesound), los cuales auditamos al final en el análisis de errores.
- **Contraste temporal:** Las clases impulsivas (`can_opening`, `fireworks`, `mouse_click`, `glass_breaking`, `clock_tick`) presentan **>85% de frames casi silenciosos** dentro de sus 5 s, mientras que sonidos estacionarios (`siren`, `wind`, `vacuum_cleaner`) tienen **<25%**. Esto motivó incorporar **Global Avg + Global Max Pooling** en nuestra CNN propia.

![Distribución de folds y macro-categorías](assets/eda_distribution.png)

![Contraste temporal: eventos impulsivos vs. sonidos continuos](assets/eda_audio_stats.png)

![Ejemplos de ondas y espectrogramas Log-Mel por macro-categoría](assets/eda_spectrogram_gallery.png)

---

## 2. Métodos

### Protocolo de partición sin fuga de datos (*Data Leakage*)
Todos los experimentos se evaluaron sobre exactamente las mismas particiones reproducibles ([src/splits.py](src/splits.py)) respetando los **5 folds oficiales** de `meta/esc50.csv`:

1. **Validación cruzada rotatoria 3-1-1:** En cada iteración $k \in \{1..5\}$, el fold $k$ es **Test** (400 clips, nunca tocado para *early stopping* ni selección de hiperparámetros), el fold $(k \bmod 5) + 1$ es **Validación** (400 clips) y los 3 folds restantes forman **Entrenamiento** (1,200 clips). Al terminar las 5 iteraciones se obtienen predicciones limpias *out-of-fold* (OOF) para los **2,000 clips**, reportando `media ± desviación estándar` entre folds.
2. **Normalización ajustada exclusivamente en Train:** `StandardScaler` (Exp 1) y la estandarización Z-score por canal en `LogMelFrontend` (Exp 2–4) se ajustan únicamente sobre los 3 folds de entrenamiento en cada iteración. En AST (Exp 5) se emplean las constantes fijas preentrenadas de AudioSet (independientes de ESC-50).
3. **Data Augmentation estrictamente *on-the-fly* en Train:** Desplazamiento temporal circular (`±25%`), ganancia aleatoria (`±6 dB`), ruido gaussiano calibrado por SNR (`15–35 dB`), **SpecAugment** (*Frequency/Time Masking* con `iid_masks=True`) y **Mixup** se aplican solo en entrenamiento; validación y prueba se evalúan siempre en audio limpio.
4. **Verificación automatizada:** Una suite de **11 pruebas en `pytest`** ([tests/test_pipeline_integrity.py](tests/test_pipeline_integrity.py)) y el auditor [scripts/generate_summary_report.py](scripts/generate_summary_report.py) validan automáticamente la integridad de los 5 folds, la normalización de probabilidades OOF, la coincidencia exacta de métricas entre CSV/JSON/README y la ausencia de audios versionados en Git.

### Escalera experimental (4 familias, 8 configuraciones + Ensemble post-hoc)
| Exp | Familia | Modelo | Representación | Comparación científica |
| :---: | :--- | :--- | :--- | :--- |
| **1a / 1b** | Clásico (Baseline) | **SVM (RBF)** y **LightGBM** | 184 descriptores `librosa` (40 MFCC + 40 $\Delta$ + espectrales) | Línea base con métodos clásicos |
| **2** | Deep Learning desde cero | **AudioCNN2D** (`1.20M`, Avg+Max Pool) Sin Aug | Log-Mel (`1×128×216`, `22.05 kHz`) | Impacto del espectrograma 2D frente a MFCC |
| **3** | Deep Learning desde cero | **AudioCNN2D** (`1.20M`) + Augmentation | Log-Mel + Wave Aug + **SpecAugment** + **Mixup** | Ablación directa de Data Augmentation |
| **4a / 4b** | Transfer Learning (Visión) | **EfficientNet-B0** (ImageNet, `4.07M`) | Log-Mel 3 canales (`Log-Mel`, $\Delta$, $\Delta^2$) | **Congelado** (*Linear Probe*) vs. **Fine-Tuning** |
| **5a / 5b** | Transfer Learning (Audio) | **AST** (`MIT/ast-finetuned-audioset`, `86.2M`) | Fbank `16 kHz` (`1024×128`) | **Congelado** (*Linear Probe*) vs. **LoRA** (`r=8`, `0.39%` params) |
| **6** | Ensamblaje post-hoc | **Soft Voting** (`AST Cong. + AST LoRA + CNN+Aug`) | Probabilidades OOF `(2000, 50)` | Complementariedad, calibración (ECE) y abstención por confianza |

---

## 3. Resultados

Todos los modelos Deep Learning se entrenaron localmente en una **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)** usando precisión mixta nativa **`bfloat16`** y atención **`SDPA`** en AST.

### Tabla Maestra Comparativa (CV 5-Fold 3-1-1, 2,000 clips OOF)

| Exp | Modelo | Acc 50 clases (Media ± Std) | Macro-F1 (Media ± Std) | Top-5 Acc | Acc 5 Macro-Cat | Params entrenables | Latencia / clip | Tiempo (5 folds) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ref | Referencia Humana (*Piczak, 2015*) | `81.3%` | — | — | — | — | — | — |
| 1a | **SVM (RBF)** + 184 MFCC/Espectrales | `51.40% ± 4.18%` | `49.70% ± 4.31%` | `82.95% ± 1.88%` | `65.15% ± 2.80%` | — *(clásico)* | `0.51 ms` | `32.2 s` |
| 1b | **LightGBM** + 184 MFCC/Espectrales | `54.05% ± 2.46%` | `52.32% ± 2.67%` | `84.40% ± 0.76%` | `68.25% ± 2.50%` | — *(clásico)* | `0.32 ms` | `73.2 s` |
| 2 | **CNN 2D desde cero** (Sin Aug) | `77.05% ± 1.52%` | `76.24% ± 2.03%` | `96.60% ± 1.46%` | `85.30% ± 2.23%` | `1,198,290` | `0.81 ms` | `18.6 min` |
| 3 | **CNN 2D desde cero** (+ Aug) | `79.70% ± 2.79%` | `79.00% ± 2.86%` | `97.40% ± 1.42%` | `87.25% ± 1.74%` | `1,198,290` | `0.86 ms` | `31.3 min` |
| 4a | **EfficientNet-B0** (ImageNet Congelado) | `47.15% ± 1.29%` | `45.78% ± 0.89%` | `81.60% ± 2.52%` | `62.85% ± 1.97%` | `64,050` *(1.6%)* | `0.68 ms` | `6.3 min` |
| 4b | **EfficientNet-B0** (ImageNet Fine-Tuning) | `79.10% ± 3.63%` | `78.39% ± 3.76%` | `95.85% ± 1.23%` | `87.15% ± 1.91%` | `4,071,598` | `0.69 ms` | `14.3 min` |
| **5a** | **AST AudioSet (Congelado / Linear Probe)** | **`94.55% ± 1.28%`** | **`94.40% ± 1.39%`** | `99.60% ± 0.38%` | `96.75% ± 1.31%` | **`39,986`** *(0.05%)* | `21.26 ms` | **`10.9 s`** |
| **5b** | **AST AudioSet + LoRA (`r=8`)** | **`94.35% ± 1.42%`** | **`94.20% ± 1.49%`** | **`99.80% ± 0.11%`** | **`96.90% ± 1.19%`** | **`334,898`** *(0.39%)* | `24.03 ms` | `61.6 min` |
| **6** | **Ensemble Post-Hoc** (`AST Cong. + AST LoRA + CNN+Aug`) | **`95.40% ± 1.65%`** | **`95.34%`** *(global)* | — | — | *(post-hoc)* | — | `< 2 s` |

> *Nota de tiempos:* `Exp 1a/1b` corresponden a entrenamiento sobre los 184 descriptores cacheados (`~71.7 s` de extracción inicial única con `librosa`); `Exp 5a` (`10.9 s`) corresponde al ajuste de los 5 cabezales lineales sobre los embeddings cacheados de AST (`~77 s` de extracción inicial única en GPU). La tabla verificable automáticamente se encuentra también en [docs/tabla_resultados.md](docs/tabla_resultados.md).

![Comparativa Maestra de los 8 Modelos y Matriz Macro AST + LoRA](assets/exp5_master_comparison.png)

### Evolución paso a paso por experimento

#### Experimento 1 — Baseline Clásico ([02_baseline_clasico.ipynb](notebooks/02_baseline_clasico.ipynb))
- **LightGBM (`54.05%`) supera a SVM RBF (`51.40%`)** en todas las métricas con menor varianza entre folds, pero ambos quedan ~27 pp debajo de la referencia humana (`81.3%`) y el **69.1%** de sus errores cruzan entre macro-categorías distintas.
- **Revisión honesta de hipótesis:** La correlación de Spearman entre proporción de silencio y F1 resultó no significativa ($\rho = -0.14$, $p = 0.336$), porque promediar MFCCs en 5 s perjudica **tanto** a eventos breves (`door_wood_creaks`, `water_drops`, `mouse_click`) **como** a motores continuos donde se pierde la cadencia temporal (`helicopter` cae a `<10%` F1 y se confunde 18/40 veces con `airplane` o `train`).

![Comparación Exp 1: SVM RBF vs. LightGBM](assets/exp1_baseline_comparison.png)

![Matriz de confusión 5 macro-categorías e importancia de descriptores](assets/exp1_feature_importance_cm.png)

![Diagnóstico por clase y relación silencio vs. F1](assets/exp1_per_class_f1.png)

#### Experimentos 2 y 3 — CNN 2D desde Cero y Ablación de Augmentation ([03_cnn_desde_cero.ipynb](notebooks/03_cnn_desde_cero.ipynb))
- **Salto de representación (+23.0 pp):** Conservar el espectrograma 2D completo con `AudioCNN2D` elevó la precisión de `54.05%` a **`77.05% ± 1.52%`** sin augmentation.
- **Ganancia pura de Data Augmentation (+2.65 pp):** Activar wave augmentation, **SpecAugment** y **Mixup** subió el rendimiento a **`79.70% ± 2.79%`** (`97.40%` Top-5; Fold 3 = `84.00%`; `91.2%` en *Interiores/Golpes*), rozando el nivel humano entrenando desde cero con solo 1,200 clips por fold. Las mayores ganancias frente a MFCC ocurrieron en eventos breves: `door_wood_creaks` (`+58.3 pp`), `water_drops` (`+57.1 pp`), `breathing` (`+55.8 pp`) y `mouse_click` (`+47.9 pp`).

![Curvas de aprendizaje Exp 2 vs Exp 3](assets/exp2_3_cnn_learning_curves.png)

![Ablación Exp 1b vs Exp 2 vs Exp 3 y Matriz Macro](assets/exp2_3_ablation_comparison.png)

#### Experimento 4 — Transfer Learning desde Visión Artificial ([04_transfer_efficientnet.ipynb](notebooks/04_transfer_efficientnet.ipynb))
- **Brecha de dominio sin ajustar (Exp 4a):** Con el backbone de ImageNet congelado, `EfficientNet-B0` cae a **`47.15% ± 1.29%`** (peor que LightGBM), demostrando que las representaciones semánticas congeladas de fotos RGB no separan espectrogramas por sí solas.
- **Fine-Tuning completo (Exp 4b):** Descongelar la red dispara el rendimiento **+31.95 pp** hasta **`79.10% ± 3.63%`** (convergiendo en `14.3 min` vs. `31.3 min` de la CNN propia y destacando en *Animales*: `89.2%`), aunque nuestra CNN propia con Avg+Max Pooling (`79.70%`) siguió superándola ligeramente en sonidos impulsivos (*Interiores*: `91.2%` vs. `87.0%`).

![Comparación Exp 4: EfficientNet-B0 Congelado vs Fine-Tuning](assets/exp4_efficientnet_comparison.png)

#### Experimento 5 — Transfer Learning Nativo de Audio: AST Congelado vs. LoRA ([05_transfer_ast_lora.ipynb](notebooks/05_transfer_ast_lora.ipynb))
- **Dominio nativo (AudioSet) rompe el techo humano por +13.25 pp:** Frente al `47.15%` de ImageNet congelado, **AST congelado** (*Linear Probe* de solo `39,986` parámetros) alcanza **`94.55% ± 1.28%`** (`+47.40 pp` sobre EfficientNet congelado!).
- **AST + LoRA (`r=8`, `0.39%` parámetros, `3.2 GB` VRAM en RTX 4050):** Logra un empate técnico en Top-1 (**`94.35% ± 1.42%`**, Fold 2 = **`96.75%`**) y consigue los mejores registros individuales en **Top-5 (`99.80%`, solo 4 fallos en 2,000 clips)** y **Macro-Categorías (`96.90%`, con `99.2%` en Animales: 397/400)**, además de incrementar la proporción de errores que al menos aciertan la familia acústica (`45.1%` intra-macro vs. `30.9%` en LightGBM).

#### Experimento 6 (Post-Hoc) — Ensemble Probabilístico, Calibración y Clasificación Selectiva ([07_ensemble_y_calibracion.ipynb](notebooks/07_ensemble_y_calibracion.ipynb))
- **Ganancia estadísticamente significativa del Ensemble (`95.40% ± 1.65%`):** Combinando por *soft voting* `AST Congelado`, `AST + LoRA` y `CNN + Aug` con pesos seleccionados únicamente en el fold de validación (`val_fold = (k mod 5) + 1`, sin tocar test), la precisión sube **+0.85 pp** frente a AST congelado (IC95% bootstrap pareado `[+0.25, +1.45] pp`; prueba exacta de McNemar **`p = 0.009`**: corrige 28 clips y rompe 11; pesos iguales `95.55%`, techo *oracle* `97.60%`).
- **Calibración (*Reliability Diagram* / ECE):** Mientras LightGBM resulta bien calibrado (`ECE = 0.027`), los modelos neuronales entrenados con *label smoothing* y *Mixup* resultan sistemáticamente **sub-confiados** (`ECE = 0.104–0.157`): aciertan más de lo que indica su probabilidad predicha.
- **Clasificación selectiva (curva Riesgo–Cobertura):** Como la confianza ordena muy bien los aciertos, abstenerse debajo de un umbral $\tau = 0.70$ en el ensemble eleva la precisión a **`99.6%`** cubriendo el **`78.1%`** de los clips (solo 6 errores en 1,563 clips aceptados), y a $\tau = 0.95$ alcanza **`100.0%`** en 325 clips.

![Ensemble post-hoc, diagrama de calibración (ECE) y curva riesgo-cobertura](assets/exp7_ensemble_calibracion.png)

---

## 4. Análisis de Errores, Explicabilidad, Eficiencia y Conclusiones

Los diagnósticos de esta sección provienen de [06_analisis_errores_gradcam_robustez.ipynb](notebooks/06_analisis_errores_gradcam_robustez.ipynb) y [08_analisis_50_clases_y_eficiencia.ipynb](notebooks/08_analisis_50_clases_y_eficiencia.ipynb).

### Evolución jerárquica y mapa completo de las 50 clases
![Evolución de Macro-F1 por Macro-Categoría en las 4 familias](assets/exp6_macro_category_evolution.png)

En el mapa granular de las 50 clases se aprecia que **AST congelado logra `F1 = 1.00` perfecto en 8 clases** (`glass_breaking`, `toilet_flush`, `crow`, `rooster`, `dog`, `clock_alarm`, `pig`, `clapping`) y **0 clases por debajo de `0.50`** (frente a 13 clases `<0.50` en LightGBM). Entre los `109` clips donde AST congelado falla, el `50.5%` (`55`) son acertados por `CNN + Aug` o `EfficientNet FT`, mientras que **36 clips fallan en los 4 modelos profundos** (techo *oracle* global `98.20%`).

![Mapa de calor de F1 por clase en las 50 clases y 5 modelos](assets/exp8_heatmap_50_clases.png)

### Frontera de Pareto: Precisión vs. Latencia y Parámetros
![Frontera de Pareto: Precisión vs. Latencia y Parámetros entrenables](assets/exp8_pareto_eficiencia.png)

La frontera de Pareto muestra un compromiso nítido para despliegue real: **AST congelado** gana **`+14.85 pp`** sobre **`AudioCNN2D + Aug`** con **`30×` menos parámetros entrenables** (`40K` vs. `1.20M`), pero a costa de **`24.7×` mayor latencia** (`21.26 ms` vs. `0.86 ms/clip`). `AST + LoRA` y `CNN sin Aug` quedan estrictamente dominados en esta frontera.

### Autopsia de errores concretos del mejor modelo individual (`AST`, `109 / 2,000` fallos = `5.45%`)
Incluso al **94.55%** de precisión, los errores residuales corresponden a **ambigüedades físicas genuinas** donde dos fuentes distintas producen firmas espectrales casi idénticas en 5 s. Las 3 clases más difíciles son `helicopter` (F1 `0.635`), `washing_machine` (`0.753`) y `wind` (`0.825`), y los pares más confundidos son `helicopter → washing_machine` (`9`), `helicopter → airplane` (`7`), `footsteps → door_wood_knock` (`5`) y `wind → sea_waves` (`4`).

| Archivo | Clase Real | Predicción (Confianza) | Hipótesis Acústica (verificada en espectrograma) |
| :--- | :--- | :--- | :--- |
| `3-154926-B-40.wav` | `helicopter` | `airplane` (`98.9%`) | Zumbido continuo de motor en bajas/medias frecuencias sin pulsación rítmica clara de aspas; indistinguible de una avioneta sin contexto visual. |
| `4-198962-A-25.wav` | `footsteps` | `door_wood_knock` (`91.8%`) | 5 impulsos periódicos de banda ancha sobre piso de madera hueco: generan la misma resonancia transitoria que golpear una puerta de madera. |
| `1-32373-A-35.wav` | `washing_machine` | `engine` (`86.9%`) | Motor eléctrico estacionario con armónicos horizontales constantes durante los 5 s, superpuesto con el espectro de un motor de vehículo en ralentí. |
| `1-69760-A-16.wav` | `wind` | `sea_waves` (`80.7%`) | Ruido rosa de banda ancha con envolvente lenta y suave; ambos fenómenos comparten la misma textura acústica turbulenta. |
| `3-124958-A-28.wav` | `snoring` | `breathing` (`78.4%`) | Respiración grave con vibración suave de baja amplitud; frontera continua entre ambas clases humanas. |
| `4-216211-A-14.wav` | `chirping_birds` | `crickets` (`78.1%`) | Pulsos agudos repetitivos concentrados entre `4–8 kHz`, muy similares al patrón rítmico de grillos. |

![Autopsia de errores concretos del mejor modelo](assets/exp6_error_autopsy_spectrograms.png)

- **Cierre de la auditoría del EDA (`src_file` inter-clase):** De los **9 clips** pertenecientes a los 4 `src_file` compartidos entre clases distintas (`hen`/`rooster` y `clock_tick`/`clock_alarm`), el modelo acertó **9 de 9 (100%)** con confianzas entre `85.6%` y `98.4%`, descartando que el ambiente compartido haya contaminado el error.

### Explicabilidad visual con Grad-CAM sobre espectrogramas (`AudioCNN2D + Aug`, Fold 1 Test)
Al superponer mapas **Grad-CAM** de la última capa convolucional (`block4`) sobre espectrogramas de clips nunca vistos del Fold 1 se observa qué aprende la red:
- **Aciertos bien fundamentados:** En `door_wood_knock` (`99.5%`) la atención se ilumina **exclusivamente** sobre las dos ráfagas verticales de impacto (`0–1 s` y `1.8–2.6 s`) ignorando el silencio posterior; en `glass_breaking` (`99.3%`) enfoca la columna aguda de rotura hasta `~11 kHz`; en `rooster` (`97.7%`) sigue los armónicos del canto y en `siren` (`97.9%`) traza las curvas sinusoidales completas.
- **Fallos explicables:** En los errores (`helicopter → engine` y `wind → sea_waves`) la atención se difumina uniformemente sobre todo el fondo estacionario, confirmando la ausencia de rasgos locales discriminativos.

![Explicabilidad Grad-CAM sobre espectrogramas Log-Mel](assets/exp6_gradcam_spectrograms.png)

### Prueba de robustez ante ruido blanco (SNR: Limpio → 20 dB → 10 dB → 0 dB, Fold 1 Test)
| Modelo | Limpio | SNR 20 dB | SNR 10 dB | SNR 0 dB *(ruido = señal)* | Caída Limpio → 0 dB |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Exp 1b: LightGBM (MFCC)** | `55.0%` | `33.2%` | `18.2%` | `5.2%` *(colapso)* | `-49.8 pp` |
| **Exp 3: CNN 2D (+ Aug)** | `76.8%` | `75.2%` | `70.5%` | `45.0%` | `-31.8 pp` |
| **Exp 4b: EfficientNet-B0 FT** | `78.0%` | `77.5%` | `74.8%` | `48.5%` | `-29.5 pp` |
| **Exp 5b: AST + LoRA** | **`93.5%`** | **`91.8%`** | **`85.2%`** | **`62.5%`** | **`-31.0 pp`** |

![Curva de robustez ante ruido blanco SNR](assets/exp6_noise_robustness_snr.png)

- El modelo clásico **MFCC + LightGBM colapsa por completo** bajo ruido (`5.2%` a `0 dB`, cercano al `2%` aleatorio) porque el ruido blanco desplaza todas las estadísticas cepstrales globales.
- Las CNNs entrenadas con ruido SNR + SpecAugment (`Exp 3` y `Exp 4b`) pierden apenas `3–6 pp` a `10 dB`, mientras que **AST + LoRA mantiene `85.2%` bajo ruido severo de `10 dB` (aún por encima del `81.3%` humano en audio limpio!)** y `62.5%` incluso a `0 dB`.

### Conclusiones honestas
- **Qué funcionó mejor:**
  1. Pasar de MFCC agregados a espectrogramas Log-Mel 2D con una CNN compacta (`1.20M`, Avg+Max Pooling) + SpecAugment/Mixup produjo el mayor salto desde cero (**`54.05% → 79.70%`**, `+25.65 pp`) con inferencia en **`0.86 ms/clip`**.
  2. El **preentrenamiento en el dominio correcto (AudioSet)** resultó el factor dominante: **AST Congelado (`94.55%`)**, **AST + LoRA (`94.35%`)** y el **Ensemble post-hoc (`95.40%`, McNemar `p = 0.009`)** superaron el estándar humano (`81.3%`) en **+13 a +14 puntos porcentuales**, cabiendo en una **RTX 4050 de 6 GB**.
  3. La abstención por umbral de confianza en el ensemble elevó la precisión selectiva a **`99.6%`** con `78.1%` de cobertura.
- **Qué no funcionó como se esperaba (hallazgos negativos/honestos):**
  1. **EfficientNet-B0 (ImageNet)** congelado rindió peor que LightGBM (`47.15%`), y aún con fine-tuning completo (`79.10%`) no logró superar a nuestra CNN 2D propia de `3.4×` menos parámetros (`79.70%`), aunque sí convergió en la mitad de tiempo.
  2. **AST + LoRA (`61.6 min`) no superó en Top-1 a AST Congelado (`10.9 s` sobre embeddings):** cuando el preentrenamiento de audio ya cubre la taxonomía destino y hay solo 24 clips de entrenamiento por clase, una cabeza lineal regularizada empata al fine-tuning con LoRA a una fracción mínima del cómputo (LoRA aportó mejoras marginales en Top-5 `99.80%` y macro-categoría `96.90%`).
  3. **Calibración:** el *soft voting* mejoró la precisión pero empeoró ligeramente el ECE (`0.157` vs. `0.104` de AST congelado), mostrando que para probabilidades fiables haría falta *temperature scaling*.
- **Limitaciones y trabajo futuro:** ESC-50 es limpio y *single-label* (una sola etiqueta por clip de 5 s); no evaluamos audio polifónico ni grabaciones reales propias con otro micrófono (*domain shift*). Con más tiempo exploraríamos **destilación de conocimiento** (AST → CNN ligera de `<1 ms`), recalibración con *temperature scaling*, mezcla de ruido ambiental real y una evaluación *in-the-wild* usando `scripts/run_custom_test.py`.

---

## 5. Instalación, Verificación y Reproducibilidad

### Requisitos de entorno
- **Python 3.12** (recomendado para compatibilidad completa con PyTorch CUDA y `librosa`).
- GPU NVIDIA con CUDA para reentrenar modelos profundos (probado en **NVIDIA GeForce RTX 4050 Laptop GPU de 6 GB**; también reproducible en Google Colab / Kaggle GPU T4).
- Para ejecutar únicamente pruebas de integridad y los análisis post-hoc (`notebooks/07` y `08`) basta CPU básica (`numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `pytest`).

### Pasos de instalación (con `uv` o `pip`)
```bash
# 1. Crear y activar entorno virtual con Python 3.12
uv venv --python 3.12
# En Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# En Linux/macOS:
# source .venv/bin/activate

# 2. Instalar PyTorch con soporte CUDA (ajustar si usas solo CPU o Colab)
uv pip install torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. Instalar el resto de dependencias
uv pip install -r requirements.txt

# 4. Descargar y verificar ESC-50 (se guarda en data/esc50, ignorado por Git)
python scripts/download_esc50.py
```

### Verificación rápida de integridad (CPU, < 2 s, sin descargar audios)
```bash
# Suite automatizada de 11 pruebas (metadatos, folds, OOF, métricas, assets e higiene Git)
pytest -v

# Auditoría automática entre results/*/summary.json y la tabla maestra del README
python scripts/generate_summary_report.py --check-readme
```

### Reproducción paso a paso (8 notebooks ejecutados con salidas visibles)
1. **EDA acústico:** [notebooks/01_eda_esc50.ipynb](notebooks/01_eda_esc50.ipynb)
2. **Baseline clásico (Exp 1a SVM y 1b LightGBM):** [notebooks/02_baseline_clasico.ipynb](notebooks/02_baseline_clasico.ipynb)
3. **CNN 2D desde cero y ablación de Augmentation (Exp 2 y 3):** [notebooks/03_cnn_desde_cero.ipynb](notebooks/03_cnn_desde_cero.ipynb)
4. **Transfer Learning Visión — EfficientNet-B0 (Exp 4a y 4b):** [notebooks/04_transfer_efficientnet.ipynb](notebooks/04_transfer_efficientnet.ipynb)
5. **Transfer Learning Audio — AST Congelado vs. LoRA (Exp 5a y 5b):** [notebooks/05_transfer_ast_lora.ipynb](notebooks/05_transfer_ast_lora.ipynb)
6. **Análisis de errores, Grad-CAM y robustez SNR:** [notebooks/06_analisis_errores_gradcam_robustez.ipynb](notebooks/06_analisis_errores_gradcam_robustez.ipynb)
7. **Ensemble post-hoc, calibración (ECE) y curva riesgo-cobertura:** [notebooks/07_ensemble_y_calibracion.ipynb](notebooks/07_ensemble_y_calibracion.ipynb)
8. **Análisis de 50 clases, complementariedad y frontera de Pareto:** [notebooks/08_analisis_50_clases_y_eficiencia.ipynb](notebooks/08_analisis_50_clases_y_eficiencia.ipynb)

### Documentación adicional y demo en vivo
- **Guion de presentación (12 min + Q&A):** [docs/guion_presentacion.md](docs/guion_presentacion.md)
- **Tabla generada desde JSON:** [docs/tabla_resultados.md](docs/tabla_resultados.md)
- **Inferencia en audios propios (.wav / .flac / .ogg):**
```bash
python scripts/run_custom_test.py ruta/a/mi_audio.wav --model ast_lora --fold 1
python scripts/run_custom_test.py --folder data/custom_test --model cnn_aug --fold 1
```
