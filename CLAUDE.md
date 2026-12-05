# Reglas del proyecto

## Commits

- **Nunca** agregar a Claude como coautor en un commit: ni `Co-Authored-By: Claude ...`
  ni ninguna otra línea de atribución a Claude en mensajes de commit o descripciones de PR.
- Después de hacer cada commit, verificar con `git log -1 --format=%B` que el mensaje no
  contenga "Co-Authored-By" ni "Claude", y **avisar explícitamente al usuario** el resultado
  de esa verificación.
- La verificación es literal: el mensaje tampoco puede nombrar este archivo (`CLAUDE.md`).
  Usar "archivo de instrucciones del proyecto".
- Los commits van a nombre de **quien está trabajando**, Noelia o Matías:
  - Noelia: `n0eli4` / `noelia.morales@usm.cl` (configuración global de git en el laptop).
  - Matías: `Matías Lara` / `matias.laraplaza2004@gmail.com`. Desde el 2026-11-17 está configurado
    **localmente en el clon del laptop** (`git config` sin `--global`), por pedido de Matías.
  - Antes de commitear, comprobar con `git config user.name` / `user.email` dentro del repo que
    corresponda a quien trabaja. Si no, preguntar y configurarlo localmente (sin `--global`).
  - Los commits ya subidos no se reescriben para cambiar su autor.
  - Después de cada commit, informar también el autor (`git log -1 --format="%an <%ae>"`).
- Mensajes de commit en español, estilo "Paso N: ..." para avances del pipeline.
- Antes de hacer push, `git pull`: se trabaja desde dos PCs.

## Mantener este archivo al día

Al terminar cada avance, actualizar las secciones **Estado**, **Hallazgos** y **Pendiente** de
abajo, para que cualquier sesión en cualquier PC pueda continuar sin contexto previo.

## Forma de trabajo acordada (desde el 2026-12-02)

- **No hay plazo**: la prioridad es mejorar los resultados con una evaluación honesta (sin fugas y sin
  sobreajustar a la CV). Se pueden proponer experimentos más costosos.
- **`pendientes.md` es el registro del estado** (listas / en trabajo / por hacer, con tiempos estimados y
  resultados). Se actualiza en cada avance; no se repite esa lista en el chat.
- **Roadmap para Noelia: actualizarlo SIEMPRE en cada avance**, junto con `pendientes.md`. Es un doc de
  Claude Docs: https://claude.ai/artifact/EiuLMjr9m15yzkAv5N6A2B (secciones "En curso", "Hecho" (tabla, una
  fila por paso), "Falta", "Para decidir juntos", tabla de resultados original contra limpio y un diagrama
  con tres columnas; en el diagrama, los textos tienen id: `n1-n`/`n1-b` para "En curso" y `t1-n`…`t5-b` para
  "Falta"). Leerlo antes de editar; escribirlo en español simple, para alguien que no siguió la sesión.
- **Presentación: cuando trabaja Matías, solo se modifica su parte** (diapositivas 13–24 y las de respaldo nuevas).
  Las de Noelia (1–12) no se tocan sin que ella lo pida (pedido de Matías, 2026-12-04). `explicacion.md` sí se puede
  modificar donde haga falta.
- Los procesos largos corren con **prioridad normal** (el 2026-12-02 se pidió dejar de bajarles la prioridad).

---

# Contexto del proyecto

**INF396 (UTFSM, 2026)**, profesor Alejandro Veloz. Autores: Noelia Morales y Matías Lara
(Ingeniería Civil Informática). Tema: detección de exoplanetas en curvas de luz de Kepler,
comparando **features físicas (estadísticos, FFT, BLS) + Random Forest/XGBoost** contra una
**CNN 1D**, con evaluación robusta al desbalance, ablación e interpretabilidad.

- **Entrega final y presentación oral: viernes 20 de noviembre de 2026.**
  - Repo en GitHub (compartido con los docentes) con README: descripción, requisitos,
    instalación e instrucciones para reproducir.
  - Informe en LaTeX en `report/` con el PDF final subido. Debe incluir: título y autores
    (nombre, apellido, carrera), resumen, introducción y datos, solución propuesta,
    implementación (arquitectura, módulos, decisiones de diseño), metodología, métricas y
    resultados, análisis crítico, conclusiones y trabajo futuro, y bibliografía con BibTeX.
    No incluir listados extensos de código.
  - Presentación presencial de 10–15 min: problema, solución, implementación, resultados y
    conclusiones, con figuras.
- **Rúbrica:** claridad del informe y la presentación 20; solución 40; implementación y repo 25;
  experimentación y análisis 15 (se premia el aporte propio).
  **−20 si el informe final no es consistente con el informe de avance.** Todo lo prometido en
  `report/parcial/parcial_v1.tex` debe aparecer en el final, o justificarse por qué cambió.
- Las instrucciones completas del curso están en `intrucciones-proyecto.pdf` (fuera del repo,
  en la carpeta padre del PC de Matías) y en https://aavelozb.github.io/inf396/evals/proyectos-inf396-2026.html

# Configuración en un PC nuevo (Windows)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu   # torch solo CPU (más liviano)
pip install -r requirements.txt
```

- Datos: `exoTrain.csv` y `exoTest.csv` de Kaggle
  (https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data, requiere
  login) en `data/`. No están en git (pesan ~290 MB).
- La consola de Windows usa cp1252 y muestra `±` y los tildes como `�`. Para evitarlo:
  `$env:PYTHONIOENCODING="utf-8"` (o `PYTHONIOENCODING=utf-8` en bash).
- Ejecutar un notebook sin abrir Jupyter:
  `cd notebooks; ..\.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace 07_ablacion.ipynb`
- Las advertencias de git "LF will be replaced by CRLF" son inofensivas.

# Máquinas y tiempos de cómputo

| PC | CPU | CV de la CNN (5 folds × 20 épocas) | BLS por variante (train + test) |
|---|---|---|---|
| Casa | 12 hilos | ~7 min (411 s, medido) | ~6 min |
| Laptop de Matías | Ryzen 5 4500U, 6 núcleos, 7 GB RAM | ~55 min (extrapolado: 4,7 s por época con 570 curvas; un entrenamiento completo, ~14 min) | ~10 min (medido: 536 s + 57 s) |

Otros tiempos medidos en el laptop: vistas plegadas, ~11 min (618 s + 79 s); notebook 10 completo
(5 CV 5×5, tres de ellas con la red feedforward), ~25 min; notebook 08 con la CNN ya entrenada,
~3 min (si tiene que entrenarla, ~8 min más); modelos clásicos y del ramo, segundos a 1 min por CV.

Probar el código en el laptop con pocas épocas y dejar las corridas largas de la CNN para el PC
de la casa.

# Estructura y convenciones

- `src/`: toda la lógica reutilizable. `notebooks/`: solo invocan `src/`, numerados en orden.
  `scripts/`: cómputo pesado, reanudable y ejecutable por línea de comandos.
  `results/`: figuras y tablas con el prefijo del notebook (`07_...`).
- Código, comentarios y docstrings en español, al estilo de los módulos existentes.
- **PR-AUC es la métrica principal** (el azar da 0,007). Recall, precisión y F1 son secundarias.
- **Misma partición en todo:** `repeated_cv(..., seed=0)`. La CV 5×1 coincide con la primera
  repetición de la 5×5, así que las configuraciones se comparan fold a fold con
  `paired_diff`. Clásicos en 5×5; CNN en 5×1 por costo.
- **El test oficial (5 positivos) solo confirma; nunca se usa para decidir.** El umbral se elige
  con `choose_threshold` sobre las predicciones fuera de fold de la CV del entrenamiento.
- Las opciones nuevas se agregan **apagadas por defecto**, para que los valores por defecto
  reproduzcan el informe de avance (por ejemplo, `CNNClassifier(augment=False, class_weight="balanced", cosine_lr=False)`).
- Ablación: cambiar **una decisión a la vez** respecto de la base.

## Archivos clave

| Archivo | Qué hace |
|---|---|
| `src/preprocessing.py` | `preprocess(X, window=101, n_sigma=4.0)`: mediana móvil, recorte de picos hacia arriba y normalización robusta. `window=None` o `n_sigma=None` omiten el paso correspondiente |
| `src/features.py` | 8 estadísticos, 4 de FFT y 6 de BLS. Supuestos: cadencia de 30 min, períodos de 0,5–30 d, duraciones de 0,05–0,3 d |
| `src/evaluation.py` | `compute_metrics`, `repeated_cv` (devuelve folds y oof), `bootstrap_ci`, `report_test`, `choose_threshold`, `paired_diff`, `paired_tests` (t-test corregido de Nadeau y Bengio + Wilcoxon) y `holm` |
| `src/models_classic.py` | `make_random_forest(balanced=)`, `make_xgboost(balanced=)` y los modelos del ramo `MODELOS_RAMO` (`make_logistic`, `make_lda`, `make_knn`, `make_svm`, con `escalado="estandar"` o `"cuantiles"`) y `DecisionScore` (adapta `decision_function` a `predict_proba`) |
| `src/folding.py` | `bls_best` (período, duración, t0), `fold_views` (vista global de 201 valores + local de 61, media por intervalo), `all_fold_views` (en paralelo) |
| `src/models_mlp.py` | `FeedforwardClassifier`: MLP con estandarización dentro de `fit`, pérdida ponderada y opción `flip_views` |
| `scripts/compute_folded.py` | Vistas plegadas de train y test → `results/folded_{train,test}.npz` (`views`, `bls`, `label`) |
| `src/models_cnn.py` | `CNN1D` (3 bloques conv, global max pool; `antialias=True` usa `BlurPool1d`, pooling con suavizado previo) y `CNNClassifier` (`augment`, `noise_std`, `class_weight` ∈ {balanced, sqrt, none}, `cosine_lr`, `arch` ∈ `ARCHS` = base, profunda, ancha, maxavg, pool2, blur, pool2_blur; `n_tab` = híbrida; `tta_shifts` = promedio de la predicción sobre desplazamientos circulares) |
| `src/pipelines.py` | `PIPELINES` "original", "limpio" (adoptado) y "limpio_hr" (descartado): preprocesamiento, cadencia, duraciones y períodos del BLS de cada uno; `features_path`, `ablation_dir` |
| `src/preprocessing.py` | además: `bin_blocks` (promedio en bloques de 12 puntos desde el índice 8: pipeline limpio), `fill_repeats` y `remove_block_offsets` (intentos descartados) |
| `src/features.py` | además: `log_periods`, features de consistencia (`consistency=True`, prefijo `cons_`) y de búsqueda del período con repetición exigida (`multi=True`, prefijo `blsm_`) |
| `scripts/compute_features.py` | `--datos original\|limpio`, `--variante base\|sin_detrend\|sin_recorte\|ventana_301\|cadencia_15\|cadencia_60\|periodos_15\|grilla_log\|consistencia\|multipico\|completo\|todas`. Escribe `results/features_[limpio_]<variante>_{train,test}.csv` |
| `scripts/run_ablation.py` | `--datos original\|limpio`, `--grupo clasicos\|cnn\|todos`, `--solo <nombres>`, `--repeats-cnn N`. Guarda `results/07_ablacion[_limpio]/<nombre>.csv` y `<nombre>_oof.npy`; se salta lo que ya existe. Configuraciones del limpio en `CNN_CONFIGS_LIMPIO` (incluye `cnn_final`) |
| `scripts/check_leaks.py` | Detectores de fuga (repetidos, fase, pico en 4 c/d, lado de arriba de la curva = sesgo por campaña, CNN desplazada) por versión de los datos; conserva las columnas que no recalcula → `results/07_fugas.csv` |
| `scripts/check_grid_invariance.py` | PR-AUC de la CNN con la validación corrida 0..S−1 puntos y con TTA, 7 configuraciones → `results/07_invariancia/` |
| `scripts/evaluate_test.py` | Evaluación ÚNICA en test (exige `--ejecutar`, no sobrescribe): `--datos limpio --cnn cnn_final --features multipico` → `results/12_test_limpio/`. **Ya corrida el 2026-12-03: no repetir** |
| `scripts/contrast_limpio.py` | Contrastes con Holm del limpio (→ `results/07_comparacion_limpio.csv`, `07_contrastes_limpio.csv`) y ensamble final en 5×5 (`results/07_ablacion_limpio/ensamble_final*`) |
| `src/interpretability.py` | `saliency`, `grad_cam` (busca sola la última ReLU; desde el 2026-12-03 aceptan la CNN híbrida: las features van como últimas columnas de X y los mapas cubren solo la curva), `smooth`, `bls_transit_mask` (puntos dentro de los tránsitos del mejor BLS) y `attention_on_transits` (concentración del Grad-CAM en esos tránsitos; ×1 = sin preferencia) |
| `scripts/interpret_cnn.py` | Interpretabilidad de `cnn_final` en el limpio: la reentrena en la CV 5×1 (reproduce el OOF exacto) para el Grad-CAM fuera de fold y la importancia por grupos (curva contra features permutadas), y con todo el entrenamiento (reproduce los puntajes del test) → `results/12_interpretabilidad/` (~8 min en el PC de la casa) |
| `notebooks/12_interpretabilidad_limpio.ipynb` | Interpretabilidad y errores en el limpio (CNN final, RF multipico y ensamble), el planeta del test que nadie encuentra y las dos fugas. Figuras `results/12_*.png` |
| `notebooks/08_interpretabilidad.ipynb` | (Pipeline original; se conserva por la primera fuga) Grad-CAM contra tránsitos BLS en el test, importancia por permutación del RF, análisis de errores con las predicciones fuera de fold y prueba de sesgo por campaña. `CNN_NOMBRE`/`CNN_PARAMS` al inicio: cambiarlos a la mejor CNN de la ablación. La CNN entrenada se guarda en `results/08_<nombre>.pt` (ignorado por git) |
| `notebooks/07_ablacion.ipynb` | Las dos ablaciones: lee `results/07_ablacion/` y `07_ablacion_limpio/` y genera `results/07_ablacion[_limpio]_resumen.csv` y `results/07_ablacion[_limpio].png`, más la tabla de qué conclusiones sobreviven a la fuga. Se reescribe con un script auxiliar que no está en el repo: editar el `.ipynb` directamente |
| `notebooks/11_mejoras_limpio.ipynb` | Mejoras del limpio y modelo final: features nuevas, invariancia a la grilla (`results/11_invariancia.png`), CNN híbrida, CV 5×5 y ensamble, estimación sin los folds de selección y test único (`results/11_comparacion_final.png`). Solo lee resultados |
| `notebooks/09_modelos_ramo.ipynb` | M3 y M4: CV 5×5 de los modelos del ramo (→ `results/09_modelos/`), selección con lasso y contrastes con Holm sobre la ablación. Agrega sola las comparaciones de la CNN cuando estén sus resultados en `results/07_ablacion/` |
| `notebooks/10_vista_plegada.ipynb` | M1: figura de las vistas y CV 5×5 de RF y red feedforward sobre vistas y 18 features + vistas (→ `results/10_plegado/`, `results/10_comparacion.csv`) |

# Estado (actualizado 2026-12-04)

**Hecho hasta el informe de avance (pasos 1–8, octubre):** carga y exploración,
preprocesamiento, protocolo de evaluación, features (estadísticos, FFT, BLS), baseline RF/XGB
con ablación por familia de features, CNN 1D inicial, informe de avance (`report/parcial/`) y
README.

**Hecho el 2026-11-17:**
- Paso 9: augmentation en la CNN (desplazamiento circular, inversión temporal, ruido
  gaussiano), opciones de peso de clase y tasa coseno; `choose_threshold`.
- Paso 10: `run_ablation.py`, variantes en `compute_features.py`, `paired_diff`, notebook 07.
- Paso 11: las 6 variantes de features calculadas y versionadas
  (`results/features_<variante>_*.csv`, no hace falta recalcularlas). **Ablación clásica
  completa:** 16 configuraciones, con conclusiones escritas en el notebook 07.
- Paso 12: `src/interpretability.py` y notebook 08 (Grad-CAM, importancia por permutación,
  análisis de errores y **fuga de información del dataset**), ejecutado con la CNN base y con
  conclusiones escritas. Figuras: `results/08_gradcam.png` y `results/08_importancia_rf.png`.
- Paso 13 (**M3 y M4 hechas**): modelos del ramo en `src/models_classic.py` (`MODELOS_RAMO`:
  logística L1/L2 con C elegido por CV interna, LDA con encogimiento, KNN k=15, SVM RBF; escalado
  estándar dentro del pipeline), `paired_tests` (t-test corregido de Nadeau y Bengio + Wilcoxon) y
  `holm` en `src/evaluation.py`, y notebook `09_modelos_ramo` con conclusiones. Resultados en
  `results/09_modelos/`, `results/09_comparacion_modelos.csv`, `results/09_contrastes_ablacion.csv`
  y `results/09_modelos.png`.
- Paso 14 (**M1 hecha, resultado negativo**): `src/folding.py` (vistas plegadas global de 201
  valores y local de 61, centradas en el tránsito del mejor BLS, promediadas con la **media** por
  intervalo porque la mediana borraba los tránsitos de período largo), `scripts/compute_folded.py`
  (→ `results/folded_{train,test}.npz`, ~10 min en el laptop, ya versionados), `src/models_mlp.py`
  (`FeedforwardClassifier`: MLP 262→64→32→1 con pérdida ponderada y opción `flip_views`) y
  notebook `10_vista_plegada` con conclusiones.
- `.venv` instalado en el laptop (torch 2.15 CPU, xgboost 3.2, scikit-learn 1.9.1).
- Los notebooks 07 a 10 se generaron con scripts auxiliares que no están en el repo. Para
  editarlos, modificar directamente el `.ipynb` (por ejemplo, con `nbformat`) y volver a ejecutarlos
  con `nbconvert`. Los `CV` ya calculados se leen de `results/` y no se recalculan.
- Al ejecutar notebooks con `nbconvert` en Windows aparecen `KeyError: ...joblib_memmapping_folder...`:
  es ruido de joblib al limpiar archivos temporales y no afecta los resultados.

**Hecho el 2026-12-02 (PC de la casa, Matías):**
- Paso 15: grilla geométrica del BLS (`log_periods`), 7 features de consistencia (`consistency=True`,
  prefijo `cons_`), arquitecturas de CNN (`ARCHS`: profunda, ancha, maxavg, pool2), CNN híbrida (`n_tab`) y
  ajuste anidado (`TunedClassifier`).
- Paso 16: **segunda fuga de información** (ver Hallazgos) y **pipeline limpio** (`src/pipelines.py`,
  `bin_blocks`, `--datos limpio` en `compute_features.py`, `run_ablation.py` y `evaluate_test.py`),
  `scripts/check_leaks.py`, `scripts/diagnose_augmentation.py`, ensamble por rankings y `scripts/evaluate_test.py`.
- Borrador del informe final en `report/final/` (marcas `\pend{}` para lo que falta).
- Paso 17: búsqueda del período con repetición exigida (features `blsm_`), ablación completa del limpio y **CNN
  invariante a la grilla** (`BlurPool1d`, `tta_shifts`, `scripts/check_grid_invariance.py`), con la CNN final
  elegida (`cnn_final`, CV 5×1 = 0,250). Roadmap para Noelia en Claude Docs.
- **El estado detallado y los pendientes con tiempos están en `pendientes.md`** (se actualiza en cada avance).
- 2026-12-03: contrastes con Holm sobre el limpio (`scripts/contrast_limpio.py`), CV 5×5 de `cnn_final`, ensamble
  final en 5×5, **modelo principal = ensamble CNN final + RF multipico** (decidido antes del test) y **evaluación
  única en test hecha** (`results/12_test_limpio/`; **no volver a correrla**).
- 2026-12-03 (tarde): interpretabilidad en el limpio (`scripts/interpret_cnn.py`, notebook 12, commit `63e8b91`) y
  notebooks 07 (las dos ablaciones) y 11 (mejoras y modelo final), con las figuras del limpio.
- 2026-12-03 (noche): la vista plegada **no se repite en el limpio** (justificado en el notebook 10 y en el informe) y el
  **informe final quedó reescrito** sobre el pipeline limpio (`report/final/informe_final.tex`, 17 páginas, sin `\pend{}`;
  incluye la tabla "Por qué cambian los números" frente al informe de avance; commit `a7dd05f`) y el **README**
  quedó al día con el pipeline limpio. Falta la presentación.
- 2026-12-04: **presentación en Claude Slides** (https://claude.ai/artifact/J5K5dL6UCXsh5JCfkA1qFD, 24 diapositivas + 4 de
  respaldo) y **guion** en Claude Docs (https://claude.ai/artifact/VZDy88Kyit2mGQBXmDgdqi; reparto Noelia 1–12, Matías
  13–24). Fórmulas en HTML (no imágenes: las SVG de LaTeX se veían pixeladas), pocas y explicadas en palabras: PR-AUC,
  normalización z, qué mide cada familia de features, SNR del BLS, protocolo (diferencia pareada y t corregido) y la
  corrección de la fuga de los bloques. Dura ~16 min: **hay que recortar ~1 min al ensayar** (máximo del curso: 15).
  El generador de las diapositivas está fuera del repo (scratchpad de la sesión); para cambios chicos, editar las
  diapositivas directamente en la página.
- 2026-12-04 (tarde): **más contenido técnico en la presentación** (fórmulas en las diapositivas 14, 16, 17, 19, 20 y 21, y dos
  de respaldo con pseudocódigo: `r_codigo_datos` y `r_codigo_cnn`) y **`explicacion.md` ampliado** con explicaciones desde cero
  (validación cruzada, FFT, CNN, pooling, grilla, BlurPool, TTA, ensamble), ejemplos con datos reales y "Para decirlo" por
  diapositiva. Matías también edita la presentación desde la página: leer siempre la versión viva antes de publicar.
- 2026-12-05: **la presentación en PDF quedó en el repo** (`report/presentacion.pdf`, 30 páginas, enlazada en el README) para
  los docentes. Se generó bajando las diapositivas (`project/slides/*.html` y `deck.css`), uniéndolas en una página e
  imprimiéndola con Chrome sin interfaz (`--headless=new --print-to-pdf`, `@page` de 1920×1080 y animaciones apagadas); la
  única imagen subida (Grad-CAM) se incrusta en base64. **Si cambia la presentación, volver a exportarlo.** Ojo con Git Bash:
  convierte las rutas que empiezan con `/` (así quedó rota la imagen de `r_gradcam`, ya corregida en la página); usar
  PowerShell o `MSYS_NO_PATHCONV=1` al escribir rutas `/_blob/…`.

# Hallazgos importantes

- **⚠ Segunda fuga de información (2026-12-02), más grave que la de la mediana. Todo resultado nuevo se
  hace con `--datos limpio`.** Las estrellas con planeta están armadas en **bloques de 12 puntos** (6 h): salto
  entre bloques y primer valor repetido, siempre en la misma fase (los bloques empiezan en los índices 8, 20,
  32…; así ocurre en 36/37 planetas de train y 5/5 de test). Detectores (`results/07_fugas.csv`): fracción de
  repetidos AP 0,96 (train) y 1,0 (test); RF sobre la variación por fase módulo 24, 1,0. La **CNN** del pipeline
  original dependía de esto (correr la validación 1 punto la deja en el azar; por eso la augmentation la
  "empeoraba"), y el **RF** lo aprovechaba vía `fft_peak_freq` (8/37 planetas con pico en 4 c/d, 0 sin planeta;
  sin esa feature, 0,394 → 0,332). Quitar solo los repetidos (`fill_repeats`) no basta. La corrección adoptada es
  **promediar en bloques alineados** (`bin_blocks`: 265 puntos por curva, 1 cada 6 h), que deja todos los
  detectores en el azar. En el limpio, la CNN sin augmentation aún depende de la alineación de la grilla, así que
  se entrena **siempre con augmentation** (`CNN_DEFAULTS_LIMPIO` en `run_ablation.py`). Los resultados del pipeline
  original se conservan para documentar la fuga (`results/07_ablacion/`).

- **CNN y la grilla (2026-12-02, `results/07_invariancia/`).** En el limpio, la CNN sin augmentation daba 0,349,
  pero era un **artefacto**: corrida 1 bloque baja a 0,12 y, promediando sobre todos los desplazamientos, a 0,06.
  Los tránsitos caen al azar respecto de la grilla, así que **no se elige "la alineación que mejor resulta"**
  (sería seleccionar el artefacto). La solución es hacer la red invariante: pooling con suavizado previo
  (BlurPool, Zhang 2019; arquitectura `pool2_blur`) más el promedio de la predicción sobre los 8 desplazamientos
  posibles (`tta_shifts=8`), que es invariante por construcción. CNN sola invariante: 0,161 (antes 0,108).
- **Mejor modelo limpio: CNN híbrida invariante con las 23 features `multipico`, con augmentation y 60 épocas
  (`cnn_final` = `cnn_hibrida_multi_aug_inv`): 0,250 ± 0,060 en CV 5×1.** En esos mismos 5 folds el RF multipico da
  0,158 (su 0,217 es la media de 25 folds): la híbrida le gana en los 5. **Ojo: comparar siempre fold a fold; un 5×1
  contra un 5×5 no es comparable.** Se eligió entre varias configuraciones mirando la misma CV: hay algo de
  selección, que hay que reportar.
- **CV 5×5 de `cnn_final` (2026-12-03): 0,238 ± 0,101.** Contra el RF multipico en 25 folds: +0,021 (gana en 16/25;
  t corregido p = 0,65, Wilcoxon p = 0,23): **la ventaja del 5×1 era en buena parte suerte de la partición.** El
  **ensamble por rankings CNN final + RF multipico** (`ensamble_final`, 5×5) da **0,259 ± 0,162**, el más alto y con la
  mejor precisión con el umbral de la CV (0,34), y gana al RF en 20/25 (Wilcoxon p = 0,0025; con Holm 0,115; t
  corregido 0,28). En 5×1 no mejoraba (0,20). **Los tres quedan estadísticamente empatados** con el t corregido
  (`results/07_comparacion_limpio.csv`, `results/07_contrastes_limpio.csv`, `scripts/contrast_limpio.py`).
  **Se eligió el ensamble como modelo principal antes de tocar el test**, reportando también la CNN y el RF.
- **Test del limpio (evaluación única, 2026-12-03, `results/12_test_limpio/`; PR-AUC con IC 95% por bootstrap):**
  ensamble (principal) 0,386 [0,06; 0,83], CNN final 0,565 [0,14; 1,0], XGBoost 0,435 [0,04; 0,82], RF 0,370
  [0,04; 0,83]. Con 5 planetas, **el test no distingue entre modelos** y no cambia la elección. El ensamble detecta
  2/5 con precisión 0,40 (umbral de la CV). Puestos de los planetas en el ensamble: 1, 3, 22, 38 y 211; un mismo
  planeta queda en el puesto ~170–240 para todos los modelos. En el pipeline original (con fuga) el test daba RF 0,58.
- **Revisión del 2026-12-03 (sesgo de selección).** La CNN final se eligió mirando los 5 primeros folds, que también
  están en su 5×5. **En los 20 folds restantes (repeticiones 1–4) la CNN final y el RF multipico empatan** (0,235
  contra 0,232; +0,003, p = 0,95): toda la ventaja de la CNN venía de los folds de selección. El ensamble mantiene
  su ventaja también ahí (0,273; +0,041 sobre el RF, Wilcoxon p = 0,021, t corregido p = 0,35), lo que respalda
  elegirlo como principal. Reportar en el informe la estimación sin los folds de selección.
- **Sesgo por campaña en el limpio (detector `lado_arriba` de `scripts/check_leaks.py`, 2026-12-03):** un RF sobre
  el lado de arriba de la curva (sin caídas) da AP 0,030 ± 0,034 en CV 5×5 y 0,010 en test (azar 0,007–0,009;
  original: 0,018 y 0,039). Queda una señal residual débil, muy por debajo de los modelos (~0,22), así que no hay
  una fuga relevante, aunque tampoco es exactamente cero.
- **Interpretabilidad en el limpio (2026-12-03, notebook 12):** la CNN híbrida depende sobre todo de las features
  (permutarlas: 0,250 → 0,047; permutar la curva: → 0,151, la curva suma ~0,10). El planeta 1 del test lo encuentra la
  curva (el RF lo deja 63.º): por eso el ensamble mejora al RF. El Grad-CAM sigue sin concentrarse en los tránsitos
  (×1,0). En el RF multipico importan `blsm_second_ratio` y `bls_power_ratio`; `fft_peak_freq` (la primera del original)
  da ~0, lo que confirma que su importancia venía de la fuga. Fuera de fold, el ensamble detecta 10/37; los no
  detectados son indistinguibles de una estrella sin planeta en las features (**cuello de botella: búsqueda del
  período**). El planeta 0 del test (nadie lo encuentra) tiene caídas de 1–2 puntos que el promedio en bloques de 6 h
  diluye ~12 veces: **posible costo de la corrección de la fuga**, reportarlo como limitación.
- **Familias de features en el limpio (notebook 11, sección 0, `results/11_familias.csv`):** estadísticos 0,04/0,03 (RF/XGB),
  FFT 0,03/0,04, BLS 0,16/0,16, todas 0,16/0,18. **Sin la fuga, la FFT ya no aporta**: su 0,14 del original era la fuga.
- **Qué sobrevive a la fuga (notebook 07, sección 3):** el detrending como decisión principal, la poca importancia del
  peso de clase y la sensibilidad a la cadencia (en el limpio, 30 min es la mejor: 15 y 60 empeoran). No sobreviven la
  mejora con 60 min o períodos hasta 15 d, la importancia del recorte y la ventana larga, ni la ablación de la CNN original.
- **Búsqueda del período con repetición exigida (features `blsm_`, variante `multipico`)**: el RF sube de 0,161 a
  0,217 en 5×5 (mejora en 19/25 folds; Wilcoxon p = 0,001; t corregido p = 0,18). En XGBoost no cambia. Las features
  de consistencia y la grilla geométrica no aportan; el ajuste anidado de hiperparámetros empeora (se descarta).

- **Vista plegada (M1): no mejora; es un resultado negativo que hay que reportar** (CV 5×5,
  `results/10_comparacion.csv`). RF sobre las vistas 0,21; red feedforward 0,11 (0,13 con
  inversión); 18 features + vistas: RF 0,32 y red 0,22. Todas por debajo del RF con 18 features
  (0,39), con diferencias significativas con Wilcoxon + Holm pero no con el t-test corregido + Holm.
  Por qué: (1) el plegado depende del período del BLS, que es justo lo que falla en los planetas
  perdidos; (2) el BLS centra todas las vistas en una caída, también en las estrellas sin planeta
  (la vista promedio sin planeta tiene una caída central de la mitad de profundidad), así que lo que
  distingue ya está en las 6 features BLS; (3) 262 entradas con 37 positivos llevan al sobreajuste.
  Diferencia con Shallue y Vanderburg: ellos pliegan en el período de candidatos ya detectados
  (DR24, miles de ejemplos). **Conclusión transversal: el cuello de botella es la búsqueda del
  período.**

- **Modelos del ramo (M3, CV 5×5, 18 features):** RF 0,394, KNN 0,378 y XGB 0,377 quedan empatados
  (Δ ≈ −0,02, p > 0,7). Logística L1 0,306, L2 0,287, LDA 0,196 y SVM RBF 0,140. La relación no es
  lineal (interacciones como "período corto **y** muchos tránsitos"). Que un KNN simple empate
  con el RF indica que **lo valioso son las features físicas, no el clasificador**. El lasso
  conserva 15 de 18 features; las de mayor peso combinan FFT y BLS.
- **Lección de preprocesamiento (reportar en el informe):** la transformación por cuantiles a
  distribución normal hundió la logística de 0,29 a 0,10, porque aplasta las colas, y con eventos
  raros la señal está en los valores extremos. Se cambió a la estandarización común. La variante
  descartada quedó registrada como `logistica_l2_cuantiles`.
- **Contraste de hipótesis (M4):** con el t-test corregido de Nadeau y Bengio y Holm (14
  comparaciones), **ninguna diferencia de la ablación es significativa**, ni siquiera quitar el
  detrending (Δ −0,23, p = 0,04 sin ajustar y 0,52 con Holm). Con Wilcoxon (optimista, ignora la
  dependencia entre folds) y Holm sí lo son: quitar el detrending y la ventana 301 en ambos
  modelos, y quitar el recorte solo en el RF. La ponderación de clases, la cadencia, los períodos y
  las diferencias RF/XGB/KNN no son significativos con ninguna prueba. **Mensaje:** los efectos
  grandes tienen una dirección muy consistente, pero con 37 positivos el experimento no tiene
  potencia para confirmarlos con una prueba conservadora. Los efectos chicos no deben presentarse
  como mejoras.

- **⚠ El dataset tiene una fuga de información (hallazgo central para el informe, notebook 08,
  sección 4):** las 5.615 estrellas sin planeta (train y test) tienen la mediana del flujo crudo
  **exactamente en 0**, pero 31 de 37 y 3 de 5 estrellas con planeta no. La regla "mediana ≠ 0 ⇒
  planeta" logra recall 0,84 y precisión 1,0 en el entrenamiento, y 0,60 / 1,0 en el test, mejor que
  cualquiera de nuestros modelos. Por eso las cifras publicadas sobre este dataset (por ejemplo, el
  99,62 % de Priyadarshini y Puri) no son comparables. **Nuestro pipeline es inmune:** el
  preprocesamiento centra todas las curvas, y un RF con solo el "lado de arriba" de la curva
  preprocesada da PR-AUC 0,018 en CV y 0,012 en el test (azar: 0,007). Ruido, tendencia y valores
  repetidos difieren un poco entre clases, pero no separan (AP ≈ 0,01).
- **Interpretabilidad de la CNN base:** el Grad-CAM no se concentra en los tránsitos del BLS
  (×1,0 en planetas, igual que en estrellas sin planeta). En los planetas de señal débil mira los
  tramos ruidosos del final; en los de tránsitos profundos marca algunas caídas. Falsos positivos:
  test 241 (tres caídas aisladas: la red detecta caídas, no su repetición, como se planteó en el
  informe de avance), test 372 (probable binaria eclipsante) y test 486 (oscilación). La lectura es
  cualitativa (resolución de ~16 puntos, 5 planetas).
- **Errores del RF (fuera de fold):** detecta 13 de 37 planetas con el umbral de la CV. Los no
  detectados tienen un período BLS de ~22 d, ~2 tránsitos y contraste 1,6, prácticamente lo mismo que
  una estrella sin planeta típica: el BLS no engancha la repetición. **El cuello de botella es la
  extracción de features, no el clasificador** (coherente con la sensibilidad a la cadencia). Los
  falsos positivos tienen muchas caídas periódicas (~21) y SNR alto, típico de binarias eclipsantes.
- **Importancia por permutación del RF:** `fft_peak_freq`, `bls_period`, `bls_power_ratio` y
  `bls_n_transits` son las más importantes, con mucha varianza entre folds.

- **Baseline (CV 5×5, PR-AUC):** Random Forest 0,394 ± 0,200 (reproducido exacto);
  XGBoost 0,377 ± 0,186 (0,374 en el informe de avance; la pequeña diferencia viene
  probablemente de la versión de xgboost).
- **Por familia de features:** estadísticos ≈ 0,04, FFT ≈ 0,14, BLS ≈ 0,33, todas ≈ 0,39.
  El BLS es lo que más aporta; la FFT suma poco.
- **CNN inicial (CV 5×1):** PR-AUC 0,27 ± 0,16, con el recall más alto (0,56) y baja precisión.
  En el test encuentra los 5 planetas entre las posiciones 3 y 7 de 570.
- **Test oficial:** intervalos bootstrap enormes (por ejemplo, PR-AUC del RF de 0,58 con
  IC [0,16; 1,0]). No hay evidencia de que un modelo sea mejor que otro.
- **Ablación clásica (diferencia pareada contra la base, 25 folds; detalle en
  `results/07_ablacion_resumen.csv` y `results/07_ablacion.png`):**
  - **Lo que más pesa es el preprocesamiento.** Sin detrending, el PR-AUC cae a ~0,17 (Δ −0,21 a
    −0,23; mejora solo en 3/25 folds). Con ventana 301 cae a 0,21–0,24 (Δ −0,14 a −0,19). Sin
    recorte de picos, Δ −0,05 a −0,09 (en el RF mejora solo en 2/25 folds).
  - **La ponderación de clases casi no importa en los árboles:** RF sin peso −0,042 (mejora en
    10/25 folds); XGB sin peso +0,029 (15/25). Ambas diferencias están dentro del ruido.
  - **Sensibilidad a la cadencia:** el PR-AUC va de 0,32 (15 min) a 0,43 (60 min); con
    períodos de 0,5–15 d (y cadencia de 30 min) da 0,41–0,43. La explicación es que la grilla
    está en días: con 15 min, el período máximo cubre casi toda la curva (~2.880 puntos) y el
    BLS ajusta caídas aisladas; limitar el período máximo a ~720 puntos (al menos ~4
    repeticiones) ayuda un poco (+0,02 a +0,05, en 16–18/25 folds). **Exigir que el tránsito se
    repita ayuda** (relacionado con la estrella 28). Estas mejoras se eligieron mirando la misma
    CV, así que **no se cambió la configuración principal**; se reportan como sensibilidad. Si se
    adoptaran, habría que decirlo en el informe.
- **Umbral 0,5 vs umbral elegido en CV:** el RF con 0,5 tiene recall 0,09; con el umbral de la
  CV (~0,25) sube a ~0,32 con precisión ~0,7. Hay que reportar las métricas con el umbral
  elegido en CV, no con 0,5.
- **Rarezas de los datos:** etiquetas originales 2 = planeta y 1 = no (`data.py` las pasa a
  1/0); sin marcas de tiempo (de ahí el supuesto de cadencia); 4 estrellas con MAD = 0 tras
  el detrending (se usa la desviación estándar); más del 99 % de los datos es de la campaña 3
  y los positivos extra vienen de otras campañas. Eso produce la fuga de la mediana descrita
  arriba (verificada).
- **Estrella 28 (con planeta):** el BLS se apoya en una sola caída profunda. Sirve como
  ejemplo para la interpretabilidad.

# Cómo leer y presentar los resultados (acordado con el usuario el 2026-11-17)

- Los números son **modestos en términos absolutos, pero sólidos**: PR-AUC de ~0,39–0,43 frente a
  0,007 del azar (unas 55 veces mejor) y 0,07 de una regresión logística simple. En el test, la CNN
  base pone los 5 planetas entre los puestos 3 y 7 de 570 estrellas. El RF, con su umbral, detecta 1
  de cada 3 planetas, con ~70 % de precisión.
- **Debilidad que hay que reconocer:** se escapan unos 2 de cada 3 planetas, sobre todo los de período
  largo o señal débil, en los que el BLS no engancha la repetición.
- **Mensaje para el informe y la presentación:** "con una evaluación honesta, el problema es mucho más
  difícil de lo que sugiere la literatura. El mejor modelo es ~55 veces mejor que el azar, los errores
  se explican por la extracción de features y no por el clasificador, y el 99 % publicado no es
  comparable (accuracy inútil con este desbalance, más la fuga de la mediana)". La rúbrica evalúa la
  solución, la implementación y el análisis, no superar un número.

# Plan de mejoras con herramientas del ramo (acordado el 2026-11-17)

El ramo es **INF396 Introducción a la Ciencia de Datos** (https://aavelozb.github.io/inf396/):
preprocesamiento y extracción de características, inferencia (bootstrap, contraste de hipótesis,
bayesiana), CV y regularización (ridge, lasso), regresión logística, LDA, KNN, SVM, redes feedforward,
procesos gaussianos, aprendizaje no supervisado y ML causal. Las mejoras deben usar estas herramientas
y justificarse con ellas en el informe.

**Orden acordado: primero M3 y M4 (rápidas y seguras), después M1. M2 solo si sobra tiempo. M5
cuando estén los resultados de la CNN.**

- **M1. Vista plegada + red feedforward (unidad 8). HECHA: resultado negativo** (ver Hallazgos y
  notebook 10).
  Plan original: Plegar la curva
  preprocesada en el período del BLS (fase de −0,5 a 0,5, centrada en el tránsito) y promediarla en
  ~200 bins: todas las repeticiones del tránsito quedan apiladas. Usarla como entrada de un MLP
  (o una CNN chica) con el mismo protocolo de CV 5×5. Es la idea de "vista global/local" de
  Shallue y Vanderburg (2018), ya citado. Ataca las dos debilidades encontradas: la CNN no ve la
  repetición, y la repetición es justo lo que la vista plegada hace explícito. Tiempo: ~2–3 h más
  ~10 min de BLS.
- **M2. Features para descartar binarias eclipsantes (extracción de características). HECHA el 2026-12-02**
  como las 7 features de consistencia (`cons_`, par/impar, secundario, una sola caída…; no aportan: +0,00) y la
  búsqueda del período con repetición exigida (`blsm_`, segundo pico del BLS; sí aporta al RF). Plan original: Comparar
  la profundidad de los tránsitos pares contra los impares (en una binaria difieren), buscar un
  eclipse secundario a fase 0,5, medir la variación de profundidad entre tránsitos individuales y
  sacar el segundo y tercer mejor período del BLS. Ataca los falsos positivos (por ejemplo, el
  test 372) y los casos con un período espurio. Tiempo: ~2 h más ~10 min de BLS.
- **M3. Modelos del ramo sobre las 18 features (clasificación). HECHA** (notebook 09). Regresión logística con L1
  (lasso, que además selecciona features) y L2, LDA, KNN y SVM, con escalado dentro del pipeline
  para que no haya fuga entre folds. Mismo protocolo (CV 5×5, seed 0). Sirve como "comparación con
  otros métodos". Tiempo: ~30 min.
- **M4. Contraste de hipótesis para comparar modelos (inferencia). HECHA** (notebook 09). Sobre las diferencias
  pareadas por fold: prueba de Wilcoxon de rangos con signo y t-test corregido para CV repetida
  (Nadeau y Bengio, 2003), que corrige la dependencia entre folds que comparten datos de
  entrenamiento. Reemplaza el "está dentro del ruido" dicho a ojo por un p-valor. Tiempo: ~30 min.
- **M5. Ensamble CNN + RF. HECHA el 2026-12-03** (`ensamble_final`, 0,259 en 5×5; es el modelo principal). Promediar los rankings: cometen errores distintos (la CNN tiene más
  recall; el RF, más precisión). Tiempo: ~20 min con los OOF de la CNN.
- **Trabajo futuro (solo mencionar en el informe):** procesos gaussianos para modelar la
  variabilidad estelar antes de buscar tránsitos (se usan en astronomía, unidad 5).

**Precaución contra el sobreajuste a la CV (obligatoria):** con 37 positivos, probar muchas
variantes y quedarse con la mejor infla los resultados. Por eso: (1) el informe reporta **todo lo
probado**, no solo lo que funcionó; (2) el **test se toca una sola vez al final**, con los modelos
ya decididos; (3) las comparaciones usan siempre la misma partición y diferencias pareadas.

# Pendiente

**Desde el 2026-12-02 la lista vigente, con tiempos, está en `pendientes.md`** (resumen: notebooks 07/08/11, informe final con la fuga, README y
presentación). Lo de abajo es la lista de noviembre, previa a la segunda fuga; queda como historia.

## Lista de noviembre (histórica), entrega original el 2026-11-20

1. M1, M3 y M4 están hechas (notebooks 10 y 09). **M2** (features contra binarias eclipsantes y
   segundo/tercer mejor período del BLS) es opcional: ataca justo el cuello de botella de la
   búsqueda del período, pero solo si sobra tiempo. Prioridad ahora: el informe final.
2. Terminar la ablación de la CNN (PC de la casa) y escribir sus conclusiones en el notebook 07.
   La parte clásica ya está lista.
3. Elegir la mejor configuración de la CNN, correrla en CV 5×5 (~35 min en el PC de la casa), hacer
   M5 y evaluar en el test, una sola vez, todos los modelos finales con el umbral elegido en CV.
4. Interpretabilidad (notebook 08): **hecha con la CNN base.** Cuando esté la ablación de la
   CNN, cambiar `CNN_NOMBRE`/`CNN_PARAMS` a la mejor configuración, volver a ejecutar el
   notebook y revisar si cambian las conclusiones (el análisis de errores ya usará los OOF de
   la CNN). Ese cambio requiere reentrenar la CNN: ~14 min en el laptop o ~4 en el PC de la casa.
5. Informe final en `report/final/`, partiendo de `parcial_v1.tex` y agregando las secciones
   que exige el curso. Se puede empezar ya, dejando marcados los números de la CNN final. Subir el PDF.
6. README: actualizar la tabla de notebooks (07, 08 y los nuevos), los resultados y el estado.
7. Presentación de 10–15 min (lista el jueves 19). Incluir una diapositiva sobre la fuga de
   información.
8. Ajuste de hiperparámetros de RF/XGB con validación anidada liviana: prioridad baja. Si no se
   hace, justificarlo en el informe (pocos positivos, riesgo de sobreajuste a la CV).

**Se puede recortar, si se justifica en el informe:** M2, la CNN híbrida con features BLS, la
validación anidada completa y la CV 5×5 de todas las variantes de la CNN.
