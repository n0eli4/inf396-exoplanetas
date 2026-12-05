# Pendientes del proyecto

Se actualiza al terminar cada avance. Tiempos de cómputo medidos o estimados en el **PC de la casa (12 hilos)**;
en el laptop multiplicar por ~4–8.

Última actualización: 2026-12-03 (noche), informe final (tareas 7 y 8, commit "Paso 21") y README (tarea 9).

## ⚠ Hallazgo 2026-12-02: segunda fuga de información (bloques de 12 puntos)

- Las estrellas **con planeta** (agregadas desde otras campañas) están armadas en **bloques de 12 puntos (6 h)**:
  entre bloques hay un salto y el primer valor de cada bloque se repite. Los bloques empiezan siempre en la misma
  fase (índices 8, 20, 32…): así ocurre en 36 de 37 planetas del entrenamiento y en 5 de 5 del test. Las
  estrellas sin planeta no tienen ese patrón.
- **Detectores:**
  - La fracción de valores repetidos sola da AP 0,963 en train y 1,000 en test.
  - Un RF sobre la variación por posición módulo 24 da **1,000** en CV y en test.
  - 8 de 37 planetas tienen el pico de la FFT en 4 ciclos/día; ninguna estrella sin planeta lo tiene.
- **CNN:** depende de la fuga. Si se corre la validación 1 punto, su PR-AUC cae de 0,47 a 0,07; si se corre 64,
  no cambia. Por eso la augmentation "empeoraba" la red.
- **RF:** sin `fft_peak_freq` baja de 0,394 a 0,332.
- **Corrección adoptada:** promediar las curvas en bloques de 12 puntos alineados con los del artefacto (pipeline
  **limpio**: 265 puntos por curva, 1 cada 6 h; `src/pipelines.py`, `bin_blocks`). El primer intento, que solo
  reemplazaba los repetidos (`fill_repeats`), **no bastó**: el detector de fase siguió en 0,97, por los saltos.
  Con bloques, todos los detectores quedan en el azar (CV 0,009–0,015, test 0,010–0,029).
- En el limpio, la CNN **sin augmentation** sigue dependiendo de la alineación de la grilla. Con *pooling* 2,
  correr la validación 1 bloque la hunde (0,22 → 0,02), pero 8 bloques no la afecta. No se encontró una fuga
  concreta que lo explique (los detectores de alternancia par/impar quedan en el azar). **Decisión:** en el
  limpio la CNN se entrena siempre con augmentation y 60 épocas; es la única variante invariante a cualquier
  desplazamiento (0,11–0,16). RF y XGBoost no lo necesitan: sus features no cambian al desplazar la curva.
- Los resultados del pipeline original se conservan (`results/07_ablacion/`, `features_*.csv`) para documentar la
  fuga; los del limpio van en `results/07_ablacion_limpio/`, `features_limpio_*.csv` y `12_test_limpio/`.

## 📊 Resultados del pipeline limpio (CV, PR-AUC; azar 0,007) — 23:15

**Resumen (CV 5×5, 25 folds): CNN final (`cnn_final`) 0,238, RF multipico 0,217 y su ensamble por rankings 0,259.
Los tres quedan estadísticamente empatados con el t corregido. El ensamble le gana al RF en 20 de 25 folds (Wilcoxon
p = 0,0025 sin ajustar, 0,115 con Holm). Modelo principal elegido antes del test: el ensamble.**

## 🧪 Evaluación única en el test (2026-12-03, ~03:00; `results/12_test_limpio/`)

Hecha **una sola vez**, con el ensamble ya fijado como principal. 5 planetas entre 570 estrellas: los intervalos
bootstrap al 95% son enormes y **el test no distingue entre modelos**. No se cambia el modelo principal por esto.

| Modelo | PR-AUC [IC 95%] | Recall | Precisión | Puestos de los 5 planetas (de 570) |
|---|---|---|---|---|
| **Ensamble CNN + RF (principal)** | **0,386 [0,055; 0,833]** | 0,4 (2/5) | 0,40 | 1, 3, 22, 38, 211 |
| CNN final | 0,565 [0,140; 1,000] | 0,6 (3/5) | 0,50 | 1, 2, 4, 76, 239 |
| XGBoost (23 features) | 0,435 [0,042; 0,824] | 0,4 | 0,29 | 1, 2, 47, 48, 167 |
| RF (23 features) | 0,370 [0,036; 0,829] | 0,4 | 0,50 | 1, 3, 30, 63, 231 |

- Los cuatro encuentran a 2 planetas en los 3 primeros puestos (los de señal fuerte). Un planeta queda en el puesto
  ~170–240 para todos: ningún modelo lo ve (revisarlo en la interpretabilidad).
- El ensamble queda entre sus dos componentes en cada planeta, como se espera de un promedio de rankings.
- Los valores son coherentes con la CV (0,22–0,26) dados los intervalos. Contra el test del pipeline original (RF
  0,58; CNN con los 5 planetas entre los puestos 3 y 7), bajan, como se espera al quitar la fuga.

- **CV 5×5 de la CNN final (2026-12-03, 02:50, 1.408 s): 0,238 ± 0,101.** La primera repetición reproduce exacto el
  0,250 del 5×1; las otras cuatro dan 0,235 de media. Con el umbral de la CV: recall 0,25 y precisión 0,17.
  - **CNN final contra RF multipico (25 folds): +0,021**, gana en 16/25; t corregido p = 0,65, Wilcoxon p = 0,23.
    **La ventaja de +0,09 en los 5 primeros folds era en buena parte suerte de la partición.**
  - **Ensamble por rankings CNN final + RF multipico (5×5, `ensamble_final`): 0,259 ± 0,162**, el más alto y con la
    mejor precisión con el umbral de la CV (0,34; recall 0,28). Contra el RF: +0,042, gana en 20/25 (t corregido
    p = 0,28; Wilcoxon p = 0,0025, con Holm 0,115). Contra la CNN: +0,021, gana en 14/25 (n.s.). En 5×1 no
    mejoraba: otra muestra de cuánto varían 5 folds.
  - Contra el RF base (18 features): CNN final +0,077 y ensamble +0,098, ambos con Wilcoxon p < 0,001, pero sin
    significancia con el t corregido + Holm.

> ⚠ Comparación justa: las CNN se evalúan en 5×1 = la **primera repetición** de la 5×5. El RF multipico da 0,217 en
> 25 folds, pero **0,158 en los 5 primeros** (folds 0,297 / 0,122 / 0,109 / 0,027 / 0,236). Comparar siempre fold a
> fold con `paired_diff` / `paired_tests`, nunca un 5×1 contra un 5×5.

- **Clásicos (5×5):** XGBoost 0,181, RF 0,161, KNN 0,170, LDA 0,144, logística L2 0,104, L1 0,094, SVM 0,052.
  Pipeline original con fuga: RF 0,394, XGB 0,377.
- **CNN (5×1, con augmentation, ablación inicial):** base 0,085; pool2 0,107; profunda 0,108; híbrida 0,151; híbrida
  + consistencia 0,186. Sin augmentation 0,349: **artefacto** (ver la prueba de invariancia más abajo).
- **CNN invariantes en la ablación (5×1, `results/07_ablacion_limpio/`):** `cnn_inv` (sola, sin augmentation, pool2
  + suavizado + TTA) 0,161; `cnn_hibrida_multi_inv` (+ 23 features `multipico`, sin augmentation) 0,211;
  **`cnn_hibrida_multi_aug_inv` (ídem con augmentation y 60 épocas) 0,250 ± 0,060** (folds 0,318 / 0,205 / 0,282 /
  0,172 / 0,271). Es la que pasa a `cnn_final`.
- **Ensamble por rankings con el RF multipico (5×1): no mejora.** Con `cnn_hibrida_multi_aug_inv` da 0,201; con
  `cnn_hibrida_multi_inv` 0,197; con `cnn_inv` 0,211 (la CNN sola sí gana algo con el RF, pero queda bajo la
  híbrida, que ya trae las features).
- **Ablación:** el detrending sigue siendo lo que más pesa (XGB 0,181 → 0,078, 3/25 folds). La cadencia supuesta
  importa (RF 0,106–0,161). La grilla geométrica da +0,01/+0,02 y la consistencia +0,00; ninguna es significativa.
- **Búsqueda del período con repetición exigida (5 features `blsm_`): mejora el RF de 0,161 a 0,217** (mejora en
  19/25 folds; Wilcoxon p = 0,001, t corregido p = 0,18). Es el mejor modelo limpio. En XGBoost no cambia (+0,004);
  con las 7 de consistencia además, el RF da 0,198. CNN híbrida con estas features: 0,186; con estas más las de
  consistencia, 0,167. Terminó a las 22:26.
- **Ajuste anidado de hiperparámetros: empeora** (RF 0,161 → 0,142; XGB 0,181 → 0,141). Los hiperparámetros
  elegidos cambian de un fold a otro (por ejemplo, la hoja mínima del RF va de 1 a 10 sin un patrón claro): con ~10
  planetas por fold interno, la elección es ruido. Se mantienen los valores por defecto, y queda justificado no
  ajustar (`results/07_ablacion_limpio/*_ajustado_params.csv`).
- **CNN invariante a la grilla (`scripts/check_grid_invariance.py`, `results/07_invariancia/`; CV 5×1).** Cada
  configuración se evalúa con la validación corrida 0..S−1 puntos (S = paso total del *pooling*) y con el promedio de
  las predicciones sobre esos desplazamientos (TTA, `tta_shifts`), que es invariante por construcción.
  - **El 0,349 de la CNN sin augmentation era un artefacto:** se reproduce exacto sin desplazar, pero corrida 1 bloque
    da 0,12, el promedio sobre desplazamientos es 0,061 y la TTA 0,081. No se usa.
  - Con augmentation la red ya era estable (0,07–0,11 según el desplazamiento; TTA 0,098). Con suavizado antes del
    *pooling* (`antialias`, BlurPool de Zhang 2019): TTA 0,120; con pool2 + suavizado: 0,133.
  - **Mejor CNN sola en el limpio: sin augmentation, pool2 + suavizado + TTA = 0,161** (antes, 0,108). Sin TTA
    todavía depende de la alineación (0,10–0,25), así que la TTA es obligatoria. Se eligió entre 7 configuraciones
    mirando la misma CV: hay algo de selección, y hay que decirlo.
- **CV 5×5 de la CNN final (2026-12-03, 02:50, 1.408 s): 0,238 ± 0,101** (la primera repetición reproduce exacto
  el 0,250 del 5×1; las otras cuatro dan 0,235 de media). Recall 0,25 y precisión 0,17 con el umbral de la CV.
  - **CNN final contra RF multipico (25 folds): +0,021**, gana en 16/25; t corregido p = 0,65, Wilcoxon p = 0,23.
    **La ventaja de +0,09 en los 5 primeros folds era en buena parte suerte de la partición.**
  - **Ensamble por rankings CNN final + RF multipico (5×5, `ensamble_final`): 0,259 ± 0,162**, el más alto, con la
    mejor precisión con el umbral de la CV (0,34; recall 0,28). Contra el RF: +0,042, gana en 20/25 (t corregido
    p = 0,28; Wilcoxon p = 0,0025, con Holm 0,115). Contra la CNN: +0,021, gana en 14/25 (n.s.). En 5×1 no
    mejoraba: otra muestra de cuánto varían 5 folds.
  - Contra el RF base (18 features): CNN final +0,077 y ensamble +0,098, ambos con Wilcoxon p < 0,001 pero sin
    significancia con el t corregido + Holm.
- **Contrastes con Holm sobre el limpio (`scripts/contrast_limpio.py` → `results/07_comparacion_limpio.csv` y
  `results/07_contrastes_limpio.csv`; 50 comparaciones con las de la CNN final y el ensamble, mismo formato que el notebook 09).**
  - Con el t-test corregido + Holm, **ninguna diferencia es significativa**, igual que en el original. Sin ajustar,
    la CNN final contra el RF base da p = 0,027 y contra `cnn_base` p = 0,06.
  - Con Wilcoxon + Holm son significativas solo tres, y las tres **empeoran**: cadencia de 15 min (RF y XGBoost) y
    quitar el detrending en XGBoost. El RF multipico queda justo en el borde (p Holm 0,061).
  - **Con 5 folds, Wilcoxon no puede bajar de p = 0,0625**: ninguna comparación de CNN en 5×1 puede salir
    significativa con esa prueba. Otra razón para la CV 5×5 de la CNN final.
  - En el limpio, el detrending pesa menos en el RF (Δ −0,05, no significativo) que en el original (−0,23); la
    ventana 301 y el recorte de picos no cambian nada.
- **Intento de recuperar la resolución (pipeline `limpio_hr`, `remove_block_offsets`): falla.** Corregir el nivel
  de cada bloque y reemplazar su primer punto a resolución completa deja fuga: detector de fase 0,48 en CV y 0,63
  en test, y además crea un pico en 4 c/d (22/37 planetas, 6 sin planeta). Resultado negativo documentado; se
  mantiene el promedio por bloques (`limpio`).

## ✅ Listas

- Pasos 1–14 (pipeline original), Paso 15 (código, commit `d753c78`), borrador del informe (commit `0e0c4d3`).
- Ensamble por rankings (`src/evaluation.py`), `scripts/evaluate_test.py` (con `--datos`, seguros y simulacro
  probado; **el test real sigue sin tocar**), README actualizado.
- Ablación completa de la CNN en el pipeline original (documenta la fuga): base 0,270, augmentation 0,080,
  peso √ 0,440, sin peso 0,385, coseno 0,185, sin detrending 0,159, sin recorte 0,246, ventana 301 0,250.
- Diagnóstico de la augmentation (`scripts/diagnose_augmentation.py`, `results/07_augmentation/`).
- Pipeline limpio implementado (`bin_blocks`, `src/pipelines.py`, `--datos limpio` en `compute_features.py`,
  `run_ablation.py` y `evaluate_test.py`). Verificado que el pipeline original sigue reproduciendo sus features.
- Features base del limpio (`features_limpio_{train,test}.csv`, 45 s).

- Commit `ff0d5cf` (Paso 16): fuga, pipeline limpio, detectores, ablación original de la CNN, ensamble y
  `evaluate_test.py`.
- Búsqueda del período con repetición exigida (features `blsm_`, variantes `multipico` y `completo`), ablación
  completa del limpio (RF/XGB, ramo, ajuste anidado, CNN) e intento `limpio_hr` (descartado).
- CNN invariante a la grilla: `BlurPool1d` y `antialias` (arquitecturas `blur`, `pool2_blur`), `tta_shifts` en
  `CNNClassifier`, `scripts/check_grid_invariance.py` (`results/07_invariancia/`), configuraciones `cnn_inv`,
  `cnn_hibrida_multi_inv`, `cnn_hibrida_multi_aug_inv` y `cnn_final` en `run_ablation.py`.
- `evaluate_test.py --features` (para usar el RF/XGB con `multipico`).
- Roadmap para Noelia (Claude Docs, ver "Cómo seguir en otro PC").
- Commit "Paso 17" con todo lo anterior y push (2026-12-02, 23:30).
- Contrastes con Holm sobre el limpio (`scripts/contrast_limpio.py`), CV 5×5 de `cnn_final`, ensamble final en 5×5
  y evaluación única en test: commit `d8ae398` (Paso 18), 2026-12-03.
- Revisión exhaustiva del repo (2026-12-03, ver la sección siguiente): interpretabilidad compatible con la CNN
  híbrida, detector del sesgo por campaña en el limpio, versiones fijadas en `requirements.txt` (commit `35ec050`).
- Interpretabilidad en el limpio (tarea 5, 2026-12-03, ver la sección siguiente): `scripts/interpret_cnn.py` (~8 min)
  y notebook `12_interpretabilidad_limpio`, con figuras `results/12_*.png`.

## 📓 Notebooks 07 y 11 (2026-12-03)

- **Notebook 07** (`07_ablacion`): las dos ablaciones (original y limpio), con tablas
  (`results/07_ablacion_resumen.csv`, `results/07_ablacion_limpio_resumen.csv`), figuras (`results/07_ablacion.png`,
  `results/07_ablacion_limpio.png`), una tabla de qué conclusiones sobreviven a la fuga y las conclusiones de la CNN.
  **Sobreviven:** el detrending como decisión principal, la poca importancia del peso de clase y la sensibilidad a la
  cadencia (pero ahora 30 min es la mejor: 15 y 60 min empeoran). **No sobreviven:** la mejora con 60 min o períodos
  hasta 15 d, la importancia del recorte y de la ventana larga, y toda la ablación de la CNN original (aprovechaba la
  fuga). En el limpio, la CNN sola es débil (0,085) y nada la mueve salvo quitar el detrending (−0,053, 0/5).
- **Notebook 11** (`11_mejoras_limpio`, nuevo): features nuevas (solo `multipico` ayuda, y solo al RF; el ajuste
  anidado empeora), invariancia a la grilla (figura `results/11_invariancia.png`), CNN híbrida y elección de la CNN
  final, CV 5×5 y ensamble, **estimación sin los folds de selección** (repeticiones 1–4: ensamble 0,273, CNN 0,235, RF
  0,232) y el test único (figura `results/11_comparacion_final.png`, CV y test juntos).

## 🔬 Interpretabilidad en el limpio (2026-12-03; notebook 12, `results/12_interpretabilidad/`)

- **La CNN híbrida se apoya sobre todo en las features, pero la curva aporta.** En la CV 5×1, al permutar las 23
  features el PR-AUC cae de 0,250 a 0,047, y al permutar la curva, a 0,151 (la curva suma ~0,10; sin ella la red
  empeora en los 5 folds). En el test, el planeta 1 se encuentra gracias a la curva (puesto 4; con la curva plana, 30):
  es el que el RF deja en el puesto 63, y explica por qué el ensamble mejora al RF.
- **El Grad-CAM no se concentra en los tránsitos del BLS** (×1,0 en todos los grupos), igual que en el original.
- **RF multipico:** importan `blsm_second_ratio` y `bls_power_ratio`; `fft_peak_freq`, la primera del original, da
  −0,005. **Confirma que su importancia venía de la fuga.**
- **Errores fuera de fold (5×5):** el ensamble detecta 10/37 (RF 8, CNN 7; al menos uno de los tres, 12). Los no
  detectados tienen las mismas features que una estrella sin planeta típica (período ~16 d, 4 tránsitos, contraste
  1,6): **el cuello de botella sigue siendo la búsqueda del período**. Los 16 falsos positivos se parecen a binarias
  eclipsantes (período corto, muchas caídas, SNR alto). El test 372 sigue siendo el falso positivo más fuerte.
- **Planeta del test que nadie encuentra (test 0):** el BLS se engancha al ruido (1,36 d, 48 "tránsitos" de 1σ). En la
  curva cruda hay caídas aisladas de 1–2 puntos (~−120) que el promedio en bloques de 6 h diluye ~12 veces: **posible
  costo de la corrección de la fuga** (los tránsitos de menos de una hora se pierden). Reportarlo como limitación.
- Figura de la fuga de los bloques (`results/12_fuga_bloques.png`): en las estrellas con planeta, el 57 % de los puntos
  en la posición 9 del bloque repiten el anterior (0,7 % en las demás), y en la posición 8 el salto es 1,6 veces el típico.
- `interpret_cnn.py` reproduce las predicciones fuera de fold y los puntajes del test: se interpretan las mismas redes
  que se evaluaron. El notebook 08 queda como el análisis del pipeline original (se le agregó una nota).

## 🔍 Revisión exhaustiva del repo (2026-12-03)

Se revisó todo `src/`, `scripts/`, el README, los notebooks, el informe de avance (lo prometido) y el borrador del
informe final. **No se encontraron errores que cambien resultados**: no hay fuga entre folds (preprocesamiento y
features son por estrella; el escalado de las features de la CNN híbrida y de los modelos del ramo se ajusta dentro
de cada fold), la partición es la misma en todo, el umbral se elige en CV, la corrección de Nadeau y Bengio usa
1/n + 1/(k−1) y el test se tocó una sola vez. Hallazgos:

- **Sesgo de selección de la CNN final (importante para el informe).** Se eligió mirando los 5 primeros folds, que
  también están en su 5×5. En los **20 folds restantes**, CNN final 0,235 y RF multipico 0,232: **empatan** (+0,003,
  p = 0,95). Toda la ventaja de la CNN venía de los folds de selección. El **ensamble** mantiene su ventaja también
  ahí: 0,273, +0,041 sobre el RF (Wilcoxon p = 0,021; t corregido p = 0,35), lo que respalda elegirlo como principal.
  Las features `blsm_` también se diseñaron después del análisis de errores sobre el mismo entrenamiento: decirlo.
- **Sesgo por campaña en el limpio (no estaba medido).** Nuevo detector `lado_arriba` en `scripts/check_leaks.py`
  (RF sobre el lado de arriba de la curva, que no contiene tránsitos): AP 0,030 ± 0,034 en CV 5×5 y 0,010 en test
  (azar 0,007–0,009; en el original 0,018 y 0,039). Señal residual débil, muy por debajo de los modelos (~0,22): no
  es una fuga relevante, pero no es exactamente cero y hay que mencionarlo.
- **La interpretabilidad no funcionaba con la CNN final** (corregido): `saliency` y `grad_cam` no pasaban las
  features tabulares de la híbrida, y Grad-CAM usaba la capa −2, que en la arquitectura con suavizado ya no es la
  ReLU. Ahora aceptan la híbrida y buscan la última ReLU solos (con la CNN base dan lo mismo que antes). Al usar
  `bls_transit_mask` en el limpio hay que pasarle la cadencia, los períodos y las duraciones de `PIPELINES["limpio"]`.
- **Ningún notebook usa el pipeline limpio**: todo el limpio está en scripts y CSV. Los notebooks 07–10 muestran el
  original (con la fuga); sus conclusiones hay que leerlas como históricas.
- **Faltan figuras del limpio** para el informe y la presentación: la fuga de los bloques (una curva con planeta,
  con los saltos y repetidos marcados), la ablación del limpio, la invariancia a la grilla y la comparación final.
- **README desactualizado:** describe solo el pipeline original (resultados de 0,39, sin la segunda fuga) y su paso 4
  usa `evaluate_test.py --cnn cnn_final --ejecutar` sin `--datos limpio`.
- **Borrador del informe** (`report/final/`): 30 marcas `\pend{}` y todos los números son del original. Además
  promete en el informe de avance Grad-CAM/saliencia, sensibilidad a la cadencia, ajuste anidado, umbral en CV y
  features de consistencia: todo está hecho, salvo la interpretabilidad en el limpio.
- **Detalles menores:**
  - En `ensamble_final.csv` (y en los CSV por fold de las CNN), recall, precisión y F1 están calculados con umbral
    0,5. Para el ensamble eso no tiene sentido (es un ranking: marca la mitad de las estrellas). Usar siempre los de
    `07_comparacion_limpio.csv`, que usan el umbral elegido en CV.
  - La CNN del test se entrenó con una sola semilla (0); su resultado en test incluye esa variabilidad.
  - `requirements.txt` no fijaba versiones (XGBoost ya había cambiado de 0,374 a 0,377): ahora fija las de este PC.
    El laptop tenía torch 2.15 y xgboost 3.2.
  - El PDF del curso (`INF396 - Proyectos 2026.pdf`) quedó excluido de git en `.git/info/exclude`.
  - El docstring de `fill_repeats` decía "cada 24 puntos"; los repetidos están cada 12 (casi todos en la posición 9
    módulo 12, el segundo punto de cada bloque). Corregido. El detector de fase usa período 24, que como es múltiplo
    de 12 los captura igual.

## 🔄 En trabajo

| Tarea | Avance | Tiempo restante |
|---|---|---|
| 10 | Presentación: primera versión completa (2026-12-03) en Claude Slides, https://claude.ai/artifact/J5K5dL6UCXsh5JCfkA1qFD — 24 diapositivas principales + 4 de respaldo, estilo espacial (ilustraciones propias de Kepler, faro y planetas), títulos técnicos con definiciones y analogías en el texto, guion en las notas de cada diapositiva. El 2026-12-04 se agregaron fórmulas en HTML (texto, no imágenes: las SVG de LaTeX se veían pixeladas), pocas y explicadas en palabras: precisión, recall y PR-AUC en la diapositiva 5, la normalización z y las tres familias de features en la 8, y una diapositiva nueva (10) sobre cómo funciona el BLS (SNR y búsqueda con repetición exigida). También una diapositiva (9) con lo que mide cada familia de features (asimetría, puntos bajo −3, suma de ondas de Fourier y el aporte de cada familia sola), fórmulas en el protocolo de evaluación (diferencia pareada por fold, t-test corregido de Nadeau y Bengio y F1 para el umbral) y una diapositiva (15) sobre cómo se corrigió la fuga de los bloques: fórmula del promedio, por qué funciona (la copia se diluye, ninguna posición especial, Nyquist = 2 ciclos/día), verificación con los detectores y costo (profundidad δ·D/6). Guion por diapositiva (2026-12-03) en Claude Docs, https://claude.ai/artifact/VZDy88Kyit2mGQBXmDgdqi: texto hablado, tiempos (~16 min: hay que recortar cerca de un minuto al ensayar), reparto propuesto (Noelia 1–12, Matías 13–24) y tabla de preguntas probables con su diapositiva de respaldo. El 2026-12-04 (tarde) se agregó más contenido técnico, a pedido de Matías: el detector de repetidos r (14), BlurPool y TTA (16, debajo del gráfico: la lista de la derecha la reescribió Matías en la página), el ensamble por rangos (17), la diferencia pareada media (19), la importancia por permutación y el Grad-CAM (20), y N_tr ≈ 66/P con SNR ∝ √N_tr (21); y dos diapositivas de respaldo con pseudocódigo verificado contra el código (`r_codigo_datos`, `r_codigo_cnn`; ahora son 6 de respaldo). `explicacion.md` ampliado (~1.300 líneas): explicaciones desde cero (validación cruzada con 10 estrellas, FFT, CNN, pooling y grilla), ejemplos con datos reales (fila 2 del CSV con la copia y el salto; estrella 23 con pooling contra BlurPool), cada fórmula explicada letra por letra, "Para decirlo" y "Si te preguntan" en la parte de Matías. Decir "señal" y no "pico" al hablar de la FFT. Falta: revisar que las diapositivas con fórmulas nuevas no se desborden (16, 20 y 21 quedaron justas). Las fórmulas que se habían puesto en la 11 (parte de Noelia) se quitaron: Matías pidió tocar solo su parte (13–24), revisión de ambos, confirmar el reparto, ensayar el tiempo (si sobra, fusionar diapositivas). **2026-12-05: PDF de la presentación en el repo (`report/presentacion.pdf`, 30 páginas: 24 + 6 de respaldo)**, para los docentes, que quizá no puedan abrir el enlace de Claude Slides. Se generó juntando las diapositivas de la página e imprimiéndolas con Chrome sin interfaz (el script quedó fuera del repo). **Si la presentación cambia, hay que volver a exportarlo** (o usar Compartir › Exportar en la página). Al exportarlo se encontró y corrigió en la página la imagen del Grad-CAM de respaldo (`r_gradcam`), que no cargaba: Git Bash había convertido su ruta `/_blob/…` en `C:/Program Files/Git/_blob/…`. Detalles vistos en el PDF, sin corregir: en la portada (de Noelia) «EXOPLANETAS» se corta en dos líneas («EXOPLANETA / S»), y en la 19 (ablación) el recuadro de la definición sobrepasa el margen derecho | ~1 h de revisión y ensayo |

## ⏳ Por hacer (sobre el pipeline limpio)

| # | Tarea | Escritura / código | Cómputo |
|---|---|---|---|
| 1 | ✅ **Decidido el 2026-12-03, antes de mirar el test: el modelo principal es el ensamble por rankings CNN final + RF multipico.** La CNN y el RF se reportan también por separado | — | — |
| 3 | ✅ Evaluación **única** en test, hecha el 2026-12-03 (`results/12_test_limpio/`). **No volver a correrla** | — | — |
| 4 | ✅ Commit de la revisión (`35ec050`, 2026-12-03) | — | — |
| 5 | ✅ Interpretabilidad en el limpio: `scripts/interpret_cnn.py` y notebook `12_interpretabilidad_limpio` (2026-12-03), commit "Paso 19" | — | — |
| 6 | ✅ Notebook 07 con las dos ablaciones y notebook 11 con las mejoras, el modelo final, la estimación sin los folds de selección y el test (2026-12-03), commit "Paso 20" | — | — |
| 6b | ✅ Figuras del limpio: `results/12_fuga_bloques.png`, `07_ablacion_limpio.png`, `11_invariancia.png` y `11_comparacion_final.png` | — | — |
| 7 | ✅ Vista plegada: **no se repite en el limpio**, justificado en el notebook 10 (celda 0) y en el informe (sección 6.6): depende del período del BLS (justo lo que falla), sus features ya están en las 6 del BLS, y en el original ya empeoraba al RF con 18 features (0,32 contra 0,39) | — | — |
| 8 | ✅ Informe final reescrito (2026-12-03, `report/final/informe_final.tex`, 17 páginas, sin `\pend{}`): las dos fugas, versiones original/limpio, invariancia, tablas del limpio con el original como contraste, sesgo de selección, test único, interpretabilidad, el planeta perdido y "Por qué cambian los números" (tabla de lo prometido en el avance). Nueva tabla de familias en el limpio (`results/11_familias.csv`, sección 0 del notebook 11): **sin la fuga, la FFT no aporta (0,03, como los estadísticos)**; el BLS lo es todo. Falta solo una relectura de Noelia | — | — |
| 9 | ✅ README reescrito con el pipeline limpio (2026-12-03): las dos fugas, las dos versiones de los datos, comandos con `--datos limpio`, scripts de diagnóstico, notebooks 11 y 12, test ya evaluado (no repetir) y tabla de resultados del limpio con el original como contraste | — | — |
| 10 | Presentación de 10–15 min (las dos fugas y la invariancia son el mensaje central) | ~2 h | — |
| 11 | (Opcional) Inyección y recuperación: insertar tránsitos sintéticos de período y profundidad conocidos en estrellas sin planeta y medir con qué frecuencia el BLS recupera el período, y cuánto mejoraría el modelo si lo encontrara (techo del cuello de botella). Está en el trabajo futuro del informe | ~2 h | ~30 min |

**Total restante aproximado:** ~2 h de trabajo (presentación), más ~2,5 h si se hace la tarea 11.

## ➡ Cómo seguir en otro PC

1. `git pull`. Datos `exoTrain.csv`/`exoTest.csv` en `data/` y `.venv` (ver el archivo de instrucciones del proyecto).
   Todas las features y resultados del limpio están versionados: no hace falta recalcular nada.
2. La CV 5×5 de `cnn_final` y la evaluación única en test ya están hechas (`results/07_ablacion_limpio/`,
   `results/12_test_limpio/`). **El test no se vuelve a correr.**
3. Seguir con la tabla "Por hacer" desde la tarea 10; se pueden repartir.
4. **Reglas de trabajo acordadas:** el estado (listas / en trabajo / por hacer) se lleva aquí, no en el chat; y el
   **roadmap para Noelia** se actualiza en cada avance. Es un doc de Claude Docs:
   https://claude.ai/artifact/EiuLMjr9m15yzkAv5N6A2B (secciones "En curso", "Hecho", "Falta", tabla de resultados
   y diagrama; en el diagrama, los textos editables tienen id `n1-n`/`n1-b` para "En curso" y `t1-n`…`t5-b` para "Falta").

*Los procesos de cómputo corren con prioridad normal (ya no hace falta bajarla).*
