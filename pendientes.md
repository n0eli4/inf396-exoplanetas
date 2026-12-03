# Pendientes del proyecto

Se actualiza al terminar cada avance. Tiempos de cómputo medidos o estimados en el **PC de la casa (12 hilos)**;
en el laptop multiplicar por ~4–8.

Última actualización: 2026-12-02, 23:20.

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

**Resumen: el mejor modelo es la CNN híbrida invariante (`cnn_final`): 0,250 en 5×1, contra 0,158 del RF multipico
en esos mismos 5 folds (le gana en los 5). Falta su CV 5×5 para compararla en los 25 folds (pendiente).**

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

## 🔄 En trabajo

Nada corriendo. (La CV 5×5 de `cnn_final` se lanzó y se detuvo a pedido, sin resultados parciales: queda pendiente.)

## ⏳ Por hacer (sobre el pipeline limpio)

| # | Tarea | Escritura / código | Cómputo |
|---|---|---|---|
| 0 | **CV 5×5 de `cnn_final`** (= `cnn_hibrida_multi_aug_inv`: CNN pool2 + suavizado + TTA de 8, con augmentation y 60 épocas, + 23 features `multipico`): `python scripts/run_ablation.py --datos limpio --grupo cnn --solo cnn_final --repeats-cnn 5` | — | ~35 min PC de la casa (~3–4 h laptop) |
| 1 | Contraste pareado `cnn_final` contra `rf_multipico` en los 25 folds (`paired_tests`), y elegir el modelo final con eso | ~10 min | — |
| 2 | Ensamble `cnn_final` + `rf_multipico` en 5×5 (`ensemble_cv`); en 5×1 no mejoró, así que es solo para reportarlo | ~10 min | ~1 min |
| 3 | Evaluación **única** en test: `python scripts/evaluate_test.py --datos limpio --cnn cnn_final --features multipico --ejecutar` | ~15 min | ~5 min |
| 4 | Contrastes con Holm sobre los resultados del limpio (ablación y modelos `ramo_*`) | ~30 min | ~1 min |
| 5 | Interpretabilidad (notebook 08) con el limpio y la CNN final, más una sección sobre la fuga | ~1 h | ~5 min |
| 6 | Notebook 07: conclusiones de las dos ablaciones, la fuga y la invariancia; notebook 11 para las mejoras nuevas | ~1,5 h | — |
| 7 | Vista plegada en el limpio (notebook 10 y `compute_folded.py`), o justificar en el informe por qué no se repite | ~30 min | ~5 min |
| 8 | Informe: sección de la fuga y de la invariancia, todas las tablas con el limpio y el original como contraste; completar `\pend{}`; explicar por qué cambian los números respecto del informe de avance (−20 si no) | ~3 h | ~1 min |
| 9 | README con el pipeline limpio y los resultados nuevos | ~30 min | — |
| 10 | Presentación de 10–15 min (las dos fugas y la invariancia son el mensaje central) | ~2 h | — |

**Total restante aproximado:** ~45 min de cómputo (PC de la casa) + ~9 h de trabajo.

## ➡ Cómo seguir en otro PC

1. `git pull`. Datos `exoTrain.csv`/`exoTest.csv` en `data/` y `.venv` (ver el archivo de instrucciones del proyecto).
   Todas las features y resultados del limpio están versionados: no hace falta recalcular nada.
2. La CV 5×5 de `cnn_final` (tarea 0) está pendiente: ~35 min en el PC de la casa; en el laptop, ~3–4 h (mejor
   dejarla para el PC de la casa). Las tareas 4 en adelante no dependen de ella y se pueden hacer antes.
3. Seguir con la tabla "Por hacer" (0 a 3 van en orden porque cada una usa la anterior).
4. **Reglas de trabajo acordadas:** el estado (listas / en trabajo / por hacer) se lleva aquí, no en el chat; y el
   **roadmap para Noelia** se actualiza en cada avance. Es un doc de Claude Docs:
   https://claude.ai/artifact/EiuLMjr9m15yzkAv5N6A2B (secciones "En curso", "Hecho", "Falta", tabla de resultados
   y diagrama; en el diagrama, los textos editables tienen id `n1-n`/`n1-b` para "En curso" y `t1-n`…`t5-b` para "Falta").

*Los procesos de cómputo corren con prioridad normal (ya no hace falta bajarla).*
