# Pendientes del proyecto

Se actualiza al terminar cada avance. Tiempos de cómputo medidos o estimados en el **PC de la casa (12 hilos)**;
en el laptop multiplicar por ~4–8.

Última actualización: 2026-12-02, 20:35.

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
- Los resultados del pipeline original se conservan (`results/07_ablacion/`, `features_*.csv`) para documentar la
  fuga; los del limpio van en `results/07_ablacion_limpio/`, `features_limpio_*.csv` y `12_test_limpio/`.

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

*Sin commit todavía:* todo lo posterior a `0e0c4d3`.

## 🔄 En trabajo

| Tarea | Avance | Tiempo restante |
|---|---|---|
| `scripts/check_leaks.py --cnn` sobre original, sin repetidos y limpio (→ `results/07_fugas.csv`) | Corriendo | ~8 min |

## ⏳ Por hacer (sobre el pipeline limpio)

| # | Tarea | Escritura / código | Cómputo |
|---|---|---|---|
| 1 | Variantes de features del limpio (`compute_features.py --datos limpio --variante todas`) | — | ~10 min |
| 2 | Ablación de la CNN en el limpio (19 configuraciones, CV 5×1) | — | ~20–30 min |
| 3 | Ablación clásica en el limpio (RF/XGB, variantes, consistencia, grilla, ajuste anidado) | — | ~1 h |
| 4 | Modelos del ramo y contrastes en el limpio (notebook 09, parametrizar `--datos`) | ~30 min | ~10 min |
| 5 | Vista plegada en el limpio (notebook 10 y `compute_folded.py`, parametrizar) | ~30 min | ~5 min |
| 6 | Elegir la CNN final, agregarla como `cnn_final` y correr su CV 5×5 | ~10 min | ~5 min |
| 7 | Ensamble CNN final + RF en CV 5×5 | ~10 min | ~1 min |
| 8 | Evaluación única en test (`evaluate_test.py --datos limpio --cnn cnn_final --ejecutar`) | ~15 min | ~2 min |
| 9 | Interpretabilidad (notebook 08) con el limpio y la CNN final, más una sección sobre la fuga | ~1 h | ~5 min |
| 10 | Notebook 07: conclusiones de las dos ablaciones y de la fuga; notebook 11 para las mejoras nuevas | ~1,5 h | — |
| 11 | Informe: nueva sección de la fuga, todas las tablas con el limpio y el original como contraste; completar `\pend{}` | ~3 h | ~1 min |
| 12 | Actualizar el archivo de instrucciones del proyecto y el README con el pipeline limpio | ~30 min | — |
| 13 | Presentación de 10–15 min (las dos fugas son el mensaje central) | ~2 h | — |
| 14 | Commits por paso y push (antes `git pull`) | ~10 min | — |

**Total restante aproximado:** ~2 h de cómputo + ~10 h de trabajo.
