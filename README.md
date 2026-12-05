# Detección de exoplanetas en curvas de luz de Kepler

Proyecto INF396 Introducción a la Ciencia de Datos (UTFSM, 2026). Comparación entre un clasificador basado en
features físicas (estadísticos, FFT y *Box Least Squares* + Random Forest / XGBoost) y una CNN 1D, con un
protocolo de evaluación robusto al desbalance de clases, estudio de ablación e interpretabilidad.

**Autores:** Noelia Morales, Matías Lara (Ingeniería Civil Informática, UTFSM)

**Informe final:** [`report/final/informe_final.pdf`](report/final/informe_final.pdf) ·
**Presentación:** [`report/presentacion.pdf`](report/presentacion.pdf) ·
**Informe de avance:** [`report/parcial/parcial_v1.pdf`](report/parcial/parcial_v1.pdf) ·
**Estado del trabajo:** [`pendientes.md`](pendientes.md)

## Descripción

Se busca detectar automáticamente estrellas con exoplanetas a partir de sus curvas de luz (brillo medido por el
telescopio Kepler a lo largo del tiempo). Solo el ~0,7% de las estrellas del dataset tiene planeta, por lo que
*accuracy* no sirve como métrica: un modelo que siempre responde "sin planeta" obtiene ~99%. Usamos PR-AUC como
métrica principal, validación cruzada estratificada repetida (5×5) con la misma partición para todos los modelos,
diferencias pareadas por fold con contrastes de hipótesis (t-test corregido de Nadeau y Bengio, Wilcoxon, Holm),
umbral elegido en validación cruzada y el conjunto de prueba evaluado **una sola vez**, al final.

**El dataset tiene dos fugas de información** que encontramos durante el proyecto (informe final, sección 6.1):

1. Las 5.615 estrellas sin planeta tienen la mediana del flujo crudo exactamente en 0; la mayoría de las estrellas
   con planeta no. Nuestro preprocesamiento centra todas las curvas, así que no la aprovecha.
2. Las estrellas con planeta vienen armadas en **bloques de 12 puntos** (saltos y valores repetidos siempre en la
   misma fase). La CNN y la FFT del informe de avance dependían de esto.

Por eso hay **dos versiones de los datos** (`src/pipelines.py`): `original` (la del informe de avance, con la fuga;
se conserva para documentarla) y **`limpio`** (la adoptada: promedia cada curva en los bloques de 12 puntos
alineados, 265 puntos por curva, lo que deja todos los detectores de fuga en el azar). **Todos los resultados
principales son del pipeline limpio.**

Enfoques comparados:

1. **Features físicas:** 18 features por estrella (8 estadísticos, 4 de FFT, 6 del periodograma BLS) más 5 de una
   búsqueda del período que exige que el tránsito se repita (variante `multipico`, 23 en total), con Random
   Forest y XGBoost (y, para comparar, regresión logística, LDA, KNN y SVM).
2. **CNN 1D:** red convolucional sobre la curva preprocesada. La versión final es **híbrida** (recibe también las
   23 features) e **invariante a la posición de la grilla** (pooling con suavizado previo y promedio de la
   predicción sobre los 8 desplazamientos posibles).
3. **Ensamble** (modelo principal): promedio de los rankings de la CNN final y el Random Forest con las 23
   features.

## Requisitos

- Python 3.10 o superior (probado con 3.13).
- Dependencias en `requirements.txt` con las versiones fijadas (numpy, pandas, scipy, scikit-learn, xgboost,
  astropy, matplotlib, torch, jupyter). PyTorch se usa en CPU; no se necesita GPU.
- Para compilar el informe: una distribución de LaTeX (MiKTeX o TeX Live).

## Instalación

```bash
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# Linux / macOS:         source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # opcional: torch solo CPU, más liviano
pip install -r requirements.txt
```

En Windows, si la consola muestra `�` en lugar de tildes o `±`, ejecutar antes `$env:PYTHONIOENCODING="utf-8"`.

## Datos

Ver [data/README.md](data/README.md) para descargar el dataset de Kaggle. Los archivos `exoTrain.csv` y
`exoTest.csv` deben quedar dentro de `data/` (no se suben al repositorio: pesan ~290 MB).

## Estructura

```
data/        datasets (no se suben) e instrucciones de descarga
src/         código reutilizable (toda la lógica)
scripts/     cálculos pesados, por línea de comandos y reanudables
notebooks/   exploración, experimentos y conclusiones (se ejecutan en orden numérico; solo invocan src/)
results/     tablas, figuras, features y predicciones fuera de fold, con el prefijo del notebook que las usa
report/      informes en LaTeX (propuesta, parcial, final) con sus PDF, y la presentación en PDF
```

Módulos en `src/`:

| Archivo | Contenido |
|---|---|
| `data.py` | Carga de los CSV; etiquetas como 1 (con planeta) y 0 (sin planeta) |
| `pipelines.py` | Las dos versiones de los datos (`original` y `limpio`): preprocesamiento, cadencia y grillas del BLS de cada una |
| `preprocessing.py` | Promedio en bloques (`bin_blocks`, pipeline limpio), detrending con mediana móvil, recorte de picos hacia arriba y normalización robusta |
| `features.py` | Features estadísticas, FFT y BLS; búsqueda del período con repetición exigida (`blsm_`); features de consistencia del tránsito; grilla geométrica de períodos |
| `evaluation.py` | Métricas, CV repetida con predicciones fuera de fold, bootstrap, umbral, diferencias pareadas, contrastes, Holm y ensamble por rankings |
| `models_classic.py` | Random Forest y XGBoost con ponderación de clases, modelos del ramo y ajuste de hiperparámetros con validación anidada |
| `models_cnn.py` | CNN 1D (PyTorch) con interfaz `fit` / `predict_proba`: augmentation, peso de clase, tasa coseno, variantes de arquitectura (incluida la invariante `pool2_blur`), predicción promediada sobre desplazamientos e híbrida |
| `folding.py`, `models_mlp.py` | Vistas plegadas en fase y red feedforward |
| `interpretability.py` | Saliencia, Grad-CAM 1D y concentración de la atención en los tránsitos del BLS |

Las opciones nuevas de cada módulo vienen **apagadas por defecto**: los valores por defecto reproducen el informe
de avance.

## Ejecución

Todos los comandos se ejecutan desde la raíz del repositorio, con el entorno virtual activado y los CSV en
`data/`. Los tiempos son de un PC de 12 hilos; en un laptop de 6 núcleos, multiplicar por ~4–8.

**Las features, las predicciones fuera de fold y todos los resultados ya están guardados en `results/`**, así que
los notebooks se pueden leer (vienen ejecutados) o volver a ejecutar sin recalcular nada. Los pasos 1 a 3 solo son
necesarios para reproducir los cálculos desde cero.

**1. Features** del pipeline limpio (el BLS tarda ~45 s por variante, porque las curvas tienen 265 puntos):

```bash
python scripts/compute_features.py --datos limpio --variante todas   # -> results/features_limpio_<variante>_{train,test}.csv
```

**2. Validación cruzada y ablación** (guarda métricas por fold y predicciones fuera de fold en
`results/07_ablacion_limpio/`; se salta lo ya calculado, así que se puede cortar y relanzar):

```bash
python scripts/run_ablation.py --datos limpio --grupo clasicos      # RF, XGBoost y modelos del ramo, CV 5x5 (minutos)
python scripts/run_ablation.py --datos limpio --grupo cnn           # variantes de la CNN, CV 5x1
python scripts/run_ablation.py --datos limpio --grupo cnn --solo cnn_final --repeats-cnn 5   # CNN final en 5x5 (~23 min)
python scripts/contrast_limpio.py                                   # contrastes con Holm y ensamble final en 5x5
```

**3. Diagnósticos e interpretabilidad:**

```bash
python scripts/check_leaks.py                # detectores de fuga en cada versión de los datos -> results/07_fugas.csv
python scripts/check_grid_invariance.py      # dependencia de la CNN de la alineación de la grilla -> results/07_invariancia/
python scripts/interpret_cnn.py              # Grad-CAM e importancia por grupos de la CNN final (~8 min)
```

**4. Notebooks**, en orden, desde `jupyter notebook`, o sin abrir Jupyter con
`jupyter nbconvert --to notebook --execute --inplace notebooks/<nombre>.ipynb`. Los notebooks 01 a 06, 08 y 10 son
del pipeline original (informe de avance, primera fuga y vista plegada); los notebooks 07, 11 y 12 tienen los
resultados del limpio.

| Notebook | Qué hace | Tiempo |
|---|---|---|
| `01_exploracion` | Tamaño del dataset, desbalance, curvas de ejemplo | segundos |
| `02_preprocesamiento` | Elección de la ventana del detrending, antes y después | ~1 min |
| `03_evaluacion` | Protocolo de evaluación y modelos de referencia | ~2 min |
| `04_features` | FFT y BLS sobre ejemplos, distribución de las features | ~1 min |
| `05_baseline` | Random Forest y XGBoost, ablación por familia de features | pocos min |
| `06_cnn` | CNN 1D inicial y comparación contra el baseline | ~12 min |
| `07_ablacion` | Las dos ablaciones (original y limpio) lado a lado y qué conclusiones sobreviven a la fuga | segundos |
| `08_interpretabilidad` | Pipeline original: Grad-CAM, importancia por permutación, análisis de errores y la primera fuga (mediana) | ~3 min (+~4 si entrena la CNN) |
| `09_modelos_ramo` | Logística, LDA, KNN y SVM; contrastes de hipótesis con Holm | ~5 min |
| `10_vista_plegada` | Vista plegada en fase con RF y red feedforward (resultado negativo; no se repite en el limpio, ver la nota inicial) | ~10 min |
| `11_mejoras_limpio` | Familias de features, búsqueda del período, CNN invariante e híbrida, CV 5×5, ensamble, estimación sin los folds de selección y test | segundos |
| `12_interpretabilidad_limpio` | Interpretabilidad de los modelos finales, análisis de errores, el planeta que nadie encuentra y la fuga de los bloques | ~1 min |

**5. Evaluación final en el conjunto de prueba.** Se hizo **una sola vez**, el 2026-12-03, con el modelo principal
decidido antes (resultados en `results/12_test_limpio/`). El script exige `--ejecutar` y no sobrescribe lo que ya
existe; no hace falta volver a correrlo:

```bash
python scripts/evaluate_test.py --datos limpio --cnn cnn_final --features multipico --ejecutar
```

**6. Compilar el informe:**

```bash
cd report/final
latexmk -pdf informe_final.tex
# o: pdflatex informe_final.tex && bibtex informe_final && pdflatex informe_final.tex && pdflatex informe_final.tex
```

**Pipeline original (opcional, para reproducir la fuga):** los mismos scripts sin `--datos limpio`
(`compute_features.py --variante todas` tarda ~6 min por variante; `compute_folded.py` calcula las vistas
plegadas del notebook 10). Sus resultados están en `results/07_ablacion/`.

## Resultados principales

Pipeline limpio, PR-AUC en validación cruzada 5×5 (media ± desviación en 25 folds; el azar da 0,007). Recall y
precisión con el umbral elegido en la validación cruzada:

| Modelo | PR-AUC | Recall | Precisión |
|---|---|---|---|
| **Ensamble CNN final + RF (principal)** | **0,259 ± 0,162** | 0,28 | 0,34 |
| CNN híbrida invariante (CNN final) | 0,238 ± 0,101 | 0,25 | 0,17 |
| Random Forest, 23 features | 0,217 ± 0,124 | 0,22 | 0,32 |
| XGBoost, 23 features | 0,185 ± 0,120 | 0,22 | 0,24 |
| Random Forest, 18 features | 0,161 ± 0,104 | 0,19 | 0,24 |

- **Los tres mejores quedan estadísticamente empatados** con el t-test corregido. La CNN final se eligió mirando
  los primeros 5 folds; en los 20 folds restantes, la CNN y el RF empatan (0,235 contra 0,232) y el ensamble se
  mantiene arriba (0,273).
- **Test oficial** (5 planetas entre 570 estrellas, evaluado una vez): ensamble 0,386 (IC 95% [0,06; 0,83]), CNN
  0,565, XGBoost 0,435 y RF 0,370. Con 5 planetas los intervalos se solapan casi por completo: el test no
  distingue entre modelos.
- **Las features del BLS aportan todo** (estadísticos y FFT ≈ 0,03; BLS ≈ 0,16). En el pipeline original la FFT
  daba 0,14: ese aporte venía de la fuga. La única mejora que funcionó fue **exigir que el tránsito se repita**
  al buscar el período (RF: 0,161 → 0,217, mejora en 19/25 folds).
- **El cuello de botella es encontrar el período:** los planetas que se escapan tienen features BLS iguales a las
  de una estrella sin planeta (períodos largos, 2–3 tránsitos poco profundos en ~66 días de datos).
- **El preprocesamiento es la decisión que más pesa:** sin detrending, el RF cae de 0,161 a 0,110 y XGBoost de 0,181
  a 0,078. Es una de las conclusiones que sobreviven a la fuga.
- **Contraste con el pipeline original:** el informe de avance reportaba un PR-AUC de 0,39 (RF) y 0,27 (CNN). La CNN
  original dependía de la fuga de los bloques: corriendo la validación un punto, caía al azar. Las cifras de
  *accuracy* cercanas al 100% publicadas para este dataset no son comparables (accuracy inútil con este desbalance,
  más las fugas).

Con solo 37 positivos en entrenamiento y 5 en prueba, las diferencias moderadas entre modelos no son
significativas con una prueba conservadora. El informe final discute el análisis completo, incluyendo todo lo que
se probó y no funcionó.
