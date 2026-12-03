# Detección de exoplanetas en curvas de luz de Kepler

Proyecto INF396 Introducción a la Ciencia de Datos (UTFSM, 2026). Comparación entre un clasificador basado en
features físicas (estadísticos, FFT y *Box Least Squares* + Random Forest / XGBoost) y una CNN 1D, con un
protocolo de evaluación robusto al desbalance de clases, estudio de ablación e interpretabilidad.

**Autores:** Noelia Morales, Matías Lara (Ingeniería Civil Informática, UTFSM)

**Informe final:** [`report/final/informe_final.pdf`](report/final/informe_final.pdf) ·
**Informe de avance:** [`report/parcial/parcial_v1.pdf`](report/parcial/parcial_v1.pdf) ·
**Estado del trabajo:** [`pendientes.md`](pendientes.md)

## Descripción

Se busca detectar automáticamente estrellas con exoplanetas a partir de sus curvas de luz (brillo medido por el
telescopio Kepler a lo largo del tiempo). Solo el ~0,7% de las estrellas del dataset tiene planeta, por lo que
*accuracy* no sirve como métrica: un modelo que siempre responde "sin planeta" obtiene ~99%. Usamos PR-AUC como
métrica principal, validación cruzada estratificada repetida (5×5) con la misma partición para todos los modelos,
diferencias pareadas por fold con contrastes de hipótesis (t-test corregido de Nadeau y Bengio, Wilcoxon, Holm),
umbral elegido en validación cruzada y el conjunto de prueba solo como confirmación final.

Dos enfoques comparados:

1. **Features físicas:** 18 features por estrella (8 estadísticos, 4 de FFT, 6 del periodograma BLS), más 7
   opcionales de consistencia del tránsito, con Random Forest y XGBoost (y, para comparar, regresión logística,
   LDA, KNN y SVM).
2. **CNN 1D:** red convolucional sobre la curva preprocesada completa, con variantes de entrenamiento, de
   arquitectura y una versión híbrida que recibe también las features del BLS.

## Requisitos

- Python 3.10 o superior (probado con 3.13).
- Dependencias en `requirements.txt` (numpy, pandas, scipy, scikit-learn, xgboost, astropy, matplotlib, torch,
  jupyter). PyTorch se usa en CPU; no se necesita GPU.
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
report/      informes en LaTeX (propuesta, parcial, final) con sus PDF
```

Módulos en `src/`:

| Archivo | Contenido |
|---|---|
| `data.py` | Carga de los CSV; etiquetas como 1 (con planeta) y 0 (sin planeta) |
| `preprocessing.py` | Detrending con mediana móvil, recorte de picos hacia arriba y normalización robusta |
| `features.py` | Features estadísticas, FFT y BLS; features de consistencia del tránsito; grilla geométrica de períodos |
| `evaluation.py` | Métricas, CV repetida con predicciones fuera de fold, bootstrap, umbral, diferencias pareadas, contrastes, Holm y ensamble por rankings |
| `models_classic.py` | Random Forest y XGBoost con ponderación de clases, modelos del ramo y ajuste de hiperparámetros con validación anidada |
| `models_cnn.py` | CNN 1D (PyTorch) con interfaz `fit` / `predict_proba`: augmentation, peso de clase, tasa coseno, variantes de arquitectura e híbrida |
| `folding.py`, `models_mlp.py` | Vistas plegadas en fase y red feedforward |
| `interpretability.py` | Saliencia, Grad-CAM 1D y concentración de la atención en los tránsitos del BLS |

Las opciones nuevas de cada módulo vienen **apagadas por defecto**: los valores por defecto reproducen el informe
de avance.

## Ejecución

Todos los comandos se ejecutan desde la raíz del repositorio, con el entorno virtual activado y los CSV en
`data/`. Los tiempos son de un PC de 12 hilos; en un laptop de 6 núcleos, multiplicar por ~4–8.

**Las features, las predicciones fuera de fold y los resultados de la ablación ya están guardados en
`results/`**, así que los notebooks se pueden leer (vienen ejecutados) o volver a ejecutar sin recalcular nada.
Los pasos 1 y 2 solo son necesarios para reproducir los cálculos desde cero.

**1. Features** (el BLS es la parte lenta, ~6 min por variante):

```bash
python scripts/compute_features.py                       # configuración base -> results/features_{train,test}.csv
python scripts/compute_features.py --variante todas      # variantes de la ablación (~1 h)
python scripts/compute_folded.py                         # vistas plegadas en fase (notebook 10)
```

**2. Ablación** (guarda métricas por fold y predicciones fuera de fold en `results/07_ablacion/`; se salta lo ya
calculado, así que se puede cortar y relanzar):

```bash
python scripts/run_ablation.py --grupo clasicos          # RF y XGBoost, CV 5x5 (minutos; el ajuste anidado ~45 min)
python scripts/run_ablation.py --grupo cnn               # CNN, CV 5x1, ~7 min por configuración
python scripts/run_ablation.py --grupo cnn --solo cnn_base cnn_peso_sqrt
python scripts/diagnose_augmentation.py                  # diagnóstico de la augmentation (~1 h)
```

**3. Notebooks**, en orden, desde `jupyter notebook`, o sin abrir Jupyter con
`jupyter nbconvert --to notebook --execute --inplace notebooks/<nombre>.ipynb`:

| Notebook | Qué hace | Tiempo |
|---|---|---|
| `01_exploracion` | Tamaño del dataset, desbalance, curvas de ejemplo | segundos |
| `02_preprocesamiento` | Elección de la ventana del detrending, antes y después | ~1 min |
| `03_evaluacion` | Protocolo de evaluación y modelos de referencia | ~2 min |
| `04_features` | FFT y BLS sobre ejemplos, distribución de las features | ~1 min |
| `05_baseline` | Random Forest y XGBoost, ablación por familia de features | pocos min |
| `06_cnn` | CNN 1D inicial y comparación contra el baseline | ~12 min |
| `07_ablacion` | Resumen de la ablación (lee `results/07_ablacion/`) | segundos |
| `08_interpretabilidad` | Grad-CAM, saliencia, importancia por permutación, análisis de errores y fuga de información | ~3 min (+~4 si entrena la CNN) |
| `09_modelos_ramo` | Logística, LDA, KNN y SVM; contrastes de hipótesis con Holm | ~5 min |
| `10_vista_plegada` | Vista plegada en fase con RF y red feedforward (resultado negativo) | ~10 min |

**4. Evaluación final en el conjunto de prueba**, una sola vez y con los modelos ya decididos (el script exige
`--ejecutar` y no sobrescribe resultados existentes):

```bash
python scripts/run_ablation.py --grupo cnn --solo cnn_final --repeats-cnn 5   # CV 5x5 de la CNN final
python scripts/evaluate_test.py --cnn cnn_final --ejecutar                    # -> results/12_test/
```

**5. Compilar el informe:**

```bash
cd report/final
pdflatex informe_final.tex && bibtex informe_final && pdflatex informe_final.tex && pdflatex informe_final.tex
```

## Resultados principales

PR-AUC en validación cruzada 5×5 (media ± desviación en 25 folds; el azar da 0,007):

| Modelo (18 features) | PR-AUC |
|---|---|
| Random Forest | 0,394 ± 0,200 |
| KNN (k = 15) | 0,378 ± 0,127 |
| XGBoost | 0,377 ± 0,186 |
| Regresión logística L1 | 0,306 ± 0,142 |
| LDA con encogimiento | 0,196 ± 0,111 |
| SVM RBF | 0,140 ± 0,128 |

- **Las features del BLS aportan casi todo** (estadísticos ≈ 0,04; FFT ≈ 0,14; BLS ≈ 0,33; todas ≈ 0,39) y el
  clasificador importa poco: Random Forest, XGBoost y KNN empatan.
- **El preprocesamiento es la decisión que más pesa:** sin detrending el PR-AUC cae a ~0,17.
- **CNN 1D** (CV 5×1, mismos folds): 0,27 en la versión inicial; con el peso de la clase positiva en raíz
  cuadrada (~12 en vez de ~136) sube a 0,44. La ablación completa y la CNN final están en curso (ver
  [`pendientes.md`](pendientes.md)).
- **Los planetas que se escapan** son aquellos en que el BLS no encuentra la repetición del tránsito (períodos
  largos, 2–3 tránsitos): el cuello de botella es la extracción de features, no el clasificador.
- **El dataset tiene una fuga de información:** todas las estrellas sin planeta tienen la mediana del flujo crudo
  exactamente en 0, y la regla trivial "mediana ≠ 0 ⇒ planeta" supera a todos los modelos. Las cifras de
  *accuracy* cercanas al 100% publicadas para este dataset no son comparables. Nuestro preprocesamiento centra
  todas las curvas y es inmune (notebook 08).

Con solo 37 positivos en entrenamiento y 5 en prueba, las diferencias moderadas entre modelos no son
significativas con una prueba conservadora; el informe final discute el análisis completo.
