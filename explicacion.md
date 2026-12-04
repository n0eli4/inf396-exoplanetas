# Explicación del proyecto, paso a paso

Este documento explica **todo el proyecto desde cero**, sin asumir que conoces ciencia de datos. Está pensado para alguien que sabe matemáticas de primeros años de universidad (promedios, desviación estándar, funciones, algo de probabilidades) pero que no es experto en programación ni en machine learning.

**Cómo leerlo**
- Cada palabra técnica aparece **como enlace** la primera vez que sale en una sección: haz clic (o pasa el mouse encima) y te lleva a su definición en el [[#Glosario|glosario]] del final. Los enlaces usan el formato de Obsidian.
- Cada vez que digo "esto se hace en tal archivo", el nombre del archivo es un enlace: haz clic para abrirlo.
- Las fórmulas son pocas y cortas, y **siempre van seguidas de su explicación en palabras**. Si no te interesa la matemática, puedes saltártelas sin perder el hilo.
- Las secciones 1 a 3 explican el problema; la 4 es un mapa de las carpetas; la 5 cuenta el trabajo paso a paso; la 6 muestra los resultados; la 7 evalúa qué tan buenos son; la 8 dice lo que falta; la 9 explica cómo ejecutar todo.

**Estado (4 de diciembre de 2026):** el cómputo, los notebooks, las figuras, el **informe final** y el **README** están terminados y subidos a GitHub (último paso: el 22). El modelo final se eligió antes de mirar la prueba y se evaluó en ella **una sola vez**. Lo único que falta es **ensayar la presentación**, que ya tiene su primera versión y su guion (sección 8). El estado al día, con tiempos, está en [pendientes.md](pendientes.md).

**Lo más importante en tres líneas:**
1. Encontramos **dos trampas (fugas) en los datos** que hacían que los modelos parecieran mucho mejores de lo que eran. La segunda inflaba nuestros propios resultados del informe de avance.
2. Rehicimos todo sobre datos "limpios". El mejor modelo honesto es una **combinación de una red neuronal y un Random Forest**, unas 37 veces mejor que adivinar al azar.
3. El problema es mucho más difícil de lo que sugieren los "99% de acierto" que circulan en internet.

---

## Índice

1. [[#1. De qué trata el proyecto|De qué trata el proyecto (en una frase y con una analogía)]]
2. [[#2. El problema|El problema: cazar planetas viendo estrellas parpadear]]
3. [[#3. Los datos|Los datos]]
4. [[#4. Mapa del proyecto|Mapa del proyecto: qué hay en cada carpeta]]
5. [[#5. El trabajo, paso a paso|El trabajo, paso a paso]]
6. [[#6. Resultados explicados|Resultados explicados]]
7. [[#7. ¿Son buenos los resultados?|¿Son buenos los resultados? Optimismo y pesimismo]]
8. [[#8. Qué falta por hacer|Qué falta por hacer]]
9. [[#9. Cómo ejecutar el proyecto|Cómo ejecutar el proyecto]]
10. [[#Glosario|Glosario]]

---

## 1. De qué trata el proyecto

**En una frase:** construimos programas que, mirando cuánta luz recibe un telescopio de una estrella a lo largo del tiempo, deciden si esa estrella tiene un [[#^exoplaneta|planeta]] girando a su alrededor.

**La analogía.** Imagina que estás en una playa de noche mirando un faro lejano. De vez en cuando pasa un barco por delante y el faro se "apaga" un instante. Si ves que se apaga **cada 7 minutos, siempre igual**, deducirías que hay algo que gira alrededor del faro y lo tapa periódicamente. Pero hay un problema: el faro también parpadea solo, hay niebla y a veces pasan pájaros. Distinguir el "apagón regular de un barco" del "ruido" es el desafío.

Eso es exactamente nuestro proyecto, con estrellas en vez de faros y planetas en vez de barcos.

**Qué comparamos.** Hay dos enfoques para que un computador aprenda a distinguirlo:

1. **Enfoque "con pistas hechas a mano"**: nosotros calculamos números que resumen la curva (por ejemplo, "¿hay caídas que se repitan con regularidad?") y se los damos a un [[#^modelo|modelo]] sencillo (Random Forest o XGBoost).
2. **Enfoque "que aprenda solo"**: le damos al computador la curva completa y dejamos que una [[#^cnn|red neuronal convolucional (CNN)]] descubra sola qué patrones importan.

La pregunta de investigación es: **¿cuál de los dos enfoques funciona mejor, y por qué?** Además hacemos la evaluación de forma cuidadosa, porque el problema tiene varias trampas (secciones 2 y 5).

**Quiénes lo hacen:** Noelia Morales y Matías Lara (Ingeniería Civil Informática, UTFSM), para el ramo INF396. La propuesta original está en [report/propuesta/propuesta.pdf](report/propuesta/propuesta.pdf) y el informe de avance en [report/parcial/parcial_v1.pdf](report/parcial/parcial_v1.pdf).

---

## 2. El problema

### 2.1 ¿Cómo se descubre un planeta lejano?
Los planetas fuera de nuestro sistema solar (llamados [[#^exoplaneta|exoplanetas]]) son demasiado pequeños y oscuros para verlos directamente. Lo que sí se puede medir es **cuánta luz llega de la estrella**.

Si un planeta pasa justo por delante de su estrella (visto desde nuestro telescopio), tapa una pequeña parte de su luz y el brillo **baja un poquito durante unas horas**. A ese evento se le llama [[#^transito|tránsito]]. Como el planeta da vueltas, el tránsito **se repite con un ritmo regular**: por ejemplo, cada 7,6 días. Ese ritmo se llama [[#^periodo|período]].

El telescopio espacial Kepler midió el brillo de miles de estrellas durante meses. El resultado, para cada estrella, es una [[#^curva-de-luz|curva de luz]]: una lista de números que dice "en el momento 1 el brillo era tanto, en el momento 2 tanto, ...".

### 2.2 ¿Por qué es difícil?
- **La caída es diminuta.** Un planeta tapa típicamente entre un 0,01% y un 1% de la luz. Es una variación pequeña comparada con el [[#^ruido|ruido]] del instrumento.
- **Las estrellas "parpadean" solas.** Tienen manchas, rotan, tienen erupciones. Eso también cambia su brillo y se puede confundir con un tránsito.
- **Los planetas son raros.** En nuestros datos, solo **menos del 1%** de las estrellas tiene planeta confirmado. Esto se llama [[#^desbalance|desbalance de clases]] y tiene una consecuencia importante:

> Un programa tonto que responda **"sin planeta" a todas las estrellas** acierta el **99,3%** de las veces. Parece excelente, pero no detectó ni un solo planeta.

Por eso la [[#^accuracy|accuracy]] (porcentaje de aciertos) **no sirve** en este problema, y gran parte de nuestro trabajo consiste en usar [[#^metricas|métricas]] más adecuadas. Muchos trabajos publicados online sobre este mismo conjunto de datos reportan "99% de accuracy", y esa cifra es engañosa por esta razón (y por las fugas que encontramos, paso 12 y paso 16).

---

## 3. Los datos

**Qué son:** el conjunto de datos público "Exoplanet Hunting in Deep Space" de Kaggle (licencia libre CC0): https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data

**Cómo vienen:** dos tablas ([[#^dataset|datasets]]) en archivos CSV (que son planillas de texto):

| Archivo | Estrellas | Con planeta | Porcentaje |
|---|---|---|---|
| `exoTrain.csv` (entrenamiento) | 5.087 | 37 | 0,73% |
| `exoTest.csv` (prueba) | 570 | 5 | 0,88% |

- **Cada fila es una estrella.**
- **Cada fila tiene 3.198 columnas:** la primera (`LABEL`) dice si tiene planeta, y las otras 3.197 son las mediciones de brillo en el tiempo (`FLUX.1`, `FLUX.2`, ..., `FLUX.3197`).
- **La [[#^etiqueta|etiqueta]]** viene como 1 = "sin planeta" y 2 = "con planeta". Nosotros la cambiamos a 0 y 1. Eso se hace en [src/data.py](src/data.py).
- Los archivos están en la carpeta `data/`, pero **no se suben a GitHub** porque pesan mucho. Las instrucciones para descargarlos están en [data/README.md](data/README.md).

**Tres limitaciones importantes de estos datos**
1. **No traen fechas.** Solo hay una lista de 3.197 números, sin decir cuándo se midió cada uno. Como el telescopio medía **una vez cada 30 minutos** (su [[#^cadencia|cadencia]] larga), **suponemos** que las mediciones están separadas por 30 minutos exactos. Eso equivale a una curva de unos **66,6 días**.
2. **Muy pocos planetas.** Con solo 37 planetas para entrenar y 5 para probar, todos los números que calculamos son inestables. Si un solo planeta cambia de lado, un resultado puede variar muchísimo. Esto condiciona **todo** lo que viene.
3. **Las estrellas con planeta vienen de otro lado.** Más del 99% de las estrellas son de la misma "campaña" (un periodo en que el telescopio apuntó a una región del cielo). Para tener más planetas, los autores del dataset añadieron estrellas con planeta de **otras campañas**. Eso dejó diferencias artificiales entre "con planeta" y "sin planeta" que no tienen nada que ver con el planeta. En octubre era una sospecha; después encontramos **dos** de esas diferencias, que son [[#^fuga|fugas de información]] (pasos 12 y 16).

---

## 4. Mapa del proyecto

Todo el trabajo está en una carpeta con esta organización. Separar en carpetas es más ordenado, y la rúbrica del curso evalúa esa organización.

```
proyecto/
├── README.md              Descripción corta del proyecto y cómo instalarlo
├── pendientes.md          Estado al día: qué está listo, qué corre y qué falta
├── explicacion.md         Este documento: el proyecto explicado desde cero
├── requirements.txt       Librerías de Python que se necesitan, con sus versiones
├── data/                  Los datos (CSV) y cómo descargarlos
├── src/                   El CÓDIGO reutilizable (funciones)
├── notebooks/             Documentos donde se muestran y explican los resultados
├── scripts/               Programas largos que se ejecutan de una vez
├── results/               Gráficos, tablas y predicciones guardadas
└── report/                Informes en LaTeX (propuesta, avance y final)
```

### ¿Qué diferencia hay entre `src/`, `scripts/` y `notebooks/`?
- **`src/` (módulos .py):** archivos con **funciones** que se usan una y otra vez (cargar datos, limpiar curvas, calcular features...). Es el "motor".
- **`scripts/`:** programas que hacen cálculos largos (minutos u horas) y guardan el resultado en `results/`. Si se cortan, se pueden relanzar y siguen donde quedaron.
- **`notebooks/` (archivos .ipynb):** documentos que mezclan **texto, código y gráficos**. Sirven para mostrar y explicar resultados. **Llaman** al motor de `src/` y leen lo que dejaron los scripts.
- **Regla:** si el código se va a reutilizar, va en `src/`. Así todos los modelos usan el mismo preprocesamiento sin copiarlo, y si hay que corregirlo se hace en un solo lugar.

### Tabla de archivos

| Tema | Código | Notebook o resultado |
|---|---|---|
| Cargar los datos | [src/data.py](src/data.py) | [01_exploracion](notebooks/01_exploracion.ipynb) |
| Limpiar las curvas | [src/preprocessing.py](src/preprocessing.py) | [02_preprocesamiento](notebooks/02_preprocesamiento.ipynb) |
| Las dos versiones de los datos (original y limpia) | [src/pipelines.py](src/pipelines.py) | — |
| Medir qué tan bueno es un modelo | [src/evaluation.py](src/evaluation.py) | [03_evaluacion](notebooks/03_evaluacion.ipynb) |
| Calcular los números que resumen cada curva | [src/features.py](src/features.py), [scripts/compute_features.py](scripts/compute_features.py) | [04_features](notebooks/04_features.ipynb), `results/features_*.csv` |
| Random Forest, XGBoost y modelos del ramo | [src/models_classic.py](src/models_classic.py) | [05_baseline](notebooks/05_baseline.ipynb), [09_modelos_ramo](notebooks/09_modelos_ramo.ipynb) |
| Red neuronal CNN 1D | [src/models_cnn.py](src/models_cnn.py) | [06_cnn](notebooks/06_cnn.ipynb) |
| Probar una decisión a la vez (ablación) | [scripts/run_ablation.py](scripts/run_ablation.py) | [07_ablacion](notebooks/07_ablacion.ipynb), `results/07_ablacion_limpio/` |
| Ver en qué se fija cada modelo | [src/interpretability.py](src/interpretability.py) | [08_interpretabilidad](notebooks/08_interpretabilidad.ipynb) |
| Vista plegada y red simple | [src/folding.py](src/folding.py), [src/models_mlp.py](src/models_mlp.py) | [10_vista_plegada](notebooks/10_vista_plegada.ipynb) |
| Buscar fugas en los datos | [scripts/check_leaks.py](scripts/check_leaks.py) | `results/07_fugas.csv` |
| CNN que no depende de la grilla | [scripts/check_grid_invariance.py](scripts/check_grid_invariance.py) | `results/07_invariancia/` |
| Pruebas estadísticas del limpio | [scripts/contrast_limpio.py](scripts/contrast_limpio.py) | `results/07_comparacion_limpio.csv`, `results/07_contrastes_limpio.csv` |
| Evaluación única en el test | [scripts/evaluate_test.py](scripts/evaluate_test.py) | `results/12_test_limpio/` |
| Mejoras de los datos limpios y modelo final | — | [11_mejoras_limpio](notebooks/11_mejoras_limpio.ipynb) |
| Ver en qué se fija el modelo final | [scripts/interpret_cnn.py](scripts/interpret_cnn.py) | [12_interpretabilidad_limpio](notebooks/12_interpretabilidad_limpio.ipynb), `results/12_interpretabilidad/` |
| Informe final | — | [report/final/informe_final.pdf](report/final/informe_final.pdf) |

**Ojo:** los notebooks 08 a 10 muestran los datos **originales** (con la fuga) y se conservan para documentarla. Los datos limpios están en el 07 (que muestra las dos versiones lado a lado), el 11 y el 12.

---

## 5. El trabajo, paso a paso

Los pasos 1 a 8 son de octubre (informe de avance). Los pasos 9 a 14 son de noviembre. Los pasos 15 a 22 son de diciembre, después de descubrir la segunda fuga.

### Paso 1 · Preparar el repositorio (Git y GitHub)

[[#^git|Git]] es un programa que guarda el historial de todo lo que se hace, y [[#^github|GitHub]] es la página donde ese historial se sube y se comparte. La carpeta del proyecto junto con su historial se llama [[#^repositorio|repositorio]].

- Se creó la estructura de carpetas de la sección 4 y el [README.md](README.md).
- Se creó el archivo [.gitignore](.gitignore), que le dice a Git qué **no** subir (los CSV de datos, el entorno virtual y archivos temporales).
- Todo está en https://github.com/n0eli4/inf396-exoplanetas. Cada paso terminado es un [[#^commit|commit]] que se sube con un [[#^push|push]].

### Paso 2 · Preparar el entorno de Python

Un [[#^entorno-virtual|entorno virtual]] es una carpeta (`.venv`) con una copia aislada de Python y solo las librerías de este proyecto. Las librerías están en [requirements.txt](requirements.txt), **con la versión exacta** con que se calcularon los resultados, porque con otras versiones los números cambian un poco:
- `numpy`, `pandas`, `scipy`: manejar números y tablas.
- `scikit-learn`: modelos clásicos y métricas. `xgboost`: el modelo XGBoost.
- `astropy`: contiene el algoritmo BLS (paso 6).
- `torch` (PyTorch): la red neuronal.
- `matplotlib`, `jupyter`: gráficos y notebooks.

### Paso 3 · Cargar y explorar los datos

Código: [src/data.py](src/data.py). Notebook: [01_exploracion](notebooks/01_exploracion.ipynb).

1. **Desbalance fuerte:** 0,73% de las estrellas tiene planeta ([gráfico](results/01_desbalance.png)).
2. **No faltan datos** (no hay celdas vacías).
3. **Las escalas son muy distintas entre estrellas.** La [[#^desviacion-estandar|desviación estándar]] de la curva va de 1,7 a más de 1.000.000 ([gráfico](results/01_escalas.png)): es como comparar una persona que mide 1,7 m con otra que mide 1.000 km. Hay que ponerlas en una misma escala.
4. **Las curvas crudas no dejan ver los tránsitos:** tienen subidas y bajadas lentas que tapan las pequeñas caídas ([gráfico](results/01_curvas_ejemplo.png)).

### Paso 4 · Preprocesamiento (limpiar las curvas)

Código: [src/preprocessing.py](src/preprocessing.py). Notebook: [02_preprocesamiento](notebooks/02_preprocesamiento.ipynb). Son tres cosas en orden:

1. **Quitar la tendencia (*detrending*).** Estimamos la subida y bajada lenta de la estrella y se la restamos. Para estimarla usamos un [[#^filtro-mediana|filtro de mediana]]: en cada instante miramos una [[#^ventana|ventana]] de 101 mediciones vecinas (unas 50 horas) y tomamos su [[#^mediana|mediana]].
   - Ventana muy **chica** → el filtro "sigue" a la caída del tránsito y la borra.
   - Ventana muy **grande** → no alcanza a seguir la tendencia.
   - Probamos 25, 101, 301 y 701 ([gráfico](results/02_ventanas.png)) y elegimos 101.
2. **Recortar picos hacia arriba.** Un tránsito solo **baja** el brillo, nunca lo sube. Los picos grandes hacia arriba son ruido, y los recortamos a 4 [[#^sigma|sigmas]]. Las caídas no se tocan.
3. **Normalizar.** A cada curva le restamos su mediana y la dividimos por su dispersión (medida con el [[#^mad|MAD]], que resiste valores extremos). Así todas quedan en la misma escala:
   $$z_i = \frac{x_i - \text{mediana}(x)}{1{,}4826 \cdot \text{MAD}(x)}$$
   En palabras: $z_i$ dice **a cuántas desviaciones de lo normal** está el punto $i$. Un $z = -3$ es una caída de 3 desviaciones. El 1,4826 es solo un factor de ajuste que hace que el MAD valga lo mismo que la [[#^desviacion-estandar|desviación estándar]] cuando los datos tienen la forma de campana de la distribución normal.

En los datos limpios (paso 16) los mismos tres pasos se aplican sobre puntos cada 6 horas, así que la ventana pasa a ser de 9 puntos (unas 54 horas, casi lo mismo que antes).

**Un error que encontramos y corregimos.** En 4 estrellas sin planeta, más de la mitad de los puntos quedaban exactamente en 0 tras quitar la tendencia. Su MAD era 0, y dividir por casi cero hacía explotar los números (hasta −1,3 × 10¹⁶). En esos casos usamos la desviación estándar común.

### Paso 5 · Cómo medir qué tan bueno es un modelo

**Este paso es lo que hace seria la comparación.** Código: [src/evaluation.py](src/evaluation.py). Notebook: [03_evaluacion](notebooks/03_evaluacion.ipynb).

1. **Separar entrenamiento y prueba.** Un modelo se evalúa con estrellas que **no vio** al entrenar; si no, estaría "recitando de memoria".
2. **El test oficial tiene solo 5 planetas:** si un modelo acierta uno más o uno menos, el resultado cambia un 20%. Por eso **el test solo confirma al final; nunca se usa para decidir**.
3. **[[#^validacion-cruzada|Validación cruzada]].** Partimos el entrenamiento en 5 partes ([[#^fold|folds]]). Entrenamos con 4 y evaluamos con la 5ª, rotando. Se repite 5 veces con particiones distintas: **5 × 5 = 25 evaluaciones** por modelo. Todos los modelos usan **exactamente la misma partición**, para poder compararlos fold a fold.
4. **Las métricas** (aquí está por qué no usamos accuracy):
   - [[#^recall|Recall]]: de los planetas reales, ¿cuántos detecté? $\;R = \frac{VP}{VP + FN}$
   - [[#^precision|Precisión]]: de las estrellas que marqué como "planeta", ¿cuántas lo eran? $\;P = \frac{VP}{VP + FP}$
   - Aquí VP son los planetas detectados (verdaderos positivos), FP las falsas alarmas y FN los planetas que se escaparon.
   - [[#^f1|F1]]: un resumen de los dos anteriores, $F1 = \frac{2 \cdot P \cdot R}{P + R}$. Solo es alto si los dos lo son.
   - **[[#^pr-auc|PR-AUC]]: nuestra métrica principal.** Mide qué tan bien el modelo **ordena** a los planetas por encima de las demás estrellas, sin depender del [[#^umbral|umbral]]. Se ordenan las estrellas de la más a la menos sospechosa y se baja el umbral de a una:
     $$\text{PR-AUC} = \sum_k (R_k - R_{k-1}) \, P_k$$
     En palabras: cada vez que aparece un planeta nuevo en la lista (el recall sube), se anota la precisión en ese punto, y se promedian. **Adivinar al azar da 0,007**, que es justo la proporción de planetas (37 de 5.087); el máximo es 1.
5. **Incertidumbre.** En el test calculamos un [[#^intervalo-confianza|intervalo de confianza]] con [[#^bootstrap|bootstrap]]: un rango donde probablemente está el valor verdadero. Un intervalo ancho dice "este resultado es incierto".

### Paso 6 · Resumir cada curva en números (features físicas)

Una [[#^feature|feature]] es un número que describe algo de la estrella. En vez de darle al modelo los 3.197 valores de brillo, le damos **18 números**. Es como describir a una persona con "estatura, edad y peso" en vez de entregar su foto píxel por píxel. Código: [src/features.py](src/features.py) y [scripts/compute_features.py](scripts/compute_features.py). Notebook: [04_features](notebooks/04_features.ipynb).

1. **Estadísticos (8):** la caída más profunda, los [[#^percentil|percentiles]] bajos, la [[#^asimetria|asimetría]], la [[#^curtosis|curtosis]] y cuántos puntos caen muy por debajo de lo normal. Las dos más intuitivas:
   - Asimetría: $\gamma_1 = \frac{\text{promedio}[(z - \mu)^3]}{\sigma^3}$, con $\mu$ el promedio y $\sigma$ la desviación estándar. Al elevar al cubo, los puntos muy bajos pesan muchísimo, así que la cola de puntos bajos que deja un tránsito la vuelve **negativa**.
   - $N_{-3}$: cuántos puntos tienen $z < -3$, o sea, cuántos están a más de 3 desviaciones bajo lo normal.
2. **[[#^fft|FFT]] (4):** toda curva se puede escribir como una suma de ondas, $z(t) = \sum_f A_f \cos(2\pi f t + \varphi_f)$, donde $A_f$ dice cuánto pesa la onda de [[#^frecuencia|frecuencia]] $f$. Guardamos la frecuencia más fuerte, cuánto destaca sobre las demás y cuánta energía hay en ritmos lentos y rápidos. Sirve para reconocer estrellas que oscilan. Un tránsito es una caída angosta, no una onda, así que su pico queda difuso: ayuda poco.
3. **[[#^bls|BLS]] (6), la más importante.** Busca una "caja": un tramo donde el brillo baja de golpe una profundidad $\delta$, se queda abajo un rato $d$ y vuelve a subir, **repetido cada $P$ días**. Para cada período mide qué tan clara es la caída con el [[#^snr|SNR]]:
   $$\text{SNR} = \frac{\delta}{\text{error de } \delta}$$
   donde $\delta$ es el brillo medio fuera de la caja menos el de dentro. El error baja cuantos más puntos caen dentro de la caja, así que una caída que se repite muchas veces da un SNR alto. El BLS prueba miles de períodos y se queda con el de mayor SNR. Si el período es correcto, al [[#^plegado|plegar]] la curva (cortarla en trozos del largo del período y apilarlos) las caídas quedan una sobre otra. Devuelve el período, la duración, la profundidad, el SNR, cuánto destaca ese SNR sobre el de los demás períodos y cuántos tránsitos caben en la curva.

Más adelante (paso 17) se agregan 5 features de la búsqueda del período, y el total sube a **23**.

**Advertencia:** en la estrella 28 (con planeta), el BLS se apoya **en una sola caída**. El BLS ayuda mucho, pero no siempre encuentra la repetición. Esto resultó ser el problema central (pasos 12 y 17).

### Paso 7 · Modelos clásicos: Random Forest y XGBoost

Código: [src/models_classic.py](src/models_classic.py). Notebook: [05_baseline](notebooks/05_baseline.ipynb).

- Un [[#^arbol|árbol de decisión]] es una cadena de preguntas de sí/no sobre las features que termina en una predicción.
- [[#^random-forest|Random Forest]]: cientos de árboles que **votan**.
- [[#^xgboost|XGBoost]]: árboles en secuencia, donde cada uno corrige los errores de los anteriores.
- Para el desbalance usamos [[#^ponderacion|ponderación de clases]]: equivocarse con una estrella con planeta "cuesta" unas 136 veces más.

Con los datos originales, el BLS aportaba casi todo: estadísticos ≈ 0,04, FFT ≈ 0,14, BLS ≈ 0,33 y todas juntas ≈ 0,39 de PR-AUC. En los datos limpios (paso 16): estadísticos 0,04, FFT 0,03, BLS 0,16 y todas juntas 0,16. **El 0,14 de la FFT era la fuga**: sin ella, la FFT no aporta nada.

### Paso 8 · La red neuronal convolucional (CNN 1D)

Código: [src/models_cnn.py](src/models_cnn.py). Notebook: [06_cnn](notebooks/06_cnn.ipynb).

Una [[#^red-neuronal|red neuronal]] es una cadena de operaciones simples con parámetros (pesos) que se ajustan al entrenar. Una [[#^cnn|CNN]] de una dimensión **desliza filtros** a lo largo de la curva: cada filtro aprende un patrón, por ejemplo "una caída brusca y breve". **Aquí no calculamos nosotros las features; la red mira la curva y aprende sola.**

- Tres bloques de [[#^convolucion|convolución]] → [[#^batchnorm|BatchNorm]] → [[#^relu|ReLU]] → [[#^pooling|max pooling]], y al final un [[#^global-max-pooling|global max pooling]], que pregunta "¿algún filtro encontró su patrón en *cualquier* parte de la curva?".
- Se entrena con [[#^perdida|pérdida]] ponderada, el [[#^optimizador|optimizador]] Adam y un número fijo de [[#^epoca|épocas]].

Con los datos originales la CNN daba 0,27: menos que el RF, pero era la que más planetas detectaba.

### Paso 9 · Mejoras a la CNN (17 de noviembre)

- [[#^augmentation|Data augmentation]]: durante el entrenamiento, a cada curva se le aplica un desplazamiento circular, una inversión temporal o ruido, para que la red vea más variedad.
- Otras opciones: peso de clase más suave, tasa de aprendizaje decreciente.
- **Elegir el umbral en la validación cruzada.** Con el umbral 0,5 el RF detectaba solo 9% de los planetas. Ahora el umbral se elige con las predicciones de la CV y se aplica tal cual al test.

**Algo raro:** la augmentation **empeoraba** la CNN (0,27 → 0,08). Eso no debería pasar, y terminó revelando la segunda fuga (paso 16).

### Paso 10 y 11 · Ablación: probar una decisión a la vez

Una [[#^ablacion|ablación]] cambia **una sola decisión** respecto de la base y mide el efecto, siempre con la misma partición. Código: [scripts/run_ablation.py](scripts/run_ablation.py). Resultados del limpio en `results/07_ablacion_limpio/`.

Lo que se probó: quitar la tendencia o no, ventana 301, quitar el recorte, quitar la ponderación, suponer otra cadencia (15 o 60 minutos), limitar los períodos a 15 días.

**Lo que más pesa es quitar la tendencia:** sin ella, XGBoost cae de 0,18 a 0,08 en los datos limpios (en los originales caía aún más). El supuesto de cadencia también importa. La ponderación de clases casi no cambia nada en los árboles.

### Paso 12 · Interpretabilidad y la primera fuga

Código: [src/interpretability.py](src/interpretability.py). Notebook: [08_interpretabilidad](notebooks/08_interpretabilidad.ipynb).

- **[[#^interpretabilidad|Grad-CAM]]:** marca en qué parte de la curva se fijó la CNN. Resultado: **no se concentraba en los tránsitos** del BLS.
- **Análisis de errores del RF:** los planetas que se le escapan tienen ~2 tránsitos y un período largo. El BLS no encuentra su repetición. **El cuello de botella es la búsqueda del período, no el clasificador.**
- **Primera fuga:** las 5.615 estrellas sin planeta tienen la mediana del brillo crudo **exactamente en 0**, y casi todas las estrellas con planeta no. La regla "mediana ≠ 0 ⇒ planeta" supera a todos los modelos. **Nuestro preprocesamiento es inmune**, porque centra cada curva en su mediana. Pero las cifras publicadas sobre este dataset no son comparables.

### Paso 13 · Modelos del ramo y pruebas estadísticas

Notebook: [09_modelos_ramo](notebooks/09_modelos_ramo.ipynb).

- Se compararon modelos vistos en el ramo: [[#^logistica|regresión logística]] (con [[#^regularizacion|lasso y ridge]]), [[#^lda|LDA]], [[#^knn|KNN]] y [[#^svm|SVM]]. **Un KNN simple empata con el Random Forest**: lo valioso son las features físicas, no el clasificador.
- **Pruebas de hipótesis** para comparar modelos con un [[#^p-valor|p-valor]] en vez de "a ojo":
  - [[#^t-test-corregido|t-test corregido]]: conservador, tiene en cuenta que los folds comparten datos. Primero se calcula, en cada fold $k$, la [[#^diferencia-pareada|diferencia pareada]] $\Delta_k = \text{PR-AUC}_{A,k} - \text{PR-AUC}_{B,k}$ entre los dos modelos. Como los dos usaron el mismo fold, lo fácil o difícil que sea ese fold se cancela en la resta. Después:
    $$t = \frac{\text{promedio de } \Delta}{s \cdot \sqrt{1/25 + 1/4}}$$
    donde $s$ es la desviación estándar de las 25 diferencias. Un t-test común usaría solo $1/25$. El $1/4$ extra (datos de validación sobre datos de entrenamiento: 1/5 contra 4/5) corrige que los 25 folds **no son independientes**, porque comparten datos de entrenamiento. Con él, el error crece unas 2,7 veces y el [[#^p-valor|p-valor]] deja de ser demasiado optimista.
  - [[#^wilcoxon|Wilcoxon]]: más optimista.
  - [[#^holm|Holm]]: corrige por haber hecho muchas comparaciones a la vez.
- **Resultado:** con la prueba conservadora, **ninguna diferencia es significativa**. Con 37 planetas, el experimento no tiene fuerza para confirmar diferencias moderadas.

### Paso 14 · Vista plegada (resultado negativo)

Notebook: [10_vista_plegada](notebooks/10_vista_plegada.ipynb). Se plegó cada curva en el período del BLS (todas las caídas apiladas) y se usó como entrada de un RF y de una [[#^feedforward|red feedforward]]. **Fue peor** que las 18 features: si el BLS se equivoca de período, la vista plegada también, y con cientos de entradas y solo 37 planetas el modelo cae en [[#^sobreajuste|sobreajuste]]. Se reporta igual, porque los resultados negativos también son resultados.

### Paso 15 · Más intentos de mejora (2 de diciembre)

- **Features de consistencia (7):** ¿las caídas pares e impares tienen la misma profundidad? ¿hay un segundo eclipse? ¿todo depende de una sola caída? Sirven para descartar estrellas dobles. **No aportaron.**
- **Grilla de períodos más fina:** casi nada.
- **Arquitecturas de CNN** (más profunda, filtros más anchos) y una **CNN híbrida**, que recibe la curva y además las features.
- **Ajuste de [[#^hiperparametro|hiperparámetros]]** con [[#^validacion-anidada|validación anidada]]: **empeoró**. Con ~10 planetas por fold interno, elegir hiperparámetros es elegir ruido. Se descartó.

### Paso 16 · La segunda fuga y los datos limpios (2 de diciembre)

**El descubrimiento.** ¿Por qué la augmentation empeoraba la CNN (paso 9)? Probamos correr la curva de validación **un solo punto**: la CNN caía al azar. Una red que detecta tránsitos no debería cambiar por eso.

**La causa:** las estrellas con planeta (las que vienen de otras campañas) están armadas en **bloques de 12 puntos (6 horas)**. Entre bloques hay un salto, y el primer valor de cada bloque es una copia del anterior. Además, los bloques empiezan siempre en la misma posición (36 de 37 planetas de entrenamiento y 5 de 5 del test). Las estrellas sin planeta no tienen ese patrón. La CNN aprendió a reconocer **el patrón de los bloques, no los planetas**. El RF también lo aprovechaba un poco, por la FFT.

**Cuánto delataba:** contar los valores repetidos, por sí solo, separaba las clases casi perfecto (0,96 en entrenamiento y 1,0 en test).

**La corrección (datos "limpios"):** **[[#^promedio-bloques|promediar cada bloque]] de 12 puntos**, alineado con los bloques del artefacto, **igual para todas las estrellas**:
$$y_j = \frac{1}{12} \sum_{m=0}^{11} x_{8 + 12j + m}, \qquad j = 0, \dots, 264$$
En palabras: el punto nuevo $y_j$ es el promedio de las 12 mediciones del bloque $j$. Se parte en la medición 8 porque ahí empiezan los bloques del artefacto. Quedan 265 puntos por curva, uno cada 6 horas. Código: [src/pipelines.py](src/pipelines.py) y `bin_blocks` en [src/preprocessing.py](src/preprocessing.py).

**Por qué funciona (tres razones):**
1. **La copia se diluye.** El valor repetido pasa a ser 1 de los 12 términos de un promedio, así que dos puntos seguidos ya nunca son iguales.
2. **Ninguna posición es especial.** Antes los saltos caían siempre en las mismas posiciones (las que dejan resto 8 al dividir por 12). Ahora cada par de puntos seguidos cruza una unión entre bloques, así que todos son iguales.
3. **El pico de 4 ciclos por día desaparece.** Con un punto cada $\Delta t = 6$ horas, la frecuencia más alta que se puede ver es $\frac{1}{2\Delta t} = 2$ ciclos por día (el límite de [[#^nyquist|Nyquist]]). El pico de la FFT en 4 ciclos por día, que delataba a 8 planetas, ya no puede aparecer.

**Verificación:** todos los detectores de fuga vuelven al azar. El de valores repetidos baja de 0,96 a 0,007, y el de posición, de 1,0 a 0,01 ([scripts/check_leaks.py](scripts/check_leaks.py), `results/07_fugas.csv`). Antes se probó solo reemplazar los valores repetidos, y **no bastó**: el detector de posición siguió en 0,97, por los saltos.

**El costo es menos resolución.** Un tránsito que dura $D$ horas, con $D < 6$, queda como mucho con una profundidad $\delta \cdot D/6$ dentro del promedio: uno de 1 hora se ve 6 veces menos profundo.

**Consecuencia: todos los números bajan a menos de la mitad.** El 0,39 del informe de avance estaba inflado. Rehicimos todo sobre los datos limpios; los originales se conservan para mostrar cuánto inflaba la fuga.

### Paso 17 · Búsqueda del período y CNN invariante (2 de diciembre)

**Búsqueda del período con repetición exigida.** Como el problema era que el BLS elegía períodos largos apoyados en 2 caídas, agregamos 5 features: el mejor período **que se repita al menos 3 o 4 veces** en la curva, y qué tan destacado es frente a su mejor rival. **El RF sube de 0,161 a 0,217.**

**CNN que no depende de la grilla.** En los datos limpios, la CNN sin augmentation daba 0,349, un número sospechosamente alto. Al correr la curva un bloque bajaba a 0,12. Era otro artefacto: dependía de cómo calzaba la curva con la "grilla" interna de la red (el [[#^pooling|pooling]]). **No se puede elegir "la alineación que mejor resulta"**, porque eso sería elegir el artefacto. La solución fue hacer la red **invariante**:
- **Suavizar antes de reducir** ([[#^blurpool|BlurPool]]): correr la curva cambia la salida de forma gradual, no de golpe.
- **Promediar la predicción sobre los 8 desplazamientos posibles** ([[#^tta|TTA]]): así el resultado no depende de la alineación, por construcción.

La **CNN final** es híbrida e invariante: recibe la curva y las 23 features, con augmentation.

### Paso 18 · CNN final, ensamble y test (3 de diciembre)

1. **CV 5×5 de la CNN final: 0,238.** En los 5 primeros folds parecía muy superior al RF, pero en los 25 folds la ventaja se reduce a +0,02 y no es significativa.
2. **[[#^ensamble|Ensamble]] CNN + RF: 0,259, el más alto.** Cada modelo ordena las estrellas de la más a la menos sospechosa ([[#^ranking|ranking]]), y se promedia la posición de cada estrella en los dos rankings. No aprende nada nuevo: combina dos formas distintas de mirar la misma estrella. Gana al RF en 20 de 25 folds.
3. **Se eligió el ensamble como modelo principal ANTES de mirar el test.**
4. **Evaluación única en el test** ([scripts/evaluate_test.py](scripts/evaluate_test.py), `results/12_test_limpio/`): ver la sección 6.

### Revisión final del repositorio (3 de diciembre)

Se revisó todo el código buscando errores de método. **No hay errores que cambien los resultados.** Hallazgos:
- **[[#^sesgo-seleccion|Sesgo de selección]]:** la CNN final se eligió mirando los 5 primeros folds. En los otros 20 folds, la CNN y el RF **empatan** (0,235 y 0,232); el ensamble sigue arriba (0,273). Esto respalda haber elegido el ensamble.
- **Sesgo por campaña:** un modelo que mira solo la parte de arriba de la curva (donde no hay tránsitos) queda casi en el azar (0,030 en CV y 0,010 en test). No queda una fuga relevante.
- Se arregló la interpretabilidad para que funcione con la CNN híbrida y se fijaron las versiones de las librerías.

### Paso 19 · Interpretabilidad con el modelo final (3 de diciembre)

Código: [scripts/interpret_cnn.py](scripts/interpret_cnn.py). Notebook: [12_interpretabilidad_limpio](notebooks/12_interpretabilidad_limpio.ipynb).

- **[[#^permutacion|Importancia por permutación]] en la CNN híbrida:** si se desordenan las 23 features, su PR-AUC cae de 0,250 a 0,047 (casi el azar); si se desordena la curva, cae a 0,151. La red se apoya **sobre todo en las features**, pero la curva aporta algo distinto: gracias a ella encuentra un planeta de la prueba que el RF deja en el puesto 63. **Por eso el ensamble mejora al RF.**
- **En el RF**, lo que más importa son dos features del BLS (`blsm_second_ratio` y `bls_power_ratio`). La que era la primera en los datos originales (la frecuencia del pico de la FFT) ahora no importa nada: **confirma que su importancia venía de la fuga**.
- **[[#^interpretabilidad|Grad-CAM]]:** igual que antes, la red no se concentra en los tránsitos.
- **Errores:** fuera de fold, el ensamble detecta 10 de 37 planetas. Los que se escapan tienen features iguales a las de una estrella sin planeta: el BLS no encuentra su período. **El cuello de botella sigue siendo la búsqueda del período.**
- **El planeta de la prueba que nadie encuentra:** tiene caídas de solo 1 o 2 mediciones (menos de 1 hora). El promedio de 6 horas las diluye unas 12 veces. **Es un costo de la corrección de la fuga**, y se reporta como limitación.

### Paso 20 · Notebooks y figuras de los datos limpios (3 de diciembre)

- [07_ablacion](notebooks/07_ablacion.ipynb) muestra ahora **las dos ablaciones lado a lado** (original y limpia) y una tabla de qué conclusiones sobreviven a la fuga. Sobreviven: quitar la tendencia es la decisión que más pesa, el peso de clase casi no importa y la cadencia sí importa (ahora 30 minutos es la mejor). No sobreviven las conclusiones sobre la CNN original, que aprovechaba la fuga.
- [11_mejoras_limpio](notebooks/11_mejoras_limpio.ipynb) (nuevo) cuenta las mejoras, la elección de la CNN final, el ensamble, la estimación sin los folds de selección y la prueba.
- Figuras nuevas para el informe y la presentación: la fuga de los bloques (`results/12_fuga_bloques.png`), la ablación limpia, la invariancia a la grilla y la comparación final.
- **La vista plegada (paso 14) no se repitió** en los datos limpios: depende del período del BLS, que es justo lo que falla, y ya empeoraba en los datos originales. Se justifica en el notebook 10 y en el informe.

### Paso 21 · Informe final (3 de diciembre)

[report/final/informe_final.pdf](report/final/informe_final.pdf), 17 páginas, reescrito sobre los datos limpios: las dos fugas, la invariancia, todos los resultados con los originales como contraste, el sesgo de selección, la prueba única, la interpretabilidad y el planeta perdido. Incluye una tabla **"Por qué cambian los números"** respecto del informe de avance, porque la rúbrica descuenta 20 puntos si el informe final no es consistente con el de avance.

### Paso 22 · README (3 de diciembre)

El [README.md](README.md) quedó al día: las dos fugas, las dos versiones de los datos, los comandos para reproducir todo con los datos limpios y la tabla de resultados.

### La presentación (4 de diciembre, en curso)

Está hecha en Claude Slides (https://claude.ai/artifact/J5K5dL6UCXsh5JCfkA1qFD): **24 diapositivas** más 4 de respaldo para las preguntas. Usa títulos técnicos con definiciones y analogías, y las fórmulas de este documento, pocas y explicadas en palabras. El guion, con lo que se dice en cada diapositiva, cuánto dura y quién la presenta (Noelia de la 1 a la 12, Matías de la 13 a la 24), está en Claude Docs (https://claude.ai/artifact/VZDy88Kyit2mGQBXmDgdqi). Hoy dura unos 16 minutos, así que al ensayar hay que recortar cerca de un minuto.

---

## 6. Resultados explicados

### 6.1 Validación cruzada: datos originales contra limpios

PR-AUC en validación cruzada 5 × 5 (el azar da 0,007). La columna "original" tiene la fuga; **la que vale es la limpia**.

| Modelo | Original (con fuga) | **Limpio** |
|---|---|---|
| **Ensamble CNN final + RF (principal)** | — | **0,259** |
| CNN final (híbrida e invariante) | — | 0,238 |
| RF + búsqueda del período (23 features) | — | 0,217 |
| XGBoost + búsqueda del período (23) | — | 0,185 |
| XGBoost (18 features) | 0,377 | 0,181 |
| KNN | 0,378 | 0,170 |
| Random Forest (18 features) | 0,394 | 0,161 |
| LDA | 0,196 | 0,144 |
| Regresión logística L2 | 0,287 | 0,104 |
| SVM | 0,140 | 0,052 |

### 6.2 El test (evaluación única, 5 planetas entre 570 estrellas)

| Modelo | PR-AUC [intervalo 95%] | Planetas detectados | Precisión | Puesto de los 5 planetas |
|---|---|---|---|---|
| **Ensamble (principal)** | **0,386 [0,06; 0,83]** | 2 de 5 | 0,40 | 1, 3, 22, 38, 211 |
| CNN final | 0,565 [0,14; 1,0] | 3 de 5 | 0,50 | 1, 2, 4, 76, 239 |
| XGBoost | 0,435 [0,04; 0,82] | 2 de 5 | 0,29 | 1, 2, 47, 48, 167 |
| Random Forest | 0,370 [0,04; 0,83] | 2 de 5 | 0,50 | 1, 3, 30, 63, 231 |

**Cómo leerlo:** con 5 planetas, los intervalos van de casi 0 a casi 1 en todos. **El test no permite decir qué modelo es mejor.** Que la CNN haya salido más alta no justifica cambiar la elección: sería elegir mirando el test. Todos encuentran 2 planetas en los 3 primeros puestos (los de señal fuerte), y hay un planeta que **ningún** modelo ve.

### 6.3 Las conclusiones firmes
1. Todos los modelos reales superan holgadamente al azar (el principal, unas 37 veces).
2. **El dataset tiene dos fugas.** Sin corregirlas, los resultados se inflan a más del doble.
3. Las features del BLS aportan casi todo. Sin la fuga, los estadísticos genéricos y la FFT quedan apenas sobre el azar (0,04 y 0,03).
4. **El cuello de botella es encontrar el período**, no el clasificador: exigir que el tránsito se repita es lo que más mejoró.
5. La accuracy no sirve en este problema.

### 6.4 Lo que NO podemos afirmar
- Que la CNN sea mejor que el RF, ni al revés: en los folds que no se usaron para elegir, empatan.
- Que el ensamble sea "el mejor demostrado": tiene la media más alta y gana en la mayoría de los folds, pero con la prueba conservadora no es significativo.
- Qué modelo es mejor en el test: tiene solo 5 planetas.

---

## 7. ¿Son buenos los resultados?

**Lo que está bien controlado:**
- No hay fuga entre folds: la limpieza y las features se calculan estrella por estrella, y lo que se ajusta con los datos se ajusta solo dentro de cada fold.
- Las dos fugas del dataset están corregidas y verificadas con detectores.
- Todos los modelos usan la misma partición y se comparan fold a fold.
- El umbral se eligió en la CV, y **el test se tocó una sola vez**, con el modelo ya elegido.
- Reportamos todo lo probado, también lo que no funcionó.

**Posiblemente optimistas:**
- La CNN final y las features de la búsqueda del período se eligieron mirando la misma validación cruzada. Por eso conviene la estimación sin los folds de selección (la CNN baja a 0,235).
- Queda una señal mínima de "campaña" (0,030 contra 0,007 del azar), muy por debajo de los modelos.

**Posiblemente pesimistas:**
- Al promediar en bloques de 6 horas se pierde resolución: los planetas con tránsitos muy cortos o períodos muy cortos quedan casi invisibles. Es lo que le pasa al planeta de la prueba que ningún modelo encuentra (paso 19).
- No se ajustaron hiperparámetros (se probó y empeoró, por los pocos planetas).

**¿Es "alto" un PR-AUC de 0,26?** Es unas 37 veces mejor que el azar, pero lejos de un detector perfecto: se escapan unos 3 de cada 4 planetas con el umbral elegido. Con 66 días de curva, la mayoría de los planetas tiene 2 o 3 tránsitos débiles, y las estrellas dobles compiten con ellos. **El mensaje del proyecto:** con una evaluación honesta, el problema es mucho más difícil de lo que sugieren los "99% de accuracy" publicados.

---

## 8. Qué falta por hacer

El detalle con tiempos está en [pendientes.md](pendientes.md). En resumen (unas 2 horas de trabajo):

1. **Presentación:** revisar las diapositivas y el guion, confirmar el reparto entre Noelia y Matías y **ensayar**. Hay que bajar de 16 a 15 minutos como máximo (por ejemplo, saltándose la diapositiva de contenido).
2. **Informe final:** una relectura de Noelia.
3. **Opcional:** un experimento de inyección y recuperación. Se insertan tránsitos falsos, de período y profundidad conocidos, en estrellas sin planeta, y se mide cuántas veces el BLS recupera el período. Diría cuánto mejoraría el modelo si se arreglara la búsqueda del período. Hoy está como trabajo futuro en el informe.

---

## 9. Cómo ejecutar el proyecto

Necesitas tener instalado Python (3.10 o superior; los resultados se calcularon con 3.13) y Git.

```
# 1. Descargar el proyecto
git clone https://github.com/n0eli4/inf396-exoplanetas.git
cd inf396-exoplanetas

# 2. Crear el entorno virtual e instalar las librerías (una sola vez)
python -m venv .venv
.venv\Scripts\Activate.ps1          # en Windows PowerShell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Poner exoTrain.csv y exoTest.csv dentro de data/ (ver data/README.md)

# 4. Abrir los notebooks
jupyter notebook
```

**No hace falta recalcular nada:** las features, las predicciones y los resultados de los datos limpios ya están guardados en `results/`. Si se quisiera rehacer todo desde cero (horas de cómputo):

```
python scripts/compute_features.py --datos limpio --variante todas   # features limpias
python scripts/run_ablation.py --datos limpio                       # toda la ablación
python scripts/contrast_limpio.py                                    # pruebas estadísticas
```

**El test NO se vuelve a correr**: ya se usó una vez (`results/12_test_limpio/`), y el script se niega a sobrescribirlo.

**Rutina de trabajo con Git** (se trabaja desde dos computadores):
1. `git pull`: trae los cambios del otro computador.
2. Trabajas.
3. `git add <archivos>` y `git commit -m "mensaje"`: guarda tus cambios.
4. `git pull` de nuevo y `git push`: los sube.

---

## Glosario

Cada término aparece con una explicación simple, más o menos en el orden en que se necesita.

### Sobre el problema y los datos

- **Exoplaneta:** un planeta que gira alrededor de una estrella que no es el Sol. ^exoplaneta
- **Tránsito:** el momento en que un planeta pasa por delante de su estrella (visto desde el telescopio) y tapa una pequeña parte de su luz durante unas horas. ^transito
- **Período:** cada cuántos días se repite un fenómeno. Un planeta que da una vuelta cada 7 días produce un tránsito cada 7 días. ^periodo
- **Curva de luz:** el brillo de una estrella medido a lo largo del tiempo: una lista de números. ^curva-de-luz
- **Cadencia:** cada cuánto tiempo el telescopio hace una medición. Aquí suponemos 30 minutos. ^cadencia
- **Ruido:** variaciones aleatorias en las mediciones que no son la señal que buscamos. ^ruido
- **Dataset (conjunto de datos):** una tabla donde cada fila es un caso (aquí, una estrella) y cada columna una medición. ^dataset
- **Etiqueta (label):** la respuesta correcta conocida de cada fila: 0 = sin planeta, 1 = con planeta. ^etiqueta
- **Desbalance de clases:** cuando una categoría es mucho más frecuente que la otra (aquí, 99,3% contra 0,7%). ^desbalance
- **Fuga de información (data leakage):** cuando el modelo encuentra una pista que delata la respuesta pero que no tiene que ver con el problema real (aquí, rastros de cómo se armó el dataset). Hace que los resultados parezcan mucho mejores de lo que son. ^fuga

### Sobre limpiar las curvas

- **Mediana:** el valor del medio cuando se ordenan los datos. Casi no se mueve por valores extremos. ^mediana
- **Filtro de mediana:** reemplaza cada valor por la mediana de sus vecinos. Sigue la tendencia lenta e ignora las variaciones rápidas. ^filtro-mediana
- **Ventana:** el grupo de valores vecinos que se mira a la vez. ^ventana
- **Desviación estándar:** cuánto se alejan, en promedio, los datos de su promedio. ^desviacion-estandar
- **MAD (desviación absoluta mediana):** una medida de dispersión basada en medianas, que resiste valores extremos. ^mad
- **Sigma (σ):** la unidad para medir qué tan lejos está un valor de lo normal. "−5 sigmas" es una caída 5 veces más grande que la variación típica. ^sigma
- **Percentil:** el valor bajo el cual queda cierto porcentaje de los datos. ^percentil
- **Promedio en bloques:** reemplazar cada grupo de mediciones seguidas (aquí, 12) por su promedio. Es la corrección de la segunda fuga. ^promedio-bloques

### Sobre medir qué tan bueno es un modelo

- **Modelo:** un programa que aprende patrones de ejemplos para hacer predicciones. ^modelo
- **Accuracy (exactitud):** porcentaje de predicciones correctas. Engañosa con desbalance. ^accuracy
- **Métricas:** números que miden qué tan bien funciona un modelo. ^metricas
- **Recall:** de los planetas que existen, qué fracción detectó el modelo. ^recall
- **Precisión:** de las estrellas marcadas como "con planeta", qué fracción lo tenía. ^precision
- **F1:** combina recall y precisión en un solo número; es alto solo si ambos lo son. ^f1
- **Umbral:** el corte a partir del cual decimos "planeta". Bajarlo detecta más planetas, pero con más falsas alarmas. Lo elegimos con la validación cruzada, nunca con el test. ^umbral
- **PR-AUC:** resume, en todos los umbrales a la vez, qué tan bien el modelo pone a los planetas por encima de las demás estrellas. Al azar da la proporción de planetas (0,007); el máximo es 1. ^pr-auc
- **Validación cruzada:** dividir los datos en partes, entrenar con unas y evaluar con la que quedó fuera, rotando. ^validacion-cruzada
- **Fold:** cada una de las partes de la validación cruzada. ^fold
- **Validación anidada:** una validación cruzada dentro de otra. La de adentro elige los hiperparámetros; la de afuera mide el resultado sin que esa elección lo infle. ^validacion-anidada
- **Bootstrap:** sacar muchas muestras al azar con reemplazo y recalcular la métrica, para ver cuánto varía. ^bootstrap
- **Intervalo de confianza (95%):** un rango donde, con alta confianza, está el valor verdadero. Ancho = incierto. ^intervalo-confianza
- **p-valor:** qué tan probable sería ver una diferencia así de grande si en realidad los dos modelos fueran iguales. Bajo (menos de 0,05) = probablemente hay una diferencia real. ^p-valor
- **t-test corregido (Nadeau y Bengio):** prueba para comparar dos modelos fold a fold, que tiene en cuenta que los folds comparten datos de entrenamiento. Es conservadora: cuesta que algo salga significativo. ^t-test-corregido
- **Diferencia pareada:** restar el resultado de dos modelos en el mismo fold. Como los dos se evaluaron con las mismas estrellas, lo fácil o difícil que sea ese fold se cancela. ^diferencia-pareada
- **Prueba de Wilcoxon:** otra prueba para comparar fold a fold; mira en cuántos folds y por cuánto gana cada modelo. Es más optimista que la anterior. ^wilcoxon
- **Corrección de Holm:** si se hacen muchas comparaciones, alguna saldrá "significativa" por suerte. Holm ajusta los p-valores para evitarlo. ^holm
- **Sesgo de selección:** si se prueban muchas versiones y se elige la que mejor salió en la misma evaluación, su resultado queda inflado, porque en parte se eligió la que tuvo suerte. ^sesgo-seleccion

### Sobre las features

- **Feature (característica):** un número que describe algo de cada estrella, usado como entrada del modelo. ^feature
- **Asimetría:** si los valores se alejan más hacia un lado. Un tránsito produce asimetría hacia abajo. ^asimetria
- **Curtosis:** si hay más valores extremos de lo normal. ^curtosis
- **Frecuencia:** cuántas veces se repite algo por unidad de tiempo. ^frecuencia
- **FFT (transformada de Fourier):** descompone una señal en ondas y dice cuánta energía tiene cada frecuencia. ^fft
- **BLS (Box Least Squares):** algoritmo que busca en una curva una "caja" (caída de brillo repetida con regularidad), probando muchos períodos y duraciones. ^bls
- **Plegado (folding):** cortar la curva en trozos del largo de un período y apilarlos. Si el período es correcto, las caídas coinciden. ^plegado
- **SNR (relación señal-ruido):** cuántas veces más grande es la señal que el ruido. En el BLS, la profundidad de la caída dividida por su error. ^snr
- **Límite de Nyquist:** si se mide una vez cada $\Delta t$, no se pueden ver ritmos más rápidos que $1/(2\Delta t)$: hacen falta al menos dos mediciones por ciclo. Con un punto cada 6 horas, el máximo es 2 ciclos por día. ^nyquist

### Sobre los modelos

- **Árbol de decisión:** una secuencia de preguntas de sí/no sobre las features que termina en una predicción. ^arbol
- **Random Forest:** muchos árboles, cada uno entrenado con una muestra distinta, que votan. ^random-forest
- **XGBoost:** árboles entrenados en secuencia, donde cada uno corrige los errores de los anteriores. ^xgboost
- **Regresión logística:** un modelo lineal que da una probabilidad: suma las features con pesos y pasa el resultado por una curva en forma de S. ^logistica
- **Lasso y ridge (regularización):** formas de evitar que un modelo lineal se sobreajuste, castigando pesos grandes. Lasso además deja en cero las features inútiles. ^regularizacion
- **LDA (análisis discriminante lineal):** separa las clases con una línea (o plano), suponiendo que cada clase tiene forma de "nube" parecida. ^lda
- **KNN (k vecinos más cercanos):** clasifica una estrella mirando a las k estrellas más parecidas del entrenamiento. ^knn
- **SVM:** busca la frontera que separa las clases con el mayor margen posible. ^svm
- **Ponderación de clases:** hacer que los errores en la clase rara cuesten más al entrenar. ^ponderacion
- **Hiperparámetro:** una configuración del modelo que se elige antes de entrenar (por ejemplo, cuántos árboles). ^hiperparametro
- **Ablación:** experimento que mide cuánto aporta cada componente cambiándolo de a uno. ^ablacion
- **Ensamble:** combinar las predicciones de varios modelos, que suelen equivocarse en cosas distintas. ^ensamble
- **Ranking:** ordenar las estrellas de la más a la menos sospechosa. Nuestro ensamble promedia la posición de cada estrella en el ranking de cada modelo; así no importa que los modelos den probabilidades en escalas distintas. ^ranking

### Sobre la red neuronal

- **Red neuronal:** capas de operaciones simples encadenadas, con parámetros (pesos) que se ajustan al entrenar. ^red-neuronal
- **Red feedforward:** la red neuronal más simple: capas que pasan los números siempre hacia adelante, sin filtros deslizantes. ^feedforward
- **CNN (red neuronal convolucional):** red que detecta patrones locales deslizando filtros sobre los datos. "1D" = los datos son una línea (una serie de tiempo). ^cnn
- **Convolución / filtro:** una ventana pequeña con valores aprendidos que se desliza sobre la señal y mide, en cada posición, qué tanto se parece a un patrón. ^convolucion
- **ReLU:** deja pasar los números positivos y convierte los negativos en 0. ^relu
- **Max pooling:** acortar la señal quedándose con el mayor de cada grupo de valores. Al hacerlo arma una "grilla": qué valores quedan juntos depende de dónde empieza la curva. ^pooling
- **Global max pooling:** quedarse con el valor más alto de toda la señal, por cada filtro: "¿apareció este patrón en alguna parte?". ^global-max-pooling
- **BlurPool (suavizar antes de reducir):** suavizar la señal justo antes del pooling, para que correr la curva un poco cambie la salida de forma gradual y no de golpe. ^blurpool
- **TTA (promedio sobre desplazamientos):** al predecir, correr la curva de todas las formas posibles respecto de la grilla y promediar las predicciones. Así el resultado no depende de dónde empezó la curva. ^tta
- **BatchNorm:** mantiene los números en una escala estable entre capas. ^batchnorm
- **Función de pérdida:** mide cuánto se equivocó la red; el entrenamiento intenta minimizarla. ^perdida
- **Optimizador (Adam):** el algoritmo que decide cómo cambiar los pesos para reducir la pérdida. ^optimizador
- **Época:** una pasada completa de la red por todos los datos de entrenamiento. ^epoca
- **Sobreajuste:** cuando el modelo memoriza los ejemplos en vez de aprender patrones generales. ^sobreajuste
- **Data augmentation:** crear variaciones artificiales de los ejemplos (desplazar la curva, invertirla, añadir ruido) para que el modelo vea más variedad. ^augmentation
- **Interpretabilidad (saliencia, Grad-CAM):** técnicas para ver **en qué parte de la curva se fijó** la red al decidir. ^interpretabilidad
- **Importancia por permutación:** desordenar al azar una entrada (una feature, o la curva entera) entre las estrellas y ver cuánto empeora el modelo. Si empeora mucho, el modelo dependía de esa entrada. ^permutacion

### Sobre las herramientas

- **Git:** programa que guarda el historial de cambios de una carpeta. ^git
- **GitHub:** sitio web donde se sube y comparte ese historial. ^github
- **Repositorio:** la carpeta de un proyecto junto con su historial. ^repositorio
- **Commit:** una "foto" del proyecto en un momento, con un mensaje y un autor. ^commit
- **Push:** subir tus commits a GitHub. (**Pull** es lo contrario: bajar los commits del otro computador.) ^push
- **Entorno virtual:** copia aislada de Python con solo las librerías de un proyecto. ^entorno-virtual
