# Explicación del proyecto, en el orden de la presentación

Este documento explica **todo el proyecto desde cero**, sin asumir que conoces ciencia de datos. Está pensado para alguien que sabe matemáticas de primeros años de universidad (promedios, desviación estándar, funciones, algo de probabilidades) pero que no es experto en programación ni en machine learning.

**Cómo leerlo**
- **Sigue el mismo orden que la presentación**: cada sección corresponde a una diapositiva (o a un par de ellas) y lleva su número. Sirve para preparar lo que se dice en cada una y para responder preguntas.
- **El cambio de presentador está marcado** entre la diapositiva 12 y la 13: Noelia presenta las partes 1 y 2 (diapositivas 1 a 12) y Matías las partes 3, 4 y 5 (diapositivas 13 a 24).
- Cada palabra técnica aparece **como enlace** la primera vez que sale en una sección: haz clic (o pasa el mouse encima) y te lleva a su definición en el [[#Glosario|glosario]] del final. Los enlaces usan el formato de Obsidian.
- Cada vez que digo "esto se hace en tal archivo", el nombre del archivo es un enlace: haz clic para abrirlo.
- Cada fórmula de las diapositivas está aquí, **explicada letra por letra** y con un **ejemplo con números**. Si no te interesa la matemática, puedes saltártelas sin perder el hilo.
- Los conceptos base (validación cruzada, FFT, CNN, pooling) tienen una explicación **desde cero**, con ejemplos chicos que se pueden hacer a mano. Están en la diapositiva donde aparecen por primera vez, y las demás los enlazan.
- Casi todas las diapositivas terminan con **"Para decirlo"** (una versión lista para decir en voz alta) y algunas con **"Si te preguntan"** (respuestas a preguntas probables).
- Lo que no sale en la presentación va en anexos al final: cómo se llegó a esto paso a paso, un mapa de las carpetas, cómo ejecutar todo y lo que falta.

**Estado (4 de diciembre de 2026):** el cómputo, los notebooks, las figuras, el **informe final** y el **README** están terminados y subidos a GitHub. El modelo final se eligió antes de mirar la prueba y se evaluó en ella **una sola vez**. Lo único que falta es **ensayar la presentación** ([[#Anexo D. Qué falta|anexo D]]). La presentación está en Claude Slides (https://claude.ai/artifact/J5K5dL6UCXsh5JCfkA1qFD) y el guion, con lo que se dice en cada diapositiva, en Claude Docs (https://claude.ai/artifact/VZDy88Kyit2mGQBXmDgdqi). El estado al día, con tiempos, está en [pendientes.md](pendientes.md).

**Lo más importante en tres líneas:**
1. Encontramos **dos trampas (fugas) en los datos** que hacían que los modelos parecieran mucho mejores de lo que eran. La segunda inflaba nuestros propios resultados del informe de avance.
2. Rehicimos todo sobre datos "limpios". El mejor modelo honesto es una **combinación de una red neuronal y un Random Forest**, unas 35 veces mejor que adivinar al azar.
3. El problema es mucho más difícil de lo que sugieren los "99% de acierto" que circulan en internet.

---

## Índice

1. [[#Parte 1. El problema|Parte 1. El problema]] (Noelia, diapositivas 1 a 5)
2. [[#Parte 2. Solución propuesta|Parte 2. Solución propuesta]] (Noelia, diapositivas 6 a 12)
3. [[#Cambio de presentador: Noelia → Matías|Cambio de presentador]]
4. [[#Parte 3. Fugas de información|Parte 3. Fugas de información]] (Matías, diapositivas 13 a 16)
5. [[#Parte 4. Resultados|Parte 4. Resultados]] (Matías, diapositivas 17 a 19)
6. [[#Parte 5. Análisis y cierre|Parte 5. Análisis y cierre]] (Matías, diapositivas 20 a 24)
7. [[#Respaldo para preguntas|Respaldo para preguntas]] (6 diapositivas que solo se muestran si preguntan, dos de ellas con pseudocódigo)
8. [[#Anexo A. Cómo se llegó aquí, paso a paso|Anexo A. Cómo se llegó aquí, paso a paso]]
9. [[#Anexo B. Mapa del proyecto|Anexo B. Mapa del proyecto: qué hay en cada carpeta]]
10. [[#Anexo C. Cómo ejecutar el proyecto|Anexo C. Cómo ejecutar el proyecto]]
11. [[#Anexo D. Qué falta|Anexo D. Qué falta]]
12. [[#Glosario|Glosario]]

---

## Parte 1. El problema

*Presenta **Noelia** · diapositivas 1 a 5 · unos 2,7 minutos.*

### Diapositivas 1 y 2 · Portada y contenido

**En una frase:** construimos programas que, mirando cuánta luz recibe un telescopio de una estrella a lo largo del tiempo, deciden si esa estrella tiene un [[#^exoplaneta|planeta]] girando a su alrededor.

**Qué comparamos.** Hay dos enfoques para que un computador aprenda a distinguirlo:

1. **Enfoque "con pistas hechas a mano"**: nosotros calculamos números que resumen la curva (por ejemplo, "¿hay caídas que se repitan con regularidad?") y se los damos a un [[#^modelo|modelo]] sencillo (Random Forest o XGBoost).
2. **Enfoque "que aprenda solo"**: le damos al computador la curva completa y dejamos que una [[#^cnn|red neuronal convolucional (CNN)]] descubra sola qué patrones importan.

La pregunta de investigación es: **¿cuál de los dos enfoques funciona mejor, y por qué?** Además hacemos la evaluación de forma cuidadosa, porque el problema tiene varias trampas.

**Quiénes lo hacen:** Noelia Morales y Matías Lara (Ingeniería Civil Informática, UTFSM), para el ramo INF396. La propuesta original está en [report/propuesta/propuesta.pdf](report/propuesta/propuesta.pdf), el informe de avance en [report/parcial/parcial_v1.pdf](report/parcial/parcial_v1.pdf) y el informe final en [report/final/informe_final.pdf](report/final/informe_final.pdf).

**La diapositiva de contenido** anuncia las cinco partes: el problema, la solución, las dos fugas, los resultados y el análisis con las conclusiones. Es la más fácil de saltar si hay que recortar tiempo.

### Diapositiva 3 · Método de tránsito

Los planetas fuera de nuestro sistema solar (llamados [[#^exoplaneta|exoplanetas]]) son demasiado pequeños y oscuros para verlos directamente. Lo que sí se puede medir es **cuánta luz llega de la estrella**.

Si un planeta pasa justo por delante de su estrella (visto desde nuestro telescopio), tapa una pequeña parte de su luz y el brillo **baja un poquito durante unas horas**. A ese evento se le llama [[#^transito|tránsito]]. Como el planeta da vueltas, el tránsito **se repite con un ritmo regular**: por ejemplo, cada 7,6 días. Ese ritmo se llama [[#^periodo|período]].

**La analogía de la diapositiva.** Un pájaro cruza frente a un faro lejano: no vemos el pájaro, pero la luz baja un instante. Si la luz baja **cada 7 minutos, siempre igual**, deducirías que algo gira alrededor del faro. El problema es que el faro también parpadea solo y hay niebla: distinguir el "apagón regular" del "ruido" es el desafío.

El telescopio espacial Kepler midió el brillo de miles de estrellas durante meses. El resultado, para cada estrella, es una [[#^curva-de-luz|curva de luz]]: una lista de números que dice "en el momento 1 el brillo era tanto, en el momento 2 tanto, ...".

**¿Por qué es difícil?**
- **La caída es diminuta.** Un planeta tapa típicamente entre un 0,01% y un 1% de la luz. Es una variación pequeña comparada con el [[#^ruido|ruido]] del instrumento.
- **Las estrellas "parpadean" solas.** Tienen manchas, rotan, tienen erupciones. Eso también cambia su brillo y se puede confundir con un tránsito.

### Diapositiva 4 · Datos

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
1. **No traen fechas.** Solo hay una lista de 3.197 números, sin decir cuándo se midió cada uno. Como el telescopio medía **una vez cada 30 minutos** (su [[#^cadencia|cadencia]] larga), **suponemos** que las mediciones están separadas por 30 minutos exactos. Eso equivale a una curva de unos **66 días**.
2. **Muy pocos planetas.** Con solo 37 planetas para entrenar y 5 para probar, todos los números que calculamos son inestables. Si un solo planeta cambia de lado, un resultado puede variar muchísimo. Esto condiciona **todo** lo que viene.
3. **Las estrellas con planeta vienen de otro lado.** Más del 99% de las estrellas son de la misma "campaña" (un periodo en que el telescopio apuntó a una región del cielo). Para tener más planetas, los autores del dataset añadieron estrellas con planeta de **otras campañas**. Eso dejó diferencias artificiales entre "con planeta" y "sin planeta" que no tienen nada que ver con el planeta: son las dos [[#^fuga|fugas de información]] de la [[#Parte 3. Fugas de información|parte 3]].

**Lo que vimos al explorarlos** (notebook [01_exploracion](notebooks/01_exploracion.ipynb)):
- **No faltan datos** (no hay celdas vacías).
- **Las escalas son muy distintas entre estrellas.** La [[#^desviacion-estandar|desviación estándar]] de la curva va de 1,7 a más de 1.000.000 ([gráfico](results/01_escalas.png)): es como comparar una persona que mide 1,7 m con otra que mide 1.000 km. Hay que ponerlas en una misma escala.
- **Las curvas crudas no dejan ver los tránsitos:** tienen subidas y bajadas lentas que tapan las pequeñas caídas ([gráfico](results/01_curvas_ejemplo.png)).

### Diapositiva 5 · Desbalance de clases y cómo medir

**Los planetas son raros.** Solo **1 de cada 137 estrellas** (37 de 5.087) tiene planeta. Esto se llama [[#^desbalance|desbalance de clases]] ([gráfico](results/01_desbalance.png)) y tiene una consecuencia importante:

> Un programa tonto que responda **"sin planeta" a todas las estrellas** acierta el **99,3%** de las veces. Parece excelente, pero no detectó ni un solo planeta.

Por eso la [[#^accuracy|accuracy]] (porcentaje de aciertos) **no sirve** en este problema, y usamos [[#^metricas|métricas]] más adecuadas (código: [src/evaluation.py](src/evaluation.py); notebook: [03_evaluacion](notebooks/03_evaluacion.ipynb)):

- [[#^precision|Precisión]]: de las estrellas que marqué como "planeta", ¿cuántas lo eran? $\;P = \frac{VP}{VP + FP}$
- [[#^recall|Recall]]: de los planetas reales, ¿cuántos detecté? $\;R = \frac{VP}{VP + FN}$
- Aquí VP son los planetas detectados (verdaderos positivos), FP las falsas alarmas y FN los planetas que se escaparon.
- [[#^f1|F1]]: un resumen de los dos anteriores, $F1 = \frac{2 \cdot P \cdot R}{P + R}$. Solo es alto si los dos lo son.
- **[[#^pr-auc|PR-AUC]]: nuestra métrica principal.** Mide qué tan bien el modelo **ordena** a los planetas por encima de las demás estrellas, sin depender del [[#^umbral|umbral]]. Se ordenan las estrellas de la más a la menos sospechosa y se baja el umbral de a una:
  $$\text{PR-AUC} = \sum_k (R_k - R_{k-1}) \, P_k$$
  En palabras: cada vez que aparece un planeta nuevo en la lista (el recall sube), se anota la precisión en ese punto, y se promedian. **Adivinar al azar da 0,007**, que es justo la proporción de planetas (37 de 5.087); el máximo es 1. Ese 0,007 es el número contra el que se compara todo lo que viene.

**Ejemplo de PR-AUC a mano.** Diez estrellas, dos con planeta. El modelo las ordena de la más a la menos sospechosa, y los planetas quedan en los puestos **1** y **4**:

| Puesto | 1 | 2 | 3 | 4 | 5 … 10 |
|---|---|---|---|---|---|
| ¿Planeta? | **sí** | no | no | **sí** | no |

- Al llegar al puesto 1 aparece el primer planeta: llevamos 1 acierto de 1 marcado (precisión 1/1 = 1) y encontramos 1 de 2 planetas (recall 0,5).
- Al llegar al puesto 4 aparece el segundo: 2 aciertos de 4 marcados (precisión 2/4 = 0,5) y recall 1.
- PR-AUC $= (0{,}5 - 0) \times 1 + (1 - 0{,}5) \times 0{,}5 = 0{,}75$.

Si los dos planetas hubieran quedado en los puestos 1 y 2, el PR-AUC sería 1 (perfecto). Si quedaran al fondo de una lista de 5.087, sería casi 0. **Lo único que importa es el orden**: por eso el PR-AUC no depende del umbral.

**Precisión y recall con un ejemplo:** si el modelo marca 30 estrellas como "planeta" y 10 lo son de verdad, la precisión es 10/30 = 0,33. Si hay 37 planetas en total y encontró esos 10, el recall es 10/37 = 0,27. Son justo los números del modelo final (diapositiva 17).

Muchos trabajos publicados sobre este mismo conjunto de datos reportan "99% de accuracy". Esa cifra es engañosa por el desbalance, y también por las fugas de la parte 3.

---

## Parte 2. Solución propuesta

*Presenta **Noelia** · diapositivas 6 a 12 · unos 5,2 minutos.*

### Diapositiva 6 · Pipeline

El camino completo de una estrella, de izquierda a derecha en el dibujo de la diapositiva:

1. **Curva cruda** (3.197 mediciones).
2. **Promedio en bloques** de 6 horas (265 puntos). Corrige la segunda fuga; se explica en la [[#Diapositiva 15 · Fuga 2: cómo la corregimos|diapositiva 15]].
3. **Preprocesamiento**: quitar la tendencia, recortar picos y normalizar (diapositiva 7).
4. Dos ramas en paralelo:
   - **Rama A:** 23 [[#^feature|features]] físicas y un [[#^random-forest|Random Forest]] (diapositivas 8 a 10).
   - **Rama B:** una [[#^cnn|CNN]] de una dimensión que mira la curva y aprende sola (diapositiva 11).
5. **[[#^ensamble|Ensamble]]**: se combinan las dos ramas.
6. **Evaluación**: validación cruzada y una única evaluación en la prueba (diapositiva 12).

En el código, cada paso es una función reutilizable en `src/`; los notebooks y los scripts solo la llaman ([[#Anexo B. Mapa del proyecto|anexo B]]).

### Diapositiva 7 · Preprocesamiento

Código: [src/preprocessing.py](src/preprocessing.py). Notebook: [02_preprocesamiento](notebooks/02_preprocesamiento.ipynb). Son tres cosas en orden:

1. **Quitar la tendencia (*detrending*).** Estimamos la subida y bajada lenta de la estrella (manchas, rotación) y se la restamos, para que solo queden las caídas cortas. Para estimarla usamos un [[#^filtro-mediana|filtro de mediana]]: en cada instante miramos una [[#^ventana|ventana]] de vecinos que cubre unos 2 días y tomamos su [[#^mediana|mediana]].
   - Ventana muy **chica** → el filtro "sigue" a la caída del tránsito y la borra.
   - Ventana muy **grande** → no alcanza a seguir la tendencia.
   - En los datos originales probamos 25, 101, 301 y 701 mediciones ([gráfico](results/02_ventanas.png)) y elegimos 101 (unas 50 horas). En los datos limpios, con un punto cada 6 horas, la ventana es de 9 puntos (unas 54 horas, casi lo mismo).
2. **Recortar picos hacia arriba.** Un tránsito solo **baja** el brillo, nunca lo sube. Los picos grandes hacia arriba son ruido, y los recortamos a 4 [[#^sigma|sigmas]]. Las caídas no se tocan.
3. **Normalizar.** A cada curva le restamos su mediana y la dividimos por su dispersión (medida con el [[#^mad|MAD]], que resiste valores extremos). Así todas quedan en la misma escala:
   $$z_i = \frac{x_i - \text{mediana}(x)}{1{,}4826 \cdot \text{MAD}(x)}$$
   En palabras: $z_i$ dice **a cuántas desviaciones de lo normal** está el punto $i$. Un $z = -3$ es una caída de 3 desviaciones. El 1,4826 es solo un factor de ajuste que hace que el MAD valga lo mismo que la [[#^desviacion-estandar|desviación estándar]] cuando los datos tienen la forma de campana de la distribución normal.

**Es la decisión que más pesa:** sin quitar la tendencia, el PR-AUC del Random Forest cae de 0,161 a 0,110 (diapositiva 19).

**Un error que encontramos y corregimos.** En 4 estrellas sin planeta, más de la mitad de los puntos quedaban exactamente en 0 tras quitar la tendencia. Su MAD era 0, y dividir por casi cero hacía explotar los números (hasta −1,3 × 10¹⁶). En esos casos usamos la desviación estándar común.

### Diapositiva 8 · Rama A: 23 features físicas

Una [[#^feature|feature]] es un número que describe algo de la estrella. En vez de darle al modelo todos los valores de brillo, le damos **23 números**. Es como describir a una persona con "estatura, edad y peso" en vez de entregar su foto píxel por píxel. Código: [src/features.py](src/features.py) y [scripts/compute_features.py](scripts/compute_features.py). Notebook: [04_features](notebooks/04_features.ipynb).

La entrada es la curva ya normalizada ($z$, diapositiva 7). Las 23 features vienen en tres familias:
- **Estadísticos (8):** describen la forma del brillo.
- **[[#^fft|Fourier]] (4):** descomponen la curva en ritmos.
- **[[#^bls|BLS]] (6) + repetición (5):** buscan una caída en forma de caja que se repita.

Las dos diapositivas siguientes explican qué mide cada familia y cómo funciona el BLS.

**Los clasificadores** (código: [src/models_classic.py](src/models_classic.py); notebook: [05_baseline](notebooks/05_baseline.ipynb)):
- Un [[#^arbol|árbol de decisión]] es una cadena de preguntas de sí/no sobre las features que termina en una predicción.
  - **Ejemplo inventado de un árbol:** "¿el SNR del BLS es mayor que 12?" → sí → "¿hay al menos 3 tránsitos?" → sí → **planeta probable**; no → **sin planeta**. El árbol aprende solo qué preguntas hacer y con qué cortes, buscando las que mejor separan las clases en el entrenamiento.
- [[#^random-forest|Random Forest]]: cientos de árboles que **votan** (el nuestro tiene 300). Cada árbol se entrena con una muestra al azar de las estrellas y, en cada pregunta, solo puede elegir entre algunas features al azar; así los árboles salen distintos entre sí. La probabilidad de planeta es la fracción de árboles que votan "planeta". Un árbol solo se equivoca mucho; el promedio de 300 árboles distintos se equivoca mucho menos.
- [[#^xgboost|XGBoost]]: árboles en secuencia, donde cada uno corrige los errores de los anteriores.
- Para el desbalance usamos [[#^ponderacion|ponderación de clases]]: equivocarse con una estrella con planeta "cuesta" unas 136 veces más.
- Para comparar, también se probaron los modelos vistos en el ramo: regresión logística, LDA, KNN y SVM ([[#Contrastes de hipótesis|respaldo]]).

### Diapositiva 9 · Rama A: qué mide cada familia

1. **Estadísticos (8):** la caída más profunda, los [[#^percentil|percentiles]] bajos, la [[#^asimetria|asimetría]], la [[#^curtosis|curtosis]] y cuántos puntos caen muy por debajo de lo normal. Las dos más intuitivas, que son las de la diapositiva:
   - Asimetría: $\gamma_1 = \frac{\text{promedio}[(z - \mu)^3]}{\sigma^3}$, con $\mu$ el promedio y $\sigma$ la desviación estándar. Al elevar al cubo, los puntos muy bajos pesan muchísimo, así que la cola de puntos bajos que deja un tránsito (en rojo en el histograma de la diapositiva) la vuelve **negativa**.
   - $N_{-3}$: cuántos puntos tienen $z < -3$, o sea, cuántos están a más de 3 desviaciones bajo lo normal.
2. **[[#^fft|Fourier]] (4):** toda curva se puede escribir como una suma de ondas, $z(t) = \sum_f A_f \cos(2\pi f t + \varphi_f)$, donde $A_f$ dice cuánto pesa la onda de [[#^frecuencia|frecuencia]] $f$ (en ciclos por día). Guardamos la frecuencia más fuerte (la barra roja del dibujo, la más alta), cuánto destaca sobre las demás y cuánta energía hay en ritmos lentos (menos de 0,5 ciclos por día) y rápidos (más de 1). Sirve para reconocer estrellas que oscilan. Un tránsito es una caída angosta, no una onda, así que su pico queda difuso: ayuda poco.
3. **BLS (6) + repetición (5):** el período, la duración, la profundidad, qué tan clara es la caída, cuánto destaca y cuántos tránsitos caben. Diapositiva siguiente.

#### La FFT desde cero

La FFT (transformada rápida de Fourier) responde una sola pregunta: **¿hay algo en esta curva que se repita cada cierto tiempo? ¿Cada cuánto?**

- **Entra** la curva de luz (brillo a lo largo del tiempo).
- **Sale un gráfico de barras** (el *espectro*): en el eje horizontal, "¿cuántas veces al día se repite?" (0,5 veces, 1 vez, 2 veces, 4 veces…); la altura de cada barra es **cuánto de ese ritmo** hay en la curva.
- **Cómo lo hace, en palabras:** prueba ritmo por ritmo. Para cada uno se pregunta "¿la curva sube y baja al compás de este ritmo?". Si coincide, la barra sale alta; si no, baja. Es como el ecualizador de un equipo de música, que muestra cuánto hay de graves y de agudos; aquí son ritmos lentos y rápidos del brillo.

**Dos ejemplos:**
- Una estrella cuyo brillo sube y baja una vez cada 2 días → barra alta en **0,5** ciclos por día (media vez al día).
- Una curva con la misma marca cada 6 horas (como los bloques de la fuga, diapositiva 14) → barra alta en **4** ciclos por día (24 h / 6 h = 4 veces al día). La FFT no sabe nada de bloques: solo detecta que algo se repite con ese ritmo.

**Las 4 features que sacamos del gráfico de barras** (`fft_features` en [src/features.py](src/features.py)):

| Feature | Qué es |
|---|---|
| `fft_peak_freq` | **Dónde está la barra más alta**: el ritmo más fuerte de la curva |
| `fft_peak_ratio` | **Cuánto sobresale** esa barra respecto de las demás (dividida por la mediana) |
| `fft_low_frac` | Qué fracción del total está en ritmos **lentos** (menos de 0,5 veces al día): la estrella que varía lento |
| `fft_high_frac` | Qué fracción está en ritmos **rápidos**: casi siempre ruido |

**La idea original era buena** (un planeta pasa cada cierto tiempo, y eso es un ritmo), pero un tránsito es una caída angosta, no una onda, así que su barra queda difusa. **Con la fuga**, `fft_peak_freq` = 4 se volvió una pista ("barra más alta en 4 = tiene bloques = planeta"), y el Random Forest la aprendió. Al hablar de esto, decir **"señal" o "barra más alta"**, no "pico".

**Cada familia sola** (Random Forest, validación cruzada, datos limpios): estadísticos 0,04, Fourier 0,03 y BLS 0,16 (el azar da 0,007). **Casi toda la información está en el BLS.** En los datos originales, Fourier daba 0,15, pero era la fuga (diapositiva 19).

### Diapositiva 10 · Rama A: cómo funciona el BLS

El [[#^bls|BLS]] (*Box Least Squares*) busca una "caja": un tramo donde el brillo baja de golpe una profundidad $\delta$, se queda abajo una duración $d$ y vuelve a subir, **repetido cada $P$ días**. Tres pasos:

1. **Modelo de caja:** para cada combinación de período, duración y momento de inicio, se dibuja la caja sobre la curva.
2. **¿Qué tan clara es la caída?** Se mide con el [[#^snr|SNR]]:
   $$\text{SNR} = \frac{\delta}{\text{error de } \delta}$$
   donde $\delta$ es el brillo medio fuera de la caja menos el de dentro. El error baja cuantos más puntos caen dentro de la caja, así que una caída que se repite muchas veces da un SNR alto.
3. **Mejor período:** se prueban **3.000 períodos entre 1 y 30 días** y duraciones de 6, 12 y 18 horas, y se queda el de mayor SNR. Si el período es correcto, al [[#^plegado|plegar]] la curva (cortarla en trozos del largo del período y apilarlos) las caídas quedan una sobre otra, como en el dibujo de la diapositiva.

El BLS devuelve 6 features: el período, la duración, la profundidad, el SNR, cuánto destaca ese SNR sobre el de los demás períodos y cuántos tránsitos caben en la curva.

**Búsqueda con repetición exigida (aporte propio, 5 features más).** Un planeta repite su tránsito, pero el BLS a veces elige un período largo apoyado en solo 2 caídas (el análisis de errores, diapositiva 21, mostró que ahí se pierden los planetas). Por eso buscamos también:
- el mejor período que deje **al menos 3 tránsitos** en los 66 días ($P \le 22$ días) y el SNR con al menos 4;
- un **período rival** que no sea múltiplo del mejor: $r_2 = \frac{\text{SNR del rival}}{\text{SNR del mejor}}$. Un período real destaca ($r_2$ bajo); uno espurio tiene rivales parecidos ($r_2$ cercano a 1).

Con estas 5 features, **el Random Forest sube de 0,161 a 0,217** (mejora en 19 de 25 folds). Es la única mejora que funcionó.

**Ejemplo de la dificultad:** en la estrella 28 (con planeta), el BLS se apoya **en una sola caída**. El BLS ayuda mucho, pero no siempre encuentra la repetición.

### Diapositiva 11 · Rama B: CNN 1D híbrida y ensamble

Código: [src/models_cnn.py](src/models_cnn.py). Notebook: [06_cnn](notebooks/06_cnn.ipynb).

Una [[#^red-neuronal|red neuronal]] es una cadena de operaciones simples con parámetros (pesos) que se ajustan al entrenar. Una [[#^cnn|CNN]] de una dimensión **desliza filtros** a lo largo de la curva: cada filtro aprende un patrón, por ejemplo "una caída brusca y breve". **Aquí no calculamos nosotros las features; la red mira la curva y aprende sola.**

- Tres bloques de [[#^convolucion|convolución]] → [[#^batchnorm|BatchNorm]] → [[#^relu|ReLU]] → [[#^pooling|pooling]], y al final un [[#^global-max-pooling|global max pooling]], que pregunta "¿algún filtro encontró su patrón en *cualquier* parte de la curva?".
- **Es híbrida:** además de la curva, recibe las 23 features de la rama A, que se juntan en una capa densa antes de dar la probabilidad de planeta.
- Se entrena 60 [[#^epoca|épocas]] con [[#^perdida|pérdida]] ponderada y el [[#^optimizador|optimizador]] Adam.
- Usa [[#^augmentation|data augmentation]]: durante el entrenamiento, a cada curva se le aplica un desplazamiento, una inversión temporal o ruido, para que la red vea más variedad.
- Está diseñada para ser **invariante a la posición** (diapositiva 16).

#### La CNN desde cero

**1. Qué es una red neuronal.** Un programa que **aprende de ejemplos** en vez de seguir reglas escritas por nosotros. Con reglas, nosotros decidiríamos "si el brillo baja más de X varias veces, es planeta"; con una red, le mostramos miles de curvas con la respuesta y la red **descubre sola** qué mirar. Por dentro es un montón de números (**pesos**): al principio son al azar y el entrenamiento los ajusta para que acierte.

**2. La convolución: buscar una forma con una ventanita.** Un **filtro** es una lista corta de números, por ejemplo `[1, −2, 1]`. Se pone sobre los primeros 3 puntos de la curva, se multiplica punto a punto, se suma, y la ventana avanza un lugar. Con la curva `[0, 0, 0, −4, 0, 0]` (una caída en la cuarta medición):

| Ventana | Cálculo | Resultado |
|---|---|---|
| `[0, 0, 0]` | 0·1 + 0·(−2) + 0·1 | 0 |
| `[0, 0, −4]` | 0·1 + 0·(−2) + (−4)·1 | −4 |
| `[0, −4, 0]` | 0·1 + (−4)·(−2) + 0·1 | **8** |
| `[−4, 0, 0]` | (−4)·1 + 0·(−2) + 0·1 | −4 |

El número grande aparece **justo donde está la caída**: este filtro es un detector de "punto más bajo que sus vecinos". En fórmula (no está en la diapositiva; sirve para entenderla):

$$h_c[t] = \text{ReLU}\Big(\sum_k w_c[k]\, z[t+k] + b_c\Big)$$

$z$ es la curva, $w_c$ es el filtro número $c$ (sus números, **aprendidos**), $k$ recorre las posiciones de la ventana y $b_c$ es un número que se suma al final (sesgo). Puntos clave: **el filtro es el mismo en toda la curva** (por eso detecta la caída esté donde esté); **los números del filtro los aprende la red**; y hay **muchos filtros** (16 en el primer bloque, 32 en el segundo, 64 en el tercero), cada uno buscando un patrón distinto.

**3. ReLU.** Convierte los negativos en 0 y deja los positivos: `[0, −4, 8, −4]` → `[0, 0, 8, 0]`. Queda solo donde el filtro "encontró algo".

**4. Pooling: achicar.** Divide la curva en **ventanas** de pocos puntos seguidos y se queda con el mayor de cada una. Con ventanas de 2: `[0 8] [0 0]` → `8, 0`. La curva queda más corta, y el bloque siguiente puede mirar tramos más largos con la misma ventanita. **Ojo:** las ventanas están en posiciones fijas, y eso arma una "grilla" que causa el problema de la diapositiva 16.

**5. Tres bloques seguidos.** Cada bloque (convolución → BatchNorm → ReLU → pooling) busca patrones en lo que encontró el anterior: el primero ve formas cortas (una bajada), el segundo combinaciones (bajada + subida = una caída) y el tercero formas más largas.

**6. Global max pooling.** Para cada uno de los 64 filtros finales, toma su valor más alto en **toda** la curva: "¿este patrón apareció en algún lugar?".

**7. La salida.** Esos 64 valores se juntan con las 23 features (pasadas por una capa de 32 neuronas) y una capa final da un solo número entre 0 y 1:

$$p = \sigma\big(\mathbf{w} \cdot [\max_t h[t]\, ;\, \varphi(\mathbf{f})] + b\big), \qquad \sigma(u) = \frac{1}{1 + e^{-u}}$$

$[\,\cdot\,;\,\cdot\,]$ significa "poner uno al lado del otro"; $\varphi(\mathbf{f})$ son las features procesadas; $\mathbf{w}\cdot$ es una suma pesada; y $\sigma$ (la *sigmoide*) convierte cualquier número en uno entre 0 y 1: **la probabilidad de planeta**.

**8. Cómo aprende.** Se le muestra un lote de 64 curvas; la red da sus probabilidades; se mide cuánto se equivocó con la **pérdida** (entropía cruzada ponderada):

$$L = -\sum_i \big[\, 136 \cdot y_i \log p_i + (1 - y_i) \log(1 - p_i) \,\big]$$

Si la estrella $i$ tiene planeta ($y_i = 1$), el error es $-\log p_i$: grande si la red dio una probabilidad baja. Si no tiene ($y_i = 0$), es $-\log(1-p_i)$. El **136** hace que equivocarse con un planeta cueste 136 veces más (hay 136 estrellas sin planeta por cada una con planeta; si no, a la red le convendría decir siempre "no"). Después, el optimizador **Adam** ajusta un poquito todos los pesos en la dirección que baja la pérdida. Una pasada por todas las curvas es una **época**; la CNN final entrena 60.

**9. Data augmentation.** Al entrenar, a cada curva se le aplica un cambio al azar: correrla unos puntos, darla vuelta en el tiempo (con probabilidad 0,5) o sumarle un poco de ruido. Es la misma estrella vista un poco distinta: así la red no puede memorizar detalles de una posición exacta y tiene que aprender la forma de la caída.

**En una frase, para la presentación:** "La CNN recorre la curva con filtros que aprenden solos a reconocer formas, como una caída de brillo, y al final dice qué tan probable es que la estrella tenga un planeta." El pseudocódigo completo está en el [[#Pseudocódigo: la CNN invariante|respaldo]].

**El ensamble.** Cada modelo ordena las estrellas de la más a la menos sospechosa (un [[#^ranking|ranking]]), y se promedia la posición de cada estrella en los dos rankings (el de la CNN y el del Random Forest). Se promedian posiciones y no probabilidades porque los dos modelos dan puntajes en escalas distintas; el orden, en cambio, es comparable, y es justo lo que mide el PR-AUC. No aprende nada nuevo: combina dos formas distintas de mirar la misma estrella.

### Diapositiva 12 · Protocolo de evaluación

**Este es el paso que hace seria la comparación.** Código: [src/evaluation.py](src/evaluation.py).

1. **Separar entrenamiento y prueba.** Un modelo se evalúa con estrellas que **no vio** al entrenar; si no, estaría "recitando de memoria". El conjunto de prueba oficial tiene solo 5 planetas: si un modelo acierta uno más o uno menos, el resultado cambia un 20%. Por eso **la prueba solo confirma al final; nunca se usa para decidir**.
2. **[[#^validacion-cruzada|Validación cruzada]].** Partimos el entrenamiento en 5 partes ([[#^fold|folds]]). Entrenamos con 4 y evaluamos con la 5ª, rotando. Se repite 5 veces con particiones distintas: **5 × 5 = 25 evaluaciones** por modelo, como rendir 25 pruebas de práctica distintas.
   **La validación cruzada, con 10 estrellas en vez de 5.087.** Se reparten al azar en 5 grupos de 2: {A, F}, {C, H}, {B, J}, {D, G}, {E, I}. Cada grupo es un **fold**. Se entrenan **5 modelos distintos**, uno por ronda:

   | Ronda | El modelo aprende con | Se evalúa con |
   |---|---|---|
   | 1 | C, H, B, J, D, G, E, I | **A, F** |
   | 2 | A, F, B, J, D, G, E, I | **C, H** |
   | 3 | A, F, C, H, D, G, E, I | **B, J** |
   | 4 | A, F, C, H, B, J, E, I | **D, G** |
   | 5 | A, F, C, H, B, J, D, G | **E, I** |

   En la última columna cada estrella aparece **una sola vez**, y siempre la evalúa un modelo que **no la vio** al aprender. A esas predicciones se les llama **fuera de fold** (*out of fold*). "Fold" se usa tanto para el grupo ("el fold 0 son A y F") como para la ronda en que ese grupo hace de examen. Con las estrellas reales, cada fold tiene ~1.017 estrellas y ~7 planetas; el reparto es **estratificado** (todos los folds con la misma proporción de planetas).

   **5×1 y 5×5.** 5×1 es hacer esto una vez: 5 resultados. El resultado depende un poco de la suerte del reparto (si los planetas difíciles quedaron juntos en un fold), así que en 5×5 se repite todo **5 veces revolviendo de nuevo**: 25 resultados, con un promedio más estable. Los modelos clásicos entrenan en segundos y van en 5×5; la CNN, que tarda minutos, se probó en 5×1 y la final se corrió en 5×5. Con la misma semilla, **el reparto 1 del 5×5 es el mismo del 5×1**, así que todo se puede comparar en las mismas rondas.

3. **Comparar fold a fold.** Todos los modelos usan **exactamente la misma partición**. Para comparar dos modelos A y B se calcula, en cada fold $k$, la [[#^diferencia-pareada|diferencia pareada]]:
   $$\Delta_k = \text{PR-AUC}_{A,k} - \text{PR-AUC}_{B,k}, \qquad k = 1, \dots, 25$$
   Como los dos usaron el mismo fold, lo fácil o difícil que sea ese fold se cancela en la resta.
4. **¿La diferencia es real?** Una [[#^p-valor|prueba de hipótesis]] responde si la diferencia podría ser solo suerte. Usamos el [[#^t-test-corregido|t-test corregido de Nadeau y Bengio]]:
   $$t = \frac{\text{promedio de } \Delta}{s \cdot \sqrt{1/25 + 1/4}}$$
   donde $s$ es la desviación estándar de las 25 diferencias. Un t-test común usaría solo $1/25$. El $1/4$ extra (datos de validación sobre datos de entrenamiento: 1/5 contra 4/5) corrige que los 25 folds **no son independientes**, porque comparten datos de entrenamiento. Con él, el error crece unas 2,7 veces ($\sqrt{1/25 + 1/4} / \sqrt{1/25} = 0{,}539 / 0{,}2 \approx 2{,}7$) y el p-valor deja de ser demasiado optimista.

   **Ejemplo con números:** si A le gana a B por $\bar\Delta = 0{,}04$ en promedio, con desviación $s = 0{,}08$, el t-test común daría $t = 0{,}04 / (0{,}08 \times 0{,}2) = 2{,}5$ (parece significativo), pero el corregido da $t = 0{,}04 / (0{,}08 \times 0{,}539) = 0{,}93$ (no lo es). Por eso, en este proyecto, casi ninguna diferencia sale significativa con el t corregido. También se reporta la prueba de [[#^wilcoxon|Wilcoxon]] (más optimista) y, como se hacen muchas comparaciones a la vez, se ajusta con [[#^holm|Holm]].
5. **El umbral se elige en la validación cruzada:** el que maximiza F1 en las predicciones de los folds, y se aplica tal cual a la prueba. Con el umbral 0,5 por defecto, el Random Forest detectaba solo el 9% de los planetas.
6. **La prueba se usa una sola vez, al final**, con el modelo ya elegido. Como tiene tan pocos planetas, se reporta con un [[#^intervalo-confianza|intervalo de confianza]] calculado con [[#^bootstrap|bootstrap]]: un rango donde probablemente está el valor verdadero. Un intervalo ancho dice "este resultado es incierto".

Noelia cierra esta diapositiva con: «Le paso la palabra a Matías».

---

## Cambio de presentador: Noelia → Matías

> **Hasta aquí presenta Noelia** (partes 1 y 2, diapositivas 1 a 12, unos 8 minutos).
> **Desde aquí presenta Matías** (partes 3, 4 y 5, diapositivas 13 a 24, unos 8 minutos).
> El total estimado es de unos 16 minutos y el curso pide de 10 a 15: al ensayar hay que recortar cerca de un minuto.

---

## Parte 3. Fugas de información

*Presenta **Matías** · diapositivas 13 a 16 · unos 3,3 minutos.*

### Antes de empezar: qué es una fuga y qué es un artefacto

Una [[#^fuga|fuga de información]] es una pista en los datos que **delata la respuesta sin tener nada que ver con el fenómeno** que se quiere detectar. Aparece por cómo se armó el dataset, no por los planetas.

**Analogía para la presentación:** un profesor que, sin darse cuenta, **siempre pone la respuesta correcta en la alternativa B**. Un alumno que aprende el truco "marcar B" saca buena nota en las pruebas de ese profesor, **incluso en pruebas nuevas con preguntas que nunca vio**, porque el profesor es el mismo. Pero no sabe la materia: con otro profesor le iría mal. Un modelo con una fuga es ese alumno.

Un **artefacto** es un resultado que **viene del método o de la herramienta, no de lo que se quiere medir**. Ejemplo: en una foto contra el sol aparecen círculos de luz que no están en el cielo; los produce el lente. Las dos fugas son artefactos **del dataset**; el problema de la diapositiva 16 es un artefacto **de la red**.

**¿Por qué importa tanto?** Porque un modelo que aprende una fuga parece muy bueno en la evaluación, pero no serviría con estrellas reales nuevas: una estrella real con planeta no trae esas marcas.

### Diapositiva 13 · Fuga 1: la mediana

Notebook: [08_interpretabilidad](notebooks/08_interpretabilidad.ipynb).

**Qué encontramos:**
- Las **5.615 estrellas sin planeta** (de entrenamiento y de prueba) tienen la [[#^mediana|mediana]] del brillo crudo **exactamente en 0**. En cambio, 31 de las 37 estrellas con planeta de entrenamiento (y 3 de las 5 de prueba) no.
- Recuerda que la mediana es el valor del medio al ordenar los datos. Que sea exactamente 0 en miles de estrellas no es casualidad: alguien las centró así al armar el dataset, y a las estrellas con planeta (que vienen de otras campañas) no les hicieron lo mismo.

**Cuánto delata:** la regla de una sola línea

$$\text{mediana}(x) \neq 0 \;\Rightarrow\; \text{planeta}$$

logra un [[#^recall|recall]] de 0,84 con [[#^precision|precisión]] 1,0 en entrenamiento (y 0,60 / 1,0 en prueba): **mejor que cualquier modelo** del proyecto. Es decir, sin mirar ningún tránsito se encuentran 31 de 37 planetas sin una sola falsa alarma.

**Por qué no nos afecta:** nuestro preprocesamiento centra cada curva en su propia mediana (diapositiva 7, $z_i = (x_i - \text{mediana}(x))/\sigma$). Después de eso, **todas** las curvas tienen mediana 0, así que la pista desaparece antes de llegar al modelo. Lo verificamos: un Random Forest que mira solo el "lado de arriba" de la curva preprocesada (donde no hay tránsitos) da PR-AUC 0,018 en CV, casi el azar.

**Por qué importa igual:** explica por qué los resultados cercanos al 100 % publicados para este dataset **no son comparables**: un modelo que no centra las curvas puede aprender esta regla.

**Para decirlo:**
> "La primera fuga es simple: todas las estrellas sin planeta tienen la mediana del brillo exactamente en cero, y casi todas las con planeta no. Con esa sola regla se encuentran 31 de 37 planetas sin falsas alarmas. Nuestro preprocesamiento centra cada curva, así que no nos afecta, pero explica los 99 % publicados."

### Diapositiva 14 · Fuga 2: los bloques

#### Cómo la descubrimos

La [[#^augmentation|augmentation]] (mostrarle a la red las curvas corridas, invertidas o con ruido) **empeoraba** la CNN del informe de avance: de 0,27 a 0,08. Eso no debería pasar, porque correr una curva no cambia la estrella. Entonces hicimos una **prueba de control**:

1. Se entrena la CNN como siempre, en el fold 0 de la [[#^validacion-cruzada|validación cruzada]] (es decir, con 4/5 de las estrellas).
2. Se toman las curvas de **validación** (el 1/5 restante, estrellas que la red no vio) y **cada una se corre una posición**: la medición 0 pasa a la posición 1, la 1 a la 2, etc., y la última pasa al principio (corrimiento circular, `np.roll(curva, 1)` en [scripts/check_leaks.py](scripts/check_leaks.py)).
3. Con **la misma red, sin reentrenarla**, se vuelve a predecir y se calcula el PR-AUC.

Ejemplo: la curva `[5, 3, 8, 2, 7]` corrida un punto queda `[7, 5, 3, 8, 2]`. Es la misma estrella, con las mismas mediciones; solo empieza 30 minutos "más tarde".

**Por qué sirve:** un tránsito es una caída que dura horas. Que empiece en la medición 1000 o en la 1001 es físicamente lo mismo. **Si la red detectara caídas, su resultado casi no cambiaría.**

**Lo que pasó** (`results/07_fugas.csv`):

| Corrimiento | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Datos originales | 0,39 | **0,07** | 0,015 | 0,03 |

Un corrimiento de **un solo punto** hundió a la red de 0,39 a 0,07; con 2 puntos quedó en 0,015, casi el azar (0,007). La red no miraba tránsitos: miraba **la posición de algo**.

#### Qué era ese "algo": los bloques de 12 mediciones

Las estrellas con planeta están armadas en **bloques de 12 mediciones seguidas** (12 × 30 min = **6 horas**). Ojo: son bloques **de** 12 mediciones, no 12 bloques; una curva tiene unos 266 bloques, uno tras otro. Cada bloque deja tres rastros:

1. **Un salto** al empezar el bloque: el brillo cambia de golpe entre la última medición de un bloque y la primera del siguiente.
2. **Una copia**: la segunda medición del bloque repite **exactamente** a la primera.
3. **Siempre en las mismas posiciones**: los bloques empiezan en las mediciones 8, 20, 32, 44… (las que dejan resto 8 al dividir por 12), en 36 de 37 planetas de entrenamiento y en 5 de 5 de prueba.

```
posición:  … 6  7 | 8  9  10 … 19 | 20  21  22 … 31 | 32  33  34 …
                  |←  bloque  →   |←   bloque   →   |←  bloque …
                  ↑               ↑                 ↑
                salto           salto             salto
                     9 copia 8      21 copia 20       33 copia 32
```

**Cómo se ve en el CSV real.** Fila 2 de `exoTrain.csv` (una estrella con planeta; la posición 0 es la columna `FLUX.1`):

| Posición | 29 | 30 | 31 | **32** | **33** | 34 | 35 |
|---|---|---|---|---|---|---|---|
| Brillo | 538,33 | 527,17 | 532,50 | **273,66** | **273,66** | 292,39 | 298,44 |

Entre la 31 y la 32 hay un salto de 532 a 273, y la 33 es **idéntica** a la 32. Con mediciones reales y ruido, que dos valores coincidan hasta el centésimo casi nunca pasa.

**¿Se ve en todos los bloques?** No, y es importante saberlo porque te lo pueden preguntar. Medido en las 37 estrellas con planeta:

| En cada inicio de bloque | % de los bloques |
|---|---|
| Salto grande (más de 2 veces el cambio típico entre vecinos) | 43 % |
| Valor copiado | 57 % |
| Al menos una de las dos | 64 % |
| **Ninguna** | **36 %** |

Más de un tercio de los bloques no muestra nada. Pero el modelo juzga **la curva completa**: una curva tiene ~266 bloques, y que ~170 estén marcados **siempre cada 12 posiciones exactas** es una huella clarísima. Es como una moneda un poco cargada: en un lanzamiento no se nota, en 266 sí.

**La prueba con todas las estrellas.** Agrupando cada posición según su lugar dentro del bloque (su resto al dividir por 12) y contando cuántas veces el valor repite al anterior:

| Lugar en el bloque | Repite al anterior (con planeta) | Repite al anterior (sin planeta) |
|---|---|---|
| 0 a 7 | 0–2 % | ~0,5 % |
| 8 (inicio del bloque) | 4 % (y el salto es 1,6 veces el normal) | 0,6 % |
| **9 (segundo valor)** | **57 %** | **0,7 %** |
| 10 y 11 | 1–4 % | ~0,5 % |

En total, una curva con planeta tiene en promedio **190 valores repetidos**; una sin planeta, **19**.

**De dónde sale:** no lo sabemos con certeza. Lo más probable es que, al armar el dataset, las curvas con planeta (de otras campañas de Kepler) se hayan **reconstruido o remuestreado en tramos de 6 horas**. Conviene decirlo como hipótesis.

#### Cuánto delataba

**Ni siquiera hace falta un modelo.** El detector más simple es contar la fracción de valores repetidos de cada curva:

$$r = \frac{\#\{\, i : x_{i+1} = x_i \,\}}{N - 1}$$

En palabras: de los $N - 1$ pares de mediciones vecinas, qué fracción son idénticas. ($\#$ significa "cuántos".) Usando $r$ como puntaje, el PR-AUC es **0,96** en entrenamiento y **1,0** en prueba (el azar da 0,007): separa las clases casi perfecto, sin mirar ningún tránsito.

**Cómo la usaba cada modelo:**
- **La CNN**: sus filtros pueden aprender la forma "salto seguido de dos valores iguales", y su respuesta depende de en qué posición cae respecto de su grilla interna (diapositiva 16). Por eso correr la curva la rompía.
- **El Random Forest**, a través de la FFT: un patrón que se repite cada 12 mediciones (6 horas) es un ritmo de **4 veces por día**, y la FFT lo marca como la señal más fuerte en 4 ciclos por día. Así ocurría en 8 de los 37 planetas y en **ninguna** estrella sin planeta (explicación de la FFT desde cero en la [[#Diapositiva 9 · Rama A: qué mide cada familia|diapositiva 9]]).

**Consecuencia: todos los números bajan a menos de la mitad.** El 0,39 del informe de avance estaba inflado. Rehicimos todo sobre los datos limpios; los originales se conservan para mostrar cuánto inflaba la fuga.

**Para decirlo:**
> "La segunda fuga la descubrimos porque la augmentation empeoraba la red, y eso no tiene sentido. Corrimos las curvas de validación media hora, un solo punto: a un detector de tránsitos eso le da igual, pero nuestra CNN pasó de 0,39 a 0,07. Las estrellas con planeta vienen armadas en bloques de 12 mediciones, con un salto y un valor copiado siempre en las mismas posiciones. Solo contar los valores repetidos separa las clases con PR-AUC 0,96. La red había aprendido los bloques, no los planetas."

**Si te preguntan:**
- *"Pero la validación eran estrellas distintas, ¿cómo le servía memorizar?"* → Todas las curvas, de entrenamiento y de validación, están armadas igual: los bloques empiezan en las mismas posiciones en todas. El truco aprendido en entrenamiento también funciona en validación (como el profesor de la B con una prueba nueva).
- *"¿Todos los bloques tienen salto?"* → No, unos dos de cada tres. Pero son ~170 por curva, siempre en las mismas posiciones; en una estrella sin planeta, ninguno.

### Diapositiva 15 · Fuga 2: cómo la corregimos

#### La corrección: promediar cada bloque

**[[#^promedio-bloques|Promediar cada bloque]] de 12 mediciones**, alineado con los bloques del artefacto, **igual para todas las estrellas**:

$$y_j = \frac{1}{12} \sum_{m=0}^{11} x_{8 + 12j + m}, \qquad j = 0, \dots, 264$$

**Cómo se lee la fórmula, letra por letra:**
- $x$ es la curva original (la del CSV): $x_{32}$ es la medición en la posición 32.
- $j$ = **qué bloque** (de 0 a 264): uno por cada punto de la curva limpia.
- $m$ = **qué medición dentro del bloque** (de 0 a 11).
- El subíndice $8 + 12j + m$ dice qué medición original se toma: **8** es el punto de partida (donde empiezan los bloques del artefacto), **12j** salta al bloque $j$ y **m** avanza dentro de él.
- El $\sum$ suma las 12 mediciones y el $\frac{1}{12}$ las divide por 12: es el **promedio**.

**Ejemplo, el bloque $j = 2$:** el subíndice es $8 + 24 + m = 32 + m$. Con $m$ de 0 a 11 se toman $x_{32}, x_{33}, \dots, x_{43}$, y

$$y_2 = \frac{x_{32} + x_{33} + \dots + x_{43}}{12}$$

Los demás: $j = 0$ promedia $x_8$ a $x_{19}$; $j = 1$, $x_{20}$ a $x_{31}$; $j = 264$, $x_{3176}$ a $x_{3187}$. En programación sería un ciclo:

```python
y[j] = sum(x[8 + 12*j + m] for m in range(12)) / 12
```

**Ejemplo con números:** un bloque `100, 100, 98, 102, 97, 101, 99, 103, 100, 98, 101, 101` se convierte en un solo número, su promedio: **100**.

**De dónde sale 265:** la curva tiene 3.197 mediciones. Se descartan las 8 primeras (0 a 7, no forman un bloque completo); quedan 3.189, que dan **265 bloques completos** (265 × 12 = 3.180); las últimas 9 sobrantes también se descartan. Resultado: **265 puntos, uno cada 6 horas**. Código: una línea en `bin_blocks` de [src/preprocessing.py](src/preprocessing.py); la versión de los datos está en [src/pipelines.py](src/pipelines.py).

**Por qué partir en la medición 8:** para que cada promedio cubra **exactamente un bloque del artefacto**. Si se partiera en 0, el grupo 0–11 mezclaría el final de un bloque (0–7) con el comienzo del siguiente (8–11): el salto y la copia quedarían **dentro** de los promedios, siempre en el mismo lugar, y la pista seguiría ahí.

```
posición:   0 … 7 | 8 ……… 19 | 20 ……… 31 | 32 ……… 43 | …
                  | promedio 0 | promedio 1 | promedio 2 |
            descartadas
```

**Por qué "igual para todas las estrellas":** si se promediaran solo las curvas con planeta (las que tenían bloques), se crearía una fuga nueva: el modelo aprendería "curva suave = planeta". Como todas pasan por el mismo promedio, todas tienen la misma nitidez y la nitidez no dice nada de la clase.

#### Por qué funciona (tres razones)

1. **La copia se diluye.** El valor repetido pasa a ser 1 de los 12 términos de un promedio; dos puntos seguidos de la curva limpia ya nunca son iguales.
2. **Ninguna posición es especial.** Antes, el salto destacaba **porque estaba rodeado de 11 pasos tranquilos**, siempre en las mismas posiciones (las que dejan resto 8 al dividir por 12):
   ```
   antes:   · · · · · · · · · · · S · · · · · · · · · · · S · · ·
   ahora:   S S S S S S S S
   ```
   Ahora cada punto limpio es un bloque completo, así que **cada par de puntos vecinos cruza una unión**. El salto sigue existiendo, pero entre **todos** los pares por igual: no hay "pasos dentro de un bloque" con qué compararlo, y se confunde con la variación normal de la curva. (Analogía: en una reja donde cada 12 barrotes hay uno más alto, el patrón salta a la vista; si te quedas con un barrote de cada 12, justo los altos, ves una reja pareja.)
3. **La señal en 4 ciclos por día desaparece** (en la diapositiva dice "pico"; al hablar, mejor decir **"señal"** o **"barra más alta"**). La FFT dice qué ritmos tiene la curva (ver la [[#Diapositiva 9 · Rama A: qué mide cada familia|diapositiva 9]]). Los bloques se repetían cada 6 horas, o sea 4 veces al día, y la FFT mostraba una señal fuerte en 4 ciclos por día. Con un punto cada $\Delta t = 6$ horas, lo más rápido que puede ver la FFT es

   $$f_{\max} = \frac{1}{2\Delta t} = \frac{1}{2 \times 0{,}25 \text{ días}} = 2 \text{ ciclos por día}$$

   (el límite de [[#^nyquist|Nyquist]]). **Por qué el 2 en el denominador:** para ver que algo sube y baja hacen falta al menos **2 puntos por repetición**, uno arriba y uno abajo. Con 4 puntos al día alcanza, como máximo, para algo que se repite 2 veces al día. El gráfico de la FFT de una curva limpia **termina en 2**: no existe la casilla del 4, así que esa señal no puede aparecer.

   **La intuición:** el ritmo de los bloques dura 6 horas y ahora medimos una vez cada 6 horas; cada punto cae en el mismo momento del ritmo, así que el ritmo se ve como una línea plana (como fotografiar un reloj cada 12 horas exactas: las agujas siempre salen en el mismo lugar). Además, cada punto es el promedio de un ciclo completo del ritmo, y al promediar un ciclo entero las subidas y bajadas se cancelan.

   - **Para decirlo:** "La FFT mostraba una señal fuerte en 4 ciclos por día, por el ritmo de los bloques. Ahora, con un punto cada 6 horas, lo más rápido que puede ver son 2 ciclos por día, así que esa señal ya no puede aparecer. Antes el Random Forest aprendía que una señal en 4 indicaba planeta; ahora esa pista ya no existe."
   - **Ojo con la palabra:** decir "señal" o "barra más alta", no "pico".

#### Verificación: los detectores

Un **detector** es una prueba que intenta encontrar a los planetas **usando solo la pista de la fuga**, sin mirar tránsitos. Se mide con el mismo PR-AUC: si da cerca de 1, la fuga sigue ahí; si da 0,007 (la proporción de planetas, 37 de 5.087), el detector está adivinando y la fuga ya no está.

| Detector | Qué mira | Antes | Después |
|---|---|---|---|
| De repetidos | La fracción $r$ de valores copiados de cada curva | 0,96 | 0,007 (azar) |
| De posición | Si la curva cambia más en ciertas posiciones fijas (Random Forest sobre la variación media por posición) | 1,0 | 0,01 (azar) |

Código: [scripts/check_leaks.py](scripts/check_leaks.py), `results/07_fugas.csv`; tabla completa en el [[#Detectores de fuga|respaldo]].

**El primer intento, que no bastó:** reemplazar **solo los valores copiados**. El detector de repetidos bajó al azar, pero el de posición siguió en **0,97**, porque **los saltos seguían ahí**, en las mismas posiciones. La copia no era la única pista: por eso hizo falta promediar, que elimina las dos.

**¿Y el salto entre promedios no delata que la curva entera sea "más saltona"?** Es una duda razonable, y por eso lo medimos: un Random Forest sobre el "lado de arriba" de la curva (que incluye cuánto varía de un punto al siguiente) da 0,030. Es una **señal residual débil**, muy por debajo de los modelos (~0,22): no es una fuga relevante, pero tampoco es exactamente cero. Conviene decirlo así.

#### El costo: se pierde detalle

**Ejemplo con números.** Brillo normal: **100**. Durante un tránsito de **1 hora** baja a **94**. Medimos cada 30 minutos, así que 1 hora son **2 mediciones** de un bloque de 12:

```
Antes:   100 100 100 100 100  94  94 100 100 100 100 100   → la caída es de 6
Después:                     99                            → la caída es de 1
```

porque el promedio del bloque es $\frac{10 \times 100 + 2 \times 94}{12} = \frac{1188}{12} = 99$. Las 10 mediciones normales "tapan" a las 2 del tránsito, y la caída se ve **6 veces más chica**. Un 99 se confunde con el ruido normal de la estrella.

**La fórmula de la diapositiva** resume ese cálculo. Ojo: la letra es **δ (delta)**, no sigma.
- $\delta$ = cuánto baja el brillo durante el tránsito (la profundidad). En el ejemplo, $\delta = 6$.
- $D$ = cuántas horas dura. En el ejemplo, $D = 1$.

$$\text{caída después de promediar} \;\le\; \delta \cdot \frac{D}{6} = 6 \cdot \frac{1}{6} = 1$$

$D/6$ es la fracción del bloque de 6 horas que ocupa el tránsito:

| Duración $D$ | Fracción $D/6$ | Caída después de promediar (si $\delta = 6$) |
|---|---|---|
| 1 hora | 1/6 | 1 |
| 2 horas | 2/6 | 2 |
| 3 horas | 3/6 | 3 |
| 6 horas o más | todo el bloque | 6 (no se pierde nada) |

**"A lo más"** porque si el tránsito cae justo en la unión de dos bloques, queda repartido entre ambos promedios y se aplasta todavía más.

**Por qué importa:** uno de los 5 planetas de la prueba tiene caídas de 1–2 mediciones, que el promedio diluye. **Ningún modelo lo encuentra** (diapositiva 21). Es el precio de corregir la fuga, y se reporta como limitación.

**Para decirlo (toda la diapositiva, ~40 s):**
> "La corrección fue reemplazar cada bloque de 6 horas por su promedio, cortando justo donde empiezan los bloques, igual para todas las estrellas. Funciona por tres razones: la copia se diluye en el promedio; el salto queda entre todos los pares de puntos por igual, así que ninguna posición es especial; y con un punto cada 6 horas la FFT solo ve ritmos de hasta 2 veces al día, así que la señal de 4 desaparece. Lo verificamos con detectores que intentan encontrar a los planetas usando solo la fuga: antes acertaban casi perfecto, ahora quedan en el azar. El costo es que se pierde detalle: una caída de 1 hora, promediada en un bloque de 6, se ve 6 veces más débil."

### Diapositiva 16 · Invariancia a la grilla

Código: [scripts/check_grid_invariance.py](scripts/check_grid_invariance.py), `results/07_invariancia/`. Para esta diapositiva hay que tener claro qué es una CNN y qué hace el pooling: está explicado desde cero en la [[#Diapositiva 11 · Rama B: CNN 1D híbrida y ensamble|diapositiva 11]].

#### El problema: incluso con datos limpios, la red dependía de la posición

Una CNN entrenada **sin augmentation** (o sea, viendo cada curva siempre exactamente igual, en la misma posición) daba **0,349**, un número sospechosamente alto. Repetimos la prueba de correr la curva:

| Versión | PR-AUC |
|---|---|
| Sin correr (la posición con que entrenó) | 0,349 |
| Corrida 1 punto | 0,122 |
| **Promedio de las 64 posiciones posibles** | **0,061** |

**Qué es "promediar las 64 posiciones":** probar la red con la curva corrida 0, 1, 2… hasta 63 puntos, calcular el PR-AUC de cada versión (en los 5 folds) y promediar:

$$\frac{0{,}349 + 0{,}122 + \dots}{64} = 0{,}061$$

**Por qué ese promedio es el número honesto:** con una estrella nueva, **nadie elige cómo cae la curva** respecto de la red: puede caer en cualquiera de las 64 posiciones, todas igual de probables. El 0,349 solo valía para la posición que la red memorizó. El promedio también demuestra que era un artefacto: si la red detectara tránsitos, las 64 posiciones darían más o menos lo mismo.

#### Qué es la "grilla interna"

Viene del **pooling** (diapositiva 11): después de cada convolución, la red **achica** la curva dividiéndola en **ventanas** de puntos seguidos (*pooling windows*) y quedándose con el mayor de cada ventana. Las ventanas están en **posiciones fijas** (0–3, 4–7, 8–11…, en la CNN de esta prueba, que agrupa de a 4): esa división fija es la **grilla**. Si la curva se corre, los puntos caen en ventanas distintas y la red ve otra cosa.

**Por qué hay 64 posiciones distintas.** La red achica tres veces, de a 4. Cada punto que queda al final resume una casilla de la curva original:

```
Después del 1.er pooling: cada punto resume  4 puntos   |0–3|4–7|8–11|…
Después del 2.º pooling:  cada punto resume 16 puntos   |0–15|16–31|…
Después del 3.er pooling: cada punto resume 64 puntos   |0–63|64–127|…
```

Correr la curva 1, 2… 63 puntos cambia dónde cae cada cosa dentro de su casilla de 64 (63 versiones distintas, más la original = 64). Correrla **64** la mueve exactamente una casilla completa, y para la red es lo mismo que no correrla (el global max pooling final no mira en qué casilla está, sino qué encontró). Por eso $64 = 4 \times 4 \times 4$. La CNN final agrupa **de a 2**: $2 \times 2 \times 2 = 8$ posiciones.

**¿Por qué la red aprovechaba la posición si la validación eran otras estrellas?** Porque **todas las curvas están cortadas igual** (todas empiezan en el mismo punto) y caen igual en la grilla. Un truco que depende de esa alineación también funciona en validación. No sabemos exactamente qué detalle usaba (probablemente un rastro muy débil de cómo se armó el dataset), pero sí que dependía de la alineación.

**¿Y el promedio en bloques no lo arreglaba?** No: son **dos grillas distintas**.

| | Grilla de los **datos** | Grilla de la **red** |
|---|---|---|
| Qué es | Los bloques de 12 mediciones del dataset | Las ventanas del pooling de la CNN |
| Dónde está | En el CSV | Dentro de la red |
| Solución | Promediar cada bloque (diapositiva 15) | BlurPool + TTA (esta diapositiva) |

El promedio arregló la primera. La segunda viene con cualquier CNN con pooling, y las curvas limpias siguen todas alineadas igual con ella.

**No se puede elegir "la alineación que mejor resulta":** un tránsito puede caer en cualquier posición, así que eso sería elegir el artefacto.

#### Lo que queremos: invariancia

**Invariante** significa "que no cambia". Queremos que la predicción $f$ de la red **no cambie** si la curva se corre:

$$f(\text{desplazar}(z, s)) = f(z) \quad \text{para todo corrimiento } s$$

Así la red no puede apoyarse en la alineación y tiene que fijarse en el tránsito mismo. La solución tiene dos partes.

#### Parte 1: BlurPool (suavizar antes de reducir)

**El problema del pooling normal**, con una estrella real: la fila 23 de `exoTrain.csv` (con planeta), en el pipeline limpio, 8 puntos alrededor de su tránsito más claro. Para que se entienda, uso la curva **dada vuelta** (las caídas hacia arriba), que es como el filtro más simple que detecta caídas; el tránsito queda como un **19,5**.

```
Original:          0   -0,3  -0,6  19,5  -1,1   0,6  -0,4   0,6
Corrida 1 punto:  -1,6   0   -0,3  -0,6  19,5  -1,1   0,6  -0,4
```

Pooling normal (ventanas de 2, se queda con el mayor):

```
Original:         [0  -0,3] [-0,6  19,5] [-1,1  0,6] [-0,4  0,6]  →  0   19,5   0,6  0,6
Corrida 1 punto:  [-1,6  0] [-0,3  -0,6] [19,5 -1,1] [0,6  -0,4]  →  0   -0,3  19,5  0,6
```

El 19,5 estaba al final de la segunda ventana y, al correr la curva un punto, **salta entero** a la tercera: la red ve otra cosa.

BlurPool **difumina antes de achicar**. Primero toma el máximo de cada punto con su vecino **sin achicar**, $m[t] = \max(h[t], h[t+1])$; después reparte cada valor con sus vecinos (pesos ¼, ½, ¼) y recién ahí se queda con uno de cada dos:

$$y[n] = \tfrac{1}{4}\, m[2n-1] + \tfrac{1}{2}\, m[2n] + \tfrac{1}{4}\, m[2n+1]$$

Con la misma estrella:

```
Original:          -0,1   14,6    5,3   0,6
Corrida 1 punto:    0      4,7   14,8   0,6
```

| | Ventana 2 | Ventana 3 |
|---|---|---|
| Pooling normal | 19,5 → −0,3 (desaparece) | 0,6 → 19,5 (aparece de golpe) |
| BlurPool | 14,6 → 4,7 (baja) | 5,3 → 14,8 (sube) |

Con BlurPool el tránsito **ya estaba repartido** entre las dos ventanas y, al correr la curva, **se traspasa de a poco**. (Analogía: al achicar una foto con líneas muy finas, las líneas aparecen o desaparecen según cómo caigan en los píxeles; si primero se desenfoca un poco, se ve estable.) Es la técnica de Zhang (2019); en el código, `BlurPool1d` de [src/models_cnn.py](src/models_cnn.py).

**BlurPool solo no basta**, y conviene decirlo:

| | Sin correr | Corrida 1 punto | Promedio de todas las posiciones |
|---|---|---|---|
| Red sin BlurPool | 0,349 | 0,122 | 0,061 |
| Red con BlurPool (de a 2) | 0,248 | 0,179 | 0,152 |

Los números cambian **mucho menos** de una posición a otra, pero todavía cambian. Por eso se agrega el TTA.

#### Parte 2: TTA (promediar sobre los 8 desplazamientos)

**TTA** = *Test-Time Augmentation*, "augmentation al momento de predecir". A diferencia de la augmentation normal (que se usa **al entrenar**, para que la red **aprenda**), el TTA se usa **al predecir**: se le **pregunta 8 veces** a la red por la misma estrella y se promedian las respuestas:

$$\hat p(z) = \frac{1}{8} \sum_{s=0}^{7} f\big(\text{desplazar}(z, s)\big)$$

**Ejemplo:** la red da 0,30 / 0,25 / 0,35 / 0,28 / 0,32 / 0,27 / 0,31 / 0,29 para las 8 versiones; la predicción final es el promedio, 0,30.

**Por qué la hace exactamente invariante:** si alguien corre la curva un punto antes de dársela a la red, las 8 versiones pasan a ser "corrida 1, 2… 8". Pero "corrida 8" calza con la grilla igual que "corrida 0". Son **las mismas 8 versiones, en otro orden**, y el promedio da lo mismo. Es invariante **por construcción**. (Analogía: tomarle la prueba al alumno con las preguntas en todos los órdenes posibles y promediar sus notas.)

**¿Para qué BlurPool, si el TTA ya garantiza la invariancia?** El TTA garantiza que la **respuesta** no dependa de la posición, pero solo promedia lo que la red sabe. BlurPool hace que la red **aprenda mejor**: como su respuesta casi no cambia con la posición, no puede apoyarse en trucos de alineación al entrenar.

**Resultado:** la CNN invariante (BlurPool + TTA) da **0,161**: más bajo que 0,349, pero **real**, y más del doble del número honesto de la red anterior (0,061). Con las 23 features (red híbrida) y augmentation llega a 0,250 en los 5 primeros folds: es la **CNN final**.

**Para decirlo (~50 s):**
> "El siguiente problema no venía de los datos, sino de la propia red. Una CNN entrenada sin augmentation daba 0,349, sospechosamente alto. Corrimos la curva un punto y bajó a 0,12; probándola en todas las posiciones posibles y promediando, a 0,06. La red tiene capas de pooling, que achican la curva en ventanas de posición fija: eso es su grilla. Y había aprendido detalles que solo funcionaban cuando la curva calzaba de una forma con esa grilla. Un tránsito puede caer en cualquier posición, así que necesitábamos una red invariante: que su predicción no cambie si la curva se corre. Y no podíamos quedarnos con la posición que daba mejor, porque eso sería elegir el artefacto. La solución tuvo dos partes: BlurPool, que difumina la curva antes de achicarla, para que correrla cambie poco lo que ve la red; y TTA: al predecir, le mostramos la misma estrella en las 8 posiciones posibles y promediamos. La CNN invariante da 0,161: más bajo, pero es un resultado real."

**Si te preguntan:**
- *"¿Por qué 64 y después 8?"* → "La primera red agrupa los puntos de a 4, tres veces: 4 × 4 × 4 = 64 posiciones distintas. La final agrupa de a 2: 2 × 2 × 2 = 8."
- *"¿Esto es otra fuga?"* → "No exactamente: una fuga viene del dataset; esto es un artefacto de la red. Pero el efecto es parecido: un resultado que no viene de los tránsitos."

---

## Parte 4. Resultados

*Presenta **Matías** · diapositivas 17 a 19 · unos 2,5 minutos.*

### Diapositiva 17 · Resultados en validación cruzada

**Qué muestra:** cuánto le va a cada modelo en la [[#^validacion-cruzada|validación cruzada]] 5×5 (25 folds), con los datos limpios. Cada barra es el PR-AUC promedio en los 25 folds. Recuerda: el PR-AUC mide qué tan bien el modelo pone a las estrellas con planeta arriba de la lista; 1 es perfecto y **el azar da 0,007**. Detalles: notebook [11_mejoras_limpio](notebooks/11_mejoras_limpio.ipynb) y `results/07_comparacion_limpio.csv`.

| Modelo | Original (con fuga) | **Limpio** | Qué es |
|---|---|---|---|
| **Ensamble CNN final + RF (principal)** | — | **0,259** | Combina la CNN y el Random Forest (abajo) |
| CNN final (híbrida e invariante) | — | 0,238 | Curva + 23 features, con BlurPool y TTA |
| RF + búsqueda del período (23 features) | — | 0,217 | Las 18 features + 5 de la búsqueda con repetición exigida |
| XGBoost + búsqueda del período (23) | — | 0,185 | Otro modelo de árboles, mismas 23 |
| XGBoost (18 features) | 0,377 | 0,181 | |
| KNN | 0,378 | 0,170 | |
| Random Forest (18 features) | 0,394 | 0,161 | El modelo base |
| LDA | 0,196 | 0,144 | |
| Regresión logística L2 | 0,287 | 0,104 | |
| SVM | 0,140 | 0,052 | |

**0,259 es unas 35 veces el azar** (0,259 / 0,007 ≈ 37). La columna "original" tiene la fuga; **la que vale es la limpia**.

#### El ensamble, paso a paso

Cada modelo produce una **lista ordenada** de las estrellas (un [[#^ranking|ranking]]), de la más a la menos probable de tener planeta. El ensamble **promedia el puesto** de cada estrella en las dos listas:

$$s(i) = \frac{\text{rango}_{\text{CNN}}(i) + \text{rango}_{\text{RF}}(i)}{2n}$$

donde $n$ es el número de estrellas que se ordenan y $\text{rango}(i)$ es la posición de la estrella $i$ (1 = la menos sospechosa, $n$ = la más). Dividir por $n$ deja el puntaje entre 0 y 1. Código: `rank_average` en [src/evaluation.py](src/evaluation.py). Los rangos se calculan **dentro de cada fold** (y en la prueba, dentro de las 570 estrellas de prueba).

**Ejemplo.** Seis estrellas; tienen planeta **A y D**. (Aquí, puesto 1 = la más sospechosa.)

| Estrella | Puesto en la CNN | Puesto en el RF | Promedio | Puesto en el ensamble |
|---|---|---|---|---|
| **A** (planeta) | 1 | 3 | 2 | **1.º** |
| **D** (planeta) | 4 | 1 | 2,5 | **2.º** |
| E | 5 | 2 | 3,5 | 3.º |
| B | 2 | 6 | 4 | 4.º |
| C | 3 | 5 | 4 | 4.º |
| F | 6 | 4 | 5 | 6.º |

La CNN sola deja a D cuarta (con B y C, falsas alarmas, arriba); el RF solo deja a A tercera (con E arriba). El ensamble pone **a los dos planetas arriba**. Funciona porque **cada modelo se equivoca en estrellas distintas**: cuando uno deja abajo a un planeta, el otro lo rescata, y una estrella sin planeta solo queda arriba si **los dos** la ponen arriba.

**¿Por qué puestos y no probabilidades?** Los dos modelos dan probabilidades en **escalas distintas** (el RF rara vez pasa de 0,3; la CNN, entrenada con peso de clase, llega a 0,9). Promediarlas directamente dejaría dominar a la CNN. Con los puestos los dos pesan lo mismo. Además, el PR-AUC solo mira el **orden**.

**¿Por qué justo estos dos?** Miran cosas distintas: el RF solo ve las 23 features; la CNN ve **la curva completa** además de las features. Un caso real: un planeta de la prueba lo encuentra la curva (la CNN lo pone 4.º) y el RF lo deja 63.º; en el ensamble sube.

#### Las tres tarjetas

**1. Empate estadístico.** Con el [[#^t-test-corregido|t-test corregido]] (la prueba que dice si una diferencia puede ser suerte, diapositiva 12), los tres mejores **no se distinguen**. Con 37 planetas, diferencias de 0,02–0,04 no se pueden confirmar. Hay que decir "el ensamble es el más alto, pero los tres están empatados", no "el ensamble es mejor".

**2. Sin los folds de selección ([[#^sesgo-seleccion|sesgo de selección]]).** Antes de elegir la CNN final probamos varias versiones y nos quedamos con la mejor **en los 5 primeros folds** (la CV 5×1). Esos 5 folds también están dentro de los 25, así que favorecen a la CNN: fue elegida justo porque le fue bien ahí. Es como tirar 5 veces al arco, quedarte con el mejor tiro y contarlo en tu promedio. Para corregirlo medimos **solo con los otros 20 folds**:
- Ensamble: 0,273
- CNN: 0,235
- RF: 0,232

Ahí la CNN y el RF **empatan**: la ventaja de la CNN venía de los folds con que se eligió. El ensamble **sigue arriba** (gana al RF en esos 20 folds con Wilcoxon p = 0,021; con el t corregido, p = 0,35), lo que respalda haberlo elegido. **El ensamble se eligió como modelo principal ANTES de mirar la prueba.**

**3. Con el umbral de la CV.** El modelo da un puntaje; para decir "planeta" o "no planeta" hay que elegir un **corte** ([[#^umbral|umbral]]). Lo elegimos en la validación cruzada (el que maximiza F1 en las predicciones fuera de fold), nunca mirando la prueba. Con ese corte:
- **Precisión 0,34:** de cada 3 estrellas que el modelo marca como "planeta", **1 lo es de verdad**.
- **Recall 0,28:** encuentra **más o menos 1 de cada 4 planetas** (10 de 37).

**Para decirlo (~40 s):**
> "En validación cruzada, con los datos limpios, el mejor es el ensamble de la CNN y el Random Forest, con un PR-AUC de 0,259: unas 35 veces el azar. El ensamble combina los dos ordenando las estrellas según cada modelo y promediando el puesto, y funciona porque se equivocan en estrellas distintas. La CNN y el Random Forest con las features nuevas quedan cerca, y estadísticamente los tres están empatados: con 37 planetas no alcanza para separarlos. Como la CNN se eligió mirando los primeros 5 folds, medimos también sin ellos: ahí la CNN y el Random Forest empatan, y el ensamble sigue arriba. Por eso lo elegimos como modelo principal. Con el umbral de la validación, una de cada tres alarmas es un planeta real."

### Diapositiva 18 · Resultado en el conjunto de prueba

Evaluación única ([scripts/evaluate_test.py](scripts/evaluate_test.py), `results/12_test_limpio/`): 5 planetas entre 570 estrellas. **Se hizo una sola vez, con el modelo y el umbral ya decididos**, y el script se niega a repetirla.

| Modelo | PR-AUC [intervalo 95%] | Planetas detectados | Precisión | Puesto de los 5 planetas |
|---|---|---|---|---|
| **Ensamble (principal)** | **0,386 [0,06; 0,83]** | 2 de 5 | 0,40 | 1, 3, 22, 38, 211 |
| CNN final | 0,565 [0,14; 1,0] | 3 de 5 | 0,50 | 1, 2, 4, 76, 239 |
| XGBoost | 0,435 [0,04; 0,82] | 2 de 5 | 0,29 | 1, 2, 47, 48, 167 |
| Random Forest | 0,370 [0,04; 0,83] | 2 de 5 | 0,50 | 1, 3, 30, 63, 231 |

**Cómo se lee la línea de puntos de la diapositiva:** se ordenan las 570 estrellas de prueba según el ensamble y se marca dónde quedó cada planeta: puestos 1, 3, 22, 38 y 211. Dos planetas quedan entre las 3 estrellas más sospechosas de 570.

**El intervalo de confianza por [[#^bootstrap|bootstrap]]:** con solo 5 planetas, el PR-AUC depende muchísimo de dónde cae cada uno. Para medir esa incertidumbre se **remuestrea** la prueba 1.000 veces: cada vez se sacan al azar, con reemplazo, 5 planetas de los 5 y 565 estrellas sin planeta de las 565 (algunos se repiten y otros no salen), y se recalcula el PR-AUC. El intervalo del 95 % va del percentil 2,5 al 97,5 de esos 1.000 valores. Código: `bootstrap_ci` en [src/evaluation.py](src/evaluation.py).

**Cómo leerlo:** los intervalos van de casi 0 a casi 1 en todos los modelos y se traslapan completamente. **La prueba confirma que el modelo funciona, pero no permite decir cuál es mejor.** Que la CNN haya salido más alta no justifica cambiar la elección: sería elegir mirando la prueba. Todos encuentran 2 planetas en los 3 primeros puestos (los de señal fuerte), y hay un planeta que **ningún** modelo ve (diapositiva 21).

**Para decirlo:**
> "En la prueba, que usamos una sola vez, el ensamble pone dos planetas en los puestos 1 y 3 de 570, y con el umbral de la validación detecta 2 de 5. Pero con 5 planetas los intervalos de confianza van de casi 0 a casi 1: la prueba confirma que el modelo funciona, pero no permite decir cuál es mejor."

### Diapositiva 19 · Ablación: qué decisiones importan

Una [[#^ablacion|ablación]] cambia **una sola decisión** respecto de la base y mide el efecto, fold a fold, con la diferencia pareada media:

$$\bar\Delta = \frac{1}{25} \sum_{k=1}^{25} \big(\text{PR-AUC}_k[\text{variante}] - \text{PR-AUC}_k[\text{base}]\big)$$

En palabras: en cada uno de los 25 folds se resta el PR-AUC de la versión modificada menos el de la base (mismas estrellas, así que lo fácil o difícil del fold se cancela), y se promedian las 25 restas. Si $\bar\Delta$ es negativo, la decisión que se quitó ayudaba. También se cuenta en cuántos de los 25 folds mejora. Código: [scripts/run_ablation.py](scripts/run_ablation.py). Notebook: [07_ablacion](notebooks/07_ablacion.ipynb), que muestra las dos versiones de los datos lado a lado.

**Cada familia de features sola** (Random Forest, PR-AUC):

| Familia | Original | Limpio | Lectura |
|---|---|---|---|
| Estadísticos (8) | 0,045 | 0,038 | casi nada |
| Fourier (4) | 0,151 | 0,028 | **era la fuga** |
| BLS (6) | 0,347 | 0,161 | lo que aporta |
| Todas (18) | 0,394 | 0,161 | |

**Lectura de la tabla:** Fourier pasa de 0,151 a 0,028 al quitar la fuga: lo que "aportaba" era la señal de 4 ciclos por día de los bloques. Casi todo lo útil viene del BLS.

**Lo que más pesa es quitar la tendencia:** sin ella, el Random Forest cae de 0,161 a 0,110 y XGBoost, de 0,181 a 0,078.

**La única mejora que funcionó:** exigir que el tránsito se repita al buscar el período (diapositiva 10): Random Forest de 0,161 a 0,217, mejor en 19 de 25 folds.

**Todo lo demás que se probó** (se reporta igual, porque los resultados negativos también son resultados):
- Ventana más larga para quitar la tendencia, quitar el recorte de picos, quitar la ponderación de clases (casi no cambia nada en los árboles), suponer otra cadencia (15 o 60 minutos; 30 es la mejor en los datos limpios) y limitar los períodos a 15 días.
- **Features de consistencia (7):** ¿las caídas pares e impares tienen la misma profundidad? ¿hay un segundo eclipse? ¿todo depende de una sola caída? Sirven para descartar estrellas dobles. **No aportaron.**
- **Grilla de períodos más fina:** casi nada.
- **Arquitecturas de CNN** (más profunda, filtros más anchos).
- **Ajuste de [[#^hiperparametro|hiperparámetros]]** con [[#^validacion-anidada|validación anidada]]: **empeoró**. Con ~10 planetas por fold interno, elegir hiperparámetros es elegir ruido. Se descartó.
- **Vista plegada** con una [[#^feedforward|red feedforward]]: peor que las features ([[#Vista plegada|respaldo]]).

**Qué conclusiones del informe de avance sobreviven a la fuga:** que quitar la tendencia es la decisión que más pesa, que el peso de clase casi no importa y que la cadencia sí importa. No sobreviven las conclusiones sobre la CNN original, que aprovechaba la fuga.

**Para decirlo:**
> "La ablación cambia una decisión a la vez y compara fold a fold con la base. Dos lecciones: lo que aportaba Fourier en el informe de avance era la fuga, porque sin ella cae al nivel de los estadísticos; y casi todo lo útil viene del BLS. Lo que más pesa es quitar la tendencia, y la única mejora que funcionó fue exigir que el tránsito se repita al buscar el período."

---

## Parte 5. Análisis y cierre

*Presenta **Matías** · diapositivas 20 a 24 · unos 2,5 minutos.*

### Diapositiva 20 · Interpretabilidad

Código: [src/interpretability.py](src/interpretability.py) y [scripts/interpret_cnn.py](scripts/interpret_cnn.py). Notebook: [12_interpretabilidad_limpio](notebooks/12_interpretabilidad_limpio.ipynb).

#### Importancia por permutación

**La idea:** si un modelo depende de una parte de su entrada, **desordenarla** debería empeorarlo. "Desordenar" (permutar) es mezclar esa parte entre las estrellas: a cada estrella le toca la curva (o las features) de otra estrella al azar, mientras el resto queda igual. Así esa parte deja de tener relación con la respuesta.

$$I_g = \text{PR-AUC}(X) - \text{PR-AUC}(X \text{ con el grupo } g \text{ permutado})$$

En palabras: la importancia del grupo $g$ es cuánto cae el PR-AUC al desordenarlo. Si cae mucho, el modelo dependía de él.

**En la CNN final** (CV 5×1):
- Sin tocar nada: **0,250**.
- Desordenando las 23 features: **0,047** (casi el azar) → $I = 0{,}20$.
- Desordenando la curva: **0,151** → $I = 0{,}10$.

La red se apoya **sobre todo en las features**, pero la curva suma unos 0,10 y aporta algo distinto: gracias a ella encuentra un planeta de la prueba que el Random Forest deja en el puesto 63 (la CNN, en el 4). **Por eso el ensamble mejora al Random Forest.**

**En el Random Forest**, lo que más importa son dos features del BLS (`blsm_second_ratio`, el $r_2$ de la diapositiva 10, y `bls_power_ratio`). La que era la primera en los datos originales (la frecuencia de la señal más fuerte de la FFT, `fft_peak_freq`) ahora no importa nada: **confirma que su importancia venía de la fuga**.

#### Grad-CAM

El [[#^interpretabilidad|Grad-CAM]] es un mapa de **qué partes de la curva empujaron la predicción hacia "planeta"**:

$$L[t] = \text{ReLU}\Big(\sum_c \alpha_c\, A_c[t]\Big), \qquad \alpha_c = \text{promedio}_t \frac{\partial p}{\partial A_c[t]}$$

**Cómo se lee:**
- $A_c[t]$ es la respuesta del filtro $c$ de la última capa convolucional en la posición $t$ (lo que "vio" ese filtro ahí).
- $\frac{\partial p}{\partial A_c[t]}$ es la derivada: cuánto subiría la probabilidad de planeta $p$ si esa respuesta subiera un poco. Su promedio, $\alpha_c$, dice **cuánto importa el filtro $c$** para decir "planeta".
- Se suman las respuestas de todos los filtros, cada una pesada por su importancia, y la ReLU deja solo lo que empuja hacia "planeta". El resultado $L[t]$ es alto donde la red "miró".

**Resultado:** la atención de la CNN **no se concentra en los tránsitos** del BLS: la concentración es ×1,0, igual que al azar (×1 = sin preferencia). Es una lectura cualitativa: con un punto cada 6 horas y tres poolings, el mapa tiene una resolución de unos 2 días, y la prueba tiene solo 5 planetas ([[#Grad-CAM de la CNN final|respaldo]]).

**Para decirlo:**
> "Para entender en qué se apoyan los modelos desordenamos partes de la entrada. Si desordenamos las features, la CNN cae casi al azar; si desordenamos la curva, baja menos. Se apoya sobre todo en las features, pero la curva aporta algo distinto: encuentra un planeta que el Random Forest no ve, y por eso el ensamble mejora. El Random Forest, sin la fuga, se apoya en la búsqueda del período, y la feature de Fourier, que era la primera con la fuga, ya no importa."

### Diapositiva 21 · Análisis de errores

**¿Por qué se escapan planetas?** Fuera de fold (es decir, cada estrella evaluada por un modelo que no la vio), el ensamble detecta 10 de 37 planetas (el Random Forest 8 y la CNN 7).

**Los que se escapan** tienen features BLS iguales a las de una estrella sin planeta: el BLS no encuentra su período. Las fórmulas de la diapositiva explican por qué:

$$N_{\text{tr}} \approx \frac{66 \text{ días}}{P}, \qquad \text{SNR} \approx \frac{\delta}{\sigma} \sqrt{N_{\text{tr}} \cdot \frac{d}{\Delta t}}$$

**Cómo se leen:**
- $N_{\text{tr}}$ = cuántos tránsitos caben en la curva. La curva dura unos 66 días: un planeta de período $P = 5$ días pasa unas **13** veces; uno de $P = 25$ días, solo **2 o 3** (66/25 ≈ 2,6).
- $N_{\text{tr}} \cdot d/\Delta t$ es cuántos **puntos** caen dentro de los tránsitos ($d$ = duración del tránsito, $\Delta t$ = 6 horas entre puntos).
- El SNR (qué tan clara es la caída, diapositiva 10) crece con la **raíz** de ese número: al promediar más puntos, el ruido $\sigma$ se cancela y la caída $\delta$ queda. Con 2 tránsitos en vez de 13, hay unas 6 veces menos puntos y el SNR es unas 2,5 veces menor ($\sqrt{6} \approx 2{,}5$).

Es como reconocer un tambor que suena dos veces en una calle ruidosa. **El cuello de botella es encontrar el período, no el clasificador**: si el BLS no encuentra la repetición, las features de esa estrella son iguales a las de una sin planeta, y ningún clasificador puede distinguirlas.

**Las falsas alarmas** se parecen a estrellas dobles (binarias eclipsantes): período corto, muchas caídas y SNR alto. Una estrella doble produce caídas reales y periódicas, pero no es un planeta.

**El planeta de la prueba que nadie encuentra** tiene caídas de solo 1 o 2 mediciones (menos de 1 hora). El promedio de 6 horas las diluye unas 12 veces (diapositiva 15: con $D$ = 0,5 h, $D/6 = 1/12$). **Es un costo de la corrección de la fuga**, y se reporta como limitación.

**Para decirlo:**
> "Los planetas que se escapan tienen features iguales a las de una estrella sin planeta: el BLS no encuentra su período. En 66 días, un planeta de período largo pasa solo 2 o 3 veces, y la claridad de la señal crece con la raíz del número de tránsitos: con tan pocas repeticiones, el ruido compite con la señal. El cuello de botella es encontrar el período, no el clasificador. Y hay un planeta que nadie encuentra porque sus tránsitos son tan cortos que el promedio de 6 horas los diluye."

### Diapositiva 22 · Comparación con el informe de avance

| Modelo (PR-AUC) | Avance | Final (limpio) |
|---|---|---|
| Random Forest, 18 features | 0,394 | 0,161 |
| Random Forest, 23 features | — | 0,217 |
| CNN 1D | 0,27 (5 folds) | 0,238 |
| Mejor modelo | 0,394 (RF) | 0,259 (ensamble) |

- **Los números bajan porque los del avance estaban inflados por la fuga de los bloques**, que encontramos después. No es que los modelos empeoraran: es que la evaluación ahora es honesta.
- Todo lo comprometido en el avance (augmentation, ablación, interpretabilidad, umbral elegido en la validación y sensibilidad a la cadencia) está hecho y en el informe final. La rúbrica descuenta 20 puntos si el informe final no es consistente con el de avance; por eso el [informe final](report/final/informe_final.pdf) tiene una tabla "Por qué cambian los números".
- El 99,62 % de accuracy publicado para este dataset (Priyadarshini y Puri) no es comparable: la accuracy no sirve con este desbalance (decir "sin planeta" siempre ya da 99,3 %), y no considera las fugas.

**Para decirlo:**
> "Comparado con el informe de avance, los números bajan: el Random Forest pasa de 0,39 a 0,16. No es que el modelo empeorara: los del avance estaban inflados por la fuga de los bloques. Todo lo comprometido en el avance está hecho, y el informe final explica por qué cambia cada número."

### Diapositiva 23 · Conclusiones y trabajo futuro

**Las cuatro conclusiones de la diapositiva:**
1. **El dataset tiene dos fugas de información.** Con una evaluación honesta, el problema es mucho más difícil de lo que sugiere la literatura.
2. **Lo valioso son el preprocesamiento y las features del BLS**; el clasificador importa poco (un KNN simple empata con el Random Forest).
3. **Una CNN sobre la curva debe ser invariante a la posición**; combinada con las features y el Random Forest, suma.
4. **El cuello de botella es encontrar el período** de los tránsitos.

**Lo que NO podemos afirmar:**
- Que la CNN sea mejor que el Random Forest, ni al revés: en los folds que no se usaron para elegir, empatan.
- Que el ensamble sea "el mejor demostrado": tiene la media más alta y gana en la mayoría de los folds, pero con la prueba conservadora no es significativo.
- Qué modelo es mejor en la prueba: tiene solo 5 planetas.

**¿Son buenos los resultados?** Para responder preguntas difíciles:
- **Bien controlado:** no hay fuga entre folds (la limpieza y las features se calculan estrella por estrella, y lo que se ajusta con los datos se ajusta solo dentro de cada fold); las dos fugas del dataset están corregidas y verificadas; todos los modelos usan la misma partición; el umbral se eligió en la validación y la prueba se tocó una sola vez; reportamos todo lo probado.
- **Posiblemente optimista:** la CNN final y las features de la búsqueda del período se eligieron mirando la misma validación cruzada (por eso conviene la estimación sin los folds de selección). Queda una señal mínima de "campaña" (0,030 contra 0,007 del azar), muy por debajo de los modelos.
- **Posiblemente pesimista:** al promediar en bloques de 6 horas se pierden los tránsitos muy cortos, y no se ajustaron hiperparámetros (se probó y empeoró).
- **¿Es "alto" un PR-AUC de 0,26?** Es unas 35 veces mejor que el azar, pero lejos de un detector perfecto: se escapan unos 3 de cada 4 planetas con el umbral elegido. **El mensaje del proyecto:** con una evaluación honesta, el problema es mucho más difícil de lo que sugieren los "99 % de accuracy" publicados.

**Trabajo futuro:**
- Inyectar tránsitos falsos, de período y profundidad conocidos, en estrellas sin planeta y medir cuántos se recuperan: diría cuánto mejoraría el modelo si se arreglara la búsqueda del período.
- Buscadores con la forma real del tránsito (TLS) en vez de una caja.
- Procesos gaussianos para modelar la variabilidad de la estrella antes de buscar tránsitos.
- Usar los datos originales de Kepler a resolución completa, sin la fuga, y conseguir más ejemplos con planeta.

**Para decirlo:**
> "Cuatro conclusiones. Uno: el dataset tiene dos fugas, y con una evaluación honesta el problema es mucho más difícil de lo que sugiere la literatura. Dos: lo valioso son el preprocesamiento y las features del BLS; el clasificador importa poco. Tres: una CNN sobre la curva tiene que ser invariante a la posición, y combinada con el Random Forest suma. Cuatro: el cuello de botella es encontrar el período. Como trabajo futuro, inyectar tránsitos falsos para medir cuánto se ganaría arreglando esa búsqueda."

### Diapositiva 24 · Gracias

Cierre y preguntas. Para las preguntas hay 6 diapositivas de respaldo (sección siguiente), y en el guion hay una tabla con las preguntas probables y qué diapositiva mostrar.

---

## Respaldo para preguntas

Estas 6 diapositivas van después de "Gracias" y solo se muestran si preguntan. Las dos últimas tienen el pipeline en **pseudocódigo**.

### Contrastes de hipótesis

Notebook: [09_modelos_ramo](notebooks/09_modelos_ramo.ipynb) (datos originales) y [scripts/contrast_limpio.py](scripts/contrast_limpio.py) (datos limpios, `results/07_contrastes_limpio.csv`). Diferencias pareadas en 25 folds contra el Random Forest con 18 features (0,161):

| Modelo | PR-AUC | Δ contra RF 18 | p t corregido | p Wilcoxon |
|---|---|---|---|---|
| Ensamble CNN + RF | 0,259 | +0,098 | 0,13 | < 0,001 |
| CNN final | 0,238 | +0,077 | 0,14 | < 0,001 |
| Random Forest, 23 features | 0,217 | +0,056 | 0,18 | 0,001 |
| XGBoost, 23 features | 0,185 | +0,024 | 0,64 | 0,10 |
| KNN (k = 15) | 0,170 | +0,009 | 0,83 | 0,75 |
| LDA con encogimiento | 0,144 | −0,017 | 0,79 | 0,38 |
| Logística L1 | 0,094 | −0,067 | 0,24 | < 0,001 |
| SVM RBF | 0,052 | −0,109 | 0,05 | < 0,001 |

- Los modelos del ramo: [[#^logistica|regresión logística]] (con [[#^regularizacion|lasso y ridge]]), [[#^lda|LDA]], [[#^knn|KNN]] y [[#^svm|SVM]]. **Un KNN simple queda cerca del Random Forest**: lo valioso son las features físicas, no el clasificador. Que la logística y el SVM queden abajo indica que la relación no es lineal (importan combinaciones como "período corto **y** muchos tránsitos").
- **Con Holm sobre las 50 comparaciones, ninguna es significativa** con el t-test corregido. Wilcoxon es más optimista porque ignora que los folds comparten datos. Con 37 planetas no hay fuerza para confirmar diferencias moderadas: los efectos grandes tienen una dirección muy consistente, pero los chicos no deben presentarse como mejoras.
- **Una lección de preprocesamiento:** transformar las features a una distribución normal hundió la logística de 0,29 a 0,10 (en los datos originales), porque aplasta las colas, y con eventos raros la señal está en los valores extremos. Se cambió a la estandarización común.

### Detectores de fuga

[scripts/check_leaks.py](scripts/check_leaks.py), `results/07_fugas.csv`. PR-AUC de cada detector (el azar da 0,007 en entrenamiento y 0,009 en prueba):

| Detector | Original | Sin repetidos | Limpio |
|---|---|---|---|
| Fracción de valores repetidos (entrenamiento / prueba) | 0,963 / 1,000 | 0,007 / 0,009 | 0,007 / 0,009 |
| Random Forest sobre la variación por posición (validación / prueba) | 1,000 / 1,000 | 0,972 / 1,000 | 0,012 / 0,022 |
| Random Forest sobre el lado de arriba de la curva (validación / prueba) | 0,018 / 0,039 | — | 0,030 / 0,010 |
| CNN base, fold 0: sin correr / corrida 1 punto | 0,392 / 0,073 | 0,326 / 0,069 | 0,414 / 0,293 |

- Quitar solo los valores repetidos no basta: la variación por posición sigue delatando a los planetas. Promediar en bloques alineados deja todos los detectores en el azar.
- **El lado de arriba de la curva** (donde no hay tránsitos) mide el "sesgo por campaña": deja una señal residual débil (0,030), muy por debajo de los modelos. No es una fuga relevante, pero tampoco es exactamente cero.

### Vista plegada

Notebook: [10_vista_plegada](notebooks/10_vista_plegada.ipynb). Código: [src/folding.py](src/folding.py) y [src/models_mlp.py](src/models_mlp.py).

Inspirados en Shallue y Vanderburg (2018), [[#^plegado|plegamos]] cada curva en el período del BLS (todas las caídas apiladas): una vista global de 201 valores y una local de 61. Se usaron como entrada de un Random Forest y de una [[#^feedforward|red feedforward]]. En los datos originales **ninguna variante superó** al Random Forest con 18 features (0,39): Random Forest sobre las vistas 0,21; red 0,11; 18 features + vistas 0,32.

**Por qué:** si el BLS se equivoca de período, la vista plegada también; lo que distingue ya está en las 6 features del BLS; y con 262 entradas y solo 37 planetas el modelo cae en [[#^sobreajuste|sobreajuste]]. Shallue y Vanderburg plegaban candidatos con el período ya bien detectado y tenían miles de ejemplos. **No se repitió en los datos limpios:** con un punto cada 6 horas, la vista local quedaría casi vacía.

### Grad-CAM de la CNN final

El [[#^interpretabilidad|Grad-CAM]] es un mapa de qué zonas de la curva empujan la predicción hacia "planeta". **No se concentra en los tránsitos** del BLS (×1,0 en planetas, igual que en estrellas sin planeta). Es una lectura cualitativa: con un punto cada 6 horas el mapa tiene una resolución de unos 2 días, y la prueba tiene solo 5 planetas. En los datos originales pasaba lo mismo: en los planetas de señal débil la red miraba tramos ruidosos, y en los de tránsitos profundos marcaba algunas caídas.

### Pseudocódigo: datos y evaluación

El pipeline completo en pseudocódigo (diapositiva de respaldo). `←` significa "se guarda en"; lo que va después de `#` es un comentario.

```
para cada estrella x:      # 3.197 mediciones
  y ← promedio_bloques(x, 12, inicio=8)   # 265 puntos, 1 cada 6 h
  y ← y − mediana_móvil(y, 9)             # quitar la tendencia
  y ← mín(y, 4σ)                          # recortar picos hacia arriba
  z ← (y − mediana(y)) / σ                # σ = 1,4826·MAD(y)
  f ← [estadísticos(z), fft(z), bls(z), bls_repetido(z)]   # 8 + 4 + 6 + 5 = 23

para rep = 1..5:           # CV 5×5, semilla 0
  para cada fold k (estratificado):
    RF  ← RandomForest(300 árboles).fit(f[≠k])
    CNN ← CNN_invariante.fit(z[≠k], f[≠k])
    s ← (rango(RF(k)) + rango(CNN(k))) / 2n
    AP[rep,k] ← PR-AUC(etiqueta[k], s)

umbral ← argmax_u F1(s_oof ≥ u)           # solo con la CV
Δ_k ← AP_A[k] − AP_B[k]                    # diferencia pareada
t ← prom(Δ) / (sd(Δ)·√(1/25 + 1/4))       # t-test corregido
prueba: UNA vez, con el umbral fijado
```

**Línea por línea:**
- **Bloque 1 (cada estrella):** es la diapositiva 15 (promedio en bloques) más la 7 (tendencia, recorte y normalización) y las 8 a 10 (features). `mediana_móvil(y, 9)` es el filtro de mediana con una ventana de 9 puntos (54 horas); `mín(y, 4σ)` corta todo lo que sube más de 4 desviaciones. Todo se hace **estrella por estrella**, así que no hay fuga entre folds.
- **Bloque 2 (validación cruzada):** `f[≠k]` significa "las features de todas las estrellas que **no** están en el fold k" (las de entrenamiento). Se entrenan los dos modelos, se predice el fold k y se combinan por rangos (diapositiva 17). `AP` es el PR-AUC (en inglés, *average precision*).
- **Bloque 3 (decisiones):** el umbral es el que maximiza F1 en las predicciones fuera de fold; las diferencias pareadas y el t corregido son los de la diapositiva 12. La prueba se usa una sola vez, al final.

### Pseudocódigo: la CNN invariante

```
red(z, f):
  h ← z
  para (c, k) en [(16,7), (32,5), (64,5)]:   # filtros, largo del filtro
    h ← ReLU(BatchNorm(conv_k(h)))
    m[t] ← máx(h[t], h[t+1])
    h ← suavizar(m, [1,2,1]/4)[::2]           # BlurPool
  g ← máx_t h                                  # global max pooling: 64 valores
  e ← ReLU(W·estandarizar(f))                  # 23 features → 32
  return σ(w·[g ; e] + b)                      # probabilidad de planeta

entrenar(Z, F, y):         # 60 épocas, lotes de 64
  repetir 60 veces, por lote:
    Z' ← desplazar_al_azar(Z)
    Z' ← invertir(Z') con prob. 0,5
    Z' ← Z' + ruido N(0; 0,1²)
    L ← −Σ [136·y·log p + (1−y)·log(1−p)]
    pesos ← Adam(pesos, ∇L)                    # lr = 0,001

predecir(z, f):            # TTA
  return (1/8)·Σ_{s=0..7} red(desplazar(z, s), f)    # 8 = 2·2·2
```

**Línea por línea:**
- **`red`:** tres bloques. En el primero hay 16 filtros de 7 puntos; en el segundo, 32 de 5; en el tercero, 64 de 5. Cada bloque hace convolución, BatchNorm (mantiene los números en una escala estable) y ReLU, y después **BlurPool**: primero el máximo de cada punto con su vecino, después el suavizado con pesos ¼, ½, ¼, y por último se queda con uno de cada dos (`[::2]`). Al final, el máximo de cada filtro en toda la curva (64 números), las 23 features pasadas por una capa de 32 neuronas, y la sigmoide da la probabilidad. Código: `CNN1D` en [src/models_cnn.py](src/models_cnn.py).
- **`entrenar`:** en cada lote, la augmentation (desplazamiento circular al azar, inversión temporal con probabilidad 0,5 y ruido gaussiano de desviación 0,1), la pérdida ponderada (136 para los planetas) y un paso de Adam. Son 60 épocas fijas, sin parar antes: con ~7 planetas por fold, decidir cuándo parar sería ruido. Código: `CNNClassifier.fit`.
- **`predecir`:** el TTA de la diapositiva 16: el promedio sobre los 8 desplazamientos posibles. Código: `CNNClassifier.predict_proba`.


---

## Anexo A. Cómo se llegó aquí, paso a paso

El orden de arriba es el de la presentación. El trabajo se hizo en este otro orden; cada paso es un commit en GitHub con el mensaje "Paso N: ...".

| Paso | Fecha | Qué se hizo | Dónde se explica |
|---|---|---|---|
| 1–2 | oct | Repositorio en GitHub y entorno de Python | Anexo C |
| 3–4 | oct | Carga, exploración y preprocesamiento | Diapositivas 4 y 7 |
| 5 | oct | Protocolo de evaluación | Diapositivas 5 y 12 |
| 6–7 | oct | 18 features, Random Forest y XGBoost | Diapositivas 8 a 10 |
| 8 | oct | CNN inicial e informe de avance | Diapositivas 11 y 22 |
| 9 | 17 nov | Augmentation en la CNN y umbral elegido en la validación | Diapositivas 11 y 12 |
| 10–11 | 17 nov | Ablación | Diapositiva 19 |
| 12 | 17 nov | Interpretabilidad y **primera fuga** | Diapositivas 13 y 20 |
| 13 | 17 nov | Modelos del ramo y pruebas estadísticas | Diapositiva 12 y respaldo |
| 14 | 17 nov | Vista plegada (resultado negativo) | Respaldo |
| 15 | 2 dic | Features de consistencia, arquitecturas, CNN híbrida y ajuste anidado | Diapositivas 11 y 19 |
| 16 | 2 dic | **Segunda fuga** y datos limpios | Diapositivas 14 y 15 |
| 17 | 2 dic | Búsqueda del período con repetición exigida y CNN invariante | Diapositivas 10 y 16 |
| 18 | 3 dic | CNN final, ensamble y evaluación única en la prueba | Diapositivas 17 y 18 |
| — | 3 dic | Revisión del repositorio: sesgo de selección y sesgo por campaña | Diapositiva 17 y respaldo |
| 19 | 3 dic | Interpretabilidad con el modelo final | Diapositivas 20 y 21 |
| 20 | 3 dic | Notebooks 07 y 11 y figuras de los datos limpios | Diapositivas 17 y 19 |
| 21 | 3 dic | Informe final | Diapositiva 22 |
| 22 | 3 dic | README | Anexo C |
| 23 | 4 dic | Presentación y guion | Este documento |
| 24 | 4 dic | Este documento en GitHub | — |
| 25 | 4 dic | Este documento en el orden de la presentación | — |
| 26 | 4 dic | Fórmulas y pseudocódigo en la presentación; este documento ampliado con explicaciones desde cero | Diapositivas 11 a 21 y respaldo |

---

## Anexo B. Mapa del proyecto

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

## Anexo C. Cómo ejecutar el proyecto

**Las herramientas.** [[#^git|Git]] es un programa que guarda el historial de todo lo que se hace, y [[#^github|GitHub]] es la página donde ese historial se sube y se comparte. La carpeta del proyecto junto con su historial se llama [[#^repositorio|repositorio]]; está en https://github.com/n0eli4/inf396-exoplanetas. Cada paso terminado es un [[#^commit|commit]] que se sube con un [[#^push|push]]. El archivo [.gitignore](.gitignore) le dice a Git qué **no** subir (los CSV de datos, el entorno virtual y archivos temporales).

Un [[#^entorno-virtual|entorno virtual]] es una carpeta (`.venv`) con una copia aislada de Python y solo las librerías de este proyecto. Las librerías están en [requirements.txt](requirements.txt), **con la versión exacta** con que se calcularon los resultados, porque con otras versiones los números cambian un poco:
- `numpy`, `pandas`, `scipy`: manejar números y tablas.
- `scikit-learn`: modelos clásicos y métricas. `xgboost`: el modelo XGBoost.
- `astropy`: contiene el algoritmo BLS.
- `torch` (PyTorch): la red neuronal.
- `matplotlib`, `jupyter`: gráficos y notebooks.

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

## Anexo D. Qué falta

El detalle con tiempos está en [pendientes.md](pendientes.md). En resumen (unas 2 horas de trabajo):

1. **Presentación:** revisar las diapositivas y el guion, confirmar el reparto entre Noelia y Matías y **ensayar**. Hay que bajar de 16 a 15 minutos como máximo (por ejemplo, saltándose la diapositiva de contenido).
2. **Informe final:** una relectura de Noelia.
3. **Opcional:** el experimento de inyección y recuperación del trabajo futuro (diapositiva 23).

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
- **Fold:** cada una de las partes de la validación cruzada; también, la ronda en que esa parte hace de examen. ^fold
- **Fuera de fold (out of fold):** la predicción de una estrella hecha por el modelo que no la vio al entrenar. ^oof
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
- **FFT (transformada de Fourier):** descompone una señal en ritmos y entrega un gráfico de barras: cuánto hay de "algo que se repite 1 vez al día", "2 veces al día", etc. ^fft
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
- **Max pooling:** acortar la señal dividiéndola en **ventanas** de pocos valores seguidos (*pooling windows*) y quedándose con el mayor de cada una. Las ventanas están en posiciones fijas y arman una "grilla": qué valores quedan juntos depende de dónde empieza la curva. ^pooling
- **Grilla (de la red):** la división fija en ventanas que hace el pooling. Con 3 poolings de a 2, la curva puede calzar de 2 × 2 × 2 = 8 formas distintas con la grilla. ^grilla
- **Invariancia:** que la predicción no cambie si la curva se corre unos puntos. ^invariancia
- **Artefacto:** un resultado que viene del método o de la herramienta, no de lo que se quiere medir. ^artefacto
- **Sigmoide (σ):** función que convierte cualquier número en uno entre 0 y 1: $\sigma(u) = 1/(1 + e^{-u})$. ^sigmoide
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

