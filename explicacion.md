# Explicación del proyecto, en el orden de la presentación

Este documento explica **todo el proyecto desde cero**, sin asumir que conoces ciencia de datos. Está pensado para alguien que sabe matemáticas de primeros años de universidad (promedios, desviación estándar, funciones, algo de probabilidades) pero que no es experto en programación ni en machine learning.

**Cómo leerlo**
- **Sigue el mismo orden que la presentación**: cada sección corresponde a una diapositiva (o a un par de ellas) y lleva su número. Sirve para preparar lo que se dice en cada una y para responder preguntas.
- **El cambio de presentador está marcado** entre la diapositiva 12 y la 13: Noelia presenta las partes 1 y 2 (diapositivas 1 a 12) y Matías las partes 3, 4 y 5 (diapositivas 13 a 24).
- Cada palabra técnica aparece **como enlace** la primera vez que sale en una sección: haz clic (o pasa el mouse encima) y te lleva a su definición en el [[#Glosario|glosario]] del final. Los enlaces usan el formato de Obsidian.
- Cada vez que digo "esto se hace en tal archivo", el nombre del archivo es un enlace: haz clic para abrirlo.
- Las fórmulas son pocas y cortas, y **siempre van seguidas de su explicación en palabras**. Si no te interesa la matemática, puedes saltártelas sin perder el hilo.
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
7. [[#Respaldo para preguntas|Respaldo para preguntas]] (4 diapositivas que solo se muestran si preguntan)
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
- [[#^random-forest|Random Forest]]: cientos de árboles que **votan**.
- [[#^xgboost|XGBoost]]: árboles en secuencia, donde cada uno corrige los errores de los anteriores.
- Para el desbalance usamos [[#^ponderacion|ponderación de clases]]: equivocarse con una estrella con planeta "cuesta" unas 136 veces más.
- Para comparar, también se probaron los modelos vistos en el ramo: regresión logística, LDA, KNN y SVM ([[#Contrastes de hipótesis|respaldo]]).

### Diapositiva 9 · Rama A: qué mide cada familia

1. **Estadísticos (8):** la caída más profunda, los [[#^percentil|percentiles]] bajos, la [[#^asimetria|asimetría]], la [[#^curtosis|curtosis]] y cuántos puntos caen muy por debajo de lo normal. Las dos más intuitivas, que son las de la diapositiva:
   - Asimetría: $\gamma_1 = \frac{\text{promedio}[(z - \mu)^3]}{\sigma^3}$, con $\mu$ el promedio y $\sigma$ la desviación estándar. Al elevar al cubo, los puntos muy bajos pesan muchísimo, así que la cola de puntos bajos que deja un tránsito (en rojo en el histograma de la diapositiva) la vuelve **negativa**.
   - $N_{-3}$: cuántos puntos tienen $z < -3$, o sea, cuántos están a más de 3 desviaciones bajo lo normal.
2. **[[#^fft|Fourier]] (4):** toda curva se puede escribir como una suma de ondas, $z(t) = \sum_f A_f \cos(2\pi f t + \varphi_f)$, donde $A_f$ dice cuánto pesa la onda de [[#^frecuencia|frecuencia]] $f$ (en ciclos por día). Guardamos la frecuencia más fuerte (el pico rojo del dibujo), cuánto destaca sobre las demás y cuánta energía hay en ritmos lentos (menos de 0,5 ciclos por día) y rápidos (más de 1). Sirve para reconocer estrellas que oscilan. Un tránsito es una caída angosta, no una onda, así que su pico queda difuso: ayuda poco.
3. **BLS (6) + repetición (5):** el período, la duración, la profundidad, qué tan clara es la caída, cuánto destaca y cuántos tránsitos caben. Diapositiva siguiente.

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

**El ensamble.** Cada modelo ordena las estrellas de la más a la menos sospechosa (un [[#^ranking|ranking]]), y se promedia la posición de cada estrella en los dos rankings (el de la CNN y el del Random Forest). Se promedian posiciones y no probabilidades porque los dos modelos dan puntajes en escalas distintas; el orden, en cambio, es comparable, y es justo lo que mide el PR-AUC. No aprende nada nuevo: combina dos formas distintas de mirar la misma estrella.

### Diapositiva 12 · Protocolo de evaluación

**Este es el paso que hace seria la comparación.** Código: [src/evaluation.py](src/evaluation.py).

1. **Separar entrenamiento y prueba.** Un modelo se evalúa con estrellas que **no vio** al entrenar; si no, estaría "recitando de memoria". El conjunto de prueba oficial tiene solo 5 planetas: si un modelo acierta uno más o uno menos, el resultado cambia un 20%. Por eso **la prueba solo confirma al final; nunca se usa para decidir**.
2. **[[#^validacion-cruzada|Validación cruzada]].** Partimos el entrenamiento en 5 partes ([[#^fold|folds]]). Entrenamos con 4 y evaluamos con la 5ª, rotando. Se repite 5 veces con particiones distintas: **5 × 5 = 25 evaluaciones** por modelo, como rendir 25 pruebas de práctica distintas.
3. **Comparar fold a fold.** Todos los modelos usan **exactamente la misma partición**. Para comparar dos modelos A y B se calcula, en cada fold $k$, la [[#^diferencia-pareada|diferencia pareada]]:
   $$\Delta_k = \text{PR-AUC}_{A,k} - \text{PR-AUC}_{B,k}, \qquad k = 1, \dots, 25$$
   Como los dos usaron el mismo fold, lo fácil o difícil que sea ese fold se cancela en la resta.
4. **¿La diferencia es real?** Una [[#^p-valor|prueba de hipótesis]] responde si la diferencia podría ser solo suerte. Usamos el [[#^t-test-corregido|t-test corregido de Nadeau y Bengio]]:
   $$t = \frac{\text{promedio de } \Delta}{s \cdot \sqrt{1/25 + 1/4}}$$
   donde $s$ es la desviación estándar de las 25 diferencias. Un t-test común usaría solo $1/25$. El $1/4$ extra (datos de validación sobre datos de entrenamiento: 1/5 contra 4/5) corrige que los 25 folds **no son independientes**, porque comparten datos de entrenamiento. Con él, el error crece unas 2,7 veces y el p-valor deja de ser demasiado optimista. También se reporta la prueba de [[#^wilcoxon|Wilcoxon]] (más optimista) y, como se hacen muchas comparaciones a la vez, se ajusta con [[#^holm|Holm]].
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

Una [[#^fuga|fuga de información]] es una pista en los datos que delata la respuesta sin tener que ver con el fenómeno. Es como un examen con las respuestas marcadas: el modelo aprende la marca, no el planeta. Encontramos dos.

### Diapositiva 13 · Fuga 1: la mediana

Notebook: [08_interpretabilidad](notebooks/08_interpretabilidad.ipynb).

- Las **5.615 estrellas sin planeta** (de entrenamiento y de prueba) tienen la [[#^mediana|mediana]] del brillo crudo **exactamente en 0**. En cambio, 31 de las 37 estrellas con planeta no.
- La regla de una línea "mediana ≠ 0 ⇒ planeta" logra un [[#^recall|recall]] de 0,84 con [[#^precision|precisión]] 1,0: **mejor que cualquier modelo**.
- **Nuestro preprocesamiento es inmune**, porque centra cada curva en su mediana (diapositiva 7): esa pista desaparece antes de llegar al modelo.
- Pero explica por qué los resultados cercanos al 100% publicados para este dataset **no son comparables**.

### Diapositiva 14 · Fuga 2: los bloques

**El descubrimiento.** La [[#^augmentation|augmentation]] **empeoraba** la CNN del informe de avance (de 0,27 a 0,08). Eso no debería pasar. Probamos correr la curva de validación **un solo punto**, y el PR-AUC de la CNN caía de 0,39 a 0,07: quedaba adivinando. Una red que detecta tránsitos no debería cambiar por eso.

**La causa:** las estrellas con planeta (las que vienen de otras campañas) están armadas en **bloques de 12 mediciones (6 horas)**. En cada unión entre bloques hay un salto, y el segundo valor de cada bloque suele repetir el primero. Además, los bloques empiezan siempre en la misma posición (las mediciones 8, 20, 32…): así pasa en 36 de 37 planetas de entrenamiento y en 5 de 5 de la prueba. Las estrellas sin planeta no tienen ese patrón ([figura](results/12_fuga_bloques.png)). La CNN aprendió a reconocer **el patrón de los bloques, no los planetas**.

**Cuánto delataba:**
- Contar los valores repetidos, por sí solo, separaba las clases casi perfecto (0,96 en entrenamiento y 1,0 en prueba).
- El Random Forest también lo aprovechaba, por la FFT: 8 de los 37 planetas tenían el pico de Fourier en 4 ciclos por día (el ritmo de los bloques) y ninguna estrella sin planeta.

**Consecuencia: todos los números bajan a menos de la mitad.** El 0,39 del informe de avance estaba inflado. Rehicimos todo sobre los datos limpios; los originales se conservan para mostrar cuánto inflaba la fuga.

### Diapositiva 15 · Fuga 2: cómo la corregimos

**La corrección (datos "limpios"):** **[[#^promedio-bloques|promediar cada bloque]] de 12 puntos**, alineado con los bloques del artefacto, **igual para todas las estrellas**:
$$y_j = \frac{1}{12} \sum_{m=0}^{11} x_{8 + 12j + m}, \qquad j = 0, \dots, 264$$
En palabras: el punto nuevo $y_j$ es el promedio de las 12 mediciones del bloque $j$. Se parte en la medición 8 porque ahí empiezan los bloques del artefacto. Quedan 265 puntos por curva, uno cada 6 horas. Código: [src/pipelines.py](src/pipelines.py) y `bin_blocks` en [src/preprocessing.py](src/preprocessing.py).

**Por qué funciona (tres razones):**
1. **La copia se diluye.** El valor repetido pasa a ser 1 de los 12 términos de un promedio, así que dos puntos seguidos ya nunca son iguales.
2. **Ninguna posición es especial.** Antes los saltos caían siempre en las mismas posiciones (las que dejan resto 8 al dividir por 12). Ahora cada par de puntos seguidos cruza una unión entre bloques, así que todos son iguales.
3. **El pico de 4 ciclos por día desaparece.** Con un punto cada $\Delta t = 6$ horas, la frecuencia más alta que se puede ver es $\frac{1}{2\Delta t} = 2$ ciclos por día (el límite de [[#^nyquist|Nyquist]]). El pico de la FFT en 4 ciclos por día ya no puede aparecer.

**Verificación:** todos los detectores de fuga vuelven al azar. El de valores repetidos baja de 0,96 a 0,007, y el de posición, de 1,0 a 0,01 ([scripts/check_leaks.py](scripts/check_leaks.py), `results/07_fugas.csv`; tabla completa en el [[#Detectores de fuga|respaldo]]). Antes se probó solo reemplazar los valores repetidos, y **no bastó**: el detector de posición siguió en 0,97, por los saltos.

**El costo es menos resolución.** Un tránsito que dura $D$ horas, con $D < 6$, queda como mucho con una profundidad $\delta \cdot D/6$ dentro del promedio: uno de 1 hora se ve 6 veces menos profundo (es lo que le pasa a un planeta de la prueba, diapositiva 21).

### Diapositiva 16 · Invariancia a la grilla

Código: [scripts/check_grid_invariance.py](scripts/check_grid_invariance.py), `results/07_invariancia/`.

**Incluso con los datos limpios apareció un problema parecido.** Una CNN sin augmentation daba 0,349, un número sospechosamente alto. Al correr la curva un punto bajaba a 0,122, y promediando 64 desplazamientos, a 0,061. Era otro artefacto: la red se fijaba en cómo calzaba la curva con su "grilla" interna (el [[#^pooling|pooling]] agrupa los puntos de a dos, y qué puntos quedan juntos depende de dónde empieza la curva).

**No se puede elegir "la alineación que mejor resulta"**: un tránsito puede caer en cualquier posición, así que eso sería elegir el artefacto. La solución fue hacer la red **invariante**, es decir, que su predicción no cambie si la curva se corre unos puntos:
- **Suavizar antes de reducir** ([[#^blurpool|BlurPool]]): correr la curva cambia la salida de forma gradual, no de golpe.
- **Promediar la predicción sobre los 8 desplazamientos posibles** ([[#^tta|TTA]]): así el resultado no depende de la alineación, por construcción.

Su resultado, **0,161**, es más bajo, pero es real. Con las 23 features (red híbrida) y augmentation llega a 0,250 en los 5 primeros folds: es la **CNN final**.

---

## Parte 4. Resultados

*Presenta **Matías** · diapositivas 17 a 19 · unos 2,5 minutos.*

### Diapositiva 17 · Resultados en validación cruzada

PR-AUC medio en los 25 folds (el azar da 0,007). La columna "original" tiene la fuga; **la que vale es la limpia**. Los detalles están en el notebook [11_mejoras_limpio](notebooks/11_mejoras_limpio.ipynb) y en `results/07_comparacion_limpio.csv`.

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

- **El ensamble es el más alto: 0,259, unas 35 veces el azar.** Gana al Random Forest en 20 de 25 folds.
- **Empate estadístico:** con el t-test corregido, los tres mejores (ensamble, CNN y Random Forest con 23 features) no se distinguen. Con 37 planetas, el experimento no tiene fuerza para confirmar diferencias moderadas.
- **[[#^sesgo-seleccion|Sesgo de selección]]:** la CNN final se eligió mirando los 5 primeros folds. En los otros 20 folds, la CNN y el RF **empatan** (0,235 y 0,232) y el ensamble sigue arriba (0,273). La ventaja de la CNN venía de los folds usados para elegirla; la del ensamble, no. Esto respalda haberlo elegido.
- **Se eligió el ensamble como modelo principal ANTES de mirar la prueba.**
- **Con el umbral de la validación cruzada:** precisión 0,34 (**1 de cada 3 alarmas es un planeta real**) y recall 0,28.

### Diapositiva 18 · Resultado en el conjunto de prueba

Evaluación única ([scripts/evaluate_test.py](scripts/evaluate_test.py), `results/12_test_limpio/`): 5 planetas entre 570 estrellas.

| Modelo | PR-AUC [intervalo 95%] | Planetas detectados | Precisión | Puesto de los 5 planetas |
|---|---|---|---|---|
| **Ensamble (principal)** | **0,386 [0,06; 0,83]** | 2 de 5 | 0,40 | 1, 3, 22, 38, 211 |
| CNN final | 0,565 [0,14; 1,0] | 3 de 5 | 0,50 | 1, 2, 4, 76, 239 |
| XGBoost | 0,435 [0,04; 0,82] | 2 de 5 | 0,29 | 1, 2, 47, 48, 167 |
| Random Forest | 0,370 [0,04; 0,83] | 2 de 5 | 0,50 | 1, 3, 30, 63, 231 |

**Cómo leerlo:** con 5 planetas, los intervalos van de casi 0 a casi 1 en todos. **La prueba confirma que el modelo funciona, pero no permite decir qué modelo es mejor.** Que la CNN haya salido más alta no justifica cambiar la elección: sería elegir mirando la prueba. Todos encuentran 2 planetas en los 3 primeros puestos (los de señal fuerte), y hay un planeta que **ningún** modelo ve (diapositiva 21).

### Diapositiva 19 · Ablación: qué decisiones importan

Una [[#^ablacion|ablación]] cambia **una sola decisión** respecto de la base y mide el efecto, fold a fold. Código: [scripts/run_ablation.py](scripts/run_ablation.py). Notebook: [07_ablacion](notebooks/07_ablacion.ipynb), que muestra las dos versiones de los datos lado a lado.

**Cada familia de features sola** (Random Forest, PR-AUC):

| Familia | Original | Limpio | Lectura |
|---|---|---|---|
| Estadísticos (8) | 0,045 | 0,038 | casi nada |
| Fourier (4) | 0,151 | 0,028 | **era la fuga** |
| BLS (6) | 0,347 | 0,161 | lo que aporta |
| Todas (18) | 0,394 | 0,161 | |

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

---

## Parte 5. Análisis y cierre

*Presenta **Matías** · diapositivas 20 a 24 · unos 2,5 minutos.*

### Diapositiva 20 · Interpretabilidad

Código: [src/interpretability.py](src/interpretability.py) y [scripts/interpret_cnn.py](scripts/interpret_cnn.py). Notebook: [12_interpretabilidad_limpio](notebooks/12_interpretabilidad_limpio.ipynb).

- **[[#^permutacion|Importancia por permutación]] en la CNN final:** sin tocar nada da 0,250. Si se desordenan las 23 features entre estrellas, cae a 0,047 (casi el azar); si se desordena la curva, cae a 0,151. La red se apoya **sobre todo en las features**, pero la curva suma unos 0,10 y aporta algo distinto: gracias a ella encuentra un planeta de la prueba que el Random Forest deja en el puesto 63 (la CNN, en el 4). **Por eso el ensamble mejora al Random Forest.**
- **En el Random Forest**, lo que más importa son dos features del BLS (`blsm_second_ratio`, el $r_2$ de la diapositiva 10, y `bls_power_ratio`). La que era la primera en los datos originales (la frecuencia del pico de Fourier) ahora no importa nada: **confirma que su importancia venía de la fuga**.
- **[[#^interpretabilidad|Grad-CAM]]:** la atención de la CNN no se concentra en los tránsitos (×1,0, igual que al azar), igual que en los datos originales ([[#Grad-CAM de la CNN final|respaldo]]).

### Diapositiva 21 · Análisis de errores

**¿Por qué se escapan planetas?** Fuera de fold, el ensamble detecta 10 de 37 planetas (el Random Forest 8 y la CNN 7).

- **Los que se escapan** tienen features BLS iguales a las de una estrella sin planeta: el BLS no encuentra su período. Con 66 días de datos, un planeta de período 5 días pasa 13 veces, pero uno de 25 días pasa solo 2 o 3, y con tan pocas repeticiones el ruido compite con la señal. Es como reconocer un tambor que suena dos veces en una calle ruidosa. **El cuello de botella es encontrar el período, no el clasificador.**
- **Las falsas alarmas** se parecen a estrellas dobles (binarias eclipsantes): período corto, muchas caídas y SNR alto.
- **El planeta de la prueba que nadie encuentra** tiene caídas de solo 1 o 2 mediciones (menos de 1 hora). El promedio de 6 horas las diluye unas 12 veces. **Es un costo de la corrección de la fuga**, y se reporta como limitación.

### Diapositiva 22 · Comparación con el informe de avance

| Modelo (PR-AUC) | Avance | Final (limpio) |
|---|---|---|
| Random Forest, 18 features | 0,394 | 0,161 |
| Random Forest, 23 features | — | 0,217 |
| CNN 1D | 0,27 (5 folds) | 0,238 |
| Mejor modelo | 0,394 (RF) | 0,259 (ensamble) |

- **Los números bajan porque los del avance estaban inflados por la fuga de los bloques**, que encontramos después.
- Todo lo comprometido en el avance (augmentation, ablación, interpretabilidad, umbral elegido en la validación y sensibilidad a la cadencia) está hecho y en el informe final. La rúbrica descuenta 20 puntos si el informe final no es consistente con el de avance; por eso el [informe final](report/final/informe_final.pdf) tiene una tabla "Por qué cambian los números".
- El 99,62% de accuracy publicado para este dataset (Priyadarshini y Puri) no es comparable: la accuracy no sirve con este desbalance, y no considera las fugas.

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
- **¿Es "alto" un PR-AUC de 0,26?** Es unas 35 veces mejor que el azar, pero lejos de un detector perfecto: se escapan unos 3 de cada 4 planetas con el umbral elegido. **El mensaje del proyecto:** con una evaluación honesta, el problema es mucho más difícil de lo que sugieren los "99% de accuracy" publicados.

**Trabajo futuro:**
- Inyectar tránsitos falsos, de período y profundidad conocidos, en estrellas sin planeta y medir cuántos se recuperan: diría cuánto mejoraría el modelo si se arreglara la búsqueda del período.
- Buscadores con la forma real del tránsito (TLS) en vez de una caja.
- Procesos gaussianos para modelar la variabilidad de la estrella antes de buscar tránsitos.
- Usar los datos originales de Kepler a resolución completa, sin la fuga, y conseguir más ejemplos con planeta.

### Diapositiva 24 · Gracias

Cierre y preguntas. Para las preguntas hay 4 diapositivas de respaldo (sección siguiente), y en el guion hay una tabla con las preguntas probables y qué diapositiva mostrar.

---

## Respaldo para preguntas

Estas 4 diapositivas van después de "Gracias" y solo se muestran si preguntan.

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

