"""Preprocesamiento de curvas de luz: detrending, recorte de picos y normalización."""
import numpy as np
from scipy.ndimage import median_filter


def fill_repeats(X: np.ndarray, seed: int = 0) -> np.ndarray:
    """Reemplaza los valores crudos repetidos (x[i] == x[i-1]) por interpolación lineal más ruido.

    Corrige una fuga de información del dataset: en las estrellas con planeta (agregadas desde otras campañas)
    hay valores consecutivos idénticos cada 24 puntos, en posiciones fijas, probablemente por cómo se procesaron
    esos datos. La fracción de repetidos por sí sola separa las clases (AP 0,96 en train y 1,0 en test), la CNN
    aprende a reconocer el patrón y la FFT lo ve como un pico en 4 ciclos/día (ver notebook 07).

    Cada repetición se trata como un dato faltante: se interpola entre los vecinos válidos y se le suma ruido
    gaussiano con la dispersión punto a punto de la propia estrella (desviación robusta de las diferencias
    entre puntos consecutivos, dividida por raíz de 2). Sin el ruido, los puntos interpolados quedarían "demasiado
    suaves" en las mismas posiciones fijas y la fuga seguiría, más débil. Se aplica igual a todas las estrellas.
    """
    X = np.atleast_2d(X).astype(np.float64).copy()
    rng = np.random.default_rng(seed)
    idx = np.arange(X.shape[1])
    for x in X:
        rep = np.r_[False, x[1:] == x[:-1]]
        ok = ~rep
        if not rep.any() or ok.sum() < 2:
            continue
        d = np.diff(x[ok])
        sigma = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
        x[rep] = np.interp(idx[rep], idx[ok], x[ok]) + rng.normal(0.0, sigma, rep.sum())
    return X


BLOCK_SIZE, BLOCK_OFFSET = 12, 8


def bin_blocks(X: np.ndarray, size: int = BLOCK_SIZE, offset: int = BLOCK_OFFSET) -> np.ndarray:
    """Promedia la curva cruda en bloques de `size` puntos, empezando en el índice `offset`.

    Corrige la fuga de información del dataset (ver notebook 07 y scripts/check_leaks.py): las estrellas con
    planeta, agregadas desde otras campañas, están armadas en bloques de 12 puntos (6 h con cadencia de 30 min)
    con un salto entre bloques y un valor repetido al inicio de cada uno, siempre en la misma fase (los bloques
    empiezan en los índices 8, 20, 32, ...: 36 de 37 planetas del entrenamiento y 5 de 5 del test). Ese patrón
    separa las clases sin mirar ningún tránsito. fill_repeats quita las repeticiones pero no los saltos; al
    promediar cada bloque, los saltos quedan entre promedios y se confunden con ruido, y los detectores de fuga
    vuelven al azar. El costo es la resolución: un punto cada 6 h (265 puntos por curva), igual para todas las
    estrellas. Los puntos sobrantes al inicio (0-7) y al final (menos de un bloque) se descartan.
    """
    X = np.atleast_2d(X)
    n = (X.shape[1] - offset) // size
    return X[:, offset:offset + n * size].reshape(len(X), n, size).mean(axis=2)


def remove_block_offsets(X: np.ndarray, size: int = BLOCK_SIZE, offset: int = BLOCK_OFFSET, smooth: int = 9,
                         seed: int = 0) -> np.ndarray:
    """Corrige el artefacto de los bloques de 12 puntos SIN perder resolución (alternativa a bin_blocks).

    1. Nivel de cada bloque: mediana de sus puntos sin contar el primero (que en los bloques del artefacto es una
       copia del último valor del bloque anterior). Los puntos 0..offset-1 forman un bloque parcial.
    2. Se reemplaza el nivel de cada bloque por una versión suavizada (mediana móvil de `smooth` bloques): los
       saltos entre bloques desaparecen y la tendencia lenta se conserva (la quita después el detrending).
    3. El primer punto de cada bloque se reemplaza por la interpolación entre sus vecinos más ruido con la
       dispersión punto a punto de la estrella.
    Se aplica igual a todas las estrellas, sin mirar la etiqueta. Riesgo: si un tránsito ocupa más de la mitad de
    un bloque (> ~3 h), mueve su mediana y queda atenuado.
    """
    X = np.atleast_2d(X).astype(np.float64).copy()
    n_pts = X.shape[1]
    starts = np.r_[0, np.arange(offset, n_pts, size)]
    ends = np.r_[starts[1:], n_pts]
    rng = np.random.default_rng(seed)
    for x in X:
        niveles = np.array([np.median(x[s + 1:e]) if e - s > 2 else np.median(x[s:e]) for s, e in zip(starts, ends)])
        suave = median_filter(niveles, size=smooth, mode="nearest")
        for s, e, nv, sv in zip(starts, ends, niveles, suave):
            x[s:e] += sv - nv
        d = np.diff(x)
        sigma = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
        primeros = starts[1:][starts[1:] < n_pts - 1]
        x[primeros] = (x[primeros - 1] + x[primeros + 1]) / 2 + rng.normal(0.0, sigma, len(primeros))
    return X


def detrend_median(X: np.ndarray, window: int = 101) -> np.ndarray:
    """Quita la tendencia lenta de cada curva restando su mediana móvil.

    window: tamaño (en puntos) de la ventana del filtro de mediana. Debe ser mucho mayor
    que la duración de un tránsito para que el filtro no lo absorba como "tendencia".
    """
    X = np.atleast_2d(X)
    trend = median_filter(X, size=(1, window), mode="nearest")
    return X - trend


def clip_upward_outliers(X: np.ndarray, n_sigma: float = 4.0) -> np.ndarray:
    """Recorta picos hacia arriba por encima de n_sigma desviaciones robustas.

    Un tránsito solo baja el brillo, así que los picos positivos son ruido
    (rayos cósmicos, erupciones). Los valores negativos no se tocan.
    """
    X = np.atleast_2d(X)
    sigma = robust_std(X)[:, None]
    return np.minimum(X, n_sigma * sigma)


def robust_std(X: np.ndarray) -> np.ndarray:
    """Desviación estándar robusta por curva: 1,4826 * MAD (mediana de desviaciones absolutas).

    Si el MAD es 0 (más de la mitad de los puntos idénticos a la mediana, como ocurre en
    algunas estrellas con oscilaciones enormes tras el detrending), se usa la desviación
    estándar común para no dividir por ~0 al normalizar.
    """
    X = np.atleast_2d(X)
    med = np.median(X, axis=1, keepdims=True)
    sigma = 1.4826 * np.median(np.abs(X - med), axis=1)
    return np.where(sigma > 0, sigma, X.std(axis=1))


def normalize(X: np.ndarray) -> np.ndarray:
    """Centra cada curva en su mediana y la divide por su desviación robusta."""
    X = np.atleast_2d(X)
    med = np.median(X, axis=1, keepdims=True)
    sigma = np.maximum(robust_std(X), 1e-12)[:, None]
    return (X - med) / sigma


def preprocess(X: np.ndarray, window: int | None = 101, n_sigma: float | None = 4.0,
               dedup: bool = False, block: bool = False, deblock: bool = False) -> np.ndarray:
    """Pipeline completo: [limpieza] -> detrending -> recorte de picos -> normalización.

    window=None omite el detrending y n_sigma=None omite el recorte (para el estudio de ablación).
    dedup=True aplica antes fill_repeats (primer intento de corregir la fuga; insuficiente, se conserva para
    documentarlo). block=True promedia antes en bloques de 12 puntos (bin_blocks): es la corrección adoptada
    (pipeline "limpio", ver src/pipelines.py); en ese caso `window` se mide en bloques, no en puntos.
    deblock=True corrige los saltos entre bloques a resolución completa (remove_block_offsets; pipeline
    "limpio_hr"). Las tres opciones están apagadas por defecto para que el pipeline original del informe de avance se reproduzca.
    La normalización siempre se aplica: sin ella las escalas entre estrellas difieren en 6 órdenes de magnitud.
    """
    if dedup:
        X = fill_repeats(X)
    if block:
        X = bin_blocks(X)
    if deblock:
        X = remove_block_offsets(X)
    if window is not None:
        X = detrend_median(X, window)
    if n_sigma is not None:
        X = clip_upward_outliers(X, n_sigma)
    return normalize(X)
