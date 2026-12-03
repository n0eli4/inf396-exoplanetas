"""Extracción de features por estrella a partir de curvas ya preprocesadas.

Tres familias:
  - estadísticos genéricos de la distribución del flujo,
  - espectro de Fourier (FFT),
  - periodograma Box Least Squares (BLS).

Todas reciben Z: array (n_estrellas, n_puntos) producido por src.preprocessing.preprocess.
"""
import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares
from joblib import Parallel, delayed
from scipy.stats import kurtosis, skew

CADENCE_MIN = 30.0  # supuesto: cadencia larga de Kepler (30 min entre mediciones)
PERIODS = np.linspace(0.5, 30.0, 3000)      # días
DURATIONS = np.array([0.05, 0.1, 0.2, 0.3])  # días


def _time_axis(n_points: int, cadence_min: float) -> np.ndarray:
    """Eje de tiempo en días: el dataset no trae marcas de tiempo, se asume cadencia uniforme."""
    return np.arange(n_points) * cadence_min / (60 * 24)


def log_periods(
    p_min: float = 0.5,
    p_max: float = 30.0,
    n_points: int = 3197,
    cadence_min: float = CADENCE_MIN,
    durations: np.ndarray = DURATIONS,
    oversample: float = 2.0,
) -> np.ndarray:
    """Grilla geométrica de períodos con la resolución que exige el BLS.

    Si el período probado difiere del real en ΔP, tras los T/P tránsitos de la curva (T = duración total)
    la caja se corre ΔP·T/P. Para que ese corrimiento no supere 1/oversample de la duración más corta d,
    hace falta ΔP/P <= d / (oversample·T): un paso RELATIVO constante, es decir, una grilla geométrica.

    La grilla lineal de 3000 puntos (PERIODS) da pasos de ~0,0098 d: sirve para períodos largos, pero bajo
    ~3 días es varias veces más gruesa de lo necesario (con P = 1 d y d = 0,05 d haría falta ~0,0004 d),
    así que el BLS puede pasar por encima del período real de los planetas cercanos a su estrella.
    """
    baseline = n_points * cadence_min / (60 * 24)
    step = np.min(durations) / (oversample * baseline)
    n = int(np.ceil(np.log(p_max / p_min) / np.log1p(step))) + 1
    return np.geomspace(p_min, p_max, n)


def stat_features(Z: np.ndarray) -> pd.DataFrame:
    """Estadísticos que resumen la distribución del flujo de cada estrella."""
    return pd.DataFrame({
        "stat_min": Z.min(axis=1),
        "stat_p1": np.percentile(Z, 1, axis=1),
        "stat_p5": np.percentile(Z, 5, axis=1),
        "stat_std": Z.std(axis=1),
        "stat_skew": skew(Z, axis=1),
        "stat_kurtosis": kurtosis(Z, axis=1),
        "stat_n_below_3": (Z < -3).sum(axis=1),
        "stat_n_below_5": (Z < -5).sum(axis=1),
    })


def fft_features(Z: np.ndarray, cadence_min: float = CADENCE_MIN, high_freq: float = 5.0) -> pd.DataFrame:
    """Features del espectro de potencia (FFT).

    peak_freq: frecuencia (ciclos/día) del pico más fuerte, excluyendo la frecuencia 0.
    peak_ratio: potencia del pico / mediana del espectro (qué tan destacado es).
    low_frac / high_frac: fracción de la potencia total en frecuencias bajas (< 0,5 ciclos/día)
        y altas (> high_freq ciclos/día; 5 por defecto, 1 en el pipeline limpio, cuya frecuencia
        máxima es 2 ciclos/día).
    """
    n = Z.shape[1]
    dt_days = cadence_min / (60 * 24)
    freqs = np.fft.rfftfreq(n, d=dt_days)
    power = np.abs(np.fft.rfft(Z - Z.mean(axis=1, keepdims=True), axis=1)) ** 2
    power, freqs = power[:, 1:], freqs[1:]  # se descarta la frecuencia 0
    peak_idx = power.argmax(axis=1)
    peak = power[np.arange(len(Z)), peak_idx]
    total = power.sum(axis=1)
    return pd.DataFrame({
        "fft_peak_freq": freqs[peak_idx],
        "fft_peak_ratio": peak / np.maximum(np.median(power, axis=1), 1e-12),
        "fft_low_frac": power[:, freqs < 0.5].sum(axis=1) / total,
        "fft_high_frac": power[:, freqs > high_freq].sum(axis=1) / total,
    })


BLS_COLUMNS = ["bls_period", "bls_duration", "bls_depth", "bls_snr", "bls_power_ratio", "bls_n_transits"]
CONS_COLUMNS = [
    "cons_odd_even_sig", "cons_secondary_sig", "cons_half_ratio", "cons_harmonic_ratio",
    "cons_max_transit_frac", "cons_frac_transits_pos", "cons_n_obs_transits",
]


def _consistency(stats: dict) -> tuple:
    """Features de consistencia del mejor tránsito BLS (mejora M2), a partir de BoxLeastSquares.compute_stats.

    Un planeta produce caídas iguales y repetidas; los impostores típicos no:
      - binaria eclipsante: eclipses pares e impares de distinta profundidad y un eclipse secundario en fase 0,5;
      - variabilidad estelar: una sinusoide explica la curva tan bien como la caja;
      - caída aislada (estrella 28): un solo tránsito aporta casi toda la señal y los demás no la confirman.
    Las profundidades vienen con su incertidumbre (la curva está en unidades de desviación robusta, así que
    se usa dy = 1), lo que permite expresar las diferencias como significancias (número de sigmas).
    """
    d, d_err = stats["depth"]
    odd, odd_err = stats["depth_odd"]
    even, even_err = stats["depth_even"]
    sec, sec_err = stats["depth_phased"]
    half, _ = stats["depth_half"]
    count = np.asarray(stats["per_transit_count"])
    ll = np.asarray(stats["per_transit_log_likelihood"])[count > 0]   # solo tránsitos que caen en la curva
    ll_pos = np.clip(ll, 0, None)
    total = ll_pos.sum()
    return (
        abs(odd - even) / max(np.hypot(odd_err, even_err), 1e-12),   # diferencia par/impar en sigmas
        sec / max(sec_err, 1e-12),                                   # caída en fase 0,5 (eclipse secundario), en sigmas
        half / d if d > 0 else 0.0,                                  # ~0,5 si el período es correcto; ~1 si es el doble del real
        stats["harmonic_delta_log_likelihood"] / max(total, 1e-12),  # > 0: una sinusoide explica mejor que la caja
        ll_pos.max() / total if total > 0 else 1.0,                  # ~1: la detección descansa en una sola caída
        float(np.mean(ll > 0)) if len(ll) else 0.0,                  # fracción de tránsitos que confirman la caja
        int(len(ll)),                                                # tránsitos con datos (no los que "caben")
    )


MULTI_COLUMNS = ["blsm_period3", "blsm_snr3", "blsm_ratio3", "blsm_snr4", "blsm_second_ratio"]


def _multipeak(res, baseline: float) -> tuple:
    """Features de una búsqueda del período más robusta, sacadas del MISMO periodograma (sin otro BLS).

    El análisis de errores mostró que los planetas que se escapan son aquellos en que el BLS elige un período largo
    espurio apoyado en 2 caídas, y la ablación, que exigir repetición ayuda. Por eso:
      - blsm_period3, blsm_snr3, blsm_ratio3: el mejor ajuste entre los períodos que dejan al menos 3 tránsitos en
        la curva (P <= T/3), con su SNR y su contraste frente al periodograma típico: la mejor señal que SÍ se
        repite, aunque el máximo global sea una caída aislada;
      - blsm_snr4: lo mismo exigiendo al menos 4 tránsitos (solo el SNR);
      - blsm_second_ratio: potencia del mejor pico que no es armónico del primero (fuera de ±2% de P·k, con
        k = 1/4, 1/3, 1/2, 1, 2, 3, 4), dividida por la del primero. Un período espurio suele tener rivales de
        potencia parecida (razón cercana a 1); uno real destaca (razón baja).
    """
    period, power = np.asarray(res.period), np.asarray(res.power)
    med = max(np.median(power), 1e-12)
    out = []
    for n_min in (3, 4):
        m = period <= baseline / n_min
        i = np.flatnonzero(m)[np.argmax(power[m])] if m.any() else int(np.argmax(power))
        out.append((period[i], power[i], power[i] / med))
    p1 = period[int(np.argmax(power))]
    armonico = np.zeros(len(period), dtype=bool)
    for k in (1 / 4, 1 / 3, 1 / 2, 1, 2, 3, 4):
        armonico |= np.abs(period / (p1 * k) - 1) < 0.02
    segundo = power[~armonico].max() / max(power.max(), 1e-12) if (~armonico).any() else 0.0
    (p3, s3, r3), (_, s4, _) = out
    return p3, s3, r3, s4, segundo


def _bls_one(t, z, periods, durations, consistency=False, multi=False):
    """BLS de una sola estrella. Devuelve el mejor ajuste (la 'caja' que mejor calza)."""
    model = BoxLeastSquares(t, z)
    res = model.power(periods, durations, objective="snr")
    i = int(np.argmax(res.power))
    period = res.period[i]
    out = (
        period,
        res.duration[i],
        res.depth[i],
        res.power[i],                                   # SNR del mejor ajuste
        res.power[i] / max(np.median(res.power), 1e-12),  # contraste frente al periodograma típico
        int((t[-1] - t[0]) // period),                  # cuántos tránsitos caben en la curva
    )
    if consistency:
        out += _consistency(model.compute_stats(period, res.duration[i], res.transit_time[i]))
    if multi:
        out += _multipeak(res, t[-1] - t[0])
    return out


def bls_features(
    Z: np.ndarray,
    cadence_min: float = CADENCE_MIN,
    periods: np.ndarray = PERIODS,
    durations: np.ndarray = DURATIONS,
    n_jobs: int = -1,
    consistency: bool = False,
    multi: bool = False,
) -> pd.DataFrame:
    """Features del periodograma BLS: período, duración, profundidad y potencia del mejor tránsito.

    consistency=True agrega las 7 features de consistencia del tránsito (prefijo cons_, ver _consistency).
    multi=True agrega las 5 de la búsqueda del período con repetición exigida (prefijo blsm_, ver _multipeak).
    """
    t = _time_axis(Z.shape[1], cadence_min)
    rows = Parallel(n_jobs=n_jobs)(delayed(_bls_one)(t, z, periods, durations, consistency, multi) for z in Z)
    return pd.DataFrame(rows, columns=BLS_COLUMNS + (CONS_COLUMNS if consistency else [])
                        + (MULTI_COLUMNS if multi else []))


def all_features(
    Z: np.ndarray,
    cadence_min: float = CADENCE_MIN,
    periods: np.ndarray = PERIODS,
    n_jobs: int = -1,
    consistency: bool = False,
    durations: np.ndarray = DURATIONS,
    fft_high: float = 5.0,
    multi: bool = False,
) -> pd.DataFrame:
    """Concatena estadísticos, FFT y BLS en un solo DataFrame (una fila por estrella).

    durations y fft_high dependen de la resolución de la curva (ver src/pipelines.py).
    """
    return pd.concat(
        [stat_features(Z), fft_features(Z, cadence_min, fft_high),
         bls_features(Z, cadence_min, periods, durations, n_jobs=n_jobs, consistency=consistency, multi=multi)],
        axis=1,
    )
