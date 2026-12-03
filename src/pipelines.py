"""Las dos versiones de los datos con que se corren los experimentos.

- "original": el pipeline del informe de avance (3.197 puntos por curva, cadencia supuesta de 30 min). Contiene
  la fuga de información de los bloques de 12 puntos; se conserva para documentarla y para reproducir el informe
  de avance.
- "limpio": las curvas se promedian en bloques de 12 puntos alineados con los bloques del artefacto
  (src.preprocessing.bin_blocks), lo que elimina la fuga (scripts/check_leaks.py). Quedan 265 puntos por curva,
  uno cada 6 h. Los parámetros que dependen de la resolución se ajustan para que signifiquen lo mismo:
    * detrending: ventana de 9 bloques (108 puntos, ~54 h; la original es de 101 puntos, ~50 h);
    * BLS: cadencia de 360 min, duraciones de 0,25, 0,5 y 0,75 días (1 a 3 bloques: no hay resolución menor) y
      períodos desde 1 día en vez de 0,5 (con un punto cada 6 h, medio día son 2 puntos; además astropy exige
      que la duración máxima sea menor que el período mínimo). Se pierden solo los planetas de período
      ultracorto, que a esta resolución no se pueden detectar;
    * FFT: con un punto cada 6 h la frecuencia máxima es 2 ciclos/día, así que la banda "alta" pasa de > 5 a
      > 1 ciclo/día.

Los resultados de cada versión se guardan por separado: el pipeline limpio agrega "limpio_" a los archivos de
features y usa results/07_ablacion_limpio/.
"""
from pathlib import Path

import numpy as np

from src.features import CADENCE_MIN, DURATIONS, PERIODS

ROOT = Path(__file__).resolve().parent.parent

PIPELINES = {
    "original": {
        "prep": {},
        "cadence_min": CADENCE_MIN,
        "durations": DURATIONS,
        "p_min": 0.5,
        "periods": PERIODS,
        "fft_high": 5.0,
        "ventana_larga": 301,   # variante "ventana_301" de la ablación, en las unidades de este pipeline
    },
    "limpio": {
        "prep": {"block": True, "window": 9},
        "cadence_min": 12 * CADENCE_MIN,
        "durations": np.array([0.25, 0.5, 0.75]),
        "p_min": 1.0,
        "periods": np.linspace(1.0, 30.0, 3000),
        "fft_high": 1.0,
        "ventana_larga": 25,    # 25 bloques = 300 puntos
    },
    # Alternativa a "limpio" que conserva los 3.197 puntos: corrige el nivel de cada bloque y reemplaza su primer
    # punto (remove_block_offsets) en vez de promediar. Mismos parámetros que el original.
    "limpio_hr": {
        "prep": {"deblock": True},
        "cadence_min": CADENCE_MIN,
        "durations": DURATIONS,
        "p_min": 0.5,
        "periods": PERIODS,
        "fft_high": 5.0,
        "ventana_larga": 301,
    },
}


def features_path(datos: str, variante: str, split: str) -> Path:
    """results/features_[limpio_][<variante>_]{train,test}.csv"""
    pre = "" if datos == "original" else f"{datos}_"
    var = "" if variante == "base" else f"{variante}_"
    return ROOT / "results" / f"features_{pre}{var}{split}.csv"


def ablation_dir(datos: str) -> Path:
    return ROOT / "results" / ("07_ablacion" if datos == "original" else f"07_ablacion_{datos}")
