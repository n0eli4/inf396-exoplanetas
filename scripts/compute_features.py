"""Calcula las features de train y test y las guarda en results/features_[limpio_][<variante>_]{train,test}.csv.

Uso (desde la raíz del repo):
    python scripts/compute_features.py                              # pipeline original, configuración base
    python scripts/compute_features.py --datos limpio               # pipeline limpio (sin la fuga), base
Tarda unos minutos (el BLS es la parte lenta; usa todos los núcleos). En el pipeline limpio las curvas tienen
265 puntos en vez de 3.197 y el BLS es mucho más rápido.

Variantes para el estudio de ablación y de sensibilidad (las usa scripts/run_ablation.py):
    python scripts/compute_features.py --variante sin_detrend
    python scripts/compute_features.py --datos limpio --variante todas   # todas las variantes, una tras otra
Las dos versiones de los datos se describen en src/pipelines.py.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_train_test
from src.features import all_features, log_periods
from src.pipelines import PIPELINES, features_path
from src.preprocessing import preprocess

N_PUNTOS = {"original": 3197, "limpio": 265, "limpio_hr": 3197}


def variantes(datos: str) -> dict:
    """Cada variante cambia UNA cosa respecto de la configuración base del pipeline (ventana ~50 h, recorte 4σ,
    cadencia supuesta de 30 min por punto original, períodos de 0,5 a 30 días)."""
    cfg = PIPELINES[datos]
    return {
        "base": {},
        "sin_detrend": {"window": None},
        "sin_recorte": {"n_sigma": None},
        "ventana_301": {"window": cfg["ventana_larga"]},
        "cadencia_15": {"cadence_min": cfg["cadence_min"] / 2},
        "cadencia_60": {"cadence_min": cfg["cadence_min"] * 2},
        "periodos_15": {"periods": np.linspace(cfg["p_min"], 15.0, 3000)},
        # Grilla geométrica con la resolución que exige el BLS (en el original, ~11 mil períodos).
        "grilla_log": {"periods": log_periods(cfg["p_min"], 30.0, N_PUNTOS[datos], cfg["cadence_min"], cfg["durations"])},
        # Mejora M2: las 18 features base + 7 de consistencia del tránsito (par/impar, secundario, una sola caída...).
        "consistencia": {"consistency": True},
        # Búsqueda del período con repetición exigida: las 18 base + 5 (prefijo blsm_).
        "multipico": {"multi": True},
        # Todas las mejoras de features juntas: 18 + 7 de consistencia + 5 de la búsqueda del período.
        "completo": {"consistency": True, "multi": True},
    }


def compute(datos: str, variante: str) -> None:
    pipe = PIPELINES[datos]
    cfg = variantes(datos)[variante]
    prep = {**pipe["prep"], **{k: cfg[k] for k in ("window", "n_sigma") if k in cfg}}
    X_train, y_train, X_test, y_test = load_train_test()
    for name, X, y in [("train", X_train, y_train), ("test", X_test, y_test)]:
        t0 = time.time()
        feats = all_features(
            preprocess(X, **prep),
            cadence_min=cfg.get("cadence_min", pipe["cadence_min"]),
            periods=cfg.get("periods", pipe["periods"]),
            consistency=cfg.get("consistency", False),
            multi=cfg.get("multi", False),
            durations=pipe["durations"],
            fft_high=pipe["fft_high"],
        )
        feats["label"] = y
        out = features_path(datos, variante, name)
        tmp = out.with_suffix(".tmp")
        feats.to_csv(tmp, index=False)
        tmp.replace(out)   # el CSV aparece completo de una vez: run_ablation.py nunca lee uno a medio escribir
        print(f"[{datos}/{variante}] {name}: {feats.shape} -> {out.name} ({time.time() - t0:.0f} s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datos", default="original", choices=list(PIPELINES))
    parser.add_argument("--variante", default="base", choices=[*variantes("original"), "todas"])
    args = parser.parse_args()
    lista = [v for v in variantes(args.datos) if v != "base"] if args.variante == "todas" else [args.variante]
    for v in lista:
        compute(args.datos, v)


if __name__ == "__main__":
    main()
