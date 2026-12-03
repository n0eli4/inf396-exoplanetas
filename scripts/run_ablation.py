"""Estudio de ablación: cambia UNA decisión de diseño a la vez y mide su efecto en CV.

Cada configuración guarda en results/07_ablacion/ (pipeline original) o results/07_ablacion_limpio/ (--datos limpio,
sin la fuga de información; ver src/pipelines.py):
    <nombre>.csv      métricas por fold (repeat, fold, recall, precision, f1, pr_auc)
    <nombre>_oof.npy  predicciones fuera de fold, (n_repeats, n_estrellas), para elegir umbral y analizar errores
Si el .csv ya existe, la configuración se salta: el script se puede cortar y volver a lanzar.

Uso (desde la raíz del repo):
    python scripts/run_ablation.py --grupo clasicos   # RF y XGBoost, rápido (minutos)
    python scripts/run_ablation.py --grupo cnn        # CNN, ~7 min por configuración con 12 hilos
    python scripts/run_ablation.py                    # ambos
    python scripts/run_ablation.py --grupo cnn --solo cnn_base cnn_aug
    python scripts/run_ablation.py --datos limpio      # todo sobre el pipeline limpio

Las variantes de preprocesamiento/cadencia de los modelos clásicos necesitan antes:
    python scripts/compute_features.py [--datos limpio] --variante todas
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_split
from src.evaluation import repeated_cv, summarize_cv
from src.models_classic import MODELOS_RAMO, TunedClassifier, make_random_forest, make_xgboost, select_columns
from src.pipelines import PIPELINES, ablation_dir
from src.pipelines import features_path as _features_path
from src.preprocessing import preprocess

DATOS = "original"                  # lo cambia --datos
OUT_DIR = ablation_dir(DATOS)

# CNN: la base es la versión del informe de avance (sin augmentation, peso balanceado, tasa fija,
# ventana 101, recorte 4σ). Ordenadas por prioridad, por si no alcanza el tiempo para correrlas todas.
CNN_CONFIGS = {
    "cnn_base":        {},
    "cnn_aug":         {"model": {"augment": True}},
    "cnn_peso_sqrt":   {"model": {"class_weight": "sqrt"}},
    "cnn_peso_none":   {"model": {"class_weight": "none"}},
    "cnn_cosine":      {"model": {"cosine_lr": True}},
    "cnn_sin_detrend": {"prep": {"window": None}},
    "cnn_sin_recorte": {"prep": {"n_sigma": None}},
    "cnn_ventana_301": {"prep": {"window": "larga"}},   # 301 puntos en el original, 25 bloques en el limpio
    # Más épocas: con augmentation la red no alcanzaba a aprender el entrenamiento en 20 (diagnóstico).
    "cnn_60_epocas":   {"model": {"epochs": 60}},
    "cnn_aug_60":      {"model": {"augment": True, "epochs": 60}},
    # Combinaciones sobre el peso √ (la mejor opción individual: 0,27 -> 0,44). Se agregaron DESPUÉS de ver la
    # ablación, así que su resultado está elegido mirando la misma CV: se reportan todas y la CNN final se
    # confirma con CV 5x5 y una sola evaluación en el test.
    "cnn_sqrt_aug":        {"model": {"class_weight": "sqrt", "augment": True}},
    "cnn_sqrt_cosine":     {"model": {"class_weight": "sqrt", "cosine_lr": True}},
    "cnn_sqrt_aug_cosine": {"model": {"class_weight": "sqrt", "augment": True, "cosine_lr": True}},
    # Arquitectura (ver ARCHS en src/models_cnn.py).
    "cnn_profunda":    {"model": {"arch": "profunda"}},
    "cnn_ancha":       {"model": {"arch": "ancha"}},
    "cnn_maxavg":      {"model": {"arch": "maxavg"}},
    "cnn_pool2":       {"model": {"arch": "pool2"}},   # pooling de 2: pensado para las curvas cortas del limpio
    # Híbridas: la curva más las features tabulares de results/features_<tab>_train.csv.
    "cnn_hibrida":      {"tab": "base"},           # + 18 features (estadísticos, FFT, BLS)
    "cnn_hibrida_cons": {"tab": "consistencia"},   # + 18 + 7 de consistencia del tránsito
}

# CNN en el pipeline limpio. La base se entrena SIEMPRE con augmentation (desplazamiento circular, inversión y
# ruido) y 60 épocas: sin augmentation, la CNN sigue dependiendo de la alineación de la grilla (en el fold 0, su
# PR-AUC pasa de 0,22 a 0,02 al correr la validación 1 bloque; con augmentation es invariante), así que su
# resultado no se puede atribuir a los tránsitos. Cada variante cambia UNA cosa respecto de esa base;
# "cnn_sin_aug" (la base del informe de avance) queda como contraste.
CNN_DEFAULTS_LIMPIO = {"augment": True, "epochs": 60}
INV = {"augment": False, "epochs": 20, "arch": "pool2_blur", "tta_shifts": 8}
CNN_CONFIGS_LIMPIO = {
    "cnn_base":         {},
    "cnn_sin_aug":      {"model": {"augment": False, "epochs": 20}},
    "cnn_20_epocas":    {"model": {"epochs": 20}},
    "cnn_sin_ruido":    {"model": {"noise_std": 0.0}},
    "cnn_peso_sqrt":    {"model": {"class_weight": "sqrt"}},
    "cnn_peso_none":    {"model": {"class_weight": "none"}},
    "cnn_cosine":       {"model": {"cosine_lr": True}},
    "cnn_pool2":        {"model": {"arch": "pool2"}},
    "cnn_profunda":     {"model": {"arch": "profunda"}},
    "cnn_ancha":        {"model": {"arch": "ancha"}},
    "cnn_maxavg":       {"model": {"arch": "maxavg"}},
    "cnn_sin_detrend":  {"prep": {"window": None}},
    "cnn_sin_recorte":  {"prep": {"n_sigma": None}},
    "cnn_ventana_301":  {"prep": {"window": "larga"}},
    "cnn_hibrida":      {"tab": "base"},
    "cnn_hibrida_cons": {"tab": "consistencia"},
    "cnn_hibrida_multi": {"tab": "multipico"},
    "cnn_hibrida_completa": {"tab": "completo"},
    # Invariantes a la grilla (scripts/check_grid_invariance.py): pooling 2 con suavizado previo y promedio de la
    # predicción sobre los 8 desplazamientos posibles. Sin augmentation da 0,161 (el 0,349 de cnn_sin_aug era artefacto).
    "cnn_inv":                   {"model": INV},
    "cnn_hibrida_multi_inv":     {"tab": "multipico", "model": INV},
    "cnn_hibrida_multi_aug_inv": {"tab": "multipico", "model": {"arch": "pool2_blur", "tta_shifts": 8}},
    # CNN final (elegida en CV 5x1: 0,250 contra 0,158 del RF multipico en los mismos 5 folds). Se corre en 5x5.
    "cnn_final":                 {"tab": "multipico", "model": {"arch": "pool2_blur", "tta_shifts": 8}},
}


def cnn_configs() -> dict:
    return CNN_CONFIGS if DATOS == "original" else CNN_CONFIGS_LIMPIO


def cnn_params(cfg: dict, epochs: int) -> dict:
    """Parámetros de CNNClassifier de una configuración (con los valores por defecto del pipeline)."""
    defaults = {} if DATOS == "original" else CNN_DEFAULTS_LIMPIO
    return {"epochs": epochs, **defaults, **cfg.get("model", {})}


# Modelos clásicos (18 features): ponderación de clases y variantes de features de compute_features.py.
FEATURE_VARIANTS = ["base", "sin_detrend", "sin_recorte", "ventana_301", "cadencia_15", "cadencia_60", "periodos_15",
                    "grilla_log", "consistencia", "multipico", "completo"]
CLASSIC_MODELS = {"rf": make_random_forest, "xgb": make_xgboost}


def classic_configs() -> dict:
    configs = {}
    for m in CLASSIC_MODELS:
        configs[f"{m}_base"] = {"model": m, "features": "base", "balanced": True}
        configs[f"{m}_sin_peso"] = {"model": m, "features": "base", "balanced": False}
        for v in FEATURE_VARIANTS[1:]:
            configs[f"{m}_{v}"] = {"model": m, "features": v, "balanced": True}
    if DATOS != "original":   # en el original están en results/09_modelos/ (notebook 09)
        for m in MODELOS_RAMO:
            configs[f"ramo_{m}"] = {"ramo": m, "features": "base"}
    for m in CLASSIC_MODELS:   # al final: son las más lentas (búsqueda de hiperparámetros dentro de cada fold)
        configs[f"{m}_ajustado"] = {"model": m, "features": "base", "tuned": True}
    return configs


def features_path(variant: str) -> Path:
    return _features_path(DATOS, variant, "train")


def save(nombre: str, folds: pd.DataFrame, oof: np.ndarray, seconds: float) -> None:
    folds.to_csv(OUT_DIR / f"{nombre}.csv", index=False)
    np.save(OUT_DIR / f"{nombre}_oof.npy", oof.astype(np.float32))
    s = summarize_cv(folds)
    print(f"{nombre:<20} PR-AUC {s.loc['pr_auc', 'mean']:.3f} ± {s.loc['pr_auc', 'std']:.3f}  "
          f"recall {s.loc['recall', 'mean']:.2f}  precisión {s.loc['precision', 'mean']:.2f}  ({seconds:.0f} s)",
          flush=True)


def run_classic(solo, repeats: int) -> None:
    for nombre, cfg in classic_configs().items():
        if (solo and nombre not in solo) or (OUT_DIR / f"{nombre}.csv").exists():
            continue
        path = features_path(cfg["features"])
        if not path.exists():
            print(f"{nombre:<20} se salta: falta {path.name} "
                  f"(python scripts/compute_features.py --datos {DATOS} --variante {cfg['features']})", flush=True)
            continue
        F = pd.read_csv(path)
        X, y = F[select_columns(F, "todas")].to_numpy(), F["label"].to_numpy()
        t0 = time.time()
        if cfg.get("tuned"):
            elegidos = []
            folds, oof = repeated_cv(
                lambda: TunedClassifier(modelo=cfg["model"]), X, y, n_splits=5, n_repeats=repeats,
                on_fit=lambda m, r, f: elegidos.append({"repeat": r, "fold": f, "pr_auc_interno": m.inner_score_,
                                                         **m.best_params_}))
            pd.DataFrame(elegidos).to_csv(OUT_DIR / f"{nombre}_params.csv", index=False)
        elif "ramo" in cfg:
            folds, oof = repeated_cv(MODELOS_RAMO[cfg["ramo"]], X, y, n_splits=5, n_repeats=repeats)
        else:
            make = CLASSIC_MODELS[cfg["model"]]
            folds, oof = repeated_cv(lambda: make(balanced=cfg["balanced"]), X, y, n_splits=5, n_repeats=repeats)
        save(nombre, folds, oof, time.time() - t0)


def run_cnn(solo, repeats: int, epochs: int) -> None:
    from src.models_cnn import CNNClassifier   # import tardío: torch solo se carga si se usa
    X, y = load_split("train")
    cache = {}
    for nombre, cfg in cnn_configs().items():
        if (solo and nombre not in solo) or (OUT_DIR / f"{nombre}.csv").exists():
            continue
        prep = {**PIPELINES[DATOS]["prep"], **cfg.get("prep", {})}
        if prep.get("window") == "larga":
            prep["window"] = PIPELINES[DATOS]["ventana_larga"]
        key = tuple(sorted(prep.items()))
        if key not in cache:
            cache[key] = preprocess(X, **prep)
        Z = cache[key]
        params = cnn_params(cfg, epochs)
        if "tab" in cfg:   # híbrida: las features van como columnas finales de X (ver CNNClassifier.n_tab)
            path = features_path(cfg["tab"])
            if not path.exists():
                print(f"{nombre:<20} se salta: falta {path.name} "
                      f"(python scripts/compute_features.py --datos {DATOS} --variante {cfg['tab']})", flush=True)
                continue
            F = pd.read_csv(path)
            assert np.array_equal(F["label"].to_numpy(), y), "las features no están en el orden de exoTrain"
            cols = select_columns(F, "todas")
            Z = np.hstack([Z, F[cols].to_numpy()])
            params["n_tab"] = len(cols)
        t0 = time.time()
        folds, oof = repeated_cv(lambda: CNNClassifier(**params), Z, y, n_splits=5, n_repeats=repeats)
        save(nombre, folds, oof, time.time() - t0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datos", choices=list(PIPELINES), default="original")
    parser.add_argument("--grupo", choices=["clasicos", "cnn", "todos"], default="todos")
    parser.add_argument("--solo", nargs="*", help="correr solo estas configuraciones")
    parser.add_argument("--repeats-clasicos", type=int, default=5)
    parser.add_argument("--repeats-cnn", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    global DATOS, OUT_DIR
    DATOS, OUT_DIR = args.datos, ablation_dir(args.datos)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.grupo in ("clasicos", "todos"):
        run_classic(args.solo, args.repeats_clasicos)
    if args.grupo in ("cnn", "todos"):
        run_cnn(args.solo, args.repeats_cnn, args.epochs)


if __name__ == "__main__":
    main()
