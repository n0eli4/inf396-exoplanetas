"""Detectores de fugas de información: ¿hay rastros del origen de los datos que separen las clases sin mirar tránsitos?

Compara tres versiones de los datos: el pipeline original; "sin_repetidos" (preprocess(..., dedup=True), primer
intento de corrección, insuficiente); y "limpio" (promedio en bloques de 12 puntos, el adoptado; src/pipelines.py).
Cada detector usa solo propiedades que no tienen que ver con un planeta; si alguno separa las clases muy por
encima del azar, hay una fuga.

  1. repetidos: fracción de valores crudos consecutivos idénticos (la fuga encontrada; AP 0,96 en train).
  2. fase: Random Forest sobre la variación punto a punto promedio en cada posición módulo k, relativa a la de toda
     la curva (k = 24 con la resolución original, el período del artefacto; k = 4 con bloques de 12, donde el
     período del artefacto queda dentro de un solo punto). Detecta cualquier rastro que quede en la grilla.
  3. pico_4cd: estrellas con el pico de la FFT a menos de 0,05 ciclos/día de 4 (armónico de los bloques de 6 h;
     no aplica al limpio, cuya frecuencia máxima es 2 ciclos/día).
  4. cnn_desplazada (opcional, --cnn): entrena la CNN base en el fold 0 y la evalúa sobre la validación corrida
     1, 2 y 3 puntos. Una CNN que detecta tránsitos no debería cambiar; con la fuga, cae al azar.
Escribe results/07_fugas.csv.

Uso: python scripts/check_leaks.py [--cnn]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_train_test
from src.evaluation import repeated_cv
from src.features import fft_features
from src.pipelines import PIPELINES
from src.preprocessing import bin_blocks, fill_repeats, preprocess, remove_block_offsets

PERIODO = 24


def frac_repetidos(X: np.ndarray) -> np.ndarray:
    return (np.diff(X, axis=1) == 0).mean(axis=1)


def fase_features(Z: np.ndarray, k: int = PERIODO) -> np.ndarray:
    """Variación punto a punto media en cada posición módulo k, dividida por la de toda la curva."""
    d = np.abs(np.diff(np.clip(Z, -30, 5), axis=1))
    total = np.maximum(d.mean(axis=1, keepdims=True), 1e-12)
    return np.stack([d[:, r::k].mean(axis=1) for r in range(k)], axis=1) / total


def rf():
    return RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnn", action="store_true", help="incluir la prueba de desplazamiento de la CNN (~5 min)")
    parser.add_argument("--solo", nargs="*", help="evaluar solo estas versiones de los datos")
    args = parser.parse_args()
    X_tr, y_tr, X_te, y_te = load_train_test()
    filas = []
    versiones = {
        "original": ({}, lambda X: X, PERIODO),
        "sin_repetidos": ({"dedup": True}, fill_repeats, PERIODO),
        "limpio": (PIPELINES["limpio"]["prep"], bin_blocks, 4),
        "limpio_hr": (PIPELINES["limpio_hr"]["prep"], remove_block_offsets, PERIODO),
    }
    if args.solo:
        versiones = {k: v for k, v in versiones.items() if k in args.solo}
    for datos, (prep, crudo, k) in versiones.items():
        R_tr, R_te = crudo(X_tr), crudo(X_te)
        Z_tr, Z_te = preprocess(X_tr, **prep), preprocess(X_te, **prep)

        fila = {"datos": datos, "azar_train": y_tr.mean(), "azar_test": y_te.mean()}
        fila["repetidos_ap_train"] = average_precision_score(y_tr, frac_repetidos(R_tr))
        fila["repetidos_ap_test"] = average_precision_score(y_te, frac_repetidos(R_te))

        P_tr, P_te = fase_features(Z_tr, k), fase_features(Z_te, k)
        folds, _ = repeated_cv(rf, P_tr, y_tr, n_repeats=1)
        fila["fase_k"] = k
        fila["fase_cv"] = folds["pr_auc"].mean()
        fila["fase_test"] = average_precision_score(y_te, rf().fit(P_tr, y_tr).predict_proba(P_te)[:, 1])

        if datos not in ("limpio",):
            pico = np.abs(fft_features(Z_tr)["fft_peak_freq"].to_numpy() - 4.0) < 0.05
            fila["pico_4cd_planetas"] = int(pico[y_tr == 1].sum())
            fila["pico_4cd_sin_planeta"] = int(pico[y_tr == 0].sum())

        if args.cnn:
            import torch
            from src.models_cnn import CNNClassifier
            torch.set_num_threads(8)
            tr, va = next(RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=0).split(Z_tr, y_tr))
            clf = CNNClassifier().fit(Z_tr[tr], y_tr[tr])
            for k in (0, 1, 2, 3):
                p = clf.predict_proba(np.roll(Z_tr[va], k, axis=1))[:, 1]
                fila[f"cnn_fold0_desplazada_{k}"] = average_precision_score(y_tr[va], p)
        filas.append(fila)
        print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in fila.items()), flush=True)
    out = ROOT / "results" / "07_fugas.csv"
    previas = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["datos"])
    nuevas = pd.DataFrame(filas)
    pd.concat([previas[~previas["datos"].isin(nuevas["datos"])], nuevas], ignore_index=True).to_csv(out, index=False)


if __name__ == "__main__":
    main()
