"""Diagnóstico de por qué la data augmentation empeora la CNN (ablación: PR-AUC 0,27 -> 0,08 en CV 5x1).

Usa los primeros folds de la MISMA partición que repeated_cv (seed 0), así que se compara fold a fold con
results/07_ablacion/cnn_base.csv y cnn_aug.csv. Tres preguntas:
  1. ¿La CNN base depende de la posición u orientación? Se entrena sin augmentation y se evalúa sobre la
     validación original, desplazada circularmente e invertida (sin reentrenar).
  2. ¿Qué componente de la augmentation daña? Solo desplazamiento, solo inversión, solo ruido.
  3. ¿Falta entrenamiento? Augmentation completa con más épocas.
Escribe results/07_augmentation/diagnostico.csv, una fila por (fold, configuración, evaluación); se puede cortar
y relanzar (se salta lo ya calculado).

Uso: python scripts/diagnose_augmentation.py [--folds 2] [--threads 4]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_split
from src.models_cnn import CNNClassifier
from src.preprocessing import preprocess

OUT = ROOT / "results" / "07_augmentation" / "diagnostico.csv"

CONFIGS = {
    "base":           {},
    "solo_desplaz":   {"augment": True, "aug_flip": False, "noise_std": 0.0},
    "solo_inversion": {"augment": True, "aug_shift": False, "noise_std": 0.0},
    "solo_ruido":     {"augment": True, "aug_shift": False, "aug_flip": False},
    "aug_60_epocas":  {"augment": True, "epochs": 60},
}


def views(Z: np.ndarray, seed: int = 123) -> dict:
    """Versiones de la validación para medir la invariancia de un modelo ya entrenado."""
    rng = np.random.default_rng(seed)
    shifts = rng.integers(0, Z.shape[1], len(Z))
    desplazada = np.stack([np.roll(z, -s) for z, s in zip(Z, shifts)])
    return {"original": Z, "desplazada": desplazada, "invertida": Z[:, ::-1].copy()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["fold", "config"])
    X, y = load_split("train")
    Z = preprocess(X)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
    for k, (tr, va) in enumerate(cv.split(Z, y)):
        if k >= args.folds:
            break
        for nombre, params in CONFIGS.items():
            if ((done["fold"] == k) & (done["config"] == nombre)).any():
                continue
            t0 = time.time()
            clf = CNNClassifier(**{"epochs": 20, **params}).fit(Z[tr], y[tr])
            rows = [{"fold": k, "config": nombre, "eval": "entrenamiento",
                     "pr_auc": average_precision_score(y[tr], clf.predict_proba(Z[tr])[:, 1])}]
            evals = views(Z[va]) if nombre == "base" else {"original": Z[va]}
            for ev, Zv in evals.items():
                rows.append({"fold": k, "config": nombre, "eval": ev,
                             "pr_auc": average_precision_score(y[va], clf.predict_proba(Zv)[:, 1])})
            for r in rows:
                r["segundos"] = round(time.time() - t0)
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_csv(OUT, index=False)
            print(f"fold {k} {nombre:<15} " + "  ".join(f"{r['eval']} {r['pr_auc']:.3f}" for r in rows)
                  + f"  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
