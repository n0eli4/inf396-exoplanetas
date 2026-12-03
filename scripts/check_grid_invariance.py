"""¿La CNN del pipeline limpio depende de la alineación entre la curva y la grilla del pooling?

Contexto (pendientes.md, notebook 07): en el limpio, la CNN sin augmentation da PR-AUC 0,349 en CV 5x1, pero si se
corre la validación 1 bloque su resultado se hunde. Un detector de tránsitos no debería cambiar: los tránsitos ocurren
en instantes al azar respecto de la grilla de muestreo. Elegir la alineación que mejor resulta sería seleccionar un
artefacto, así que aquí se mide qué queda cuando la red NO puede depender de la alineación:

  - antialias (arquitecturas "blur" y "pool2_blur" de src/models_cnn.py): pooling con suavizado previo (BlurPool,
    Zhang 2019), que hace a la red casi invariante a desplazamientos por construcción;
  - TTA: promedio de la probabilidad sobre la validación corrida 0, 1, ..., S-1 puntos (S = paso total del pooling,
    pool ** 3). Esa predicción es invariante a cualquier desplazamiento entero, sea cual sea la red.

Para cada configuración se entrena una vez por fold (CV 5x1, la partición de siempre) y se evalúa la validación
corrida k = 0..S-1 puntos. Si la red usa tránsitos, el PR-AUC casi no cambia con k y la TTA queda cerca del k = 0; si
usa un artefacto sincronizado con la grilla, el k = 0 queda muy por encima del resto.

Escribe results/07_invariancia/<config>.csv (PR-AUC por fold y desplazamiento), <config>_tta_oof.npy y
results/07_invariancia/resumen.csv. Se salta las configuraciones ya hechas.
Uso: python scripts/check_grid_invariance.py [--solo cfg1 cfg2 ...]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_train_test  # noqa: E402
from src.models_cnn import ARCHS, CNNClassifier  # noqa: E402
from src.pipelines import PIPELINES  # noqa: E402
from src.preprocessing import preprocess  # noqa: E402

OUT = ROOT / "results" / "07_invariancia"
SIN_AUG = {"augment": False, "epochs": 20}      # = cnn_sin_aug del limpio (run_ablation.py)
CON_AUG = {"augment": True, "epochs": 60}       # = CNN_DEFAULTS_LIMPIO
CONFIGS = {
    "sin_aug":            {**SIN_AUG},
    "sin_aug_blur":       {**SIN_AUG, "arch": "blur"},
    "sin_aug_pool2":      {**SIN_AUG, "arch": "pool2"},
    "sin_aug_pool2_blur": {**SIN_AUG, "arch": "pool2_blur"},
    "aug":                {**CON_AUG},
    "aug_blur":           {**CON_AUG, "arch": "blur"},
    "aug_pool2_blur":     {**CON_AUG, "arch": "pool2_blur"},
}


def paso_total(arch: str) -> int:
    a = ARCHS[arch]
    return a.get("pool", 4) ** len(a.get("channels", (16, 32, 64)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--solo", nargs="*")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    X_tr, y, _, _ = load_train_test()
    Z = preprocess(X_tr, **PIPELINES["limpio"]["prep"])
    folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=0).split(Z, y))

    for nombre, params in CONFIGS.items():
        if args.solo and nombre not in args.solo:
            continue
        if (OUT / f"{nombre}.csv").exists():
            print(f"{nombre}: ya existe, se salta", flush=True)
            continue
        S = min(paso_total(params.get("arch", "base")), Z.shape[1])
        t0, filas, oof = time.time(), [], np.zeros(len(y))
        for f, (tr, va) in enumerate(folds):
            clf = CNNClassifier(**params).fit(Z[tr], y[tr])
            probs = np.stack([clf.predict_proba(np.roll(Z[va], k, axis=1))[:, 1] for k in range(S)])
            oof[va] = probs.mean(axis=0)
            fila = {"fold": f, "tta": average_precision_score(y[va], oof[va])}
            fila.update({f"k{k}": average_precision_score(y[va], probs[k]) for k in range(S)})
            filas.append(fila)
        df = pd.DataFrame(filas)
        df.to_csv(OUT / f"{nombre}.csv", index=False)
        np.save(OUT / f"{nombre}_tta_oof.npy", oof)
        ks = df[[f"k{k}" for k in range(S)]].mean()        # PR-AUC medio (sobre folds) de cada desplazamiento
        print(f"{nombre:20s} S={S:3d}  k=0 {ks.iloc[0]:.3f}  k=1 {ks.iloc[1]:.3f}  media sobre k {ks.mean():.3f}  "
              f"[{ks.min():.3f}; {ks.max():.3f}]  TTA {df['tta'].mean():.3f}  ({time.time() - t0:.0f} s)", flush=True)

    filas = []
    for nombre in CONFIGS:
        p = OUT / f"{nombre}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        ks = df[[c for c in df.columns if c.startswith("k")]].mean()
        filas.append({"config": nombre, "S": len(ks), "k0": ks.iloc[0], "k1": ks.iloc[1], "media_k": ks.mean(),
                      "min_k": ks.min(), "max_k": ks.max(), "tta": df["tta"].mean(), "tta_std": df["tta"].std()})
    pd.DataFrame(filas).to_csv(OUT / "resumen.csv", index=False)


if __name__ == "__main__":
    main()
