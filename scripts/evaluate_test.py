"""Evaluación ÚNICA de los modelos finales en el conjunto de prueba oficial (5 planetas entre 570 estrellas).

El test se toca una sola vez, con los modelos ya decididos en validación cruzada. Por eso el script exige
--ejecutar y se niega a correr si ya existen resultados (salvo --sobrescribir, que hay que justificar en el
informe).

Modelos:
  - Random Forest y XGBoost con la variante de features de --features (por defecto las 18 base; en el limpio, la
    final es "multipico", 23 features);
  - la CNN final (una configuración de CNN_CONFIGS en scripts/run_ablation.py, ya evaluada en CV 5x5);
  - el ensamble CNN + RF por promedio de rankings.
El umbral de cada modelo se elige con choose_threshold sobre sus predicciones fuera de fold del entrenamiento
(results/07_ablacion/<nombre>_oof.npy) y se aplica tal cual al test. Cada modelo se reentrena con todo el
entrenamiento.

Uso (desde la raíz del repo):
    python scripts/evaluate_test.py --datos limpio --cnn cnn_final --features multipico --ejecutar
Con --datos limpio (el pipeline sin la fuga, ver src/pipelines.py) los resultados van a results/12_test_limpio/.
Escribe results/12_test/resumen.csv (métricas con IC 95% por bootstrap), results/12_test/puntajes.csv
(puntaje de cada modelo para cada estrella del test) y results/12_test/posiciones.csv (puesto de cada planeta).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_ablation  # noqa: E402

from src.data import load_train_test  # noqa: E402
from src.evaluation import choose_threshold, ensemble_cv, rank_average, report_test  # noqa: E402
from src.models_classic import make_random_forest, make_xgboost, select_columns  # noqa: E402
from src.pipelines import PIPELINES, ablation_dir, features_path  # noqa: E402
from src.preprocessing import preprocess  # noqa: E402

DATOS = "original"   # lo cambia --datos
ABL = ablation_dir(DATOS)
OUT = ROOT / "results" / "12_test"


def features(variant: str, split: str) -> pd.DataFrame:
    return pd.read_csv(features_path(DATOS, variant, split))


def cnn_inputs(cfg: dict, X_train, X_test):
    """Entradas de la CNN según su configuración: curva preprocesada y, si es híbrida, las features al final."""
    prep = {**PIPELINES[DATOS]["prep"], **cfg.get("prep", {})}
    if prep.get("window") == "larga":
        prep["window"] = PIPELINES[DATOS]["ventana_larga"]
    Z_tr, Z_te = preprocess(X_train, **prep), preprocess(X_test, **prep)
    params = run_ablation.cnn_params(cfg, 20)
    if "tab" in cfg:
        F_tr, F_te = features(cfg["tab"], "train"), features(cfg["tab"], "test")
        cols = select_columns(F_tr, "todas")
        Z_tr, Z_te = np.hstack([Z_tr, F_tr[cols].to_numpy()]), np.hstack([Z_te, F_te[cols].to_numpy()])
        params["n_tab"] = len(cols)
    return Z_tr, Z_te, params


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datos", choices=list(PIPELINES), default="original")
    parser.add_argument("--cnn", required=True, help="nombre de la CNN final en CNN_CONFIGS (con su CV 5x5 hecha)")
    parser.add_argument("--features", default="base",
                        help="variante de features de RF y XGBoost (en el limpio, la final es 'multipico')")
    parser.add_argument("--ejecutar", action="store_true", help="confirma que los modelos ya están decididos")
    parser.add_argument("--sobrescribir", action="store_true")
    args = parser.parse_args()
    global DATOS, ABL, OUT
    DATOS, ABL = args.datos, ablation_dir(args.datos)
    OUT = ROOT / "results" / ("12_test" if DATOS == "original" else f"12_test_{DATOS}")

    if not args.ejecutar:
        sys.exit("El test se evalúa una sola vez. Revisa que los modelos estén decididos y agrega --ejecutar.")
    if (OUT / "resumen.csv").exists() and not args.sobrescribir:
        sys.exit(f"Ya existe {OUT / 'resumen.csv'}: el test ya se evaluó. Usa --sobrescribir solo si se justifica.")
    oof_cnn_path = ABL / f"{args.cnn}_oof.npy"
    if not oof_cnn_path.exists():
        sys.exit(f"Falta {oof_cnn_path.name}: corre antes run_ablation.py --datos {DATOS} --grupo cnn --solo {args.cnn} "
                 "--repeats-cnn 5")

    from src.models_cnn import CNNClassifier   # import tardío: torch solo se carga si se usa

    X_train, y_train, X_test, y_test = load_train_test()
    F_tr, F_te = features(args.features, "train"), features(args.features, "test")
    cols = select_columns(F_tr, "todas")
    assert np.array_equal(F_tr["label"].to_numpy(), y_train) and np.array_equal(F_te["label"].to_numpy(), y_test)

    v = args.features
    oof = {"random_forest": np.load(ABL / f"rf_{v}_oof.npy"), "xgboost": np.load(ABL / f"xgb_{v}_oof.npy"),
           "cnn": np.load(oof_cnn_path)}
    _, oof["ensamble_cnn_rf"] = ensemble_cv([oof["cnn"], oof["random_forest"]], y_train)
    umbrales = {m: choose_threshold(y_train, o) for m, o in oof.items()}

    puntajes = {}
    puntajes["random_forest"] = make_random_forest().fit(F_tr[cols].to_numpy(), y_train).predict_proba(
        F_te[cols].to_numpy())[:, 1]
    puntajes["xgboost"] = make_xgboost().fit(F_tr[cols].to_numpy(), y_train).predict_proba(F_te[cols].to_numpy())[:, 1]
    run_ablation.DATOS = DATOS
    Z_tr, Z_te, params = cnn_inputs(run_ablation.cnn_configs()[args.cnn], X_train, X_test)
    puntajes["cnn"] = CNNClassifier(**params).fit(Z_tr, y_train).predict_proba(Z_te)[:, 1]
    puntajes["ensamble_cnn_rf"] = rank_average([puntajes["cnn"], puntajes["random_forest"]])

    OUT.mkdir(parents=True, exist_ok=True)
    filas, posiciones = [], {}
    for m, s in puntajes.items():
        r = report_test(y_test, s, threshold=umbrales[m])
        filas.append({"modelo": m, "umbral_cv": umbrales[m],
                      **{f"{met}_{c}": r.loc[met, c] for met in r.index for c in r.columns}})
        orden = (-s).argsort().argsort() + 1                      # puesto de cada estrella (1 = más sospechosa)
        posiciones[m] = orden[y_test == 1]
    resumen = pd.DataFrame(filas)
    resumen.to_csv(OUT / "resumen.csv", index=False)
    pd.DataFrame({"label": y_test, **puntajes}).to_csv(OUT / "puntajes.csv", index=False)
    pd.DataFrame(posiciones, index=[f"planeta_{i}" for i in np.where(y_test == 1)[0]]).to_csv(OUT / "posiciones.csv")
    print(resumen.round(3).to_string(index=False))
    print("\nPuesto de cada planeta del test (de 570):")
    print(pd.DataFrame(posiciones, index=np.where(y_test == 1)[0]).to_string())


if __name__ == "__main__":
    main()
