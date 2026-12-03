"""Interpretabilidad de la CNN final del pipeline limpio (híbrida: curva + 23 features multipico).

Dos partes, ambas con la configuración "cnn_final" de scripts/run_ablation.py:

1. CV 5x1 (los mismos 5 folds que la primera repetición de la 5x5, seed 0). Se reentrena la red en cada fold y,
   sobre las estrellas de validación (fuera de fold, 37 planetas en total):
   - se comprueba que la predicción reproduce results/07_ablacion_limpio/cnn_final_oof.npy (repetición 0);
   - Grad-CAM de la curva y su concentración en los tránsitos del mejor BLS (attention_on_transits, con los
     parámetros del BLS del limpio);
   - importancia por grupos: cuánto cae el PR-AUC del fold al permutar entre estrellas la curva completa (las
     features quedan) o las 23 features completas (la curva queda). Mide en cuál de las dos partes se apoya la red.
2. Red entrenada con todo el entrenamiento (la misma que dio los puntajes del test en scripts/evaluate_test.py; se
   comprueba que los reproduce): Grad-CAM de las estrellas del test y predicción con cada parte neutralizada. El
   test ya se evaluó una vez; aquí solo se describe en qué se fija la red, no se decide nada con él.

Resultados en results/12_interpretabilidad/ (se salta lo que ya existe; ~6 min en el PC de la casa):
    cv_estrellas.csv     una fila por estrella del entrenamiento (fold, oof, atención en tránsitos, período BLS)
    cv_grupos.csv        PR-AUC por fold con la curva o las features permutadas
    cv_mapas.npz         Grad-CAM y máscara de tránsitos de los planetas y los 30 falsos positivos más fuertes
    test_estrellas.csv   una fila por estrella del test (puntaje, puntaje sin curva / sin features, atención)
    test_mapas.npz       Grad-CAM y máscara de tránsitos de todas las estrellas del test
    cnn_final_completa.pt  pesos de la red entrenada con todo el entrenamiento (ignorado por git)

Uso (desde la raíz del repo): python scripts/interpret_cnn.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_test  # noqa: E402
import run_ablation  # noqa: E402

from src.data import load_train_test  # noqa: E402
from src.interpretability import attention_on_transits, bls_transit_mask, grad_cam  # noqa: E402
from src.pipelines import PIPELINES, ablation_dir  # noqa: E402

DATOS, CNN = "limpio", "cnn_final"
OUT = ROOT / "results" / "12_interpretabilidad"
P = PIPELINES[DATOS]
N_PERM = 5   # repeticiones de cada permutación por grupo


def mascaras(Z: np.ndarray) -> list:
    """Máscara de los tránsitos del mejor BLS de cada curva, con los parámetros del pipeline limpio."""
    f = lambda z: bls_transit_mask(z, P["cadence_min"], P["periods"], P["durations"])   # noqa: E731
    return Parallel(n_jobs=-1)(delayed(f)(z) for z in Z)


def permutar(X: np.ndarray, cols: slice, rng) -> np.ndarray:
    """Copia de X con las columnas `cols` permutadas entre filas (la curva o las features de otra estrella)."""
    Xp = X.copy()
    Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
    return Xp


def parte_cv(Z_tr, y, params, masks):
    from src.models_cnn import CNNClassifier
    n_tab = params["n_tab"]
    curva, tab = slice(0, -n_tab), slice(-n_tab, None)
    oof_ref = np.load(ablation_dir(DATOS) / f"{CNN}_oof.npy")[0]
    est = pd.DataFrame({"label": y, "fold": -1, "oof": np.nan, "oof_guardado": oof_ref, "atencion_cam": np.nan})
    grupos, cams = [], np.zeros((len(y), Z_tr.shape[1] - n_tab), dtype=np.float32)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=0)
    for k, (tr, va) in enumerate(cv.split(Z_tr, y)):
        print(f"fold {k}: entrenando...", flush=True)
        clf = CNNClassifier(**params).fit(Z_tr[tr], y[tr])
        p = clf.predict_proba(Z_tr[va])[:, 1]
        est.loc[va, "fold"], est.loc[va, "oof"] = k, p
        cam = grad_cam(clf, Z_tr[va])
        cams[va] = cam
        est.loc[va, "atencion_cam"] = [attention_on_transits(c, masks[i][0]) for c, i in zip(cam, va)]
        rng = np.random.default_rng(k)
        fila = {"fold": k, "pr_auc": average_precision_score(y[va], p)}
        for nombre, cols in [("sin_curva", curva), ("sin_features", tab)]:
            fila[nombre] = np.mean([average_precision_score(
                y[va], clf.predict_proba(permutar(Z_tr[va], cols, rng))[:, 1]) for _ in range(N_PERM)])
        grupos.append(fila)
        print({c: round(v, 3) for c, v in fila.items()}, flush=True)
    return est, pd.DataFrame(grupos), cams


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from src.models_cnn import ARCHS, CNN1D, CNNClassifier
    import torch

    X_train, y_train, X_test, y_test = load_train_test()
    evaluate_test.DATOS = run_ablation.DATOS = DATOS
    Z_tr, Z_te, params = evaluate_test.cnn_inputs(run_ablation.cnn_configs()[CNN], X_train, X_test)
    n_tab = params["n_tab"]
    print("parámetros de la CNN:", params, flush=True)

    if not (OUT / "cv_estrellas.csv").exists():
        print("máscaras BLS del entrenamiento...", flush=True)
        masks = mascaras(Z_tr[:, :-n_tab])
        est, grupos, cams = parte_cv(Z_tr, y_train, params, masks)
        est["bls_period"] = [m[1] for m in masks]
        est["frac_transito"] = [m[0].mean() for m in masks]
        # Mapas solo de los planetas y de los 30 falsos positivos más fuertes (fuera de fold)
        guardar = np.r_[np.flatnonzero(y_train == 1),
                        est[est.label == 0].sort_values("oof", ascending=False).index[:30].to_numpy()]
        np.savez_compressed(OUT / "cv_mapas.npz", idx=guardar, cam=cams[guardar].astype(np.float16),
                            mascara=np.stack([masks[i][0] for i in guardar]))
        est.to_csv(OUT / "cv_estrellas.csv", index_label="estrella")
        grupos.to_csv(OUT / "cv_grupos.csv", index=False)
        print("diferencia máxima con el oof guardado:", np.abs(est.oof - est.oof_guardado).max(), flush=True)

    if not (OUT / "test_estrellas.csv").exists():
        ruta = OUT / "cnn_final_completa.pt"
        clf = CNNClassifier(**params)
        if ruta.exists():
            estado = torch.load(ruta, weights_only=False)   # archivo propio: incluye arrays de numpy
            clf.net_ = CNN1D(dropout=clf.dropout, n_tab=n_tab, **ARCHS[params["arch"]])
            clf.net_.load_state_dict(estado["net"])
            clf.tab_mean_, clf.tab_std_ = estado["tab_mean"], estado["tab_std"]
            clf.classes_ = np.array([0, 1])
        else:
            print("entrenando con todo el entrenamiento...", flush=True)
            clf.fit(Z_tr, y_train)
            torch.save({"net": clf.net_.state_dict(), "tab_mean": clf.tab_mean_, "tab_std": clf.tab_std_}, ruta)
        p = clf.predict_proba(Z_te)[:, 1]
        guardado = pd.read_csv(ROOT / "results" / f"12_test_{DATOS}" / "puntajes.csv")["cnn"].to_numpy()
        print("diferencia máxima con los puntajes del test guardados:", np.abs(p - guardado).max(), flush=True)
        # Cada parte neutralizada: la curva plana (0 = nivel de la mediana tras el preprocesamiento) o las
        # features en la mediana del entrenamiento.
        Z_sin_curva, Z_sin_tab = Z_te.copy(), Z_te.copy()
        Z_sin_curva[:, :-n_tab] = 0.0
        Z_sin_tab[:, -n_tab:] = np.median(Z_tr[:, -n_tab:], axis=0)
        masks = mascaras(Z_te[:, :-n_tab])
        cam = grad_cam(clf, Z_te)
        pd.DataFrame({"label": y_test, "p_cnn": p, "p_sin_curva": clf.predict_proba(Z_sin_curva)[:, 1],
                      "p_sin_features": clf.predict_proba(Z_sin_tab)[:, 1],
                      "atencion_cam": [attention_on_transits(c, m[0]) for c, m in zip(cam, masks)],
                      "bls_period": [m[1] for m in masks], "frac_transito": [m[0].mean() for m in masks]}
                     ).to_csv(OUT / "test_estrellas.csv", index_label="estrella")
        np.savez_compressed(OUT / "test_mapas.npz", cam=cam.astype(np.float16), mascara=np.stack([m[0] for m in masks]))
    print("listo:", OUT)


if __name__ == "__main__":
    main()
