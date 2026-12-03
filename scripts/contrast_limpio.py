"""Contrastes de hipótesis sobre los resultados del pipeline limpio (mismo formato que el notebook 09).

Lee results/07_ablacion_limpio/ (lo escribe run_ablation.py --datos limpio) y escribe:
  - results/07_comparacion_limpio.csv: cada modelo con su PR-AUC, recall y precisión con el umbral elegido en CV, y
    la diferencia pareada contra el Random Forest base (t-test corregido de Nadeau y Bengio, Wilcoxon y Holm).
  - results/07_contrastes_limpio.csv: cada variante de la ablación contra su base (RF, XGBoost y CNN), con Holm
    sobre todas las comparaciones juntas, como en el notebook 09.
Las CNN tienen CV 5x1 (la primera repetición de la 5x5): paired_diff las compara solo en esos 5 folds. Si ya está
la CV 5x5 de cnn_final, se agregan esa CNN, su ensamble con el RF multipico (results/07_ablacion_limpio/
ensamble_final.csv y _oof.npy) y sus contrastes en los 25 folds.

Uso: python scripts/contrast_limpio.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_train_test  # noqa: E402
from src.evaluation import (choose_threshold, compute_metrics, ensemble_cv, holm, paired_diff,  # noqa: E402
                            paired_tests, summarize_cv)

ABL = ROOT / "results" / "07_ablacion_limpio"

MODELOS = {   # clave en ABL -> etiqueta
    "rf_base": "Random Forest (18 features)",
    "rf_multipico": "Random Forest + búsqueda del período (23)",
    "xgb_base": "XGBoost (18)",
    "xgb_multipico": "XGBoost + búsqueda del período (23)",
    "ramo_knn": "KNN (k=15)",
    "ramo_lda": "LDA con encogimiento",
    "ramo_logistica_l1": "Logística L1 (lasso)",
    "ramo_logistica_l2": "Logística L2 (ridge)",
    "ramo_svm": "SVM RBF",
    "cnn_base": "CNN con augmentation (5x1)",
    "cnn_inv": "CNN invariante: pool2 + suavizado + TTA (5x1)",
    "cnn_hibrida_multi": "CNN híbrida + 23 features (5x1)",
    "cnn_hibrida_multi_aug_inv": "CNN híbrida invariante + 23 features = cnn_final (5x1)",
}
VARIANTES_CLASICAS = ["sin_peso", "sin_detrend", "sin_recorte", "ventana_301", "cadencia_15", "cadencia_60",
                      "periodos_15", "grilla_log", "consistencia", "multipico", "completo", "ajustado"]
EXTRA = [   # contrastes puntuales: (etiqueta, nuevo, referencia)
    ("CNN final vs Random Forest + búsqueda del período (5 folds)", "cnn_hibrida_multi_aug_inv", "rf_multipico"),
    ("CNN final vs CNN híbrida sin invariancia", "cnn_hibrida_multi_aug_inv", "cnn_hibrida_multi"),
    ("CNN invariante sin augmentation vs con augmentation", "cnn_hibrida_multi_inv", "cnn_hibrida_multi_aug_inv"),
]


def leer(clave: str) -> pd.DataFrame:
    return pd.read_csv(ABL / f"{clave}.csv")


def agregar_final(y):
    """Si ya está la CV 5x5 de cnn_final: la suma a las tablas, con su ensamble con el RF multipico (5x5)."""
    if not (ABL / "cnn_final.csv").exists():
        return
    folds, oof = ensemble_cv([np.load(ABL / "cnn_final_oof.npy"), np.load(ABL / "rf_multipico_oof.npy")], y)
    folds.to_csv(ABL / "ensamble_final.csv", index=False)
    np.save(ABL / "ensamble_final_oof.npy", oof)
    MODELOS["cnn_final"] = "CNN final (5x5)"
    MODELOS["ensamble_final"] = "Ensamble por rankings CNN final + RF búsqueda del período (5x5)"
    EXTRA.extend([
        ("CNN final (5x5) vs Random Forest + búsqueda del período (25 folds)", "cnn_final", "rf_multipico"),
        ("Ensamble final vs CNN final (25 folds)", "ensamble_final", "cnn_final"),
        ("Ensamble final vs Random Forest + búsqueda del período (25 folds)", "ensamble_final", "rf_multipico"),
    ])


def main():
    _, y, _, _ = load_train_test()
    agregar_final(y)
    ref = leer("rf_base")
    filas = []
    for clave, etiqueta in MODELOS.items():
        folds, oof = leer(clave), np.load(ABL / f"{clave}_oof.npy")
        oof = np.atleast_2d(oof)
        s = summarize_cv(folds)
        thr = choose_threshold(y, oof)
        m = compute_metrics(np.tile(y, len(oof)), oof.ravel(), thr)
        fila = {"modelo": etiqueta, "clave": clave, "n_folds": len(folds), "pr_auc": s.loc["pr_auc", "mean"],
                "pr_auc_std": s.loc["pr_auc", "std"], "recall@umbral_cv": m["recall"], "prec@umbral_cv": m["precision"]}
        if clave != "rf_base":
            fila.update({f"vs RF: {k}": v for k, v in paired_tests(paired_diff(folds, ref)).items()
                         if k in ("delta", "p_t_corregido", "p_wilcoxon", "n_folds")})
        filas.append(fila)
    comp = pd.DataFrame(filas)
    mask = comp["vs RF: p_t_corregido"].notna()
    comp.loc[mask, "vs RF: p_holm"] = holm(comp.loc[mask, "vs RF: p_t_corregido"])
    comp.to_csv(ROOT / "results" / "07_comparacion_limpio.csv", index=False)

    filas = []
    for m, nombre in [("rf", "Random Forest"), ("xgb", "XGBoost")]:
        base = leer(f"{m}_base")
        for v in VARIANTES_CLASICAS:
            if (ABL / f"{m}_{v}.csv").exists():
                filas.append({"modelo": nombre, "variante": v, **paired_tests(paired_diff(leer(f"{m}_{v}"), base))})
    base = leer("cnn_base")
    for p in sorted(ABL.glob("cnn_*.csv")):
        if p.stem not in ("cnn_base", "cnn_final"):     # cnn_final repite a cnn_hibrida_multi_aug_inv (en 5x5)
            filas.append({"modelo": "CNN 1D", "variante": p.stem[4:],
                          **paired_tests(paired_diff(pd.read_csv(p), base))})
    for etiqueta, nuevo, refe in EXTRA:
        filas.append({"modelo": "contraste", "variante": etiqueta, **paired_tests(paired_diff(leer(nuevo), leer(refe)))})
    pruebas = pd.DataFrame(filas)
    pruebas["p_holm"] = holm(pruebas.p_t_corregido.fillna(1.0))
    pruebas["p_wilcoxon_holm"] = holm(pruebas.p_wilcoxon.fillna(1.0))
    pruebas["signif. t corregido (Holm)"] = pruebas.p_holm < 0.05
    pruebas["signif. Wilcoxon (Holm)"] = pruebas.p_wilcoxon_holm < 0.05
    pruebas.to_csv(ROOT / "results" / "07_contrastes_limpio.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 60)
    print(comp.drop(columns=["clave"]).round(3).to_string(index=False))
    print()
    print(pruebas.drop(columns=["n_folds"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
