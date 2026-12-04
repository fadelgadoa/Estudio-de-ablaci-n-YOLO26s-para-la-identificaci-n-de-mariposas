# -*- coding: utf-8 -*-
"""Reproduce la seleccion top_n=6 y el split por individuo (seed 42) del SESADRN, para E1/E2/E3."""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
RAIZ = r"D:\mariposa"; sys.path.insert(0, RAIZ)
from sesadrn_cv_fusion import cargar_datasets_multiples

EXPERIMENTOS = {
    "E1": ["dataset_A"],
    "E2": ["dataset_A", "dataset_aumentado2"],
    "E3": ["dataset_A", "dataset_aumentado2", "dataset_aumentado_aleatorio"],
}
# Seleccion del SESADRN se hizo con las TRES bases (comando de python.txt); se fija igual en E1/E2/E3
BASES_SELECCION = EXPERIMENTOS["E3"]; TOP_N = 6; MIN_IND = 14; VAL_FRAC = 0.2; SEED = 42

def dividir_por_individuo(df, val_frac, seed):          # copia exacta de sesadrn_entrenamiento_unico_fusion_resume.py
    n = max(2, int(round(1.0 / val_frac)))
    skf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    return next(skf.split(np.zeros(len(df)), df["y"].to_numpy(), df["grupo"].to_numpy()))

def especies_top(df_all):
    an = df_all.groupby("especie").agg(individuos=("grupo", "nunique"), imagenes=("ruta", "count")).reset_index()
    an = an.sort_values(["individuos", "imagenes"], ascending=False)
    an["apta"] = an["individuos"] >= MIN_IND
    return an, an[an["apta"]]["especie"].tolist()[:TOP_N]

def split_experimento(exp, especies):
    df_all = cargar_datasets_multiples([os.path.join(RAIZ, b) for b in EXPERIMENTOS[exp]])
    df = df_all[df_all["especie"].isin(especies)].copy().reset_index(drop=True)
    nombres = sorted(df["especie"].unique())
    df["y"] = df["especie"].map({c: i for i, c in enumerate(nombres)})
    tr, va = dividir_por_individuo(df, VAL_FRAC, SEED)
    df["subconjunto"] = "train"; df.loc[va, "subconjunto"] = "val"
    return df.drop(columns=["y"])

if __name__ == "__main__":
    out = os.path.join(RAIZ, "ENTRENAMIENTO_YOLO", "_datos_comunes"); os.makedirs(out, exist_ok=True)
    an, esp = especies_top(cargar_datasets_multiples([os.path.join(RAIZ, b) for b in BASES_SELECCION]))
    an.to_csv(os.path.join(out, "analisis_especies.csv"), index=False, encoding="utf-8-sig")
    print("Especies:", esp); json.dump(sorted(esp), open(os.path.join(out, "clases.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for e in EXPERIMENTOS:
        df = split_experimento(e, esp); df.to_csv(os.path.join(out, f"split_{e}.csv"), index=False, encoding="utf-8-sig")
        print(e, len(df), df.subconjunto.value_counts().to_dict())
        print(df.groupby(["especie", "subconjunto"]).size().unstack(fill_value=0).to_string())
