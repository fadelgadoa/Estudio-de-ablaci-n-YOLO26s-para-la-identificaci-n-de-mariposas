# -*- coding: utf-8 -*-
"""Construye por especie: dataset/images (hardlinks en D:), dataset/labels, listas E1/E2/E3 train/val, yaml, meta y scripts."""
import os, sys, json, re
import pandas as pd
RAIZ = r"D:\mariposa"; EY = os.path.join(RAIZ, "ENTRENAMIENTO_YOLO"); COM = os.path.join(EY, "_datos_comunes")
sys.path.insert(0, COM)
from split_sesadrn import split_experimento, especies_top, BASES_SELECCION, EXPERIMENTOS
from sesadrn_cv_fusion import cargar_datasets_multiples
cache = json.load(open(os.path.join(COM, "cajas_cache.json"), encoding="utf-8"))
_, ESP = especies_top(cargar_datasets_multiples([os.path.join(RAIZ, b) for b in BASES_SELECCION]))
slug = lambda s: s.replace(" ", "_")

def estado(k):
    r = cache.get(k)
    if r is None or r["caja"] is None: return "sin_caja"
    c = r["caja"]; a = c[2] * c[3]
    # cajas >95 % son reales (mariposa de perfil que llena el cuadro, verificado visualmente); solo <2 % se descarta
    return "sospechosa" if a < 0.02 else "ok"

def nombre_plano(ruta):
    rel = os.path.relpath(ruta, RAIZ); return re.sub("[" + re.escape(chr(92)) + "/ ]+", "__", rel)

def main():
    dfs = {e: split_experimento(e, ESP) for e in EXPERIMENTOS}
    for e, d in dfs.items():
        d["clave"] = d.ruta.map(lambda p: os.path.relpath(p, RAIZ)); d["estado"] = d.clave.map(estado)
        d["plano"] = d.ruta.map(nombre_plano)
    rep = []
    for sp in ESP:
        base = os.path.join(EY, slug(sp)); dsd = os.path.join(base, "dataset")
        for sub in ("images", "labels"): os.makedirs(os.path.join(dsd, sub), exist_ok=True)
        todas = dfs["E3"]
        for r in todas.itertuples():
            dst = os.path.join(dsd, "images", r.plano)
            if not os.path.exists(dst): os.link(r.ruta, dst)             # hardlink: sin copiar bytes, mismo disco D:
            lab = os.path.join(dsd, "labels", os.path.splitext(r.plano)[0] + ".txt")
            txt = ""
            if r.especie == sp and r.estado == "ok":
                c = cache[r.clave]["caja"]; txt = "0 %.6f %.6f %.6f %.6f\n" % tuple(c)
            open(lab, "w").write(txt)
        for e, d in dfs.items():
            # descartar positivos sin caja o con caja sospechosa; los negativos se mantienen (etiqueta vacia)
            mal = (d.especie == sp) & (d.estado != "ok"); dd = d[~mal]
            for sub in ("train", "val"):
                s = dd[dd.subconjunto == sub]
                open(os.path.join(dsd, f"{e}_{sub}.txt"), "w").write("\n".join(os.path.join(dsd, "images", p).replace("\\", "/") for p in s.plano) + "\n")
            dd.assign(positivo=(dd.especie == sp)).drop(columns=["ruta"]).to_csv(os.path.join(dsd, f"meta_{e}.csv"), index=False, encoding="utf-8-sig")
            pos = dd[dd.especie == sp]
            rep.append(dict(especie=sp, exp=e, train=int((dd.subconjunto == "train").sum()), val=int((dd.subconjunto == "val").sum()),
                            pos_train=int((pos.subconjunto == "train").sum()), pos_val=int((pos.subconjunto == "val").sum()),
                            descartados_pos=int(mal.sum())))
            open(os.path.join(dsd, f"{e}.yaml"), "w", encoding="utf-8").write(
                f"# {sp} - {e}\npath: {dsd.replace(chr(92), '/')}\ntrain: {e}_train.txt\nval: {e}_val.txt\nnames:\n  0: {sp}\n")
    pd.DataFrame(rep).to_csv(os.path.join(COM, "resumen_datasets.csv"), index=False)
    print(pd.DataFrame(rep).to_string())
    est = pd.concat([d.assign(exp_=e) for e, d in dfs.items() if e == "E3"]).groupby(["dataset_origen", "estado"]).size().unstack(fill_value=0)
    print(est.to_string())
if __name__ == "__main__": main()
