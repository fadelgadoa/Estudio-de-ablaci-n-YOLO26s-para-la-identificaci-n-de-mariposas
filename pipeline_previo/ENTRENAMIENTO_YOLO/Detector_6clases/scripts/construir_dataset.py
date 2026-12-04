# -*- coding: utf-8 -*-
"""Detector unico de 6 clases: etiquetas (clase = especie, caja = rembg de cajas_cache.json) y listas E1/E2/E3.
Imagenes = hardlinks ya existentes en D: (Danaus_gilippus/dataset/images, que contiene las 4050 de E3). Mismos splits y mismas
cajas que los 6 detectores; se descartan los positivos con caja sospechosa (<2 %). Sin negativos: toda imagen tiene su especie."""
import os, json, pandas as pd
EY = r"D:\mariposa\ENTRENAMIENTO_YOLO"; OUT = os.path.join(EY, "Detector_6clases", "dataset")
ESP = ["Phoebis sennae", "Hamadryas februa", "Hamadryas feronia", "Dione vanillae", "Danaus gilippus", "Pyrisitia leuce"]   # = ESPECIES del orquestador
cache = json.load(open(os.path.join(EY, "_datos_comunes", "cajas_cache.json"), encoding="utf-8"))
IMG = os.path.join(EY, "Danaus_gilippus", "dataset", "images")
os.makedirs(os.path.join(OUT, "images"), exist_ok=True); os.makedirs(os.path.join(OUT, "labels"), exist_ok=True)
for e in ("E1", "E2", "E3"):
    d = pd.concat([pd.read_csv(os.path.join(EY, s.replace(" ", "_"), "dataset", f"meta_{e}.csv"), encoding="utf-8-sig").query("positivo") for s in ESP])
    assert (d.estado == "ok").all()
    for r in d.itertuples():
        src = os.path.join(IMG, r.plano); dst = os.path.join(OUT, "images", r.plano)
        if not os.path.exists(dst): os.link(src, dst)
        c = cache[r.clave]["caja"]
        open(os.path.join(OUT, "labels", os.path.splitext(r.plano)[0] + ".txt"), "w").write("%d %.6f %.6f %.6f %.6f\n" % ((ESP.index(r.especie),) + tuple(c)))
    for sub in ("train", "val"):
        s = d[d.subconjunto == sub]
        open(os.path.join(OUT, f"{e}_{sub}.txt"), "w").write("\n".join((OUT + "/images/" + p).replace("\\", "/") for p in s.plano) + "\n")
    d.drop(columns=["positivo"]).to_csv(os.path.join(OUT, f"meta_{e}.csv"), index=False, encoding="utf-8-sig")
    open(os.path.join(OUT, f"{e}.yaml"), "w", encoding="utf-8").write(
        f"# detector unico 6 clases - {e}\npath: {OUT.replace(chr(92), '/')}\ntrain: {e}_train.txt\nval: {e}_val.txt\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(ESP)))
    print(e, d.groupby(["subconjunto", "especie"]).size().unstack(fill_value=0).to_string())
