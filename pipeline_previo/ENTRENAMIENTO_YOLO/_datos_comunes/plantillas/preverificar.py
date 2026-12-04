# -*- coding: utf-8 -*-
"""Pre-verificacion de @ESPECIE@: imagenes legibles, cada imagen con su .txt, formato YOLO valido,
sin duplicados entre train y val y sin individuos cruzados. Uso: python preverificar.py E1"""
import os, sys, hashlib
import pandas as pd
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
DS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset")

def verificar(exp, rapido=False):
    errores = []
    meta = pd.read_csv(os.path.join(DS, f"meta_{exp}.csv"), encoding="utf-8-sig")
    listas = {s: [l.strip() for l in open(os.path.join(DS, f"{exp}_{s}.txt")) if l.strip()] for s in ("train", "val")}
    for s, lst in listas.items():
        if not lst: errores.append(f"lista {s} vacia")
        for p in lst:
            lab = p.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            if not os.path.exists(p): errores.append(f"falta imagen {p}"); continue
            if not os.path.exists(lab): errores.append(f"falta etiqueta {lab}"); continue
            try:
                with Image.open(p) as im: im.verify()
            except Exception as e: errores.append(f"imagen corrupta {p}: {e}")
            for ln in open(lab).read().splitlines():
                v = ln.split()
                if len(v) != 5 or v[0] != "0": errores.append(f"formato invalido {lab}: {ln}"); continue
                x, y, w, h = map(float, v[1:])
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1 and x - w / 2 >= -1e-6 and x + w / 2 <= 1 + 1e-6 and y - h / 2 >= -1e-6 and y + h / 2 <= 1 + 1e-6):
                    errores.append(f"caja fuera de rango {lab}: {ln}")
    inter = set(listas["train"]) & set(listas["val"])
    if inter: errores.append(f"{len(inter)} imagenes en train y val")
    m = meta.set_index("plano"); nombre = lambda p: os.path.basename(p)
    gt = set(m.loc[[nombre(p) for p in listas["train"]], "grupo"]); gv = set(m.loc[[nombre(p) for p in listas["val"]], "grupo"])
    if gt & gv: errores.append(f"{len(gt & gv)} individuos cruzados entre train y val: {list(gt & gv)[:5]}")
    pos = meta[meta.positivo]; n_pos_tr = int((pos.subconjunto == "train").sum()); n_pos_va = int((pos.subconjunto == "val").sum())
    if n_pos_va == 0 or n_pos_tr == 0: errores.append("sin positivos en train o val")
    print(f"[@ESPECIE@ {exp}] train {len(listas['train'])} (pos {n_pos_tr}) | val {len(listas['val'])} (pos {n_pos_va}) | errores {len(errores)}")
    for e in errores[:20]: print("  -", e)
    return not errores

if __name__ == "__main__":
    ok = verificar(sys.argv[1] if len(sys.argv) > 1 else "E1"); sys.exit(0 if ok else 1)
