# -*- coding: utf-8 -*-
"""Hojas de contacto con cajas: 100 imagenes al azar por base (seed 42), en 4 hojas de 25. Estadisticas de cajas."""
import os, sys, json, random
from PIL import Image, ImageDraw, ImageOps
import pandas as pd
RAIZ = r"D:\mariposa"; COM = os.path.join(RAIZ, "ENTRENAMIENTO_YOLO", "_datos_comunes")
sys.path.insert(0, COM)
from split_sesadrn import split_experimento, especies_top, BASES_SELECCION
from sesadrn_cv_fusion import cargar_datasets_multiples
cache = json.load(open(os.path.join(COM, "cajas_cache.json"), encoding="utf-8"))
_, esp = especies_top(cargar_datasets_multiples([os.path.join(RAIZ, b) for b in BASES_SELECCION]))
df = split_experimento("E3", esp); df["clave"] = df.ruta.map(lambda p: os.path.relpath(p, RAIZ))
df["caja"] = df.clave.map(lambda k: cache[k]["caja"]); df["metodo"] = df.clave.map(lambda k: cache[k]["metodo"])
df["area"] = df.caja.map(lambda c: c[2] * c[3] if c else None)
df["estado"] = df.area.map(lambda a: "sin_caja" if a is None or a != a else ("sospechosa" if a > 0.95 or a < 0.02 else "ok"))
out = os.path.join(COM, "verificacion_cajas"); os.makedirs(out, exist_ok=True)
df.drop(columns=["ruta"]).to_csv(os.path.join(out, "cajas_todas.csv"), index=False, encoding="utf-8-sig")
st = df.groupby("dataset_origen").agg(n=("clave", "count"), sin_caja=("estado", lambda s: (s == "sin_caja").sum()),
        sospechosas=("estado", lambda s: (s == "sospechosa").sum()), area_gt95=("area", lambda s: (s > .95).sum()),
        area_lt2=("area", lambda s: (s < .02).sum()), alterno=("metodo", lambda s: (s == "alterno").sum()), area_media=("area", "mean"))
st.to_csv(os.path.join(out, "estadisticas_cajas.csv")); print(st.to_string())
print(df.groupby(["especie", "estado"]).size().unstack(fill_value=0).to_string())
rng = random.Random(42); T = 300
for base, d in df.groupby("dataset_origen"):
    idx = rng.sample(range(len(d)), min(100, len(d))); sel = d.iloc[idx]
    for h in range(4):
        hoja = Image.new("RGB", (5 * T, 5 * T), "white")
        for j, r in enumerate(sel.iloc[h * 25:(h + 1) * 25].itertuples()):
            im = ImageOps.exif_transpose(Image.open(r.ruta)).convert("RGB"); im.thumbnail((T, T)); w, hh = im.size
            if r.caja:
                dr = ImageDraw.Draw(im); cx, cy, bw, bh = r.caja
                dr.rectangle([(cx - bw / 2) * w, (cy - bh / 2) * hh, (cx + bw / 2) * w, (cy + bh / 2) * hh], outline="red", width=3)
            hoja.paste(im, ((j % 5) * T, (j // 5) * T))
        hoja.save(os.path.join(out, f"{os.path.basename(base)}_hoja{h+1}.jpg"), quality=85)
