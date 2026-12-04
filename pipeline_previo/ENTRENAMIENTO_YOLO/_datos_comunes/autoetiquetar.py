# -*- coding: utf-8 -*-
"""Auto-etiquetado de cajas con rembg (CPU). Cache JSON en _datos_comunes/cajas_cache.json.
mascara alfa > UMBRAL -> componente conexo mas grande -> caja minima + margen 3 % -> YOLO normalizado.
Si falla (sin mascara / caja >95 % o <2 % del area) cae a un metodo alternativo (diferencia con el color del fondo)."""
import os, sys, json, time
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from rembg import new_session, remove
Image.MAX_IMAGE_PIXELS = None
RAIZ = r"D:\mariposa"; COM = os.path.join(RAIZ, "ENTRENAMIENTO_YOLO", "_datos_comunes")
sys.path.insert(0, COM)
from split_sesadrn import split_experimento, especies_top, BASES_SELECCION
from sesadrn_cv_fusion import cargar_datasets_multiples
UMBRAL, MARGEN, LADO = 128, 0.03, 1024
CACHE = os.path.join(COM, "cajas_cache.json")

def mayor_componente(m):
    lab, n = ndi.label(m)
    if n == 0: return None
    cnt = np.bincount(lab.ravel()); cnt[0] = 0
    return lab == cnt.argmax()

def caja(m):
    ys, xs = np.where(m); h, w = m.shape
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    mx, my = MARGEN * w, MARGEN * h
    x0, x1 = max(0, x0 - mx), min(w, x1 + mx); y0, y1 = max(0, y0 - my), min(h, y1 + my)
    return [float((x0 + x1) / 2 / w), float((y0 + y1) / 2 / h), float((x1 - x0) / w), float((y1 - y0) / h)]

def metodo_alterno(im):
    a = np.asarray(im).astype(np.float32); h, w, _ = a.shape; b = max(4, h // 20)
    borde = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    d = np.linalg.norm(a - np.median(borde, 0), axis=2)
    m = ndi.binary_opening(d > max(25, d.mean() * 0.8), iterations=2)
    return mayor_componente(m)

def etiquetar(im, sesion):
    mask = np.array(remove(im, session=sesion, only_mask=True)) > UMBRAL
    m = mayor_componente(mask); metodo = "rembg"
    def malo(mm): 
        if mm is None or mm.sum() == 0: return True
        c = caja(mm); return c[2] * c[3] > 0.95 or c[2] * c[3] < 0.02
    if malo(m):
        m2 = metodo_alterno(im)
        if not malo(m2): m, metodo = m2, "alterno"
    if m is None or m.sum() == 0: return None, "sin_mascara"
    return caja(m), metodo

def main():
    cache = json.load(open(CACHE, encoding="utf-8")) if os.path.exists(CACHE) else {}
    _, esp = especies_top(cargar_datasets_multiples([os.path.join(RAIZ, b) for b in BASES_SELECCION]))
    df = split_experimento("E3", esp)
    sesion = new_session("isnet-general-use", providers=["CPUExecutionProvider"])
    t0 = time.time(); hechos = 0
    for i, r in enumerate(df.itertuples()):
        k = os.path.relpath(r.ruta, RAIZ)
        if k in cache: continue
        try:
            im = ImageOps.exif_transpose(Image.open(r.ruta)).convert("RGB"); im.thumbnail((LADO, LADO))
            c, met = etiquetar(im, sesion)
        except Exception as e:
            c, met = None, f"error:{str(e)[:60]}"
        cache[k] = dict(caja=c, metodo=met); hechos += 1
        if hechos % 100 == 0:
            json.dump(cache, open(CACHE, "w", encoding="utf-8")); print(f"{i+1}/{len(df)} {time.time()-t0:.0f}s", flush=True)
    json.dump(cache, open(CACHE, "w", encoding="utf-8")); print("listo", len(cache), f"{time.time()-t0:.0f}s")
if __name__ == "__main__": main()
