# -*- coding: utf-8 -*-
"""Orquestador de los 6 detectores YOLO26 (uno por especie, clase 0 = su especie).

Una imagen entra a todos los modelos a la vez (misma imagen decodificada una sola vez, GPU, half precision);
cada modelo devuelve su mejor confianza (0 si no detecta) y la respuesta es la especie de mayor confianza.

Uso:
  python orquestador.py FOTO.jpg [--exp E1]                      -> especie, ranking top-3, 'sin deteccion'
  python orquestador.py --evaluar D:\\mariposa\\natarulis --exp E1  -> metricas y registro en resultados_<exp>/
Las confianzas de modelos independientes pueden no ser comparables; si hace falta calibrar, se hace con la
VALIDACION (--calibrar), nunca con natarulis.
"""
import os, sys, json, argparse, time
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageOps
Image.MAX_IMAGE_PIXELS = None

os.environ.setdefault("YOLO_CONFIG_DIR", r"D:\mariposa\_cache\yolo")
EY = r"D:\mariposa\ENTRENAMIENTO_YOLO"
ESPECIES = ["Phoebis sennae", "Hamadryas februa", "Hamadryas feronia", "Dione vanillae", "Danaus gilippus", "Pyrisitia leuce"]
UMBRAL_DETECCION = 0.25          # por debajo, la respuesta se marca 'sin deteccion'
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def cargar_modelos(exp, intento=None):
    from ultralytics import YOLO
    modelos = []
    for sp in ESPECIES:
        w = os.path.join(EY, sp.replace(" ", "_"), "weights")
        cand = sorted(f for f in os.listdir(w) if f.startswith(exp + "_i") and f.endswith("_best.pt"))
        if intento: cand = [f for f in cand if f.startswith(f"{exp}_i{intento}_")]
        if not cand: raise SystemExit(f"Falta modelo de {sp} para {exp}")
        modelos.append(YOLO(os.path.join(w, cand[-1])))   # ultimo intento disponible
    return modelos


def leer(ruta, lado=640):
    im = Image.open(ruta); im.draft("RGB", (lado * 2, lado * 2))
    im = ImageOps.exif_transpose(im).convert("RGB"); im.thumbnail((lado, lado))
    return np.ascontiguousarray(np.asarray(im)[:, :, ::-1])      # BGR, como espera ultralytics


def puntuar(rutas, modelos, lote=32, imgsz=640, workers=4, verbose=True):
    """Devuelve matriz (N, n_modelos) con la mejor confianza de cada detector (0 si no detecta) y la caja."""
    S = np.zeros((len(rutas), len(modelos)), dtype=np.float32); B = [[None] * len(modelos) for _ in rutas]
    t0 = time.time()
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(rutas), lote):
            imgs = list(pool.map(leer, rutas[i:i + lote]))
            for j, m in enumerate(modelos):
                res = m.predict(imgs, imgsz=imgsz, conf=0.001, half=True, device=0, verbose=False, batch=len(imgs))
                for k, r in enumerate(res):
                    if len(r.boxes):
                        q = int(r.boxes.conf.argmax()); S[i + k, j] = float(r.boxes.conf[q]); B[i + k][j] = [round(float(v), 1) for v in r.boxes.xyxy[q]]
            if verbose and (i // lote) % 10 == 0: print(f"  {i + len(imgs)}/{len(rutas)}  {time.time() - t0:.0f}s", flush=True)
    return S, B


def decidir(s, calib=None):
    """s: vector de confianzas por modelo. Devuelve (especie, confianza, top3, sin_deteccion)."""
    v = s * calib if calib is not None else s
    orden = np.argsort(-v)
    return ESPECIES[orden[0]], float(s[orden[0]]), [ESPECIES[k] for k in orden[:3]], bool(s.max() < UMBRAL_DETECCION)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("imagen", nargs="?"); ap.add_argument("--exp", default="E1"); ap.add_argument("--intento", type=int)
    ap.add_argument("--evaluar", nargs="*", help="carpeta(s) de prueba (natarulis)")
    ap.add_argument("--lote", type=int, default=32)
    a = ap.parse_args()
    modelos = cargar_modelos(a.exp, a.intento)
    if a.evaluar:
        import evaluar_orquestador as ev
        ev.evaluar(a.evaluar, modelos, a.exp, a.lote)
    elif a.imagen:
        S, B = puntuar([a.imagen], modelos, verbose=False)
        sp, conf, top3, sin = decidir(S[0])
        print(json.dumps(dict(especie=None if sin else sp, mejor_candidata=sp, confianza=round(conf, 4), top3=top3, sin_deteccion=sin,
                              confianzas={e: round(float(c), 4) for e, c in zip(ESPECIES, S[0])}), ensure_ascii=False, indent=1))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
