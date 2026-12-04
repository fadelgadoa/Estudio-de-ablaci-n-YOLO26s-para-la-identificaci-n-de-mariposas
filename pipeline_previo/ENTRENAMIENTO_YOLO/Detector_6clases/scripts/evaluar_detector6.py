# -*- coding: utf-8 -*-
"""Evalua el detector unico en natarulis con las mismas metricas del orquestador (evaluar_orquestador.evaluar).
Confianza de la especie c = mayor confianza entre las cajas de clase c (conf>=0.001). Uso: python evaluar_detector6.py E1"""
import os, sys, numpy as np, time
for k, v in dict(YOLO_CONFIG_DIR=r"D:\mariposa\_cache\yolo", TEMP=r"D:\mariposa\_cache\tmp", TMP=r"D:\mariposa\_cache\tmp").items(): os.environ.setdefault(k, v)
EY = r"D:\mariposa\ENTRENAMIENTO_YOLO"; sys.path.insert(0, os.path.join(EY, "_orquestador"))
import orquestador as oq, evaluar_orquestador as ev
from concurrent.futures import ThreadPoolExecutor
exp = sys.argv[1]; B = os.path.join(EY, "Detector_6clases")
from ultralytics import YOLO
modelo = YOLO(os.path.join(B, "weights", f"{exp}_best.pt"))
def puntuar(rutas, modelos, lote=32, imgsz=640, workers=4, verbose=True):
    S = np.zeros((len(rutas), 6), dtype=np.float32); t0 = time.time()
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(rutas), lote):
            imgs = list(pool.map(oq.leer, rutas[i:i + lote]))
            for k, r in enumerate(modelo.predict(imgs, imgsz=imgsz, conf=0.001, half=True, device=0, verbose=False, batch=len(imgs))):
                for c, p in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()): S[i + k, int(c)] = max(S[i + k, int(c)], p)
            if verbose and (i // lote) % 10 == 0: print(f"  {i + len(imgs)}/{len(rutas)} {time.time() - t0:.0f}s", flush=True)
    return S, None
ev.puntuar = puntuar
ev.OUT_BASE = B
ev.evaluar([r"D:\mariposa\natarulis"], [modelo], f"natarulis_{exp}")
