# -*- coding: utf-8 -*-
"""Espera a que termine la cola 1 (A_AL s42 o fallo) y ejecuta la cola 2 (no usa la GPU a la vez que la cola 1)."""
import os, sys, time, subprocess
AB = r"D:\mariposa\ABLACION_YOLO"; LOG = os.path.join(AB, "logs", "cola.log")
while True:
    t = open(LOG, encoding="utf-8", errors="ignore").read()
    if "=== FIN A A_AL s42 r640" in t or "JOB fallo" in t: break
    time.sleep(60)
if "JOB fallo" in t: print("cola 1 fallo; no se lanza la cola 2", flush=True); sys.exit(1)
time.sleep(30)
subprocess.run([sys.executable, "-I", os.path.join(AB, "scripts", "ablacion.py"), "cola", os.path.join(AB, "cola2.csv")], cwd=r"D:\mariposa\_cache")
