# -*- coding: utf-8 -*-
"""Espera a que termine la cola6 (su ultimo trabajo: A E2 s44 r640) y ejecuta la cola7 (384 px, semilla 42).
No usa la GPU a la vez que la cola6. Si la cola6 falla o su log deja de avanzar 3 h sin terminar, NO lanza la cola7."""
import os, sys, time, subprocess
AB = r"D:\mariposa\ABLACION_YOLO"
LOG = os.path.join(AB, "logs", "cola6.log")
FIN = "=== FIN A E2 s44 r640"
print("esperando el fin de la cola6...", flush=True)
while True:
    t = open(LOG, encoding="utf-8", errors="ignore").read()
    if FIN in t:
        break
    if "JOB fallo" in t:
        print("la cola6 fallo; no se lanza la cola7", flush=True); sys.exit(1)
    if time.time() - os.path.getmtime(LOG) > 3 * 3600:
        print("el log de la cola6 lleva 3 h sin avanzar y no termino; no se lanza la cola7", flush=True); sys.exit(1)
    time.sleep(60)
print("cola6 terminada; lanzando cola7", flush=True)
time.sleep(30)
subprocess.run([sys.executable, "-I", "-u", os.path.join(AB, "scripts", "ablacion.py"), "cola", os.path.join(AB, "cola7.csv")], cwd=r"D:\mariposa\_cache")
