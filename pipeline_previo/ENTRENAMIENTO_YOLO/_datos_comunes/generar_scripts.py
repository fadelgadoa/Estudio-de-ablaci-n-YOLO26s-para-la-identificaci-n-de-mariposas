import os
EY = r"D:\mariposa\ENTRENAMIENTO_YOLO"; PL = os.path.join(EY, "_datos_comunes", "plantillas")
for d in os.listdir(EY):
    if d.startswith("_") or not os.path.isdir(os.path.join(EY, d)): continue
    os.makedirs(os.path.join(EY, d, "scripts"), exist_ok=True)
    for f in ("preverificar.py", "entrenar.py"):
        open(os.path.join(EY, d, "scripts", f), "w", encoding="utf-8").write(open(os.path.join(PL, f), encoding="utf-8").read().replace("@ESPECIE@", d.replace("_", " ")))
print("scripts generados")
