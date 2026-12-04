# -*- coding: utf-8 -*-
import csv, os, statistics as st
AB = r"D:\mariposa\ABLACION_YOLO"
R = list(csv.DictReader(open(os.path.join(AB, "resumen_ablacion.csv"), encoding="utf-8-sig")))
_k = lambda r: (r["arq"], r["dataset"], r["semilla"], r["imgsz"])
_nuevos = {_k(r) for r in R if r["fuente"] == "ablacion"}
R = [r for r in R if not (r["fuente"] == "previo" and r["dataset"] in ("E1", "E2") and _k(r) in _nuevos)]   # el reentrenado con split E3 reemplaza al previo
DESC = {"E1": "dataset_A (referencia previa, split antiguo)", "E2": "A + aumentado2 (referencia previa, split antiguo)", "E3": "A + aumentado2 + aleatorio (BASELINE)",
        "AU": "solo aumentado2", "AL": "solo aleatorio", "AU_AL": "aumentado2 + aleatorio", "A_AL": "dataset_A + aleatorio"}
def filas(a, c, img="640"): return [r for r in R if r["arq"] == a and r["dataset"] == c and r["imgsz"] == img]
def f(x, k, p=1): return f"{float(x[k])*100:.{p}f}" if p == 1 else f"{float(x[k]):.3f}"
def celda(a, c):
    x = filas(a, c)
    if not x: return "—"
    ac = [float(r["acc"]) * 100 for r in x]; f1 = [float(r["f1_macro"]) for r in x]
    if len(x) == 1: return f"{ac[0]:.1f} % / {f1[0]:.3f}"
    return f"{st.mean(ac):.1f} ± {st.stdev(ac):.1f} % / {st.mean(f1):.3f} ± {st.stdev(f1):.3f} (n={len(x)})"
out = ["# Cuadro comparativo — ablación YOLO26s (natarulis, 3448 fotos, solo prueba)", "",
       "Generado de `resumen_ablacion.csv` con `scripts/cuadro.py`. Todo yolo26s.pt (COCO), 100 épocas. Celda = accuracy / F1 macro (media ± desv. si hay varias semillas).", "",
       "## 1. Matriz de experimentos (imgsz 640)", "", "| Dataset | Descripción | Arq. A: 6 detectores + orquestador | Arq. B: detector único 6 clases |", "|---|---|---|---|"]
for c in DESC: out.append(f"| **{c}** | {DESC[c]} | {celda('A', c)} | {celda('B', c)} |")
out += ["", "## 2. Todas las corridas disponibles", "", "| Arq. | Dataset | Semilla | imgsz | Acc % | F1 macro | Top-3 % | Bal. acc % | AUC | Sin detección % | Acc. detectadas % | mAP50 val | Fuente |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in sorted(R, key=lambda r: (r["arq"], r["dataset"], int(r["semilla"]), int(r["imgsz"]))):
    out.append(f"| {r['arq']} | {r['dataset']} | {r['semilla']} | {r['imgsz']} | {f(r,'acc')} | {f(r,'f1_macro',3)} | {f(r,'top3')} | {f(r,'bal_acc')} | {f(r,'auc',3)} | {f(r,'sin_deteccion')} | {f(r,'acc_detectadas')} | {r['mAP50_val']} | {r['fuente']} |")
hechos = {(r["arq"], r["dataset"], r["semilla"], r["imgsz"]) for r in R}
por = []
for a in "AB":
    for c in ("E3", "AU", "AL", "AU_AL", "A_AL"):
        for s in ("42", "43", "44"):
            if c != "E3" and s != "42": continue
            if (a, c, s, "640") not in hechos: por.append((a, c, s, "640"))
out += ["", "## 3. Lo que falta", "", "### Dentro de la cola actual (cola.csv)", ""]
for p in por: out.append(f"- Arq. {p[0]}, dataset {p[1]}, semilla {p[2]}, {p[3]} px")
if not por: out.append("- (nada: la cola actual terminó)")
out += ["", "### Aún NO en la cola (por decidir)", "",
        "- **Paso 3 del profe:** resoluciones 384 / 720 / 1024 px sobre la mejor configuración de cada arquitectura (1024 puede requerir batch 8 en la RTX A2000 de 12 GB).",
        "- Semillas 43 y 44 para los datasets del Paso 1 (hoy solo semilla 42) — necesarias para decidir si una diferencia supera el ruido (A: ±4.8 pts acc, B: ±1.8 pts).",
        "- E1 y E2 re-entrenados con el split de E3 (hoy las referencias previas usan un split ligeramente distinto).",
        "- Ablaciones del plan inicial no pedidas por el profe: preentrenado vs desde cero, tamaño del modelo (n/s/m), aumentos, negativos, umbral/calibración del orquestador."]
open(os.path.join(AB, "CUADRO_COMPARATIVO_ABLACION.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out[:16]))
