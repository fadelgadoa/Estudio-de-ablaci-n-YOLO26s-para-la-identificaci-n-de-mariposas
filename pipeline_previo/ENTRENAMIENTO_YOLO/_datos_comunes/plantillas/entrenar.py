# -*- coding: utf-8 -*-
"""Entrenamiento YOLO26 de una clase: @ESPECIE@.  Uso: python entrenar.py E1 [--intento N] [--resume]
Hiperparametros: HP_BASE, sobrescritos por hp_<exp>_i<N>.json si existe (ajustes del control de calidad, solo con VALIDACION)."""
import os, sys, json, time, argparse, shutil, platform
AQUI = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.abspath(os.path.join(AQUI, ".."))
os.environ.setdefault("YOLO_CONFIG_DIR", r"D:\mariposa\_cache\yolo"); os.environ.setdefault("TEMP", r"D:\mariposa\_cache\tmp"); os.environ.setdefault("TMP", r"D:\mariposa\_cache\tmp")
sys.path.insert(0, AQUI)
from preverificar import verificar
HP_BASE = dict(imgsz=640, epochs=100, patience=20, batch=16, workers=4, seed=42, deterministic=True, optimizer="AdamW", lr0=0.001, lrf=0.01,
               cos_lr=True, warmup_epochs=3, weight_decay=0.0005, mosaic=0.5, close_mosaic=10, hsv_h=0.01, hsv_s=0.4, hsv_v=0.3,
               degrees=10, translate=0.1, scale=0.5, shear=0.0, fliplr=0.5, flipud=0.0, amp=True, cache=False, plots=True, single_cls=True)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("exp"); ap.add_argument("--intento", type=int, default=1); ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if not verificar(a.exp): sys.exit("Pre-verificacion fallida: no se entrena.")
    hp = dict(HP_BASE); ov = os.path.join(AQUI, f"hp_{a.exp}_i{a.intento}.json")
    if os.path.exists(ov): hp.update(json.load(open(ov)))
    from ultralytics import YOLO
    nombre = f"{a.exp}_i{a.intento}"; proj = os.path.join(BASE, "resultados"); t0 = time.time()
    if a.resume:
        model = YOLO(os.path.join(proj, nombre, "weights", "last.pt")); model.train(resume=True)
    else:
        model = YOLO(r"D:\mariposa\_cache\yolo26s.pt")
        model.train(data=os.path.join(BASE, "dataset", f"{a.exp}.yaml"), project=proj, name=nombre, exist_ok=False, device=0, **hp)
    run = os.path.join(proj, nombre); best = os.path.join(run, "weights", "best.pt")
    os.makedirs(os.path.join(BASE, "weights"), exist_ok=True)
    for src, dst in ((best, f"{nombre}_best.pt"), (os.path.join(run, "weights", "last.pt"), f"{nombre}_last.pt")):
        if os.path.exists(src): shutil.copy2(src, os.path.join(BASE, "weights", dst))
    m = YOLO(best).val(data=os.path.join(BASE, "dataset", f"{a.exp}.yaml"), split="val", imgsz=hp["imgsz"], batch=8, workers=2, plots=False, verbose=False)
    met = dict(precision=float(m.box.mp), recall=float(m.box.mr), mAP50=float(m.box.map50), mAP50_95=float(m.box.map), hp=hp, seed=hp["seed"], segundos=round(time.time() - t0))
    json.dump(met, open(os.path.join(run, "metricas.json"), "w"), indent=1)
    open(os.path.join(run, "notas.txt"), "w").write(f"comando: python entrenar.py {a.exp} --intento {a.intento}\nespecie: @ESPECIE@\nsemilla: {hp['seed']}\npc: {platform.node()}\nduracion_s: {met['segundos']}\n")
    print(json.dumps({k: v for k, v in met.items() if k != 'hp'}))
