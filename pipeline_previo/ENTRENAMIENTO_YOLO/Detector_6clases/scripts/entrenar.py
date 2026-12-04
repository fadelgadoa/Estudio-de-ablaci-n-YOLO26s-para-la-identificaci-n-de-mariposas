# -*- coding: utf-8 -*-
"""Detector unico de 6 clases. Uso: python entrenar.py E1 [--resume]. Mismos hiperparametros que los 6 detectores (single_cls=False).
Checkpoints: last.pt cada epoca + epoch<N>.pt cada 10 (save_period). Reanudar con --resume (o lo hace solo correr_todo.py)."""
import os, sys, json, time, argparse, shutil, platform
for k, v in dict(YOLO_CONFIG_DIR=r"D:\mariposa\_cache\yolo", TEMP=r"D:\mariposa\_cache\tmp", TMP=r"D:\mariposa\_cache\tmp", TORCH_HOME=r"D:\mariposa\_cache\torch").items(): os.environ.setdefault(k, v)
BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HP = dict(imgsz=640, epochs=100, patience=20, batch=16, workers=4, seed=42, deterministic=True, optimizer="AdamW", lr0=0.001, lrf=0.01,
          cos_lr=True, warmup_epochs=3, weight_decay=0.0005, mosaic=0.5, close_mosaic=10, hsv_h=0.01, hsv_s=0.4, hsv_v=0.3,
          degrees=10, translate=0.1, scale=0.5, shear=0.0, fliplr=0.5, flipud=0.0, amp=True, cache=False, plots=True, single_cls=False, save_period=10)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("exp"); ap.add_argument("--resume", action="store_true"); a = ap.parse_args()
    from ultralytics import YOLO
    proj = os.path.join(BASE, "resultados"); run = os.path.join(proj, a.exp); t0 = time.time()
    if a.resume: YOLO(os.path.join(run, "weights", "last.pt")).train(resume=True)
    else: YOLO(r"D:\mariposa\_cache\yolo26s.pt").train(data=os.path.join(BASE, "dataset", f"{a.exp}.yaml"), project=proj, name=a.exp, exist_ok=False, device=0, **HP)
    best = os.path.join(run, "weights", "best.pt"); os.makedirs(os.path.join(BASE, "weights"), exist_ok=True)
    for s, d in ((best, f"{a.exp}_best.pt"), (os.path.join(run, "weights", "last.pt"), f"{a.exp}_last.pt")): shutil.copy2(s, os.path.join(BASE, "weights", d))
    m = YOLO(best).val(data=os.path.join(BASE, "dataset", f"{a.exp}.yaml"), split="val", imgsz=640, batch=8, workers=2, plots=False, verbose=False)
    met = dict(precision=float(m.box.mp), recall=float(m.box.mr), mAP50=float(m.box.map50), mAP50_95=float(m.box.map), por_clase_mAP50=dict(zip(m.names.values(), map(float, m.box.ap50))), hp=HP, segundos_ultimo_tramo=round(time.time() - t0))
    json.dump(met, open(os.path.join(run, "metricas.json"), "w"), indent=1)
    open(os.path.join(run, "notas.txt"), "w").write(f"comando: python entrenar.py {a.exp}\npc: {platform.node()}\n")
    print(json.dumps({k: v for k, v in met.items() if k != "hp"}))
