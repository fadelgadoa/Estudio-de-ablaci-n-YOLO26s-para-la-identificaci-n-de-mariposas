# -*- coding: utf-8 -*-
"""Estudio de ablacion YOLO (todo en D:). Arquitecturas: A = 6 detectores de 1 clase + orquestador; B = detector unico de 6 clases.
Uso:  python ablacion.py listas
      python ablacion.py job  <A|B> <codigo_dataset> <semilla> <imgsz> [batch]   (entrena y evalua en natarulis)
      python ablacion.py cola [cola.csv]                                         (ejecuta en serie; salta lo hecho, reanuda lo interrumpido)
      python ablacion.py resumen                                                 (regenera resumen_ablacion.csv)
Codigos de dataset (se filtran de las listas E3 existentes por prefijo de base; val con las mismas bases que train):
  E1=A | E2=A+aumentado2 | E3=A+aumentado2+aleatorio | AU=solo aumentado2 | AL=solo aleatorio | AU_AL=aumentado2+aleatorio | A_AL=A+aleatorio
Fijos: yolo26s.pt preentrenado COCO, 100 epocas, patience 20, mismos hiperparametros que los experimentos previos (solo cambian semilla/imgsz/batch/datos)."""
import os, sys, json, csv, time, subprocess, shutil, glob
for k, v in dict(YOLO_CONFIG_DIR=r"D:\mariposa\_cache\yolo", TEMP=r"D:\mariposa\_cache\tmp", TMP=r"D:\mariposa\_cache\tmp",
                 TORCH_HOME=r"D:\mariposa\_cache\torch", PYTHONPYCACHEPREFIX=r"D:\mariposa\_cache\pycache").items(): os.environ.setdefault(k, v)
AB = r"D:\mariposa\ABLACION_YOLO"; EY = r"D:\mariposa\ENTRENAMIENTO_YOLO"; PESOS = r"D:\mariposa\_cache\yolo26s.pt"
ESPECIES = ["Phoebis sennae", "Hamadryas februa", "Hamadryas feronia", "Dione vanillae", "Danaus gilippus", "Pyrisitia leuce"]
BASES = dict(A="dataset_A__", AU="dataset_aumentado2__", AL="dataset_aumentado_aleatorio__")
DS = {"E1": ["A"], "E2": ["A", "AU"], "E3": ["A", "AU", "AL"], "AU": ["AU"], "AL": ["AL"], "AU_AL": ["AU", "AL"], "A_AL": ["A", "AL"]}
HP = dict(epochs=100, patience=20, workers=4, deterministic=True, optimizer="AdamW", lr0=0.001, lrf=0.01, cos_lr=True, warmup_epochs=3,
          weight_decay=0.0005, mosaic=0.5, close_mosaic=10, hsv_h=0.01, hsv_s=0.4, hsv_v=0.3, degrees=10, translate=0.1, scale=0.5,
          shear=0.0, fliplr=0.5, flipud=0.0, amp=True, cache=False, plots=True)
sp_dir = lambda s: s.replace(" ", "_")
run_root = lambda arch, code, seed, imgsz: os.path.join(AB, "runs", arch, f"{code}_s{seed}_r{imgsz}")


def listas():
    """Crea listas train/val filtrando las E3 existentes (mismas imagenes/etiquetas, sin copiar nada)."""
    def filtrar(src, dst, bases):
        pref = tuple(BASES[b] for b in bases)
        L = [l for l in open(src, encoding="utf-8").read().splitlines() if l and os.path.basename(l).startswith(pref)]
        open(dst, "w", encoding="utf-8").write("\n".join(L) + "\n"); return len(L)
    filas = []
    for arch, origenes in (("A", {sp: os.path.join(EY, sp_dir(sp), "dataset") for sp in ESPECIES}),
                           ("B", {"6clases": os.path.join(EY, "Detector_6clases", "dataset")})):
        for nombre, d in origenes.items():
            out = os.path.join(AB, "datasets", arch, nombre); os.makedirs(out, exist_ok=True)
            for code, bases in DS.items():
                ntr = filtrar(os.path.join(d, "E3_train.txt"), os.path.join(out, f"{code}_train.txt"), bases)
                nva = filtrar(os.path.join(d, "E3_val.txt"), os.path.join(out, f"{code}_val.txt"), bases)
                nombres = [nombre] if arch == "A" else ESPECIES
                y = (f"path: {out.replace(chr(92), '/')}\ntrain: {code}_train.txt\nval: {code}_val.txt\nnames:\n"
                     + "".join(f"  {i}: {n}\n" for i, n in enumerate(nombres)))
                open(os.path.join(out, f"{code}.yaml"), "w", encoding="utf-8").write(y)
                filas.append((arch, nombre, code, ntr, nva))
    with open(os.path.join(AB, "datasets", "resumen_listas.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["arq", "detector", "dataset", "train", "val"]); w.writerows(filas)
    print(f"{len(filas)} listas creadas en {AB}\\datasets")


def entrenar_uno(arch, code, seed, imgsz, batch, nombre_det):
    """Entrena un modelo (un detector de especie en A, o el unico en B). Salta si ya hay metricas.json, reanuda si hay last.pt."""
    from ultralytics import YOLO
    rr = run_root(arch, code, seed, imgsz); proj = os.path.join(rr, "detectores"); run = os.path.join(proj, sp_dir(nombre_det))
    data = os.path.join(AB, "datasets", arch, nombre_det if arch == "A" else "6clases", f"{code}.yaml")
    if os.path.exists(os.path.join(run, "metricas.json")): return run
    t0 = time.time()
    if os.path.exists(os.path.join(run, "weights", "last.pt")):
        YOLO(os.path.join(run, "weights", "last.pt")).train(resume=True)
    else:
        if os.path.exists(run): shutil.rmtree(run)       # corrida previa sin last.pt: empezar limpia
        YOLO(PESOS).train(data=data, project=proj, name=sp_dir(nombre_det), exist_ok=True, device=0, seed=seed, imgsz=imgsz, batch=batch,
                          single_cls=(arch == "A"), **HP)
    m = YOLO(os.path.join(run, "weights", "best.pt")).val(data=data, split="val", imgsz=imgsz, batch=8, workers=2, plots=False, verbose=False)
    met = dict(precision=float(m.box.mp), recall=float(m.box.mr), mAP50=float(m.box.map50), mAP50_95=float(m.box.map), seed=seed, imgsz=imgsz,
               batch=batch, dataset=code, modelo_inicial=PESOS, segundos_ultimo_tramo=round(time.time() - t0))
    json.dump(met, open(os.path.join(run, "metricas.json"), "w"), indent=1); return run


def evaluar(arch, code, seed, imgsz):
    """Evalua en natarulis (solo prueba) con el mismo codigo/metricas del orquestador previo."""
    import numpy as np, functools
    from concurrent.futures import ThreadPoolExecutor
    rr = run_root(arch, code, seed, imgsz)
    if os.path.exists(os.path.join(rr, "resultados_natarulis", "metricas_externas.json")): return
    sys.path.insert(0, os.path.join(EY, "_orquestador")); import orquestador as oq, evaluar_orquestador as ev
    from ultralytics import YOLO
    leer = functools.partial(oq.leer, lado=imgsz)
    if arch == "A":
        modelos = [YOLO(os.path.join(rr, "detectores", sp_dir(sp), "weights", "best.pt")) for sp in ESPECIES]

        def punt(rutas, modelos, lote=32, imgsz_=imgsz, workers=4, verbose=True):
            S = np.zeros((len(rutas), len(modelos)), dtype=np.float32)
            with ThreadPoolExecutor(workers) as pool:
                for i in range(0, len(rutas), lote):
                    imgs = list(pool.map(leer, rutas[i:i + lote]))
                    for j, m in enumerate(modelos):
                        for k, r in enumerate(m.predict(imgs, imgsz=imgsz, conf=0.001, half=True, device=0, verbose=False, batch=len(imgs))):
                            if len(r.boxes): S[i + k, j] = float(r.boxes.conf.max())
                    if verbose and (i // lote) % 20 == 0: print(f"  {i + len(imgs)}/{len(rutas)}", flush=True)
            return S, None
    else:
        modelos = [YOLO(os.path.join(rr, "detectores", "6clases", "weights", "best.pt"))]

        def punt(rutas, modelos, lote=32, imgsz_=imgsz, workers=4, verbose=True):
            S = np.zeros((len(rutas), 6), dtype=np.float32)
            with ThreadPoolExecutor(workers) as pool:
                for i in range(0, len(rutas), lote):
                    imgs = list(pool.map(leer, rutas[i:i + lote]))
                    for k, r in enumerate(modelos[0].predict(imgs, imgsz=imgsz, conf=0.001, half=True, device=0, verbose=False, batch=len(imgs))):
                        for c, p in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()): S[i + k, int(c)] = max(S[i + k, int(c)], p)
                    if verbose and (i // lote) % 20 == 0: print(f"  {i + len(imgs)}/{len(rutas)}", flush=True)
            return S, None
    ev.puntuar = punt; ev.OUT_BASE = rr
    ev.evaluar([r"D:\mariposa\natarulis"], modelos, "natarulis")


def job(arch, code, seed, imgsz, batch=16):
    print(f"=== JOB {arch} {code} s{seed} r{imgsz} b{batch}", flush=True); t = time.time()
    for nombre in (ESPECIES if arch == "A" else ["6clases"]): entrenar_uno(arch, code, seed, imgsz, batch, nombre)
    evaluar(arch, code, seed, imgsz); resumen(); print(f"=== FIN {arch} {code} s{seed} r{imgsz} {time.time()-t:.0f}s", flush=True)


def resumen():
    filas = []

    def fila(arch, code, seed, imgsz, ext, val, fuente):
        d = json.load(open(ext)); f = d["fallos_de_deteccion"]
        filas.append(dict(arq=arch, dataset=code, semilla=seed, imgsz=imgsz, acc=round(d["accuracy"], 4), f1_macro=round(d["macro_f1"], 4),
                          top3=round(d["top3_accuracy"], 4), bal_acc=round(d["balanced_accuracy"], 4), auc=round(d["auc_macro_ovr"], 4),
                          sin_deteccion=round(f["pct"], 4), acc_detectadas=round(f["accuracy_sin_contar_fallos"], 4), mAP50_val=val, fuente=fuente))
    for code in ("E1", "E2", "E3"):   # corridas previas (semilla 42, 640)
        e = os.path.join(EY, "_orquestador", f"resultados_{code}", "metricas_externas.json")
        v = [json.load(open(p))["mAP50"] for p in glob.glob(os.path.join(EY, "*_*", "resultados", f"{code}_i1", "metricas.json"))]
        if os.path.exists(e): fila("A", code, 42, 640, e, round(sum(v) / len(v), 4) if v else "", "previo")
        e = os.path.join(EY, "Detector_6clases", f"resultados_natarulis_{code}", "metricas_externas.json")
        p = os.path.join(EY, "Detector_6clases", "resultados", code, "metricas.json")
        if os.path.exists(e): fila("B", code, 42, 640, e, round(json.load(open(p))["mAP50"], 4) if os.path.exists(p) else "", "previo")
    for ext in sorted(glob.glob(os.path.join(AB, "runs", "*", "*", "resultados_natarulis", "metricas_externas.json"))):
        rr = os.path.dirname(os.path.dirname(ext)); arch = os.path.basename(os.path.dirname(rr)); n = os.path.basename(rr)
        code, s, r = n.rsplit("_", 2); v = [json.load(open(p))["mAP50"] for p in glob.glob(os.path.join(rr, "detectores", "*", "metricas.json"))]
        fila(arch, code, int(s[1:]), int(r[1:]), ext, round(sum(v) / len(v), 4) if v else "", "ablacion")
    with open(os.path.join(AB, "resumen_ablacion.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys())); w.writeheader(); w.writerows(filas)


def cola(ruta):
    rows = [r for r in csv.DictReader(open(ruta, encoding="utf-8")) if r["arq"] and not r["arq"].startswith("#")]
    for r in rows:
        rc = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "job", r["arq"], r["dataset"], r["semilla"], r["imgsz"], r.get("batch") or "16"],
                            cwd=r"D:\mariposa\_cache").returncode
        if rc: print("JOB fallo rc", rc, r, flush=True); break


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "listas": listas()
    elif c == "job": job(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]) if len(sys.argv) > 6 else 16)
    elif c == "cola": cola(sys.argv[2] if len(sys.argv) > 2 else os.path.join(AB, "cola.csv"))
    elif c == "resumen": resumen()
