# -*- coding: utf-8 -*-
"""Bloque 1 (sin entrenar): analisis posterior de TODAS las corridas ya hechas, solo con confianzas guardadas + inferencia en VALIDACION.
 1) barrido de umbral de deteccion (cobertura vs exactitud en las detectadas)
 2) intervalos de confianza bootstrap (acc, F1 macro) y comparacion pareada de cada configuracion contra E3 (misma arquitectura)
 3) calibracion de confianzas (Platt por detector) AJUSTADA SOLO con validacion de laboratorio y aplicada a natarulis
Salidas en D:\\mariposa\\ABLACION_YOLO\\analisis\\ ; informe ANALISIS_UMBRALES_BOOTSTRAP.md"""
import os, sys, json, csv, glob, re
for k, v in dict(YOLO_CONFIG_DIR=r"D:\mariposa\_cache\yolo", TEMP=r"D:\mariposa\_cache\tmp", TMP=r"D:\mariposa\_cache\tmp",
                 TORCH_HOME=r"D:\mariposa\_cache\torch", PYTHONPYCACHEPREFIX=r"D:\mariposa\_cache\pycache").items(): os.environ.setdefault(k, v)
import numpy as np
AB = r"D:\mariposa\ABLACION_YOLO"; EY = r"D:\mariposa\ENTRENAMIENTO_YOLO"; OUT = os.path.join(AB, "analisis"); os.makedirs(os.path.join(OUT, "val_S"), exist_ok=True)
ESPECIES = ["Phoebis sennae", "Hamadryas februa", "Hamadryas feronia", "Dione vanillae", "Danaus gilippus", "Pyrisitia leuce"]
EIDX = {e: i for i, e in enumerate(ESPECIES)}
BASES = ("dataset_A__", "dataset_aumentado2__", "dataset_aumentado_aleatorio__")
sp_dir = lambda s: s.replace(" ", "_")
NB = 1000; rng = np.random.default_rng(0)


def corridas():
    """Lista de dicts: arq, dataset, semilla, imgsz, carpeta de resultados, pesos."""
    L = []
    for code in ("E1", "E2", "E3"):
        L.append(dict(arq="A", dataset=code, semilla=42, imgsz=640, res=os.path.join(EY, "_orquestador", f"resultados_{code}"), previo=True,
                      pesos=[os.path.join(EY, sp_dir(sp), "weights", f"{code}_i1_best.pt") for sp in ESPECIES]))
        L.append(dict(arq="B", dataset=code, semilla=42, imgsz=640, res=os.path.join(EY, "Detector_6clases", f"resultados_natarulis_{code}"), previo=True,
                      pesos=[os.path.join(EY, "Detector_6clases", "weights", f"{code}_best.pt")]))
    for d in sorted(glob.glob(os.path.join(AB, "runs", "*", "*"))):
        n = os.path.basename(d); arq = os.path.basename(os.path.dirname(d)); code, s, r = n.rsplit("_", 2)
        if not os.path.exists(os.path.join(d, "resultados_natarulis", "confianzas.npy")): continue
        pes = [os.path.join(d, "detectores", sp_dir(sp), "weights", "best.pt") for sp in ESPECIES] if arq == "A" else [os.path.join(d, "detectores", "6clases", "weights", "best.pt")]
        L.append(dict(arq=arq, dataset=code, semilla=int(s[1:]), imgsz=int(r[1:]), res=os.path.join(d, "resultados_natarulis"), previo=False, pesos=pes))
    for c in L: c["nombre"] = f"{c['arq']}_{c['dataset']}_s{c['semilla']}_r{c['imgsz']}"
    return L


def cargar(c):
    import csv as _csv
    P = list(_csv.DictReader(open(os.path.join(c["res"], "predicciones.csv"), encoding="utf-8-sig")))
    S = np.load(os.path.join(c["res"], "confianzas.npy")).astype(np.float64)
    y = np.array([EIDX.get(p["especie_real"], -1) for p in P]); rutas = [os.path.normpath(p["ruta"]).lower() for p in P]
    return S, y, rutas


def f1_macro(y, yp, clases):
    f = []
    for k in clases:
        tp = np.sum((yp == k) & (y == k)); fp = np.sum((yp == k) & (y != k)); fn = np.sum((yp != k) & (y == k))
        f.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(f))


def metricas(S, y, clases):
    yp = S.argmax(1); top3 = (np.argsort(-S, 1)[:, :3] == y[:, None]).any(1)
    return float(np.mean(yp == y)), f1_macro(y, yp, clases), float(top3.mean())


def boot_idx(n): return rng.integers(0, n, size=(NB, n))


def main():
    C = corridas(); print(len(C), "corridas")
    datos = {}
    for c in C:
        S, y, rutas = cargar(c); ok = y >= 0
        datos[c["nombre"]] = (S[ok], y[ok], [r for r, o in zip(rutas, ok) if o])
    ref_rutas = datos[C[0]["nombre"]][2]
    pos = {r: i for i, r in enumerate(ref_rutas)}
    for k, (S_, y_, r_) in list(datos.items()):   # alinear al orden de referencia (por ruta)
        assert set(r_) == set(ref_rutas), f"conjunto de fotos distinto en {k}"
        o = np.empty(len(r_), dtype=int)
        for i, r in enumerate(r_): o[pos[r]] = i
        datos[k] = (S_[o], y_[o], ref_rutas)
    y = datos[C[0]["nombre"]][1]; clases = sorted(set(y.tolist())); N = len(y); print("fotos", N, "clases", clases)
    IDX = boot_idx(N)

    # 1) barrido de umbral
    UM = [0.05, 0.10, 0.25, 0.40, 0.50, 0.60, 0.70]
    with open(os.path.join(OUT, "umbrales_cobertura.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["corrida", "umbral", "cobertura_%", "acc_en_detectadas_%", "acc_estricta_%(sin det.=error)"])
        for c in C:
            S, yy, _ = datos[c["nombre"]]; yp = S.argmax(1); cm = S.max(1)
            for u in UM:
                m = cm >= u; cov = m.mean(); a = float(np.mean(yp[m] == yy[m])) if m.any() else float("nan")
                w.writerow([c["nombre"], u, round(cov * 100, 1), round(a * 100, 1), round(a * cov * 100, 1) if m.any() else 0])

    # 2) bootstrap + pareado vs E3 (misma arquitectura, semilla 42, 640)
    resultados = []; base = {a: datos[f"{a}_E3_s42_r640"] for a in "AB"}
    for c in C:
        S, yy, _ = datos[c["nombre"]]; yp = S.argmax(1); ok = (yp == yy).astype(float)
        accs = ok[IDX].mean(1); f1s = np.array([f1_macro(yy[i], yp[i], clases) for i in IDX])
        Sb, _, _ = base[c["arq"]]; ypb = Sb.argmax(1); okb = (ypb == yy).astype(float)
        dif = (ok[IDX] - okb[IDX]).mean(1)
        a0, f0, t0 = metricas(S, yy, clases)
        p = 2 * min(np.mean(dif <= 0), np.mean(dif >= 0))
        resultados.append(dict(corrida=c["nombre"], acc=a0, acc_lo=np.percentile(accs, 2.5), acc_hi=np.percentile(accs, 97.5), f1=f0,
                               f1_lo=np.percentile(f1s, 2.5), f1_hi=np.percentile(f1s, 97.5), top3=t0,
                               dif_acc_vs_E3_s42=float(ok.mean() - okb.mean()), dif_lo=np.percentile(dif, 2.5), dif_hi=np.percentile(dif, 97.5), p_boot=float(p)))
    with open(os.path.join(OUT, "bootstrap_ic.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(resultados[0].keys())); w.writeheader()
        for r in resultados: w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    # 3) calibracion Platt por detector con validacion (E3-split); inferencia solo en val
    from ultralytics import YOLO
    from sklearn.linear_model import LogisticRegression
    import functools
    sys.path.insert(0, os.path.join(EY, "_orquestador")); import orquestador as oq
    cal = []
    for c in C:
        if c["previo"] and c["dataset"] in ("E1", "E2"): continue   # split de validacion distinto
        vl = os.path.join(AB, "datasets", "B", "6clases", f"{c['dataset']}_val.txt")
        rutas = [l for l in open(vl, encoding="utf-8").read().splitlines() if l]
        cache = os.path.join(OUT, "val_S", c["nombre"] + ".npy")
        yv = []
        for r in rutas:
            b = os.path.basename(r)
            for p in BASES:
                if b.startswith(p): b = b[len(p):]
            t = b.split("__"); yv.append(EIDX.get(f"{t[1]} {t[2]}", -1))
        yv = np.array(yv)
        if os.path.exists(cache): Sv = np.load(cache)
        else:
            modelos = [YOLO(p) for p in c["pesos"]]; leer = functools.partial(oq.leer, lado=c["imgsz"]); Sv = np.zeros((len(rutas), 6))
            for i in range(0, len(rutas), 32):
                imgs = [leer(r) for r in rutas[i:i + 32]]
                if c["arq"] == "A":
                    for j, m in enumerate(modelos):
                        for k, r in enumerate(m.predict(imgs, imgsz=c["imgsz"], conf=0.001, half=True, device=0, verbose=False, batch=len(imgs))):
                            if len(r.boxes): Sv[i + k, j] = float(r.boxes.conf.max())
                else:
                    for k, r in enumerate(modelos[0].predict(imgs, imgsz=c["imgsz"], conf=0.001, half=True, device=0, verbose=False, batch=len(imgs))):
                        for cl, p in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()): Sv[i + k, int(cl)] = max(Sv[i + k, int(cl)], p)
            np.save(cache, Sv); del modelos
        S, yy, _ = datos[c["nombre"]]
        lg = lambda x: np.log(np.clip(x, 1e-4, 1 - 1e-4) / (1 - np.clip(x, 1e-4, 1 - 1e-4)))
        Sc = np.zeros_like(S); Svc = np.zeros_like(Sv)
        for j in range(6):
            lab = (yv == j).astype(int)
            if lab.sum() < 3 or lab.sum() == len(lab): Sc[:, j] = S[:, j]; Svc[:, j] = Sv[:, j]; continue
            lr = LogisticRegression(C=1.0).fit(lg(Sv[:, [j]]), lab); Sc[:, j] = lr.predict_proba(lg(S[:, [j]]))[:, 1]; Svc[:, j] = lr.predict_proba(lg(Sv[:, [j]]))[:, 1]
        a0, f0, t0 = metricas(S, yy, clases); a1, f1c, t1 = metricas(Sc, yy, clases)
        va0 = float(np.mean(Sv.argmax(1) == yv)); va1 = float(np.mean(Svc.argmax(1) == yv))
        cal.append(dict(corrida=c["nombre"], acc_val_sin_cal=va0, acc_val_cal=va1, acc_nat_sin_cal=a0, acc_nat_cal=a1, f1_nat_sin_cal=f0, f1_nat_cal=f1c, top3_sin=t0, top3_cal=t1))
        print("cal", c["nombre"], round(a0, 3), "->", round(a1, 3), flush=True)
    with open(os.path.join(OUT, "calibracion.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(cal[0].keys())); w.writeheader()
        for r in cal: w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    # figura riesgo-cobertura
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 5))
    for n, col in (("A_E3_s42_r640", "tab:blue"), ("B_E3_s42_r640", "tab:orange"), ("A_AU_AL_s42_r640", "tab:cyan"), ("B_AU_AL_s42_r640", "tab:red")):
        if n not in datos: continue
        S, yy, _ = datos[n]; cm = S.max(1); yp = S.argmax(1); o = np.argsort(-cm)
        cov = np.arange(1, N + 1) / N; acc = np.cumsum((yp[o] == yy[o])) / np.arange(1, N + 1)
        plt.plot(cov * 100, acc * 100, label=n, color=col)
    plt.xlabel("Cobertura (% de fotos con respuesta)"); plt.ylabel("Accuracy en las respondidas (%)"); plt.grid(alpha=.3); plt.legend(); plt.title("Riesgo-cobertura en natarulis")
    plt.savefig(os.path.join(OUT, "riesgo_cobertura.png"), dpi=150, bbox_inches="tight"); plt.close()
    print("listo")


if __name__ == "__main__":
    main()
