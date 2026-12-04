# -*- coding: utf-8 -*-
"""Evaluacion del orquestador en la base natural (natarulis), con las mismas metricas del SESADRN."""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import (precision_recall_fscore_support, balanced_accuracy_score, confusion_matrix,
                             classification_report, roc_auc_score)
sys.path.insert(0, r"D:\mariposa")
import probar_modelo_externo_fusion as pme
from orquestador import puntuar, decidir, ESPECIES, UMBRAL_DETECCION

OUT_BASE = os.path.dirname(os.path.abspath(__file__))


def evaluar(carpetas, modelos, exp, lote=32):
    out = os.path.join(OUT_BASE, f"resultados_{exp}"); os.makedirs(out, exist_ok=True)
    df = pme.listar_base(carpetas)
    idx = {pme.clave(n): i for i, n in enumerate(ESPECIES)}
    df["y"] = df["especie_real"].map(lambda c: idx.get(pme.clave(c)) if c else None)
    print(f"{len(df)} imagenes; de especies conocidas: {int(df.y.notna().sum())}", flush=True)
    S, B = puntuar(df["ruta"].tolist(), modelos, lote=lote)
    np.save(os.path.join(out, "confianzas.npy"), S)

    filas = []
    for k, r in enumerate(df.itertuples()):
        sp, conf, top3, sin = decidir(S[k])
        filas.append(dict(ruta=r.ruta, dataset=r.dataset, especie_real=ESPECIES[int(r.y)] if r.y == r.y and r.y is not None else r.especie_real,
                          pred=sp, confianza=conf, top3=" | ".join(top3), sin_deteccion=sin,
                          **{f"conf_{e.replace(' ', '_')}": float(S[k, j]) for j, e in enumerate(ESPECIES)}))
    P = pd.DataFrame(filas); P["y"] = df["y"].values
    P.drop(columns=["y"]).to_csv(os.path.join(out, "predicciones.csv"), index=False, encoding="utf-8-sig")

    m = P[P.y.notna()]; y = m.y.astype(int).to_numpy(); Sm = S[m.index.to_numpy()]
    yp = Sm.argmax(1); presentes = sorted(set(y.tolist()))
    p, r_, f, _ = precision_recall_fscore_support(y, yp, labels=presentes, average="macro", zero_division=0)
    topk = (np.argsort(-Sm, 1)[:, :3] == y[:, None]).any(1)
    probs = Sm / np.maximum(Sm.sum(1, keepdims=True), 1e-9)
    aucs = {}
    for c in presentes:
        yb = (y == c).astype(int)
        if 0 < yb.sum() < len(yb): aucs[c] = float(roc_auc_score(yb, probs[:, c]))
    sin = m.sin_deteccion.to_numpy()
    met = dict(experimento=exp, imagenes_total=int(len(df)), imagenes_evaluadas=int(len(m)),
               especies_evaluadas=[ESPECIES[i] for i in presentes],
               especies_ausentes_en_la_base=[e for i, e in enumerate(ESPECIES) if i not in presentes],
               accuracy=float(np.mean(yp == y)), macro_f1=float(f), top3_accuracy=float(topk.mean()),
               balanced_accuracy=float(balanced_accuracy_score(y, yp)), macro_precision=float(p), macro_recall=float(r_),
               auc_macro_ovr=float(np.mean(list(aucs.values()))) if aucs else None,
               fallos_de_deteccion=dict(n=int(sin.sum()), pct=float(sin.mean()), umbral=UMBRAL_DETECCION,
                                        accuracy_sin_contar_fallos=float(np.mean((yp == y)[~sin])) if (~sin).any() else None),
               por_clase={ESPECIES[c]: dict(soporte=int((y == c).sum()), recall=float(((yp == y) & (y == c)).sum() / max(1, (y == c).sum())),
                                            auc=aucs.get(c)) for c in presentes})
    json.dump(met, open(os.path.join(out, "metricas_externas.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    rep = classification_report(y, yp, labels=presentes, target_names=[ESPECIES[i] for i in presentes], zero_division=0)
    open(os.path.join(out, "reporte_clasificacion.txt"), "w", encoding="utf-8").write(rep)
    usados = sorted(set(presentes) | set(yp.tolist())); cm = confusion_matrix(y, yp, labels=usados)
    et = [ESPECIES[i] for i in usados]
    pd.DataFrame(cm, index=et, columns=et).to_csv(os.path.join(out, "matriz_confusion.csv"), encoding="utf-8-sig")
    plt.figure(figsize=(8, 7)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=et, yticklabels=et)
    plt.xlabel("Predicho"); plt.ylabel("Real"); plt.title(f"Orquestador YOLO {exp} - natarulis"); plt.xticks(rotation=45, ha="right")
    plt.tight_layout(); plt.savefig(os.path.join(out, "matriz_confusion.png"), dpi=200); plt.close()
    print(rep); print(json.dumps({k: v for k, v in met.items() if k != "por_clase"}, ensure_ascii=False, indent=1))
    return met
