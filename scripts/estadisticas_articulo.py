# Estadisticas y figuras del articulo (solo lectura de resumen_ablacion.csv y runs/*/resultados_natarulis)
import os
os.environ["MPLCONFIGDIR"] = r"D:\mariposa\ABLACION_YOLO\analisis_articulo\mplcfg"
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
R = r"D:\mariposa\ABLACION_YOLO"
OUT = R + r"\analisis_articulo"; FIG = R + r"\figuras_articulo"
df = pd.read_csv(R + r"\resumen_ablacion.csv", encoding="utf-8-sig")
ab = df[df.fuente == "ablacion"].copy()
ab["provisional"] = False
prev_A_E3 = df[(df.fuente == "previo") & (df.arq == "A") & (df.dataset == "E3")].iloc[0].copy()
prev_A_E3["provisional"] = True
if not ((ab.arq == "A") & (ab.dataset == "E3") & (ab.semilla == 42) & (ab.imgsz == 640)).any():
    ab = pd.concat([ab, prev_A_E3.to_frame().T], ignore_index=True)
for c in ["semilla", "imgsz"]:
    ab[c] = ab[c].astype(int)
for c in ["acc", "f1_macro", "top3", "bal_acc", "auc", "sin_deteccion", "acc_detectadas", "mAP50_val"]:
    ab[c] = ab[c].astype(float)
ab["provisional"] = ab["provisional"].astype(bool)
ab.to_csv(OUT + r"\base_articulo.csv", index=False)
CONF = ["E1", "E2", "E3", "AU", "AL", "AU_AL", "A_AL"]

rows = []
for arq in "AB":
    for d in CONF:
        for res in (640, 224):
            s = ab[(ab.arq == arq) & (ab.dataset == d) & (ab.imgsz == res)].sort_values("semilla")
            if d in ("E1", "E2") and arq == "A" and res == 640:
                rows.append(dict(arq=arq, dataset=d, imgsz=res, n=0))
                continue
            a = s.acc.values * 100
            rows.append(dict(arq=arq, dataset=d, imgsz=res, n=len(s),
                             s42=a[0], s43=a[1], s44=a[2],
                             acc=a.mean(), sd=a.std(ddof=1),
                             f1=s.f1_macro.mean() * 100, f1sd=s.f1_macro.std(ddof=1) * 100,
                             sin=s.sin_deteccion.mean() * 100, accdet=s.acc_detectadas.mean() * 100,
                             top3=s.top3.mean() * 100, mAP=s.mAP50_val.mean() * 100,
                             prov=bool(s.provisional.any())))
T = pd.DataFrame(rows)
T.to_csv(OUT + r"\resumen_por_configuracion.csv", index=False)
print(T.round(1).to_string())

comp = []
for arq in "AB":
    for res in (640, 224):
        base = ab[(ab.arq == arq) & (ab.dataset == "E3") & (ab.imgsz == res)].acc.values * 100
        for d in CONF:
            if d == "E3":
                continue
            x = ab[(ab.arq == arq) & (ab.dataset == d) & (ab.imgsz == res)].acc.values * 100
            if len(x) < 2 or len(base) < 2:
                continue
            diff = x.mean() - base.mean()
            t, p = stats.ttest_ind(x, base, equal_var=False)
            vx, vb = x.var(ddof=1) / len(x), base.var(ddof=1) / len(base)
            se = np.sqrt(vx + vb)
            dfw = se ** 4 / (vx ** 2 / (len(x) - 1) + vb ** 2 / (len(base) - 1))
            tc = stats.t.ppf(0.975, dfw)
            umbral = max(x.std(ddof=1), base.std(ddof=1))
            comp.append(dict(arq=arq, imgsz=res, config=d, diff=diff, lo=diff - tc * se, hi=diff + tc * se,
                             p=p, umbral=umbral, supera_umbral=abs(diff) > umbral))
C = pd.DataFrame(comp)
C.to_csv(OUT + r"\comparaciones_vs_E3.csv", index=False)
print(C.round(2).to_string())

cmp2 = []
for d in CONF:
    for res in (640, 224):
        a = ab[(ab.arq == "A") & (ab.dataset == d) & (ab.imgsz == res)].acc.values * 100
        b = ab[(ab.arq == "B") & (ab.dataset == d) & (ab.imgsz == res)].acc.values * 100
        if len(a) >= 2 and len(b) >= 2:
            t, p = stats.ttest_ind(b, a, equal_var=False)
            cmp2.append(dict(config=d, imgsz=res, B_menos_A=b.mean() - a.mean(), p=p, sdA=a.std(ddof=1), sdB=b.std(ddof=1)))
D2 = pd.DataFrame(cmp2)
D2.to_csv(OUT + r"\B_vs_A.csv", index=False)
print(D2.round(2).to_string())

for arq in "AB":
    sds = [T[(T.arq == arq) & (T.dataset == d) & (T.imgsz == 640)].sd.values[0] for d in ["AU", "AL", "AU_AL", "A_AL", "E3"]]
    print(arq, "SD media 640:", np.nanmean(sds).round(2), "rango", np.nanmin(sds).round(2), np.nanmax(sds).round(2))
    sds = [T[(T.arq == arq) & (T.dataset == d) & (T.imgsz == 224)].sd.values[0] for d in CONF]
    print(arq, "SD media 224:", np.nanmean(sds).round(2))
for arq in "AB":
    for d in CONF:
        a = T[(T.arq == arq) & (T.dataset == d) & (T.imgsz == 640)].acc.values[0]
        b = T[(T.arq == arq) & (T.dataset == d) & (T.imgsz == 224)].acc.values[0]
        print(arq, d, "224-640 =", round(b - a, 1))

ESP = ["Phoebis sennae", "Hamadryas februa", "Hamadryas feronia", "Dione vanillae", "Danaus gilippus"]


def conf_runs(arq, d, res=640, seeds=(42, 43, 44)):
    mats = []
    for s in seeds:
        p = f"{R}\\runs\\{arq}\\{d}_s{s}_r{res}\\resultados_natarulis\\matriz_confusion.csv"
        if os.path.exists(p):
            mats.append(pd.read_csv(p, index_col=0, encoding="utf-8-sig"))
    return mats


rec = {}
for arq, d in [("A", "A_AL"), ("A", "AU_AL"), ("B", "E3"), ("B", "AU_AL"), ("B", "A_AL"), ("B", "E1"), ("B", "E2")]:
    mats = conf_runs(arq, d)
    rr = [[m.loc[e, e] / m.loc[e].sum() for e in ESP] for m in mats]
    rec[f"{arq}·{d}"] = (np.mean(rr, 0) * 100, np.std(rr, 0, ddof=1) * 100, len(rr))
for k, v in rec.items():
    print(k, np.round(v[0], 1), np.round(v[1], 1), v[2])
pd.DataFrame({k: v[0] for k, v in rec.items()}, index=ESP).round(1).to_csv(OUT + r"\recall_por_especie.csv")

M = sum(conf_runs("B", "E3"))
Mn = M.div(M.sum(1).replace(0, np.nan), axis=0) * 100
Mn.round(1).to_csv(OUT + r"\confusion_B_E3_agregada.csv")
print(Mn.round(1).to_string())
M2 = sum(conf_runs("A", "A_AL"))
Mn2 = M2.div(M2.sum(1).replace(0, np.nan), axis=0) * 100
print(Mn2.round(1).to_string())
for nm, MM in (("B·E3", M), ("A·A_AL", M2)):
    r = MM.loc["Hamadryas feronia"]
    print(nm, "feronia ->", (r / r.sum() * 100).round(1).to_dict())

# ---------------- FIGURAS
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
col = {"A": "#8c6d31", "B": "#2b6ca3"}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for k, (res, titulo) in enumerate([(224, "224 px"), (640, "640 px")]):
    for j, arq in enumerate("AB"):
        for i, d in enumerate(CONF):
            x = i + (j - 0.5) * 0.36
            if arq == "A" and d in ("E1", "E2") and res == 640:
                ax[k].text(x, 3, "pend.", rotation=90, ha="center", va="bottom", fontsize=6, color=col[arq])
                continue
            s = ab[(ab.arq == arq) & (ab.dataset == d) & (ab.imgsz == res)].sort_values("semilla")
            v = s.acc.values * 100
            ax[k].bar(x, v.mean(), 0.32, color=col[arq], alpha=.55, label=("Arq. " + arq) if i == 0 else None)
            ax[k].errorbar(x, v.mean(), yerr=v.std(ddof=1), color="k", capsize=2, lw=.8)
            ax[k].scatter([x] * len(v), v, s=7, c=["white" if q else "k" for q in s.provisional.values],
                          edgecolors="k", linewidths=.6, zorder=3)
    ax[k].set_xticks(range(len(CONF)))
    ax[k].set_xticklabels([c.replace("_", "+") for c in CONF], fontsize=7)
    ax[k].set_title(titulo, fontsize=8)
    ax[k].set_ylim(0, 100)
    ax[k].grid(axis="y", lw=.3)
ax[0].set_ylabel("Exactitud en natarulis (%)")
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax[0].legend(handles=[Patch(color=col["A"], alpha=.55, label="Arq. A"), Patch(color=col["B"], alpha=.55, label="Arq. B"),
                      Line2D([], [], marker="o", color="k", ls="", ms=3, label="semilla")],
             frameon=False, fontsize=6.5, loc="lower right", ncol=3)
plt.tight_layout()
plt.savefig(FIG + r"\fig_exactitud_configuraciones.pdf"); plt.savefig(FIG + r"\fig_exactitud_configuraciones.png", dpi=200)
plt.close()

fig, ax = plt.subplots(figsize=(7.0, 2.8))
etq, xs = [], 0
for arq in "AB":
    for d in CONF:
        r6 = T[(T.arq == arq) & (T.dataset == d) & (T.imgsz == 640)].iloc[0]
        r2 = T[(T.arq == arq) & (T.dataset == d) & (T.imgsz == 224)].iloc[0]
        if r6.n > 0:
            ax.plot([xs, xs], [r2.acc, r6.acc], color=col[arq], lw=1.2)
            ax.scatter([xs], [r6.acc], color=col[arq], s=18, zorder=3)
            ax.scatter([xs], [r2.acc], facecolors="white", edgecolors=col[arq], s=18, zorder=3)
        else:
            ax.scatter([xs], [r2.acc], facecolors="white", edgecolors=col[arq], s=18, zorder=3)
        etq.append(arq + "·" + d.replace("_", "+"))
        xs += 1
    xs += 0.6
ax.set_xticks([i + (0.6 if i >= 7 else 0) for i in range(14)])
ax.set_xticklabels(etq, rotation=45, ha="right", fontsize=7)
ax.set_ylabel("Exactitud media (%)"); ax.set_ylim(30, 90); ax.grid(axis="y", lw=.3)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", color="k", ls="", ms=4, label="640 px"),
                   Line2D([], [], marker="o", mfc="white", mec="k", color="k", ls="", ms=4, label="224 px")],
          frameon=False, fontsize=7, loc="lower right")
plt.tight_layout()
plt.savefig(FIG + r"\fig_resolucion_224_640.pdf"); plt.savefig(FIG + r"\fig_resolucion_224_640.png", dpi=200)
plt.close()

short = lambda e: e.replace("Hamadryas", "H.").replace("Phoebis", "P.").replace("Dione", "D.").replace("Danaus", "D.").replace("Pyrisitia", "P.")
fig, ax = plt.subplots(figsize=(7.0, 2.6))
keys = ["A·A_AL", "B·E3", "B·AU_AL", "B·A_AL"]
w = 0.2
cs = ["#c9a45c", "#2b6ca3", "#6aa0d1", "#a9c8e8"]
for i, k in enumerate(keys):
    m, sd, n = rec[k]
    ax.bar(np.arange(5) + (i - 1.5) * w, m, w, color=cs[i], label=k.replace("·", " · "), yerr=sd, capsize=1.5, error_kw=dict(lw=.6))
ax.set_xticks(range(5)); ax.set_xticklabels([short(e) for e in ESP], style="italic")
ax.set_ylabel("Recall (%)"); ax.set_ylim(0, 100); ax.grid(axis="y", lw=.3)
ax.legend(frameon=False, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.16))
plt.tight_layout()
plt.savefig(FIG + r"\fig_recall_especie.pdf"); plt.savefig(FIG + r"\fig_recall_especie.png", dpi=200)
plt.close()

fig, ax = plt.subplots(figsize=(3.6, 3.1))
lab = [short(e) for e in Mn.columns]
ax.imshow(Mn.values[:5], cmap="Blues", vmin=0, vmax=100)
for i in range(5):
    for j in range(6):
        ax.text(j, i, f"{Mn.values[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if Mn.values[i, j] > 55 else "black")
ax.set_xticks(range(6)); ax.set_xticklabels(lab, rotation=45, ha="right", style="italic", fontsize=7)
ax.set_yticks(range(5)); ax.set_yticklabels(lab[:5], style="italic", fontsize=7)
ax.set_xlabel("Predicción"); ax.set_ylabel("Especie real")
plt.tight_layout()
plt.savefig(FIG + r"\fig_confusion_B_E3.pdf"); plt.savefig(FIG + r"\fig_confusion_B_E3.png", dpi=200)
plt.close()
print("ok")
