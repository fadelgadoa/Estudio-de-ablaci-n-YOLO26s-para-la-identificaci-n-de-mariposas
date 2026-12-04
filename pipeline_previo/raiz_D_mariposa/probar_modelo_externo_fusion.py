# -*- coding: utf-8 -*-
"""
probar_modelo_externo_fusion.py - Version para los resultados de sesadrn_cv_fusion.py: carga el mejor modelo que
ese entrenamiento guarda, lo prueba con una base de datos distinta y reporta pesos, metricas del entrenamiento y
metricas en la base nueva.

Usa el mismo codigo del modelo que sesadrn_cv_fusion.py (debe estar en la misma carpeta) y el archivo
clases.json que genera el entrenamiento (las mariposas con las que se entreno el modelo).

Checkpoint esperado: el de sesadrn_cv_fusion.py (claves head.3.*, SE + SA tipo CBAM en cada bloque), igual que el
de las versiones anteriores sesadrn_cv.py / train_sesadrn.py. El tamano del modelo (tiny, small, medium) y el numero
de clases se deducen de los pesos guardados. Para checkpoints de sesadrn_cv_fusion_opt.py usa probar_modelo_externo.py.

Que produce en --out_dir:
  resumen_modelo.json / pesos_modelo.csv        arquitectura, parametros por modulo y estadisticas por tensor
  metricas_entrenamiento.json                   metricas de la validacion cruzada (leidas de los resultados)
  predicciones_externas.csv, metricas_externas.json, reporte_clasificacion_externa.txt,
  matriz_confusion_externa.png / .csv           resultados en la base nueva (si se da --test_dir)

Estructura esperada de la base nueva (igual que en el entrenamiento):
  RAIZ/Familia/Genero/Especie/<fotos>   o   RAIZ/Genero/Especie/<fotos>   o   RAIZ/"Genero especie"/<fotos>
Las especies de la base nueva que el modelo no conoce no entran en las metricas (se reportan aparte).

Uso:
  python probar_modelo_externo_fusion.py --model resultados_sesadrn/mejor_modelo.pth --test_dir RUTA/base_nueva
  a1Q            (solo pesos y metricas de entrenamiento)
"""
import argparse, json, os, re, sys, time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (balanced_accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from sesadrn_cv_fusion import ALIAS, EXTS, DiskDataset, build_model, clase_desde_ruta, get_transforms
except ImportError as e:
    raise SystemExit(f"No se pudo importar sesadrn_cv_fusion.py (debe estar junto a este archivo): {e}")


def to_dev(x, dev):
    if dev == "cuda":
        return x.to(dev, non_blocking=True, memory_format=torch.channels_last)
    return x.to(dev)


def amp_dtype(dev):
    return torch.float16 if dev == "cuda" else torch.bfloat16

LAYERS = {"tiny": (2, 2, 2, 2), "small": (2, 2, 2, 2), "medium": (3, 4, 6, 3)}
BUFFER_SUFFIX = ("running_mean", "running_var", "num_batches_tracked")


def py(o):
    """Convierte tipos numpy/torch a tipos de Python para json."""
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    raise TypeError(type(o))


def guardar_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=py)


def clave(nombre):
    """'Pieridae/Phoebis/sennae' y 'Phoebis sennae' -> 'phoebis sennae' (compara especies entre bases)."""
    p = [t for t in re.split(r"[/\\\s_]+", str(nombre).strip()) if t]
    if len(p) < 2: return str(nombre).strip().lower()
    g, e = p[-2].lower(), p[-1].lower()
    return f"{ALIAS.get(g, g)} {ALIAS.get(e, e)}"


# ----------------------------------------------------------------------------
# 1. MODELO Y PESOS
# ----------------------------------------------------------------------------
def leer_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    extra = {}
    if isinstance(ck, dict) and "state_dict" in ck:
        extra = {k: v for k, v in ck.items() if k != "state_dict" and isinstance(v, (int, float, str))}
        ck = ck["state_dict"]
    return dict(ck), extra


def deducir_arquitectura(sd_orig):
    """Devuelve (pesos con las claves originales, pesos con 'head.3' renombrado a 'fc' solo para el resumen, datos)."""
    if "fc.weight" in sd_orig or any(k.startswith("fuse.") for k in sd_orig):
        raise SystemExit("Este checkpoint tiene el formato de sesadrn_cv_fusion_opt.py (claves fc.* o fuse.*): "
                         "usa probar_modelo_externo.py.")
    if "head.3.weight" not in sd_orig or "stem.0.weight" not in sd_orig:
        raise SystemExit("El checkpoint no tiene la estructura de sesadrn_cv_fusion.py (faltan stem.0.weight o head.3.weight).")
    if not any(".se.fc." in k for k in sd_orig):
        raise SystemExit("No se detectaron modulos SE/SA por bloque en los pesos; arquitectura no soportada por este script.")
    sd = {k.replace("head.3.", "fc.", 1) if k.startswith("head.3.") else k: v for k, v in sd_orig.items()}
    attn, legacy = "block", True
    n_blocks = len({k.split(".")[1] for k in sd if k.startswith("body.")})
    c0 = sd["stem.0.weight"].shape[0]
    size = {(8, 32): "tiny", (8, 64): "small", (16, 64): "medium"}.get((n_blocks, c0))
    if size is None:
        raise SystemExit(f"Configuracion no reconocida: {n_blocks} bloques, {c0} canales en el stem.")
    return sd_orig, sd, dict(attn=attn, size=size, num_clases=int(sd["fc.weight"].shape[0]), bloques=n_blocks,
                             formato_checkpoint="sesadrn_cv_fusion.py (head.3.*)")


def resumen_pesos(sd, arq, ckpt_path, extra, nombres, out_dir):
    layers = LAYERS[arq["size"]]
    bounds = np.cumsum(layers)
    filas, grupos = [], {}
    for k, v in sd.items():
        buf = k.endswith(BUFFER_SUFFIX)
        fila = dict(nombre=k, forma="x".join(map(str, v.shape)) or "escalar", numel=int(v.numel()),
                    dtype=str(v.dtype).replace("torch.", ""), tipo="buffer" if buf else "parametro")
        if v.is_floating_point() and v.numel() > 0:
            a = v.detach().double().numpy()
            fila.update(media=a.mean(), std=a.std(), min=a.min(), max=a.max(), norma_l2=float(np.sqrt((a ** 2).sum())),
                        nan_inf=int((~np.isfinite(a)).sum()))
        filas.append(fila)
        if buf: continue
        if k.startswith("stem."): g = "stem"
        elif k.startswith("body."):
            i = int(k.split(".")[1]); et = int(np.searchsorted(bounds, i, side="right")) + 1
            g = "SE (todas las etapas)" if ".se." in k else ("SA por bloque (CBAM)" if ".sa." in k else f"etapa {et}: convoluciones + BN")
        elif k.startswith(("se.", "sa.")): g = "SE final (articulo)" if k.startswith("se.") else "SA de posicion final (articulo)"
        elif k.startswith("fuse."): g = "fusion conv 1x1 (articulo)"
        elif k.startswith("fc."): g = "clasificador (fc)"
        else: g = "otros"
        grupos[g] = grupos.get(g, 0) + int(v.numel())

    df = pd.DataFrame(filas)
    df.to_csv(os.path.join(out_dir, "pesos_modelo.csv"), index=False, encoding="utf-8-sig")
    n_par = int(df.loc[df.tipo == "parametro", "numel"].sum())
    n_buf = int(df.loc[df.tipo == "buffer", "numel"].sum())
    res = dict(
        checkpoint=os.path.abspath(ckpt_path),
        tamano_archivo_MB=round(os.path.getsize(ckpt_path) / 1e6, 2),
        fecha_archivo=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(ckpt_path))),
        contenido="solo state_dict" if not extra else f"state_dict + {sorted(extra)}",
        arquitectura=dict(modelo="SESADRN", **arq, capas_por_etapa=list(layers),
                          canales=[32, 64, 128, 256] if arq["size"] == "tiny" else [64, 128, 256, 512],
                          dilataciones=[1, 1, 2, 4]),
        parametros_entrenables=n_par, buffers_bn=n_buf, tensores=int(len(df)),
        parametros_por_modulo=dict(sorted(grupos.items(), key=lambda t: -t[1])),
        valores_no_finitos=int(df["nan_inf"].fillna(0).sum()),
        clases=nombres,
        nota_epoca=("El checkpoint no guarda epoca, fold ni hiperparametros: solo se puede decir que es el modelo "
                    "con menor loss de seleccion entre los folds, segun el codigo que lo genero."),
    )
    if extra: res["metadatos_en_checkpoint"] = extra
    if "sa.beta" in sd: res["beta_sa_aprendido"] = float(sd["sa.beta"].item())
    guardar_json(res, os.path.join(out_dir, "resumen_modelo.json"))
    return res


# ----------------------------------------------------------------------------
# 2. METRICAS DEL ENTRENAMIENTO (leidas de los resultados guardados)
# ----------------------------------------------------------------------------
def metricas_desde_predicciones(real, pred, nombres):
    labels = sorted(set(nombres) | set(real) | set(pred))
    rep = classification_report(real, pred, labels=labels, zero_division=0, output_dict=True)
    p, r, f, _ = precision_recall_fscore_support(real, pred, labels=labels, average="macro", zero_division=0)
    return dict(imagenes=len(real), accuracy=float(np.mean(np.array(real) == np.array(pred))),
                balanced_accuracy=float(balanced_accuracy_score(real, pred)),
                macro_precision=float(p), macro_recall=float(r), macro_f1=float(f),
                weighted_f1=float(rep["weighted avg"]["f1-score"]),
                por_clase={k: dict(precision=v["precision"], recall=v["recall"], f1=v["f1-score"], soporte=int(v["support"]))
                           for k, v in rep.items() if k in labels})


def metricas_entrenamiento(res_dir, nombres, out_dir):
    out = dict(carpeta_resultados=os.path.abspath(res_dir), fuentes=[])
    pj = os.path.join(res_dir, "metricas.json")
    if os.path.exists(pj):
        out["metricas_json"] = json.load(open(pj, encoding="utf-8")); out["fuentes"].append("metricas.json")
    pc = os.path.join(res_dir, "predicciones.csv")
    if os.path.exists(pc):
        d = pd.read_csv(pc, encoding="utf-8-sig")
        out["validacion_cruzada_fuera_de_fold"] = metricas_desde_predicciones(d["real"].tolist(), d["pred"].tolist(), nombres)
        out["fuentes"].append("predicciones.csv")
        n_aug = int(d["ruta"].astype(str).str.contains(r"_aug\.[A-Za-z]+$", regex=True).sum())
        out["imagenes_aumentadas_en_test"] = dict(
            cantidad=n_aug, porcentaje=round(100 * n_aug / len(d), 1),
            nota="Las copias _aug estaban en los folds de test; el agrupamiento por individuo evita fuga, "
                 "pero el test mezcla fotos reales con fotos sinteticas.")
        if "dataset" in d.columns:
            out["accuracy_por_dataset"] = {k: float((g.real == g.pred).mean()) for k, g in d.groupby("dataset")}
    pd_ = os.path.join(res_dir, "accuracy_por_dataset.csv")
    if os.path.exists(pd_):
        out["accuracy_por_dataset_csv"] = pd.read_csv(pd_, encoding="utf-8-sig").to_dict("records"); out["fuentes"].append("accuracy_por_dataset.csv")
    if not out["fuentes"]:
        out["aviso"] = "No se encontraron metricas.json ni predicciones.csv en la carpeta de resultados."
    out["limitacion"] = ("Estas metricas son de la validacion cruzada (test fuera de fold), no del checkpoint en una "
                         "base independiente. Las metricas por fold no se pueden reconstruir desde predicciones.csv.")
    guardar_json(out, os.path.join(out_dir, "metricas_entrenamiento.json"))
    return out


# ----------------------------------------------------------------------------
# 3. PRUEBA EN LA BASE NUEVA
# ----------------------------------------------------------------------------
def listar_base(directorios):
    filas = []
    for root in directorios:
        for dp, _, fs in os.walk(root):
            for f in fs:
                if os.path.splitext(f)[1].lower() not in EXTS: continue
                ruta = os.path.join(dp, f)
                c = clase_desde_ruta(os.path.relpath(ruta, root).split(os.sep))
                filas.append(dict(ruta=ruta, dataset=os.path.basename(os.path.normpath(root)), especie_real=c))
    return pd.DataFrame(filas)


@torch.no_grad()
def predecir(model, loader, dev, amp):
    model.eval(); probs, paths = [], []
    for x, _, p in loader:
        with torch.autocast(device_type=dev, dtype=amp_dtype(dev), enabled=amp):
            out = model(to_dev(x, dev))
        probs.append(torch.softmax(out.float(), 1).cpu().numpy()); paths += list(p)
    return np.concatenate(probs), paths


def auc_macro(y, probs, presentes):
    from sklearn.metrics import roc_auc_score
    aucs = {}
    for c in presentes:
        yb = (y == c).astype(int)
        if 0 < yb.sum() < len(yb):
            aucs[c] = float(roc_auc_score(yb, probs[:, c]))
    return aucs


def plot_confusion(cm, etiquetas, path):
    n = len(etiquetas); s = max(6, n * 1.0)
    plt.figure(figsize=(s, s * 0.85))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=etiquetas, yticklabels=etiquetas)
    plt.xlabel("Predicho"); plt.ylabel("Real"); plt.title("Matriz de confusion - base externa")
    plt.xticks(rotation=45, ha="right"); plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def probar(model, nombres, a, dev, amp, out_dir):
    df = listar_base(a.test_dir)
    if df.empty: raise SystemExit(f"No se encontraron imagenes en {a.test_dir}")
    idx_modelo = {clave(n): i for i, n in enumerate(nombres)}
    df["clave"] = df["especie_real"].map(lambda c: clave(c) if c else None)
    df["y"] = df["clave"].map(idx_modelo)                      # NaN si el modelo no conoce la especie
    df["en_clases"] = df["y"].notna()

    sin_etiqueta = int(df["especie_real"].isna().sum())
    fuera = df[~df.en_clases & df.especie_real.notna()].groupby("especie_real").size().sort_values(ascending=False)
    comunes = df[df.en_clases].groupby("clave").size()
    print(f"\nBase nueva: {len(df)} imagenes | {int(df.en_clases.sum())} de especies conocidas por el modelo "
          f"({comunes.shape[0]}/{len(nombres)} especies del entrenamiento) | {int(len(df) - df.en_clases.sum())} fuera")
    if not df.en_clases.any():
        raise SystemExit("Ninguna especie de la base nueva coincide con las clases del modelo "
                         f"({[clave(n) for n in nombres]}). Revisa los nombres de carpeta.")

    _, tf_eval = get_transforms(a.image_size)
    loader = DataLoader(DiskDataset(df["ruta"].tolist(), [-1] * len(df), tf_eval),
                        batch_size=a.batch_size, shuffle=False, num_workers=a.workers_n,
                        pin_memory=(dev == "cuda"), persistent_workers=False,
                        prefetch_factor=(4 if a.workers_n > 0 else None))
    probs, paths = predecir(model, loader, dev, amp)
    assert paths == df["ruta"].tolist()
    top = np.argsort(-probs, 1)
    df["pred"] = [nombres[i] for i in top[:, 0]]
    df["confianza"] = probs.max(1)
    df[f"top{a.top_k}"] = [" | ".join(nombres[j] for j in row[:a.top_k]) for row in top]
    df.drop(columns=["clave", "y"]).to_csv(
        os.path.join(out_dir, "predicciones_externas.csv"), index=False, encoding="utf-8-sig")

    m = df[df.en_clases]
    y = m["y"].astype(int).to_numpy(); pm = probs[m.index.to_numpy()]
    yp = pm.argmax(1)
    presentes = sorted(set(y.tolist()))
    p, r, f, _ = precision_recall_fscore_support(y, yp, labels=presentes, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y, yp, labels=presentes, average="weighted", zero_division=0)
    k = min(a.top_k, len(nombres))
    topk_hit = (np.argsort(-pm, 1)[:, :k] == y[:, None]).any(1)
    aucs = auc_macro(y, pm, presentes)
    met = dict(
        imagenes_total=int(len(df)), imagenes_evaluadas=int(len(m)), imagenes_fuera_de_clases=int((~df.en_clases).sum()),
        imagenes_sin_etiqueta=sin_etiqueta,
        especies_evaluadas=[nombres[i] for i in presentes],
        especies_del_modelo_ausentes_en_la_base=[n for i, n in enumerate(nombres) if i not in presentes],
        especies_de_la_base_desconocidas_para_el_modelo={k_: int(v) for k_, v in fuera.items()},
        accuracy=float(np.mean(yp == y)), **{f"top{k}_accuracy": float(topk_hit.mean())},
        balanced_accuracy=float(balanced_accuracy_score(y, yp)),
        macro_precision=float(p), macro_recall=float(r), macro_f1=float(f),
        weighted_precision=float(pw), weighted_recall=float(rw), weighted_f1=float(fw),
        auc_macro_ovr=float(np.mean(list(aucs.values()))) if aucs else None,
        confianza_media_aciertos=float(pm.max(1)[yp == y].mean()) if (yp == y).any() else None,
        confianza_media_errores=float(pm.max(1)[yp != y].mean()) if (yp != y).any() else None,
        nota_metricas="Las medias macro se calculan solo sobre las especies presentes en la base nueva.",
    )
    if (~df.en_clases).any():
        met["confianza_media_fuera_de_clases"] = float(df.loc[~df.en_clases, "confianza"].mean())
    if df["dataset"].nunique() > 1:
        met["accuracy_por_base"] = {d: float((mm.pred == mm.especie_real.map(lambda c: nombres[idx_modelo[clave(c)]])).mean())
                                    for d, mm in m.groupby("dataset")}
    rep = classification_report(y, yp, labels=presentes, target_names=[nombres[i] for i in presentes], zero_division=0)
    with open(os.path.join(out_dir, "reporte_clasificacion_externa.txt"), "w", encoding="utf-8") as fh:
        fh.write(rep)
    met["por_clase"] = {nombres[c]: dict(auc=aucs.get(c), soporte=int((y == c).sum()),
                                         recall=float(((yp == y) & (y == c)).sum() / max(1, (y == c).sum())))
                        for c in presentes}

    usados = sorted(set(presentes) | set(yp.tolist()))
    cm = confusion_matrix(y, yp, labels=usados)
    etiquetas = [nombres[i].split("/")[-1] for i in usados]
    pd.DataFrame(cm, index=etiquetas, columns=etiquetas).to_csv(
        os.path.join(out_dir, "matriz_confusion_externa.csv"), encoding="utf-8-sig")
    plot_confusion(cm, etiquetas, os.path.join(out_dir, "matriz_confusion_externa.png"))
    guardar_json(met, os.path.join(out_dir, "metricas_externas.json"))
    print("\n" + rep)
    return met


# ----------------------------------------------------------------------------
# 4. MAIN
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resultados_sesadrn/mejor_modelo.pth", help="checkpoint .pth (state_dict)")
    ap.add_argument("--results_dir", default=None, help="carpeta de resultados (default: la del modelo)")
    ap.add_argument("--classes", default=None, help="clases.json (default: <results_dir>/clases.json)")
    ap.add_argument("--test_dir", nargs="*", default=[], help="una o mas bases nuevas; sin esto solo reporta pesos y metricas de entrenamiento")
    ap.add_argument("--out_dir", default="resultados_prueba_externa")
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument("--workers", type=int, default=-1, help="-1 = automatico")
    ap.add_argument("--no_amp", action="store_true")
    a = ap.parse_args()

    res_dir = a.results_dir or os.path.dirname(os.path.abspath(a.model))
    cls_path = a.classes or os.path.join(res_dir, "clases.json")
    if not os.path.exists(a.model): raise SystemExit(f"No existe el modelo: {a.model}")
    if not os.path.exists(cls_path): raise SystemExit(f"No existe clases.json: {cls_path}")
    nombres = json.load(open(cls_path, encoding="utf-8"))
    os.makedirs(a.out_dir, exist_ok=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = dev == "cuda" and not a.no_amp
    a.workers_n = a.workers if a.workers >= 0 else (min(8, max(1, (os.cpu_count() or 2) // 2)) if dev == "cuda" else 0)
    if dev == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"Dispositivo: cuda ({torch.cuda.get_device_name(0)}) | AMP: {amp}")
    else:
        print("Dispositivo: cpu (no se detecto CUDA)")

    sd_orig, extra = leer_checkpoint(a.model)
    sd_orig, sd, arq = deducir_arquitectura(sd_orig)
    if arq["num_clases"] != len(nombres):
        raise SystemExit(f"El modelo tiene {arq['num_clases']} salidas pero clases.json lista {len(nombres)} clases: "
                         "no corresponden al mismo entrenamiento.")

    # --- pesos
    res = resumen_pesos(sd, arq, a.model, extra, nombres, a.out_dir)
    print("\n=== MODELO ===")
    print(f"Checkpoint : {res['checkpoint']} ({res['tamano_archivo_MB']} MB, {res['fecha_archivo']}) | contiene: {res['contenido']}")
    print(f"Arquitectura: SESADRN {arq['size']} | atencion: {arq['attn']} (SE + SA por bloque) | {arq['bloques']} bloques | "
          f"{arq['num_clases']} clases | formato {arq['formato_checkpoint']}")
    print(f"Parametros entrenables: {res['parametros_entrenables']:,} | buffers BN: {res['buffers_bn']:,} | "
          f"tensores: {res['tensores']} | no finitos: {res['valores_no_finitos']}")
    for g, n in res["parametros_por_modulo"].items():
        print(f"  {g:38s} {n:>12,}  ({100 * n / res['parametros_entrenables']:.1f}%)")
    if "beta_sa_aprendido" in res: print(f"  beta (SA) aprendido: {res['beta_sa_aprendido']:.4f}")
    print(f"Clases: {', '.join(nombres)}")
    print(f"Nota: {res['nota_epoca']}")

    # --- metricas del entrenamiento
    mt = metricas_entrenamiento(res_dir, nombres, a.out_dir)
    print("\n=== METRICAS DEL ENTRENAMIENTO (validacion cruzada, fuera de fold) ===")
    cv = mt.get("validacion_cruzada_fuera_de_fold")
    if cv:
        print(f"Imagenes: {cv['imagenes']} | accuracy {cv['accuracy']:.4f} | balanced acc {cv['balanced_accuracy']:.4f} | "
              f"macro P/R/F1 {cv['macro_precision']:.4f}/{cv['macro_recall']:.4f}/{cv['macro_f1']:.4f} | weighted F1 {cv['weighted_f1']:.4f}")
        for c, v in sorted(cv["por_clase"].items(), key=lambda t: -t[1]["f1"]):
            print(f"  {c:38s} P {v['precision']:.3f}  R {v['recall']:.3f}  F1 {v['f1']:.3f}  n={v['soporte']}")
        ag = mt["imagenes_aumentadas_en_test"]
        print(f"Aviso: {ag['cantidad']} imagenes del test ({ag['porcentaje']}%) son copias aumentadas (_aug).")
    else:
        print(mt.get("aviso", "Sin predicciones.csv en la carpeta de resultados."))

    if not a.test_dir:
        print(f"\nSin --test_dir: no se probo ninguna base nueva. Archivos en {a.out_dir}/")
        return

    # --- prueba en la base nueva
    model = build_model(arq["num_clases"], arq["size"])
    model.load_state_dict(sd_orig, strict=True)
    model = model.to(dev)
    if dev == "cuda": model = model.to(memory_format=torch.channels_last)
    met = probar(model, nombres, a, dev, amp, a.out_dir)

    print("\n=== BASE NUEVA ===")
    print(f"Evaluadas {met['imagenes_evaluadas']}/{met['imagenes_total']} imagenes en {len(met['especies_evaluadas'])} especies")
    print(f"accuracy {met['accuracy']:.4f} | top{a.top_k} {met[f'top{min(a.top_k, len(nombres))}_accuracy']:.4f} | "
          f"balanced acc {met['balanced_accuracy']:.4f} | macro F1 {met['macro_f1']:.4f} | weighted F1 {met['weighted_f1']:.4f}"
          + (f" | AUC macro {met['auc_macro_ovr']:.4f}" if met['auc_macro_ovr'] is not None else ""))
    if cv:
        print(f"Entrenamiento (CV): accuracy {cv['accuracy']:.4f} | macro F1 {cv['macro_f1']:.4f}  ->  "
              f"diferencia de accuracy {met['accuracy'] - cv['accuracy']:+.4f}")
    if met["especies_del_modelo_ausentes_en_la_base"]:
        print(f"Especies del modelo sin imagenes en la base nueva: {met['especies_del_modelo_ausentes_en_la_base']}")
    if met["especies_de_la_base_desconocidas_para_el_modelo"]:
        print(f"Especies de la base nueva que el modelo no conoce (no evaluadas): {met['especies_de_la_base_desconocidas_para_el_modelo']}")
    print(f"\nArchivos guardados en: {a.out_dir}/")


if __name__ == "__main__":
    main()
