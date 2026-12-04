# -*- coding: utf-8 -*-
"""
sesadrn_cv_fusion.py - SESADRN con extracción avanzada de etiquetas y soporte multi-dataset.

Uso para dos bases de datos:
  python sesadrn_cv_fusion.py --data_dir ruta/dataset_original ruta/dataset_modificado --top_n 4
"""
import argparse, copy, os, random, re, json
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.datasets.folder import default_loader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (confusion_matrix, classification_report, roc_curve, auc)
from sklearn.preprocessing import label_binarize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
except ImportError:
    print("[AVISO] Para ejecutar Grad-CAM: pip install grad-cam opencv-python")

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
ALIAS = {"hamandryas": "hamadryas"} # Erratas conocidas

# ----------------------------------------------------------------------------
# 1. MODELO SESADRN (Sin Cambios)
# ----------------------------------------------------------------------------
class SEBlock(nn.Module):
    def __init__(self, c: int, r: int = 16):
        super().__init__()
        h = max(1, c // r)
        self.fc = nn.Sequential(nn.Linear(c, h, bias=False), nn.ReLU(inplace=True),
                                nn.Linear(h, c, bias=False), nn.Sigmoid())
    def forward(self, x):
        b, c, _, _ = x.shape
        s = self.fc(x.mean((2, 3))).view(b, c, 1, 1)
        return x * s

class SpatialAttention(nn.Module):
    def __init__(self, k: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)
    def forward(self, x):
        m = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * torch.sigmoid(self.conv(m))

class DRNBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, dilation=1, se=True, sa=True):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, dilation, dilation=dilation, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, dilation, dilation=dilation, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        self.se = SEBlock(cout) if se else nn.Identity()
        self.sa = SpatialAttention() if sa else nn.Identity()
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        o = self.relu(self.b1(self.c1(x)))
        o = self.b2(self.c2(o))
        o = self.sa(self.se(o))
        r = x if self.short is None else self.short(x)
        return self.relu(o + r)

class SESADRN(nn.Module):
    def __init__(self, num_classes, layers=(2, 2, 2, 2), ch=(64, 128, 256, 512), se=True, sa=True, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, ch[0], 7, 2, 3, bias=False), nn.BatchNorm2d(ch[0]),
                                  nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1))
        dil, strides = (1, 1, 2, 4), (1, 2, 1, 1)
        blocks, cin = [], ch[0]
        for n, c, s, d in zip(layers, ch, strides, dil):
            for i in range(n):
                blocks.append(DRNBlock(cin, c, s if i == 0 else 1, d, se, sa))
                cin = c
        self.body = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(ch[-1], num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
    def forward(self, x):
        return self.head(self.body(self.stem(x)))

def build_model(num_classes: int, size: str = "medium") -> nn.Module:
    cfg = {"tiny": ((2, 2, 2, 2), (32, 64, 128, 256)),
           "small": ((2, 2, 2, 2), (64, 128, 256, 512)),
           "medium": ((3, 4, 6, 3), (64, 128, 256, 512))}[size]
    return SESADRN(num_classes, *cfg)

# ----------------------------------------------------------------------------
# 2. CARGA Y SELECCION DE DATOS (Fusionado)
# ----------------------------------------------------------------------------
def _norm(t):
    t = t.strip().lower()
    return ALIAS.get(t, t)

def clase_desde_ruta(rel_parts):
    dirs = rel_parts[:-1]
    if len(dirs) >= 3: gen, esp = dirs[1], dirs[2]
    elif len(dirs) == 2: gen, esp = dirs[0], dirs[1]
    elif len(dirs) == 1:
        tok = re.split(r"[_\s]+", dirs[0])
        if len(tok) < 2: return None
        gen, esp = tok[0], tok[1]
    else: return None
    return f"{_norm(gen).capitalize()} {_norm(esp)}"

def id_individuo(fname):
    stem = os.path.splitext(fname)[0]
    if stem.lower().endswith("_aug"):
        stem = stem[:-4]
    m = re.search(r"UNPAZ-?E_?(\d+)", stem, re.I)
    if m: return "E" + m.group(1)
    num = re.search(r"(\d+)[A-Za-z]?$", stem)
    num = num.group(1) if num else stem
    f = re.match(r"^(\d{4,6})_(\d{2})_(\d{2})", stem)
    return (f"{f.group(1)}-{f.group(2)}-{f.group(3)}_" if f else "") + num

def vista_luz(fname):
    s = os.path.splitext(fname)[0].upper()
    m = re.search(r"_([VD])_([LN])(?:_|\d|$)", s) or re.search(r"\(([VD])\)\(([LN])\)", s)
    return (m.group(1), m.group(2)) if m else ("?", "?")

def cargar_datasets_multiples(directorios):
    """Permite iterar sobre N carpetas y consolidarlas en un solo DataFrame."""
    filas = []
    for root in directorios:
        for dp, _, fs in os.walk(root):
            for f in fs:
                stem, ext = os.path.splitext(f)
                if ext.lower() not in EXTS:
                    continue
                ruta = os.path.join(dp, f)
                rel = os.path.relpath(ruta, root).split(os.sep)
                c = clase_desde_ruta(rel)
                if c is None: continue
                v, l = vista_luz(f)
                ind = id_individuo(f)
                filas.append(dict(ruta=ruta, dataset_origen=root, especie=c, individuo=ind,
                                  grupo=f"{c}|{ind}", vista=v, luz=l))
    return pd.DataFrame(filas)

class DiskDataset(Dataset):
    def __init__(self, paths, labels, tf):
        self.paths, self.labels, self.tf = paths, labels, tf
    def __len__(self): return len(self.labels)
    def __getitem__(self, i): 
        # Carga la imagen desde el disco solo cuando se necesita
        img = Image.open(self.paths[i]).convert('RGB')
        return self.tf(img), self.labels[i], self.paths[i]

def get_transforms(size: int):
    fill = tuple(int(m * 255) for m in MEAN)
    train = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.3),
        transforms.RandomRotation(15, fill=fill),
        transforms.RandomAffine(0, translate=(0.05, 0.05), fill=fill),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    ev = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    return train, ev

# ----------------------------------------------------------------------------
# 3. ENTRENAMIENTO / EVALUACION
# ----------------------------------------------------------------------------
def train_one_epoch(model, loader, crit, opt, dev):
    model.train(); tot = 0.0
    for x, y, _ in loader:
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step()
        tot += loss.item() * x.size(0)
    return tot / len(loader.dataset)

@torch.no_grad()
def evaluate(model, loader, crit, dev, return_preds=False):
    model.eval(); tot, correct, ys, ps, pr, pts = 0.0, 0, [], [], [], []
    for x, y, p in loader:
        x, y = x.to(dev), y.to(dev)
        out = model(x); tot += crit(out, y).item() * x.size(0)
        pred = out.argmax(1); correct += (pred == y).sum().item()
        if return_preds:
            ys += y.cpu().tolist(); ps += pred.cpu().tolist()
            pr.append(torch.softmax(out, 1).cpu().numpy())
            pts += list(p)
    n = len(loader.dataset)
    if return_preds: return tot / n, correct / n, ys, ps, np.concatenate(pr), pts
    return tot / n, correct / n

def plot_confusion(cm, names, path):
    short = [n.split("/")[-1] for n in names]
    n = len(names); s = max(6, n * 1.2)
    plt.figure(figsize=(s, s * 0.85))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=short, yticklabels=short)
    plt.xlabel("Predicho"); plt.ylabel("Real"); plt.title("Matriz de confusion")
    plt.xticks(rotation=45, ha="right"); plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()

def plot_curves(tr, te, ylabel, path):
    L = max(len(a) for a in tr)
    pad = lambda a: a + [a[-1]] * (L - len(a))
    tr, te = np.array([pad(a) for a in tr]), np.array([pad(a) for a in te])
    x = np.arange(1, L + 1)
    plt.figure(figsize=(8, 5))
    for arr, lab in ((tr, "train"), (te, "test")):
        m, s = arr.mean(0), arr.std(0)
        plt.plot(x, m, label=lab, lw=2); plt.fill_between(x, m - s, m + s, alpha=0.25)
    plt.xlabel("Epoca"); plt.ylabel(ylabel); plt.legend(); plt.tight_layout()
    plt.savefig(path, dpi=200); plt.close()

def plot_roc(y_true, probs, names, path):
    n = len(names)
    yb = label_binarize(y_true, classes=list(range(n)))
    if n == 2: yb = np.hstack([1 - yb, yb])
    fpr_mi, tpr_mi, _ = roc_curve(yb.ravel(), probs.ravel())
    grid = np.linspace(0, 1, 300); tprs = []
    plt.figure(figsize=(8, 6))
    for i in range(n):
        f, t, _ = roc_curve(yb[:, i], probs[:, i]); tprs.append(np.interp(grid, f, t))
        plt.plot(f, t, alpha=0.4, label=f"{names[i].split('/')[-1]} (AUC={auc(f, t):.3f})")
    mt = np.mean(tprs, 0); mt[0] = 0
    plt.plot(fpr_mi, tpr_mi, lw=2.5, label=f"micro AUC={auc(fpr_mi, tpr_mi):.3f}")
    plt.plot(grid, mt, lw=2.5, ls="--", label=f"macro AUC={auc(grid, mt):.3f}")
    plt.plot([0, 1], [0, 1], "gray", ls=":"); plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.legend(fontsize=8, loc="lower right"); plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()

# ----------------------------------------------------------------------------
# 4. MAIN
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    # AHORA ACEPTA MULTIPLES CARPETAS
    ap.add_argument("--data_dir", nargs="+", required=True, help="Ej: --data_dir dir_original dir_modificado")
    ap.add_argument("--out_dir", default="resultados_sesadrn")
    ap.add_argument("--top_n", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--model_size", choices=["tiny", "small", "medium"], default="medium")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only_report", action="store_true")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out_dir, exist_ok=True)
    print(f"Dispositivo: {dev}")

    # --- Carga desde N directorios mediante Pandas (como el script 50)
    df_completo = cargar_datasets_multiples(a.data_dir)
    if df_completo.empty: raise RuntimeError(f"No se encontraron imagenes en {a.data_dir}")
    
    # Análisis de Especies
    df_analisis = df_completo.groupby("especie").agg(
        individuos=("grupo", "nunique"), imagenes=("ruta", "count")).reset_index()
    df_analisis = df_analisis.sort_values(["individuos", "imagenes"], ascending=False)
    df_analisis["apta_cv"] = df_analisis["individuos"] >= a.folds
    df_analisis.to_csv(os.path.join(a.out_dir, "analisis_especies.csv"), index=False, encoding="utf-8-sig")
    
    n_plot = min(len(df_analisis), 40)
    df_top = df_analisis.head(n_plot)
    x = np.arange(n_plot)
    plt.figure(figsize=(max(8, n_plot * 0.4), 5))
    plt.bar(x - 0.2, df_top.individuos, 0.4, label="Individuos")
    plt.bar(x + 0.2, df_top.imagenes, 0.4, label="Imágenes")
    plt.xticks(x, df_top.especie, rotation=75, ha="right", fontsize=8)
    plt.legend(); plt.title(f"Top {n_plot} especies por individuos")
    plt.tight_layout(); plt.savefig(os.path.join(a.out_dir, "analisis_especies.png"), dpi=150); plt.close()
    
    if a.only_report: return

    # Filtrado según top_n y min individuos
    especies_validas = df_analisis[df_analisis["apta_cv"]]["especie"].tolist()
    if a.top_n: especies_validas = especies_validas[:a.top_n]
    if len(especies_validas) < 2: raise RuntimeError("Menos de 2 especies aptas. Baja --folds.")
    
    df = df_completo[df_completo["especie"].isin(especies_validas)].copy()
    names = sorted(df["especie"].unique())
    c2i = {c: i for i, c in enumerate(names)}
    df["y"] = df["especie"].map(c2i)
    n_cls = len(names)
    json.dump(names, open(os.path.join(a.out_dir, "clases.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"\nUSANDO {n_cls} especies | {len(df)} imagenes | {df.grupo.nunique()} individuos agrupados.")

    # Convertimos DF a listas para compatibilidad con la clase Dataset RAM existente
    paths = df["ruta"].tolist()
    labels = df["y"].tolist()
    groups = df["grupo"].tolist()


    tf_train, tf_eval = get_transforms(a.image_size)
    skf = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=a.seed)
    folds = list(skf.split(np.zeros(len(labels)), labels, np.array(groups)))

    crit = nn.CrossEntropyLoss()
    tr_l, te_l, tr_a, te_a = [], [], [], []
    best_ep, best_te_loss, best_te_acc = [], [], []
    agg_y, agg_p, agg_pr, agg_paths = [], [], [], []
    best_global, best_state = float("inf"), None

    for k, (tri, tei) in enumerate(folds, 1):
        print(f"\n=== Fold {k}/{a.folds} | train {len(tri)} img / test {len(tei)} img ===")
        mk = lambda idx, tf, sh: DataLoader(
            DiskDataset([paths[i] for i in idx], [labels[i] for i in idx], tf),
            batch_size=a.batch_size, shuffle=sh, num_workers=a.workers, pin_memory=(dev == "cuda"),
            generator=torch.Generator().manual_seed(a.seed) if sh else None)
        
        ltr, lte, ltr_ev = mk(tri, tf_train, True), mk(tei, tf_eval, False), mk(tri, tf_eval, False)
        model = build_model(n_cls, a.model_size).to(dev)
        opt = optim.SGD(model.parameters(), lr=a.lr, momentum=a.momentum, weight_decay=a.weight_decay)
        h_tl, h_el, h_ta, h_ea = [], [], [], []
        best_f, state_f, no_imp = float("inf"), None, 0
        
        for ep in range(a.epochs):
            train_one_epoch(model, ltr, crit, opt, dev)
            tl, ta = evaluate(model, ltr_ev, crit, dev)
            el, ea = evaluate(model, lte, crit, dev)
            h_tl.append(tl); h_ta.append(ta); h_el.append(el); h_ea.append(ea)
            print(f"  ep {ep+1:3d} | train {tl:.4f}/{ta:.4f} | test {el:.4f}/{ea:.4f}")
            if el < best_f - 1e-9:
                best_f, state_f, no_imp = el, copy.deepcopy(model.state_dict()), 0
            else:
                no_imp += 1
                if no_imp >= a.patience:
                    print(f"  parada temprana en epoca {ep+1}"); break
                    
        model.load_state_dict(state_f)
        bi = int(np.argmin(h_el))
        best_ep.append(bi + 1); best_te_loss.append(h_el[bi]); best_te_acc.append(h_ea[bi])
        tr_l.append(h_tl); te_l.append(h_el); tr_a.append(h_ta); te_a.append(h_ea)
        
        _, _, y, p, pr, pts = evaluate(model, lte, crit, dev, return_preds=True)
        agg_y += y; agg_p += p; agg_pr.append(pr); agg_paths += pts
        
        if best_f < best_global: best_global, best_state = best_f, copy.deepcopy(state_f)
        del model, opt, ltr, lte, ltr_ev
        if dev == "cuda": torch.cuda.empty_cache()

    print("\n" + "=" * 60 + "\nRESUMEN GLOBAL")
    print(f"  media acc = {np.mean(best_te_acc):.4f} +- {np.std(best_te_acc):.4f}")
    
    # Exportar CSV de predicciones
    df_predicciones = pd.DataFrame({"ruta": agg_paths, "real": [names[i] for i in agg_y], "pred": [names[i] for i in agg_p]})
    df_predicciones.to_csv(os.path.join(a.out_dir, "predicciones.csv"), index=False, encoding="utf-8-sig")
    
    cm = confusion_matrix(agg_y, agg_p, labels=list(range(n_cls)))
    plot_confusion(cm, names, os.path.join(a.out_dir, "matriz_confusion.png"))
    plot_curves(tr_l, te_l, "Loss", os.path.join(a.out_dir, "curva_loss.png"))
    plot_curves(tr_a, te_a, "Accuracy", os.path.join(a.out_dir, "curva_accuracy.png"))
    plot_roc(np.array(agg_y), np.concatenate(agg_pr), names, os.path.join(a.out_dir, "roc.png"))
    torch.save(best_state, os.path.join(a.out_dir, "mejor_modelo.pth"))
    
    # Grad-CAM Automático
    print("\nGenerando Grad-CAM para especies evaluadas...")
    gradcam_dir = os.path.join(a.out_dir, "gradcam")
    os.makedirs(gradcam_dir, exist_ok=True)
    best_model = build_model(n_cls, a.model_size).to(dev)
    best_model.load_state_dict(best_state)
    best_model.eval()

    try:
        target_layers = [best_model.body[-1]]
        cam = GradCAM(model=best_model, target_layers=target_layers)
        df_correctas = df_predicciones[df_predicciones["real"] == df_predicciones["pred"]]
        muestras = df_correctas.groupby("real").sample(n=1, random_state=a.seed)
        
        for _, fila in muestras.iterrows():
            ruta = fila["ruta"]
            especie = fila["real"].replace(' ', '_')
            img_pil = Image.open(ruta).convert("RGB")
            img_tensor = tf_eval(img_pil).unsqueeze(0).to(dev)
            img_fondo = np.float32(img_pil.resize((a.image_size, a.image_size))) / 255.0
            
            mapa_gris = cam(input_tensor=img_tensor, targets=None)[0, :]
            visualizacion = show_cam_on_image(img_fondo, mapa_gris, use_rgb=True)
            
            fig, ax = plt.subplots(1, 2, figsize=(10, 5))
            ax[0].imshow(img_pil.resize((a.image_size, a.image_size)))
            ax[0].set_title(f"Original: {especie}")
            ax[0].axis("off")
            ax[1].imshow(visualizacion)
            ax[1].set_title("Grad-CAM")
            ax[1].axis("off")
            
            plt.tight_layout()
            plt.savefig(os.path.join(gradcam_dir, f"gradcam_{especie}.png"), dpi=150)
            plt.close()
        print(f"Grad-CAM finalizado. Mapas guardados en: {gradcam_dir}/")
    except Exception as e:
        print(f"\n[ERROR] No se pudo generar Grad-CAM. Detalles: {e}")

    print(f"\nTodos los archivos guardados exitosamente en: {a.out_dir}/")

if __name__ == "__main__":
    main()