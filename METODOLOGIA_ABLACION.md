# Estudio de ablación YOLO26s — clasificación de mariposas

Proyecto aparte, misma línea del principal (SESADRN). Objetivo: medir **qué componentes de YOLO realmente mejoran** la clasificación de 6 especies de mariposas, entrenando en imágenes de laboratorio y probando en fotos naturales (`natarulis`).

Todo el código y los resultados viven en `D:\mariposa\ABLACION_YOLO` (ningún dato original se copia ni se modifica).

---

## 1. Visión general del flujo

```mermaid
flowchart LR
    subgraph DATOS["Datos de laboratorio (train/val)"]
        A["dataset_A<br/>fotos originales"]
        AU["dataset_aumentado2<br/>fondos sintéticos"]
        AL["dataset_aumentado_aleatorio<br/>aumentos aleatorios"]
    end
    R["Auto-etiquetado de cajas<br/>rembg isnet-general-use<br/>mayor componente + margen 3 %"]
    S["Split por individuo<br/>StratifiedGroupKFold (5, seed 42)<br/>pliegue 1 = val"]
    DATOS --> R --> S
    S --> L["Listas train/val por combinación<br/>E1, E2, E3, AU, AL, AU_AL, A_AL"]
    L --> TA["Arq. A: entrena 6 detectores<br/>(1 clase cada uno)"]
    L --> TB["Arq. B: entrena 1 detector<br/>de 6 clases"]
    P["yolo26s.pt<br/>preentrenado COCO"] --> TA
    P --> TB
    TA --> OA["Orquestador A"]
    TB --> OB["Decisión B"]
    N["natarulis<br/>3448 fotos NATURALES<br/>SOLO PRUEBA"] --> OA
    N --> OB
    OA --> M["Métricas: acc, F1 macro, top-3,<br/>balanced acc, AUC, % sin detección"]
    OB --> M
    M --> CSV["resumen_ablacion.csv"]
```

Reglas de higiene experimental:
- `natarulis` **nunca** se usa para entrenar, validar ni calibrar: solo para la prueba final.
- El split train/val es **por individuo** (ningún individuo aparece en ambos), idéntico para todas las variantes de dataset.
- Todas las corridas parten de `yolo26s.pt` (pesos COCO, 80 clases); no hay entrenamiento desde cero.

---

## 2. Las dos arquitecturas

### Arquitectura A — 6 detectores de 1 clase + orquestador

```mermaid
flowchart TD
    IMG["Foto de entrada"] --> D1["Detector<br/>Phoebis sennae"]
    IMG --> D2["Detector<br/>Hamadryas februa"]
    IMG --> D3["Detector<br/>Hamadryas feronia"]
    IMG --> D4["Detector<br/>Dione vanillae"]
    IMG --> D5["Detector<br/>Danaus gilippus"]
    IMG --> D6["Detector<br/>Pyrisitia leuce"]
    D1 --> C["Mejor confianza de cada detector<br/>(0 si no detecta)"]
    D2 --> C
    D3 --> C
    D4 --> C
    D5 --> C
    D6 --> C
    C --> ARG["Especie = detector de mayor confianza<br/>ranking top-3 por confianza"]
    ARG --> TH{"confianza máx. < 0.25 ?"}
    TH -- sí --> SD["«sin detección»"]
    TH -- no --> OUT["Especie predicha"]
```

- Cada detector se entrena con su especie como clase 0 (`single_cls=True`) y con las **otras 5 especies como negativos** (etiqueta vacía).
- Ventaja: modular. Inconveniente: las confianzas de modelos independientes no son comparables y el ruido entre semillas se acumula (6 modelos).

### Arquitectura B — detector único de 6 clases

```mermaid
flowchart TD
    IMG["Foto de entrada"] --> DET["Un solo detector YOLO26s<br/>6 clases (single_cls=False)"]
    DET --> BOX["Cajas con clase y confianza"]
    BOX --> MAXC["Por cada clase: mayor confianza<br/>entre sus cajas (conf ≥ 0.001)"]
    MAXC --> ARG["Especie = clase de mayor confianza<br/>top-3 por confianza"]
    ARG --> TH{"confianza máx. < 0.25 ?"}
    TH -- sí --> SD["«sin detección»"]
    TH -- no --> OUT["Especie predicha"]
```

- Ambas arquitecturas usan **la misma regla de decisión y el mismo umbral (0.25)**, por lo que sus métricas son directamente comparables.

---

## 3. Diseño del estudio de ablación (plan del profesor)

```mermaid
flowchart TD
    BASE["Baseline: E3 = A + aumentado2 + aleatorio<br/>yolo26s COCO · 640 px · 100 épocas · seed 42"]
    P2["PASO 2 — Ruido<br/>E3 con semillas 42, 43, 44<br/>(2 arquitecturas)"]
    P1["PASO 1 — ¿Qué dataset mejora?<br/>AU · AL · AU+AL · A+AL<br/>(2 arquitecturas)"]
    P3["PASO 3 — Resolución<br/>384 · 720 · 1024 px<br/>sobre la mejor config de cada arquitectura"]
    BASE --> P2 --> P1 --> P3
    P2 -. "umbral de significancia:<br/>media ± desviación entre semillas" .-> P1
    P1 -. "elige la mejor configuración" .-> P3
```

> Orden de ejecución: se hizo el Paso 2 antes del Paso 1 para conocer el ruido y poder decidir si las diferencias entre datasets son reales.

### 3.1 Combinaciones de datos

| Código | Bases usadas en train y val | Imágenes por detector (train / val) |
|---|---|---|
| E1 | dataset_A | 1082 / 268 (referencia previa con split ligeramente distinto) |
| E2 | A + aumentado2 | 2164 / 536 (referencia previa) |
| **E3** | A + aumentado2 + aleatorio | 3246 / 804 (**baseline**) |
| **AU** | solo aumentado2 | 1082 / 268 |
| **AL** | solo aleatorio | 1080–1082 / 268 |
| **AU_AL** | aumentado2 + aleatorio | 2164 / 536 |
| **A_AL** | dataset_A + aleatorio | 2164 / 536 |

Las listas se filtran de las listas E3 existentes por prefijo de base, de modo que **todas las variantes comparten el mismo split por individuo** (mismos individuos en val).

### 3.2 Hiperparámetros fijos en todas las corridas

| Parámetro | Valor |
|---|---|
| Modelo inicial | `yolo26s.pt` (COCO) |
| Épocas / patience | 100 / 20 |
| imgsz / batch | 640 / 16 (Paso 3 varía imgsz) |
| Optimizador | AdamW, lr0 0.001, lrf 0.01, cos_lr, warmup 3, weight_decay 5e-4 |
| Aumentos | mosaic 0.5, close_mosaic 10, hsv (0.01, 0.4, 0.3), degrees 10, translate 0.1, scale 0.5, fliplr 0.5 |
| Otros | AMP, deterministic, workers 4 |
| Variables del estudio | semilla, dataset, imgsz, arquitectura |

### 3.3 Cola de trabajos (12 trabajos, 1 por línea de `cola.csv`)

| # | Arq. | Dataset | Semilla | Paso |
|---|---|---|---|---|
| 1–2 | B | E3 | 43, 44 | 2 |
| 3–4 | A | E3 | 43, 44 | 2 |
| 5–8 | B | AU, AL, AU_AL, A_AL | 42 | 1 |
| 9–12 | A | AU, AL, AU_AL, A_AL | 42 | 1 |

El Paso 3 (resoluciones) se agrega a la cola cuando se conozca la mejor configuración.

---

## 4. Mapa del código

```mermaid
flowchart LR
    subgraph PREVIO["ENTRENAMIENTO_YOLO (trabajo previo)"]
        CA["autoetiquetar.py<br/>cajas con rembg"]
        CD["construir_datasets.py<br/>datasets por especie y split"]
        OR["_orquestador/orquestador.py<br/>puntuar · decidir"]
        EV["_orquestador/evaluar_orquestador.py<br/>métricas en natarulis"]
    end
    subgraph ABL["ABLACION_YOLO"]
        AB["scripts/ablacion.py"]
        Q["cola.csv"]
        RES["resumen_ablacion.csv"]
    end
    CA --> CD --> AB
    Q --> AB
    AB -->|"listas"| LST["datasets/ (listas + yaml)"]
    AB -->|"job: entrenar"| RUN["runs/arq/dataset_sSEMILLA_rIMGSZ/detectores"]
    AB -->|"job: evaluar"| EV
    OR --> EV
    EV --> NAT["runs/.../resultados_natarulis"]
    NAT --> AB
    AB -->|"resumen"| RES
```

| Archivo | Función |
|---|---|
| `scripts/ablacion.py listas` | Crea listas y `.yaml` de cada combinación de datos |
| `scripts/ablacion.py job A\|B DATASET SEMILLA IMGSZ [BATCH]` | Entrena (6 detectores o 1) y evalúa en natarulis |
| `scripts/ablacion.py cola` | Ejecuta `cola.csv` en serie; salta lo hecho y **reanuda** con `last.pt` si hubo interrupción |
| `scripts/ablacion.py resumen` | Consolida todo en `resumen_ablacion.csv` |
| `runs/<A\|B>/<dataset>_s<semilla>_r<imgsz>/` | Pesos, curvas y métricas por corrida |
| `logs/cola.log` | Registro de la ejecución |

Todo el cómputo usa la GPU RTX A2000 12 GB y todas las cachés/temporales están en `D:` (nada en `C:`).

---

## 5. Métricas (evaluación en natarulis, 3448 fotos de 5 especies presentes)

| Métrica | Qué mide |
|---|---|
| Accuracy | % de fotos con la especie correcta (máxima confianza) |
| F1 macro | Promedio de F1 por especie (penaliza clases difíciles) |
| Top-3 | % donde la especie real está entre las 3 de mayor confianza |
| Balanced accuracy | Recall promedio por clase (robusto al desbalance) |
| AUC macro OvR | Calidad del ranking de confianzas |
| % sin detección | Fotos con confianza máxima < 0.25 |
| Acc. en detectadas | Accuracy solo en las fotos que superan el umbral |
| mAP50 val | Calidad del detector en validación de laboratorio |

Referencia externa del proyecto principal (SESADRN top-6, 384 px): acc 64.3 %, F1 macro 0.641, top-3 92.7 %.
*Pyrisitia leuce* no aparece en natarulis: cualquier predicción de esa especie cuenta como error.

---

## 6. Resultados (cola completa, 16–18 nov 2026)

Todas las cifras: natarulis (3448 fotos), yolo26s COCO, 100 épocas. Tabla completa en `CUADRO_COMPARATIVO_ABLACION.md` y `resumen_ablacion.csv`.

### Paso 2 — Ruido entre semillas (E3, 640 px)

| Arquitectura | Acc por semilla (42 / 43 / 44) | Acc media ± desv. | F1 macro media ± desv. | Top-3 media | % sin detección |
|---|---|---|---|---|---|
| A (6 detectores) | 79.6 / 73.7 / 83.1 % | **78.8 ± 4.8 %** | 0.773 ± 0.051 | 95.9 % | 47–64 % |
| B (detector único) | 78.7 / 82.1 / 79.7 % | **80.2 ± 1.8 %** | 0.806 ± 0.012 | 96.1 % | 24–33 % |

### Paso 1 — ¿Qué dataset mejora? (semilla 42, 640 px)

| Dataset | Arq. A acc / F1 | Arq. B acc / F1 |
|---|---|---|
| E3 baseline (media 3 semillas) | 78.8 ± 4.8 % / 0.773 | 80.2 ± 1.8 % / 0.806 |
| AU (solo aumentado2) | 60.1 % / 0.586 | 76.7 % / 0.787 |
| AL (solo aleatorio) | 72.2 % / 0.696 | 78.5 % / 0.777 |
| AU_AL | 75.5 % / 0.759 | 83.8 % / 0.840 (3 semillas: 80.0 ± 3.8 %) |
| A_AL | 77.3 % / 0.768 | 77.2 % / 0.773 |

Verificación en B de la candidata AU_AL (semillas 42 / 43 / 44): acc 83.8 / 80.1 / 76.2 % → **80.0 ± 3.8 %**, F1 0.840 / 0.779 / 0.745 → 0.788 ± 0.049. **No supera a E3** (80.2 ± 1.8 %): el 83.8 % inicial era la semilla favorable.

### Paso 3 — Resolución (B, AU_AL, semilla 42)

| imgsz | Acc | F1 macro | Top-3 | % sin detección | mAP50 val |
|---|---|---|---|---|---|
| 384 | 78.9 % | 0.776 | 95.3 % | 28.9 % | 0.953 |
| **640** (referencia; media 3 semillas 80.0 ± 3.8) | 83.8 % | 0.840 | 97.3 % | 30.8 % | 0.956 |
| 720 | 79.9 % | 0.796 | 95.6 % | 38.5 % | 0.955 |
| 1024 (batch 8) | 75.4 % | 0.735 | 95.8 % | 45.8 % | 0.962 |

### Conclusiones

1. **El ruido entre semillas domina**: A ±4.8 pts de acc, B ±1.8 (E3) y ±3.8 (AU_AL). Diferencias menores a ~4 pts con una sola semilla no son interpretables.
2. **Datasets**: usar una sola base (AU o AL) empeora en ambas arquitecturas; combinar bases (E3, AU_AL, A_AL) rinde parecido (~77–80 %). **No se demostró que ninguna combinación supere a E3**; AU_AL logra lo mismo con menos datos (2164 vs 3246 imágenes de train).
3. **Arquitectura**: A y B tienen media parecida (≈79 vs ≈80 %), pero B es más estable y deja menos fotos sin detección (24–33 % vs 47–64 %).
4. **Resolución**: ni subir a 720/1024 ni bajar a 384 mejora; 1024 es la peor (75.4 %, con más fotos sin detección) y con 1 semilla 640 queda en o por encima del resto. 640 px es una elección razonable.
5. **Pendiente / limitaciones**: Paso 3 con una sola semilla (el 640 de referencia es la mejor semilla de AU_AL, por lo que la comparación favorece a 640); Paso 3 solo en B; E1/E2 previos con split antiguo.

---

## 7. Amenazas a la validez y límites (para discutir con el profesor)

- **Una semilla por dataset** en el Paso 1: la comparación necesita semillas adicionales (en B es barato, ~30 min por corrida) para superar el ruido medido.
- **Mezcla de factores en E1/E2/E3 previos:** las corridas anteriores usaron un split ligeramente distinto; solo E3 es exactamente comparable con las nuevas variantes.
- **Val con imágenes sintéticas:** la validación incluye versiones aumentadas de los individuos de val; la prueba realista es solo `natarulis`.
- **Ausencia de una especie:** *Pyrisitia leuce* no está en natarulis.
- **Confianzas no calibradas** en A (modelos independientes); una calibración con validación (nunca con natarulis) queda como trabajo futuro.
- **Elevado % sin detección** (24–64 %): el umbral 0.25 y la brecha laboratorio → naturaleza explican gran parte del error.
