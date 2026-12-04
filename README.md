# Ablación de YOLO26s para clasificar mariposas

Código para reproducir el estudio de ablación de datos de entrenamiento con **YOLO26s** (preentrenado en COCO) aplicado a seis especies de mariposas
(*Phoebis sennae*, *Hamadryas februa*, *H. feronia*, *Dione vanillae*, *Danaus gilippus*, *Pyrisitia leuce*). 
## Autores

- Fabian Delgado (fadelgadoa@unal.edu.co)
- Alcides Becerra (albecerrao@unal.edu.co)

Se comparan dos arquitecturas:

- **A**: seis detectores de una clase (uno por especie) más un orquestador que responde con la especie de mayor confianza.
- **B**: un único detector de seis clases.

Cada configuración de datos se entrena con tres semillas (42, 43, 44) y varias resoluciones (224, 384, 640, 720 y 1024 px) y se **evalúa solo en `natarulis`**
(3448 fotos de campo de iNaturalist, nunca usadas para entrenar ni validar).

> Guía detallada de requisitos, instalación y orden de ejecución: **[docs/REQUISITOS_Y_ORDEN.md](docs/REQUISITOS_Y_ORDEN.md)**.
> Descripción metodológica completa: [METODOLOGIA_ABLACION.md](METODOLOGIA_ABLACION.md).

## Qué NO está en este repositorio (y por qué)

| Elemento | Motivo | Cómo obtenerlo |
|---|---|---|
| `dataset_A` (fotos de laboratorio, 2479 imágenes) | Pesado; datos propios | Pedir a la autora/autor o ver *Datos* abajo (`<ENLACE_POR_DEFINIR>`) |
| `dataset_aumentado2`, `dataset_aumentado_aleatorio` | Derivados de `dataset_A`; pesados | Se regeneran con `pipeline_previo/raiz_D_mariposa/aumentacion.py` (ver *Aumentados* abajo) |
| `natarulis` (3448 fotos de iNaturalist) | Licencias de cada fotógrafo (no se redistribuyen) | Descargar de iNaturalist (ver *natarulis* abajo) |
| Pesos `.pt`, `runs/`, `logs/`, imágenes, PDFs, zips | Pesados / no publicables | Se generan al entrenar |
| Artículo en LaTeX, póster, referencias | Trabajo en redacción | — |

## Estructura

```
.
├── README.md                    este archivo
├── requirements.txt             versiones exactas de las librerías
├── docs/REQUISITOS_Y_ORDEN.md   requisitos por programa y orden de ejecución
├── cola*.csv                    colas de entrenamiento (un trabajo por fila)
├── scripts/                     código de la ablación
│   ├── ablacion.py              núcleo: listas, entrenar, evaluar, resumen, cola
│   ├── lanzar_cola.cmd          lanza una cola (Windows) con cachés en D:
│   ├── esperar_y_correr*.py     encadenan colas sin solapar la GPU
│   ├── cuadro.py                genera CUADRO_COMPARATIVO_ABLACION.md
│   ├── analisis_post.py         umbrales, bootstrap, calibración (carpeta analisis/)
│   ├── estadisticas_articulo.py pruebas estadísticas (carpeta analisis_articulo/)
│   └── figura_ejemplos.py       figura de ejemplos de las cuatro fuentes
├── pipeline_previo/             código del trabajo previo del que depende la ablación
│   ├── ENTRENAMIENTO_YOLO/      etiquetado con rembg, splits, orquestador, detector de 6 clases
│   └── raiz_D_mariposa/         aumentacion.py, SESADRN (split por individuo), activar_yolo.bat
├── resumen_ablacion.csv         métricas de todas las corridas
├── TABLA_COMPLETA_*.csv/.md     tabla de entrenamientos (estado y exactitud)
├── CUADRO_*.md                  cuadros de resultados por fecha
├── analisis/, analisis_articulo/ salidas de análisis (CSV y md)
└── datasets/resumen_listas.csv  tamaño de cada lista train/val
```

### Disposición de carpetas que el código espera

Las rutas están escritas con `D:\mariposa\...` en los scripts. Para ejecutar en otra ruta, reemplazar ese prefijo (búsqueda y reemplazo; ver la guía).
Los archivos de `pipeline_previo/` son **copias**: en la máquina original viven en `D:\mariposa\ENTRENAMIENTO_YOLO\` y `D:\mariposa\` (misma estructura relativa).

```
D:\mariposa\
├── .venv\                  entorno único (ver requirements.txt)
├── _cache\                 TEMP, TORCH_HOME, YOLO_CONFIG_DIR, yolo26s.pt (pesos COCO), u2net\ ...
├── dataset_A\  dataset_aumentado2\  dataset_aumentado_aleatorio\  natarulis\
├── aumentacion.py  sesadrn_cv_fusion.py  probar_modelo_externo_fusion.py
├── ENTRENAMIENTO_YOLO\     (contenido de pipeline_previo/ENTRENAMIENTO_YOLO)
└── ABLACION_YOLO\          (este repositorio)
```

## Aumentados: aumentado2 y aleatorio

Ambos salen del **mismo script**, `aumentacion.py` (rembg recorta el ejemplar, ajuste de color LAB 15 %, sombra al 25 %, fondo 1024×768, JPEG 95), cambiando solo los parámetros de colocación:

- **aleatorio** (lo que contiene hoy el script): escala 20-70 % del ancho del fondo y posición aleatoria con margen de 10 px.
- **aumentado2**: desplazamiento respecto al centro de ±20 px (x) / ±15 px (y) y escala ±15 % del tamaño del ejemplar (valores del artículo). Para generarlo hay que ajustar esos parámetros en el script; la versión con ellos no se conserva en disco.

El script no fija semilla, por lo que una regeneración no será idéntica píxel a píxel.

## Los conjuntos de datos

| Código | Contenido | Imágenes (E3 base 4050 por especie-detector aprox.) |
|---|---|---|
| E1 | `dataset_A` | fotos de laboratorio |
| E2 | A + aumentado2 | + fondos nuevos, desplazamiento y escala del ejemplar |
| E3 (línea base) | A + aumentado2 + aleatorio | + ejemplar recortado con rembg y pegado en fondo y posición aleatorios |
| AU | solo aumentado2 | |
| AL | solo aleatorio | |
| AU_AL | aumentado2 + aleatorio | |
| A_AL | A + aleatorio | |

Las listas de train/val (`datasets/<A|B>/<detector>/<CODIGO>_{train,val}.txt` + `.yaml`) no se copian: las crea `python scripts/ablacion.py listas`
filtrando las listas E3 por prefijo del nombre de archivo. La partición (por individuo, `StratifiedGroupKFold`, semilla 42) está en
`pipeline_previo/ENTRENAMIENTO_YOLO/_datos_comunes/split_E3.csv`, y las cajas autoetiquetadas en `cajas_cache.json`.

### natarulis (solo validación natural)
3448 fotos de iNaturalist de 5 de las 6 especies (carpetas `Nymphalidae/` y `Pieridae/`). **No se distribuyen.** Para recrearla: descargar observaciones
de grado de investigación de las especies en iNaturalist, conservando licencia y autor de cada foto (no existe un manifiesto de la descarga original;
fecha y filtros exactos: `<COMPLETAR>`). No se usa para entrenar ni para elegir hiperparámetros.

## Cómo lanzar los entrenamientos

Un trabajo = `arquitectura, dataset, semilla, imgsz, batch`. Una **cola** es un CSV con esas columnas:

```csv
arq,dataset,semilla,imgsz,batch
A,AU,43,640,16
```

```powershell
# un trabajo suelto (entrena y evalúa en natarulis)
python scripts\ablacion.py job B AU_AL 42 640 16
# una cola completa (salta lo ya hecho; reanuda con last.pt si se cortó)
scripts\lanzar_cola.cmd cola4
```

| Cola | Qué contiene |
|---|---|
| `cola.csv`, `cola2.csv`, `cola3.csv` | Plan base a 640 px: B completa, E3 con semillas 42-44, AU/AL/AU_AL/A_AL, resoluciones 384/720/1024 de B·AU_AL |
| `cola4.csv` | Arquitectura A, semillas 43 y 44 de AU/AL/AU_AL/A_AL (≈29 GPU-h) |
| `cola5.csv`, `cola5b.csv` | Resolución 224 px (semilla 42; semillas 43-44) |
| `cola6.csv` | Completa E1/E2/E3 en A y B a 640 px con la partición E3 |
| `cola7.csv` | Resolución 384 px, semilla 42 |

Los tiempos van de ≈0,5 GPU-h (B, un dataset) a ≈5 GPU-h (A, un dataset) en una RTX A2000 12 GB.

## Cómo reproducir las tablas

```powershell
python scripts\ablacion.py resumen          # -> resumen_ablacion.csv (todas las corridas)
python scripts\cuadro.py                    # -> CUADRO_COMPARATIVO_ABLACION.md
python scripts\analisis_post.py             # -> analisis\ (umbral, bootstrap, calibración)
python scripts\estadisticas_articulo.py     # -> analisis_articulo\*.csv (comparaciones contra E3)
```

`resumen_ablacion.csv` y las tablas ya calculadas se incluyen en el repositorio, de modo que se pueden revisar sin reentrenar.
Las cifras de exactitud son sobre `natarulis`; el entrenamiento usa `deterministic=True`, aun así pueden variar levemente entre GPU/controladores.

## Limitaciones conocidas (honestidad de la réplica)

- Rutas absolutas `D:\mariposa\...` en los scripts.
- `aumentacion.py` contiene solo los parámetros de *aleatorio* (los de *aumentado2* están en el artículo) y no fija semilla: los datasets aumentados **no** se pueden regenerar idénticos.
- Hay corridas previas (E1/E2 a 640 px) con una partición distinta a la de la ablación; `cuadro.py` las reemplaza por las reentrenadas.
- No hay manifiesto de la descarga de `natarulis` ni de las licencias.
