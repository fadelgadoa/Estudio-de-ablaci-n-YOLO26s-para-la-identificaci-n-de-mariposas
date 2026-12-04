# Requisitos por programa y orden de ejecución

## 1. Hardware y sistema probado

| Elemento | Valor probado | Mínimo razonable |
|---|---|---|
| SO | Windows 11 Pro (los `.cmd` y rutas son de Windows) | Windows 10/11; en Linux hay que adaptar rutas y los `.cmd` |
| GPU | NVIDIA RTX A2000, 12 GB | NVIDIA con 8 GB para 640 px / batch 16; **1024 px usa batch 8** y necesita ≈12 GB |
| Driver / CUDA | Driver 596.71, ruedas de PyTorch **cu126** (CUDA 12.6) | Driver que soporte CUDA 12.6 |
| Python | **3.13.x** | 3.11-3.13 (no probado fuera de 3.13) |
| Disco | Todo en `D:` (nada en `C:`) | ≈ 60 GB entre datasets, `runs/` y pesos |
| Tiempo | A: ≈ 2-5 GPU-h por configuración y semilla; B: ≈ 0,5-1,5 GPU-h | |

## 2. Instalación del entorno (una sola vez)

```powershell
cd D:\mariposa
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r ABLACION_YOLO\requirements.txt
python -c "import torch;print(torch.cuda.is_available(), torch.version.cuda)"   # debe imprimir True 12.6
```

Cachés y temporales **en D:** (regla del proyecto): usar `pipeline_previo\raiz_D_mariposa\activar_yolo.bat` (copiar a `D:\mariposa`) o definir
`TEMP, TMP, PIP_CACHE_DIR, TORCH_HOME, HF_HOME, U2NET_HOME, YOLO_CONFIG_DIR, PYTHONPYCACHEPREFIX` apuntando a `D:\mariposa\_cache\...`.
Los scripts ya fijan `TEMP/TMP/YOLO_CONFIG_DIR/TORCH_HOME` a `D:\mariposa\_cache`.

Pesos preentrenados: poner `yolo26s.pt` en `D:\mariposa\_cache\yolo26s.pt` (descargable con ultralytics; si se descarga, que sea con `YOLO_CONFIG_DIR` en D:).
Los modelos de rembg van en `D:\mariposa\_cache\u2net\models` (se descargan solos con `U2NET_HOME`). **rembg corre en CPU** (onnxruntime-gpu pide CUDA 13, torch usa 12.6).

## 3. Requisitos por programa

| Programa | Para qué | Librerías clave | GPU |
|---|---|---|---|
| `pipeline_previo/.../autoetiquetar.py` | Cajas con rembg → `cajas_cache.json` | rembg, onnxruntime, scipy, numpy, pillow | No (CPU) |
| `pipeline_previo/.../split_sesadrn.py`, `construir_datasets.py` | Selección de 6 especies, split por individuo, datasets por especie | pandas, scikit-learn, `sesadrn_cv_fusion.py` | No |
| `pipeline_previo/raiz_D_mariposa/aumentacion.py` | Dataset aleatorio (1024×768) | rembg, opencv, pillow, numpy | No |
| `pipeline_previo/.../Detector_6clases/scripts/construir_dataset.py` | Etiquetas y listas del detector B | pandas | No |
| `scripts/ablacion.py` (`listas`, `resumen`) | Listas/yaml y consolidación | stdlib (+ ultralytics solo en `job`) | No |
| `scripts/ablacion.py job / cola` | Entrenar y evaluar | ultralytics 8.4.198, torch 2.14.1+cu126, numpy, scikit-learn, seaborn, matplotlib | **Sí** |
| `.../_orquestador/*.py` | Orquestador y métricas en natarulis | torch, scikit-learn, seaborn, pandas | Sí (inferencia) |
| `scripts/cuadro.py`, `analisis_post.py`, `estadisticas_articulo.py` | Tablas y estadística | pandas, scipy, numpy, matplotlib | No (`analisis_post.py` hace inferencia en validación → GPU) |
| `sesadrn_cv_fusion.py`, `probar_modelo_externo_fusion.py` | Clasificador SESADRN (de él solo se reutiliza la selección de especies y el split) | torch, torchvision, scikit-learn, grad-cam (opcional) | Sí si se entrena el clasificador |

Todos se ejecutan con el Python del `.venv` (`D:\mariposa\.venv\Scripts\python.exe`); las colas usan la opción `-I` (modo aislado) y `cwd=D:\mariposa\_cache`.

## 4. Orden de ejecución

1. **Datos.** Dejar `dataset_A` (y las carpetas `Nymphalidae/`, `Pieridae/` de `natarulis`) en `D:\mariposa`.
2. **Aumentados.** `dataset_aumentado_aleatorio`: `python aumentacion.py` desde `D:\mariposa` (necesita carpeta `fondos_nuevos/` con fondos .jpg/.png; no incluida). `dataset_aumentado2`: el mismo script con otros parámetros de escala y desplazamiento (ver README, sección *Aumentados*).
3. **Cajas y datasets por especie** (en `D:\mariposa\ENTRENAMIENTO_YOLO\_datos_comunes`): `autoetiquetar.py` → `construir_datasets.py` → `generar_scripts.py` → (B) `Detector_6clases\scripts\construir_dataset.py`. Los productos ya incluidos (`cajas_cache.json`, `split_E*.csv`) permiten saltar el autoetiquetado.
4. **Listas de la ablación:** `python ABLACION_YOLO\scripts\ablacion.py listas`.
5. **Entrenar y evaluar:** `ABLACION_YOLO\scripts\lanzar_cola.cmd cola` y siguientes (`cola2`, `cola3`, `cola6`, `cola4`, `cola5`, `cola5b`, `cola7`). Una cola a la vez en la GPU; `esperar_y_correr*.py` encadenan.
6. **Consolidar y analizar:** `ablacion.py resumen` → `cuadro.py` → `analisis_post.py` → `estadisticas_articulo.py`.

Ante un corte (apagón, cierre de sesión) basta volver a lanzar la misma cola: salta lo terminado (`metricas.json`) y reanuda con `last.pt`.

## 5. Problemas frecuentes

- `torch.cuda.is_available()` en `False`: instalaste torch sin `--extra-index-url .../cu126` o el driver es antiguo.
- CUDA out of memory a 1024 px: usar `batch` 8 (como `cola2.csv`) o menos.
- Archivos temporales en `C:`: faltan las variables de entorno de la sección 2.
- `ModuleNotFoundError: sesadrn_cv_fusion`: los archivos de `raiz_D_mariposa/` deben estar en `D:\mariposa`.
- Rutas distintas de `D:\mariposa`: reemplazar el prefijo en todos los `.py`/`.cmd` (`grep -rl "D:\\\\mariposa"`).
