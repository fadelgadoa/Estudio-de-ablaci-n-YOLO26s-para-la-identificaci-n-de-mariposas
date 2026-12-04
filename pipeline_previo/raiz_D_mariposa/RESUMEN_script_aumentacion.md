# Script de aumentación — hallazgos (solo lectura, 2026-11-16 ~20:20 hora local)

## 1. Qué se encontró y dónde
- **Único script:** `D:\mariposa\aumentacion.py` (5794 B). Fecha de modificación **16/11/2026 8:16:16 p. m.**; fecha de creación en este disco **16/11/2026 8:16:43 p. m.** (o sea, el archivo llegó/se guardó aquí hoy, minutos antes de esta búsqueda). Antes de esa hora **no existía** en `D:\mariposa` (el listado de la raíz de la sesión anterior no lo tenía).
- **No encontrado:** otra versión (`aumentacion*.py`, `*augment*`, `*.bak`, `*.orig`, notebooks, historial) en `D:\mariposa` (excluyendo `.venv` y `_cache`); los únicos `__pycache__` son los de `sesadrn_cv_fusion` / `probar_modelo_externo_fusion` (28/10) y del orquestador, no de este script. No hay carpeta `fondos_nuevos` en `D:\mariposa` ni a nombre `*fondo*` en D:\ (profundidad ≤ 3). No hay en ningún lado el listado ni la cantidad de imágenes de fondo. Los zips `dataset_A.zip` y `dataset_aumentado2.zip` solo contienen 2479 `.jpg` y carpetas (sin scripts). Otros `augmentation.py` en D: (p. ej. `D:\documentos\escritorio\beto_ia\LlamaGen\dataset\augmentation.py`, de 2025) pertenecen a otros proyectos; no los leí.
- **Rutas del script:** entrada `Path("dataset_A")`, fondos `Path("fondos_nuevos")`, **salida `Path("dataset_aumentado_aleatorio")`** (relativas al directorio de ejecución).

## 2. Código vigente (parámetros textuales, con número de línea de `aumentacion.py`)
El script **no tiene modos ni flags** (no usa argparse ni parámetros); es una sola configuración, y su carpeta de salida es la de **aleatorio**.
- **Segmentación (l.58):** `from rembg import remove` y `mariposa_cut = remove(img_mariposa)` — **sin nombre de modelo** (`new_session` no se usa): se usa el modelo por defecto de rembg (el comentario del código dice "modelo de segmentación tipo U²-Net"). La foto se pasa en tamaño original (dataset_A es 4608×3456), convertida a RGBA.
- **Erosión y suavizado del alfa (l.13–28, `limpiar_borde_adaptativo`):** área = píxeles con alfa > 50; `px_erosion = 1 if area_pixeles < 150000 else 2`; `kernel = np.ones((px_erosion, px_erosion), np.uint8)`; `cv2.erode(alpha, kernel, iterations=1)` (con kernel 1×1 la erosión no cambia nada); luego `cv2.GaussianBlur(alpha_erodido, (3, 3), 0.2)`.
- **Ajuste de color LAB (l.30–50):** conversión RGB→LAB (float32); medias de la mariposa y del fondo; solo los canales **a y b**: `mariposa_lab[:, :, 1] += (a_mean_f - a_mean_m) * 0.15` y lo mismo para b (**15 %**); el canal L no se toca. La media de la mariposa se calcula sobre toda la imagen RGB convertida (no sobre los píxeles con alfa), y el alfa original se re-aplica.
- **Fondo de salida (l.54):** `.resize((1024, 768))` (fondo reescalado, sin conservar proporción).
- **Escala (l.62–70):** `factor_escala = random.uniform(0.20, 0.70)`; `nuevo_ancho = int(ancho_fondo * factor_escala)` → **relativa al ancho del fondo** (205–717 px para 1024), alto proporcional; tope: si `nuevo_alto > int(alto_fondo * 0.95)` se reduce ancho y alto para que quepa (alto máx. 729 px). Remuestreo `LANCZOS`.
- **Desenfoque de fondo (l.78):** `ImageFilter.GaussianBlur(radius=0.5)` sobre el fondo.
- **Sombra (l.81–96):** `offset_x = int(nuevo_ancho * 0.02) + 2`; `offset_y = int(nuevo_alto * 0.03) + 3`; `radio_sombra = max(3, int(nuevo_ancho * 0.015))`; máscara = alfa de la mariposa con `GaussianBlur(radius=radio_sombra)` y `point(lambda p: int(p * 0.25))` (**opacidad 25 %**); color `(10, 15, 10, 255)`; se pega en `(pos_x + offset_x, pos_y + offset_y)`.
- **Posición (l.86–88):** `margen = 10`; `pos_x = random.randint(margen, max(margen, ancho_fondo - nuevo_ancho - margen))` y análogo en y → posición uniforme aleatoria en todo el fondo, **margen mínimo 10 px**.
- **Rotación / volteo / brillo / ruido:** **ninguno** en el código.
- **Semilla:** **no hay `random.seed`** (ni numpy seed) → no reproducible exactamente.
- **Versiones por imagen:** 1 por foto (el bucle recorre `rglob("*.jpg")` ∪ `rglob("*.JPG")` de `dataset_A`; `fondo_elegido = random.choice(lista_fondos)`, un fondo al azar por imagen, entre `fondos_nuevos/*.jpg` y `*.png`).
- **Salida (l.128–129):** `destino_dir / f"{ruta_foto.stem}_aug.jpg"`, `img_final.save(ruta_destino, "JPEG", quality=95)`; conserva la estructura de carpetas relativa de `dataset_A`.

## 3. Qué modo está activo y qué parece sobrescrito
- **El script vigente corresponde solo a "aleatorio"** (nombre de carpeta de salida y escala 20–70 % del ancho + posición aleatoria). **No contiene ningún código del modo "aumentado2"** (desplazamiento ±20/±15 px respecto al centro, escala ±15 % del ejemplar): no hay centro, desplazamiento ni escala relativa al ejemplar en este archivo. Esa versión **no está en disco**.
- Fechas (hora local):
  - `dataset_aumentado2`: imágenes con fecha de modificación entre **02/10/2026 7:26 a. m. y 2:01 p. m.** (n = 2479); carpeta creada/modificada 28/10/2026 (copiada); `dataset_aumentado2.zip` (copia) modificado 13/10/2026 10:54.
  - `dataset_aumentado_aleatorio`: imágenes con fecha de modificación entre **26/10/2026 10:22 a. m. y 4:52 p. m.** (n = 2479; la creación de cada archivo es 28/10, por copia); carpeta modificada 28/10/2026 2:40 p. m.
  - `aumentacion.py`: **16/11/2026 8:16 p. m.**, es decir **posterior a la generación de ambos datasets** (6 semanas tras aumentado2, 2 de octubre; 3 semanas tras aleatorio, 26 de octubre). El archivo actual **no puede ser el que corrió en octubre sin cambios** salvo que se haya guardado de nuevo; el script de aumentado2 fue claramente sobrescrito o sustituido (hay 24 días entre una generación y la otra, con una misma ruta de script), pero **no hay evidencia en disco de las versiones intermedias**; esto es una inferencia, no un dato.
- Todas las imágenes de muestra de ambos datasets son **1024×768** (revisado en Amysoria galgala D_L_1b: aumentado2 1024×768, aleatorio 1024×768; el original de dataset_A es 4608×3456). Cada dataset tiene 2479 imágenes `_aug.jpg` (una por foto original).

## 4. Comparación con lo que dice el artículo principal
| Parámetro | Artículo | Código vigente | Resultado |
|---|---|---|---|
| Aleatorio: escala | 20–70 % del ancho del fondo | `random.uniform(0.20, 0.70)` × ancho del fondo (con tope de alto 95 %) | **Coincide** (el tope por alto del 95 % no se menciona en el artículo) |
| Aleatorio: posición | aleatoria, margen mínimo 10 px | `randint(10, …)` en x e y | **Coincide** |
| LAB 15 % | 15 % | 0.15 solo en a y b, sin L | **Coincide** (precisar que es solo a/b y hacia las medias del fondo) |
| Sombra 25 % | 25 % | opacidad 0.25 (máscara desenfocada, offset 2 %/3 % + 2/3 px, color (10,15,10)) | **Coincide** |
| Fondo 1024×768 | 1024×768 | `resize((1024, 768))` | **Coincide** |
| Blur 0.5 | 0.5 | `GaussianBlur(radius=0.5)` sobre el fondo | **Coincide** (el blur es del fondo, no de la mariposa) |
| JPEG 95 | 95 | `quality=95` | **Coincide** |
| Aumentado2: desplazamiento ±20 px (x) / ±15 px (y) respecto al centro | ±20 / ±15 px | **No está en el código** | **No verificable** (script no encontrado) |
| Aumentado2: escala ±15 % del ejemplar | ±15 % del tamaño del ejemplar | **No está en el código** | **No verificable** |
| rembg / modelo / erosión / suavizado | (no indicados) | modelo por defecto (sin nombre), erosión 1 o 2 px según área < 150000, `GaussianBlur((3,3), 0.2)` | Agregar a la metodología |
Discrepancias/omisiones a señalar: (a) ningún modo de aumentado2 en el script; (b) sin semilla (no reproducible); (c) tope de alto 95 %; (d) la erosión de 1×1 es nula; (e) media de color calculada sobre toda la imagen del ejemplar (incluye píxeles transparentes); (f) la lista y número de fondos de `fondos_nuevos` es desconocida, y aumentado2 pudo usar fondos distintos (no verificable); (g) el script actual se guardó el 16/11, después de generar ambos datasets.
