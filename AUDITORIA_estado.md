# Auditoría de estado — ablación YOLO (solo lectura)

Equipo DESKTOP-M5N7OM7, revisado el 21-11-2026 ~18:55 (hora local). No se lanzó, borró ni movió nada. **[V]** = verificado leyendo archivos; **[I]** = inferencia.

## Conclusiones

1. **La cola terminó; no está detenida ni hay nada en curso [V].** No hay procesos de Python ni de entrenamiento y la GPU no tiene ninguna aplicación de cómputo. La última escritura en `logs` y en `runs` es del 19-11-2026 08:10 (B E2 s44), es decir ~59 h de GPU libre. Las 3 colas (`cola.csv` 12 trabajos, `cola2.csv` 5, `cola3.csv` 12) están completas.
2. **27 corridas de ablación completas + 6 previas = 33 filas en `resumen_ablacion.csv` [V].** Cada una tiene `weights/best.pt` y `last.pt`, `results.csv`, `metricas.json`, `metricas_externas.json` y `predicciones.csv` con 3448 filas. Las que paran antes de 100 épocas son early stopping (patience 20), no cortes.
3. **Arquitectura B está completa para el plan (7 datasets × 3 semillas a 640 px, más resoluciones de AU_AL s42). Arquitectura A está incompleta:** solo semilla 42 en AU/AL/AU_AL/A_AL y ninguna resolución distinta de 640.
4. **El Paso 3 (resoluciones) está hecho solo para B·AU_AL·s42.** Falta A y falta repetir con semillas 43/44.
5. **B-E1/B-E2 no reproducen la corrida previa porque las particiones son distintas, no por resume ni hiperparámetros [V].** La ablación filtró E1/E2 de la partición E3; las corridas previas usaron particiones propias por experimento.
6. **La diferencia de 2 imágenes está en Phoebis sennae y en el detector B (3244 vs 3246), no en H. februa [V].** Son 2 fotos aumentadas (aleatorio) de Phoebis descartadas como positivos por caja <2 %.
7. **Documentos desactualizados:** `CUADRO_COMPARATIVO_ABLACION.md`, `METODOLOGIA_ABLACION.md` y `analisis/` son del 18-11 (≤22:42) y dicen que la cola terminó, pero `cola3` siguió corriendo hasta el 19-11 08:10 [I por fechas y contenido].

## (a) Matriz configuración × arquitectura × semilla (640 px salvo indicación)

Acc. en natarulis (3448 fotos). ✓ = hecha y verificada; P = corrida previa (otra partición, ver d); — = no existe.

| Dataset | A s42 | A s43 | A s44 | B s42 | B s43 | B s44 |
|---|---|---|---|---|---|---|
| E1 | P 44,6 | — | — | P 49,4 / ✓ 60,0 | ✓ 62,3 | ✓ 58,0 |
| E2 | P 74,1 | — | — | P 82,6 / ✓ 76,7 | ✓ 76,7 | ✓ 77,5 |
| E3 (baseline) | P 79,6 | ✓ 73,7 | ✓ 83,1 | P 78,7 (reanudada) | ✓ 82,1 | ✓ 79,7 |
| AU | ✓ 60,1 | **falta** | **falta** | ✓ 76,7 | ✓ 80,7 | ✓ 78,1 |
| AL | ✓ 72,2 | **falta** | **falta** | ✓ 78,5 | ✓ 79,4 | ✓ 74,1 |
| AU_AL | ✓ 75,5 | **falta** | **falta** | ✓ 83,8 | ✓ 80,1 | ✓ 76,2 |
| A_AL | ✓ 77,3 | **falta** | **falta** | ✓ 77,2 | ✓ 78,7 | ✓ 79,8 |

Resoluciones (solo B · AU_AL · s42): 384 → 78,9; 640 → 83,8; 720 → 79,9; 1024 (batch 8) → 75,4. **Hechas.** Para A: 384/720/1024 **faltan** (ninguna existe en `runs/A`).

Nota: en las filas E1/E2 de B s42 hay dos corridas: la previa (P) y la de ablación (✓). B-E3 s42 es solo la previa; no hay B-E3 s42 con el pipeline de ablación.

## (b) Procesos y GPU [V]

- `Get-Process`/`CimInstance`/`tasklist`: sin python ni yolo. `nvidia-smi`: RTX A2000 12 GB, 762 MiB usados, 30 % de uso (procesos del escritorio, no de entrenamiento).
- Cola 3 terminó con `=== FIN B E2 s44 r640 3921s` (19-11 ~08:10). Cola 2 terminó el 17-11 18:29; cola 1 el 17-11 11:56.

## (c) Corridas incompletas, interrumpidas o reanudadas

- **Interrumpida y reanudada [V]:** A·E3·s44, detector *H. februa*: `args.yaml` con `resume: ...last.pt`; `cola_1.log` termina en `JOB fallo rc 1` el 16-11 ~13:30 (en época ~90, sin traceback: el proceso se cortó) y `cola.log` muestra `Resuming ... from epoch 91 to 100`. Su `segundos_ultimo_tramo` (603 s) subestima el tiempo real.
- **Reanudada en las previas [V]:** B-E3 s42 previa (`resume: ...E3\weights\last.pt`; DIARIO: "reanudado en época 84 tras cierre de sesión"). No se encontró otro `resume` en las previas ni en las otras 26 corridas de ablación.
- **Sin corridas incompletas:** las 27 corridas (todos los detectores de A y el de B) tienen pesos y métricas. Ninguna tiene épocas duplicadas en `results.csv`.
- Efecto lateral fuera de la carpeta: `ENTRENAMIENTO_YOLO\Detector_6clases\dataset\labels.cache` fue reescrito el 19-11 07:04 (caché de Ultralytics durante la ablación; no cambia las listas).

## (d) B-E1 / B-E2 con semilla 42 no reproducen la previa

Verificado [V]:
- **Listas distintas.** B-E1: previa 1076/274, ablación 1082/268; solo coinciden 40 de las 274 imágenes de val; 228 imágenes de train previas pasan a val y 234 de val pasan a train. B-E2: 2152/548 vs 2164/536 (468 de 548 de val cambian). **B-E3: listas idénticas (mismo orden).**
- **Causa:** `ablacion.py` crea E1/E2 filtrando las listas E3 por prefijo de base; las previas se generaron con `split_experimento(e)` (StratifiedGroupKFold por individuo, seed 42, por experimento: `split_E1/E2/E3.csv`). DIARIO 02-11: "E2 = 2152/548, E1 = 1076/274, E3 = 3246/804".
- **Hiperparámetros:** `args.yaml` previo vs ablación son idénticos salvo `save_period` (10 vs −1) y `exist_ok`. Misma semilla 42, `deterministic: true`, mismo `yolo26s.pt`, batch 16, 100 épocas, `resume: false` en ambas E1/E2.
- **Evaluación:** `evaluar_detector6.py` (previa) y `evaluar()` (ablación) usan el mismo código de puntuación (conf 0,001, half, mayor confianza por clase).
- **Dispersión con partición fija:** B-E1 ablación 60,0/62,3/58,0 (media 60,1); B-E2 76,7/76,7/77,5. La previa (49,4 y 82,6) queda fuera de ambos rangos.

Inferido [I]: la partición explica la diferencia (≈60 vs 49,4 en E1; ≈77 vs 82,6 en E2). No se puede separar del azar de semilla con los datos actuales; para confirmarlo habría que reentrenar B-E1/E2 con la partición vieja (≈1,7 GPU-h) o aceptar que E1/E2 previas no son comparables.

## (e) Diferencia de 2 imágenes

- **No es H. februa.** *H. februa*, feronia, Dione, Danaus y Pyrisitia tienen E3 3246/804, AL 1082 y AU_AL/A_AL 2164. **Phoebis sennae y el detector B tienen 3244, AL 1080 y AU_AL/A_AL 2162** [V, `resumen_listas.csv` y comparación de listas].
- Las 2 imágenes son `dataset_aumentado_aleatorio__...Phoebis_sennae_marcellina_V_N_109a_aug.jpg` y `..._V_L_130_aug.jpg`.
- Motivo [V, DIARIO y `meta_E3.csv`]: cajas <2 % del área marcadas «sospechosa»; «positivos descartados». En los otros 5 detectores esas fotos siguen como negativos (existen en las listas) y en Phoebis/B no. Mismo conjunto en la previa y en la ablación.

## (f) Scripts y documentos

Existen [V]: `scripts/ablacion.py`, `analisis_post.py`, `cuadro.py`, `esperar_y_correr.py`; `cola*.csv`; `resumen_ablacion.csv`; `CUADRO_COMPARATIVO_ABLACION.md`; `METODOLOGIA_ABLACION.md`; `analisis/` (umbral, bootstrap, calibración); artículos `.tex` (21-11); `D:\mariposa\RESUMEN_ablacion_plan_y_estado.md`, `RESUMEN_para_articulo_IA.md`, `RESUMEN_script_aumentacion.md`; `D:\mariposa\aumentacion.py`.

Faltan o están incompletos:
- **Script de aumentado2:** no está en disco. `aumentacion.py` (16-11 20:16) es solo el modo *aleatorio* (carpeta de salida `dataset_aumentado_aleatorio`), posterior a la generación de ambos datasets; sin `random.seed`. La carpeta `fondos_nuevos` tampoco existe.
- **Registro de descarga de natarulis:** no hay manifiesto/CSV/log; `natarulis/` tiene 3448 archivos de imagen y ningún otro tipo de archivo, solo en `Nymphalidae` y `Pieridae`.
- **Licencias:** ninguna búsqueda por nombre (`licen*`, `descarga*`, `download*`, `inaturalist*`) en `D:\mariposa` (profundidad 3, sin `.venv`/`_cache`) encontró algo. No abrí los zips ni busqué más profundo.
- **Documento del plan del profe:** no existe como archivo; el plan solo está reconstruido en `METODOLOGIA_ABLACION.md` §3. En `RESUMEN_ablacion_plan_y_estado.md` aparece 736 px; la cola usó 720.
- **Documentos desactualizados:** ver conclusión 7.

## (g) Qué falta, por prioridad, con GPU-h

Tiempos medidos [V, líneas `=== FIN` de los logs, incluyen ~2 min de evaluación]: B: E1 0,63 h, E2 1,05 h, AU 0,53 h, AL 0,55 h, AU_AL 1,06 h, A_AL 1,04 h, E3 1,5 h. A: AU 1,95 h, AL 2,66 h, AU_AL 4,5 h, A_AL 5,4 h, E3 4,8 h (con resume) a 7,4 h. Factores de resolución medidos en B·AU_AL (tiempo / 640): 384 ×0,47; 720 ×1,32; 1024 (batch 8) ×2,48.

| Prio | Qué | GPU-h [estimación] |
|---|---|---|
| 1 | Definir la «mejor configuración» de A y de B (con 3 semillas, AU_AL no supera a E3 en B; en A el mejor nuevo es A_AL 77,3 frente a E3 78,8 ± 4,8). Sin GPU | 0 |
| 2 | **Paso 3 en A:** 384/720/1024 sobre la mejor config de A (una semilla). Con A_AL: 5,4 h × 4,27 ≈ 23 h; con E3: ≈ 26 h | ≈ 23–26 |
| 3 | **Semillas 43 y 44 de AU, AL, AU_AL, A_AL en A** (hoy 1 semilla; el ruido de A es ±4,8 pts): 14,5 h por semilla | ≈ 29 |
| 4 | Paso 3 en B con semillas 43/44 (AU_AL: 1,06 h × 4,27 × 2) y/o B-E3 s42 en 384/720/1024 (≈ 6,4 h) | ≈ 9 (+6,4) |
| 5 | Cerrar E1/E2: A y B con la partición de E3, 3 semillas (A: 6,5 h por semilla, B: 1,7 h por semilla; B s43/s44 ya están) | ≈ 20 (A) + 0 (B ya hecho) |
| 6 | Test de causa de (d): B-E1/E2 s42 con partición antigua | ≈ 1,7 |
| 7 | Sin GPU: regenerar `CUADRO_COMPARATIVO`, `analisis_post.py` y `METODOLOGIA` con las 27 corridas; documentar aumentado2, natarulis y licencias | 0 |

Cierre estricto del plan del profe (2 y 4): ≈ 23–26 h (A) + ≈ 9 h (B). Con A a 3 semillas (3): ≈ 61–64 h. Todo lo anterior más E1/E2 (5): ≈ 80–85 h. Son estimaciones por proporción de los tiempos medidos; el early stopping suele bajarlas.
