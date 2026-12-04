# DIARIO ENTRENAMIENTO_YOLO
Todo dentro de D:\mariposa\ENTRENAMIENTO_YOLO. Entorno: D:\mariposa\.venv (activar_yolo.bat). Cachés en D:\mariposa\_cache. Nada en C:.

## 2026-11-02 20:20 FASE 1
- Leídos sesadrn_cv_fusion.py (clase_desde_ruta, id_individuo, cargar_datasets_multiples) y sesadrn_entrenamiento_unico_fusion_resume.py (selección top_n, split por individuo).
- Selección SESADRN: especies con >=14 individuos, orden por (individuos, imágenes), top 6: Phoebis sennae, Hamadryas februa, Hamadryas feronia, Dione vanillae, Danaus gilippus, Pyrisitia leuce.
- Split por individuo: StratifiedGroupKFold(n=5, shuffle, seed 42), primer pliegue = val. Copiado en _datos_comunes/split_sesadrn.py.
- Reproducción: E2 (A+aumentado2) = 2152 train / 548 val (coincide con la referencia). E1 = 1076/274. E3 = 3246/804.
- Estructura creada: una carpeta por especie (dataset, scripts, weights, resultados) + _datos_comunes + _orquestador.
- natarulis = SOLO prueba. No se usa natarulis_nuevo ni resultados_top6_384_tres_bases.

## 2026-11-02 FASE 2 (auto-etiquetado)
- rembg modelo isnet-general-use en CPU (imagen reducida a 1024 px, umbral alfa 128, mayor componente conexo, caja mínima + margen 3 %). 4050 imágenes en 34 min (0,5 s/img). Caché: _datos_comunes/cajas_cache.json.
- Método alterno (color de fondo) usado en 145 (dataset_A), 3 (aumentado2), 41 (aleatorio). 0 imágenes sin máscara.
- Cajas con >95 % del área: 123 en dataset_A, 0 en las demás. Revisadas visualmente: son mariposas de perfil que llenan el cuadro (cajas correctas), se conservan. Cajas <2 %: 2 (dataset_aumentado_aleatorio, Phoebis sennae), mal etiquetadas: positivos descartados.
- Hojas de contacto (100 imágenes por base, seed 42): _datos_comunes/verificacion_cajas/. Estadísticas en estadisticas_cajas.csv.
- Datasets por especie: hardlinks en D: (sin copiar bytes) en <Especie>/dataset/images + labels; positivos = su especie (clase 0), negativos = otras 5 con .txt vacío. Proporción positivos ~ 1:2.5 a 1:12 según especie (ver _datos_comunes/resumen_datasets.csv).

## 2026-11-02 FASE 3
- Notas con fuentes: NOTAS_hiperparametros.md. Config base en <Especie>/scripts/entrenar.py (yolo26s, imgsz 640, AdamW lr0 0.001, mosaic 0.5, close_mosaic 10, patience 20, batch 16, workers 4, seed 42, AMP, GPU).
- Pre-verificación (preverificar.py por especie): imágenes legibles, etiqueta por imagen, formato válido, sin duplicados ni individuos cruzados entre train y val. 6 especies x E1/E3: 0 errores.

## 2026-11-02 FASE 4/5 - E1
- E1 entrenado con 6 detectores (intento 1, sin reajustes: curvas sin sobreajuste, mAP50 >= 0.993). GPU llegó a 91 C con throttling térmico normal, sin fallos.
- orquestador.py + evaluar_orquestador.py escritos (GPU, half). Evaluación E1 en natarulis: acc 44.6 %, F1 0.412, top-3 82.5 % (ver REGISTRO_pruebas_YOLO.md).

## 2026-11-03 E2
- E2 entrenado con 6 detectores (1 intento cada uno, sin reajustes). Evaluación del orquestador E2 en natarulis hecha durante la consulta de Fabian (solo inferencia): acc 74.1 %, F1 0.730, top-3 95.9 % (ver REGISTRO_pruebas_YOLO.md). Supera la referencia SESADRN.
- QC pendiente: Hamadryas februa (mAP50 0.948, paró en época 30) y Pyrisitia leuce (0.939) en E2.
- Se lanza E3 (dataset_A + aumentado2 + aleatorio, 3246/804), 1 intento por especie, mismas reglas.

## 2026-11-04 E3
- E3 entrenado (6 detectores, 1 intento, rc=0, sin fallos; GPU ~89-91 C). Orquestador E3 en natarulis: acc 79.6 %, F1 0.777, top-3 96.3 % (mejor que E2 y que SESADRN). Pyrisitia leuce E3 mAP50 0.851 es la más floja de validación; sin reajuste.

## 2026-11-12 Detector único de 6 clases
- Entrenados E1/E2/E3 (Detector_6clases), evaluados en natarulis; ver REGISTRO_pruebas_YOLO.md y resultados/cuadro_comparativo_pruebas.md. E3 reanudado en época 84 tras cierre de sesión.
