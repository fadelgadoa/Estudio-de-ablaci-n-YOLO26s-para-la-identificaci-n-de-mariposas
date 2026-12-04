# Registro de pruebas YOLO (natarulis = SOLO prueba, 3448 fotos; sin Pyrisitia leuce)
Referencia SESADRN top6 384 px: acc 64.3 %, F1 macro 0.641, top-3 92.7 %.

## E1 - solo dataset_A (6 detectores yolo26s, imgsz 640, 1 intento cada uno)
Validación interna (individuos separados, con negativos), mAP50 / mAP50-95 / P / R:
- Phoebis sennae 0.995 / 0.972 / 0.9996 / 1.00 (100 ep)
- Hamadryas februa 0.995 / 0.953 / 0.998 / 1.00 (100 ep)
- Hamadryas feronia 0.993 / 0.819 / 0.991 / 0.964 (65 ep, early stop)
- Dione vanillae 0.995 / 0.795 / 0.998 / 1.00 (52 ep, early stop)
- Danaus gilippus 0.993 / 0.837 / 1.00 / 0.909 (81 ep, early stop)
- Pyrisitia leuce 0.995 / 0.822 / 0.990 / 1.00 (61 ep, early stop)
Orquestador en natarulis (máxima confianza, sin calibrar): acc 44.6 %, F1 macro 0.412, top-3 82.5 %, balanced acc 41.7 %, AUC macro 0.712.
Recall: Phoebis 0.57, februa 0.28, feronia 0.44, Dione 0.64, Danaus 0.15. 51.4 % de las fotos sin detección (>=0.25 de confianza): acc 56.2 % en las detectadas.
Conclusión: los detectores aprenden bien en laboratorio (validación ~0.99) pero hay brecha de dominio hacia fotos naturales; E2/E3 (con fondos sintéticos) deberían reducirla.
Archivos: _orquestador/resultados_E1/ (predicciones.csv, matriz_confusion, metricas_externas.json, confianzas.npy).

## E2 - dataset_A + dataset_aumentado2 (2152 train / 548 val; 1 intento por especie, sin reajustes)
Validación interna, mAP50 / mAP50-95 / P / R (épocas):
- Phoebis sennae 0.986 / 0.906 / 0.970 / 0.980 (100)
- Hamadryas februa 0.948 / 0.681 / 0.919 / 0.985 (30)
- Hamadryas feronia 0.976 / 0.700 / 0.964 / 0.963 (65)
- Dione vanillae 0.995 / 0.792 / 0.999 / 1.00 (76)
- Danaus gilippus 0.994 / 0.707 / 0.994 / 0.977 (94)
- Pyrisitia leuce 0.939 / 0.724 / 0.925 / 0.911 (68)
Orquestador en natarulis (sin calibrar): acc 74.1 %, F1 macro 0.730, top-3 95.9 %, balanced acc 70.1 %, AUC macro 0.909; 29.0 % de fotos sin detección (1000; acc 78.5 % en las detectadas).
Recall: Phoebis 0.819, februa 0.873, feronia 0.434, Dione 0.586, Danaus 0.794. Confusiones principales: feronia→februa 286, Phoebis→februa 141, Dione→februa 138. Predijo Pyrisitia leuce (ausente en natarulis) en 27 fotos (E1: 222).
Frente a SESADRN top6 384 px (acc 64.3 %, F1 0.641, top-3 92.7 %): +9.8 pts acc, +0.089 F1, +3.2 pts top-3.
Nota: la evaluación de E2 se hizo durante la consulta del 2026-11-03 (solo inferencia). Pendiente de revisión de QC: februa (mAP50 0.948) y Pyrisitia (0.939) no se reajustaron.
Archivos: _orquestador/resultados_E2/, <Especie>/resultados/E2_i1/.

## E3 - dataset_A + dataset_aumentado2 + dataset_aumentado_aleatorio (3246 train / 804 val; 1 intento por especie, sin reajustes)
Validación interna, mAP50 / mAP50-95 / P / R (épocas):
- Phoebis sennae 0.946 / 0.841 / 0.954 / 0.913 (100)
- Hamadryas februa 0.976 / 0.857 / 0.954 / 0.965 (100)
- Hamadryas feronia 0.978 / 0.810 / 0.979 / 0.979 (100)
- Dione vanillae 0.974 / 0.831 / 0.971 / 0.972 (93)
- Danaus gilippus 0.947 / 0.829 / 0.966 / 0.956 (95)
- Pyrisitia leuce 0.851 / 0.580 / 0.908 / 0.867 (81)  <- la más floja; sin reajuste (1 intento por orden)
Orquestador en natarulis (sin calibrar): acc 79.6 %, F1 macro 0.777, top-3 96.3 %, balanced acc 76.2 %, AUC macro 0.895; 53.4 % de fotos con confianza máxima <0.25 (1841; acc 95.9 % en las que superan el umbral).
Recall: Phoebis 0.892, februa 0.881, feronia 0.428, Dione 0.775, Danaus 0.832. Confusiones: feronia→februa 208, feronia→Phoebis 70, Dione→februa 65. Pyrisitia leuce (ausente) predicha en 29 fotos.
Frente a SESADRN (64.3 / 0.641 / 92.7): +15.3 pts acc, +0.136 F1, +3.6 pts top-3. Frente a E2: +5.5 pts acc, +0.048 F1, +0.4 pts top-3, AUC -0.014.
Archivos: _orquestador/resultados_E3/, <Especie>/resultados/E3_i1/.

## Detector único de 6 clases (12 nov 2026) - E1/E2/E3, 1 intento cada uno, semilla 42
Carpeta: Detector_6clases/ (dataset hardlinks, scripts/, resultados/E1-E3, resultados_natarulis_E*/, weights/, logs/). Mismos hiperparámetros que los 6 detectores salvo single_cls=False; cajas rembg de cajas_cache.json; sin negativos vacíos (cada foto lleva solo la caja de su especie). Checkpoints last.pt y epoch cada 10. E3 se interrumpió en la época 84 (cierre de sesión) y se reanudó con resume desde last.pt.
Validación interna (mAP50 / mAP50-95): E1 0.995 / 0.976; E2 0.992 / 0.907; E3 0.974 / 0.882.
Natarulis (3448 fotos), ganador por mayor confianza de clase:
- E1: acc 49.4 %, F1 0.497, top-3 89.5 %, bal. acc 0.535, AUC 0.742, sin detección 3.0 %, recall feronia 0.77 (februa 0.26)
- E2: acc 82.6 %, F1 0.829, top-3 96.8 %, bal. acc 0.828, AUC 0.937, sin detección 32.4 %, recall feronia 0.766
- E3: acc 78.7 %, F1 0.803, top-3 97.0 %, bal. acc 0.828, AUC 0.945, sin detección 32.6 %, recall feronia 0.755
Frente a los 6 detectores: mejora en F1, top-3 y recall de feronia en las tres pruebas; en accuracy mejora E1 (+4.8) y E2 (+8.5) y empata/baja ligeramente en E3 (-0.9). Costo: baja el recall de februa (feronia<->februa se reparte).
