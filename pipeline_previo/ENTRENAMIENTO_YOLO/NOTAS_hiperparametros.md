# Notas de hiperparámetros YOLO26 (fuentes consultadas 2026-11-02)
Fuentes:
- Ultralytics, YOLO26 Training Recipe: https://docs.ultralytics.com/guides/yolo26-training-recipe
- Ultralytics, Fine-tuning guide: https://docs.ultralytics.com/guides/finetuning-guide
- Ultralytics, Tips for best training results: https://docs.ultralytics.com/tutorials/training-tips-best-results/
- Imageomics, butterfly_detection_yolo (800 imágenes, shear 10, scale 0.5, translate 0.1, sin flip horizontal): https://huggingface.co/imageomics/butterfly_detection_yolo
- Butterfly Detection and Classification Based on Integrated YOLO Algorithm (ensamble de YOLO, clases desbalanceadas, aumentos geométricos/contraste): https://arxiv.org/pdf/2001.00361

Decisiones (aplicadas a los 6 detectores de una clase):
- Partir de yolo26s.pt preentrenado; defaults de Ultralytics como base y cambiar solo con motivo (Recipe).
- Dataset pequeño (<1000 positivos por especie): mosaic 0.5 y close_mosaic 10 (Fine-tuning guide); no se halló guía concreta de close_mosaic/patience en las fuentes, se usan valores estándar (patience 20).
- Optimizador explícito AdamW lr0 0.001 (con optimizer=auto Ultralytics ignora lr0), cos_lr, warmup 3; weight_decay 5e-4.
- imgsz 640 inicial (las mariposas ocupan buena parte del cuadro); 1280 solo si el recall es bajo por objetos pequeños.
- Aumentos de color suaves (el color es diagnóstico entre especies): hsv_h 0.01, hsv_s 0.4, hsv_v 0.3. Geométricos: scale 0.5, translate 0.1, degrees 10, shear 0, fliplr 0.5 (mariposa simétrica), flipud 0.
- Negativos: las otras 5 especies con etiqueta vacía para que el detector aprenda a distinguir su especie (no solo "mariposa").
- batch 16, workers 4 (con 8 hubo error 1455), seed 42, deterministic, AMP, guardar last.pt para reanudar.
