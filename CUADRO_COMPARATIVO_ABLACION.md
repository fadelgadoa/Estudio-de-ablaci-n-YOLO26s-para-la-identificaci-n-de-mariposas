# Cuadro comparativo — ablación YOLO26s (natarulis, 3448 fotos, solo prueba)

Generado de `resumen_ablacion.csv` con `scripts/cuadro.py`. Todo yolo26s.pt (COCO), 100 épocas. Celda = accuracy / F1 macro (media ± desv. si hay varias semillas).

## 1. Matriz de experimentos (imgsz 640)

| Dataset | Descripción | Arq. A: 6 detectores + orquestador | Arq. B: detector único 6 clases |
|---|---|---|---|
| **E1** | dataset_A (referencia previa, split antiguo) | 44.6 % / 0.412 | 49.4 % / 0.497 |
| **E2** | A + aumentado2 (referencia previa, split antiguo) | 74.1 % / 0.730 | 82.6 % / 0.829 |
| **E3** | A + aumentado2 + aleatorio (BASELINE) | 78.8 ± 4.8 % / 0.773 ± 0.051 (n=3) | 80.2 ± 1.8 % / 0.806 ± 0.012 (n=3) |
| **AU** | solo aumentado2 | 60.1 % / 0.586 | 76.7 % / 0.787 |
| **AL** | solo aleatorio | 72.2 % / 0.696 | 78.5 % / 0.777 |
| **AU_AL** | aumentado2 + aleatorio | 75.5 % / 0.759 | 80.0 ± 3.8 % / 0.788 ± 0.048 (n=3) |
| **A_AL** | dataset_A + aleatorio | 77.3 % / 0.768 | 77.2 % / 0.773 |

## 2. Todas las corridas disponibles

| Arq. | Dataset | Semilla | imgsz | Acc % | F1 macro | Top-3 % | Bal. acc % | AUC | Sin detección % | Acc. detectadas % | mAP50 val | Fuente |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | AL | 42 | 640 | 72.2 | 0.696 | 95.1 | 71.1 | 0.903 | 53.6 | 87.6 | 0.8726 | ablacion |
| A | AU | 42 | 640 | 60.1 | 0.586 | 92.3 | 61.1 | 0.856 | 63.0 | 79.4 | 0.9296 | ablacion |
| A | AU_AL | 42 | 640 | 75.5 | 0.759 | 97.0 | 75.4 | 0.926 | 47.2 | 89.3 | 0.8949 | ablacion |
| A | A_AL | 42 | 640 | 77.3 | 0.768 | 95.8 | 77.3 | 0.904 | 56.9 | 93.3 | 0.9352 | ablacion |
| A | E1 | 42 | 640 | 44.6 | 0.412 | 82.5 | 41.7 | 0.712 | 51.4 | 56.2 | 0.9944 | previo |
| A | E2 | 42 | 640 | 74.1 | 0.730 | 95.9 | 70.1 | 0.909 | 29.0 | 78.5 | 0.9731 | previo |
| A | E3 | 42 | 640 | 79.6 | 0.777 | 96.3 | 76.2 | 0.895 | 53.4 | 95.9 | 0.9454 | previo |
| A | E3 | 43 | 640 | 73.7 | 0.721 | 94.7 | 71.6 | 0.872 | 64.1 | 93.9 | 0.9312 | ablacion |
| A | E3 | 44 | 640 | 83.1 | 0.822 | 96.6 | 82.0 | 0.935 | 47.5 | 92.7 | 0.9478 | ablacion |
| B | AL | 42 | 640 | 78.5 | 0.777 | 96.3 | 80.8 | 0.935 | 34.7 | 88.1 | 0.9177 | ablacion |
| B | AU | 42 | 640 | 76.7 | 0.787 | 95.2 | 79.6 | 0.935 | 41.6 | 88.2 | 0.9791 | ablacion |
| B | AU_AL | 42 | 384 | 78.9 | 0.776 | 95.3 | 80.5 | 0.933 | 28.9 | 86.3 | 0.9525 | ablacion |
| B | AU_AL | 42 | 640 | 83.8 | 0.840 | 97.3 | 85.2 | 0.952 | 30.8 | 90.7 | 0.9564 | ablacion |
| B | AU_AL | 42 | 720 | 79.9 | 0.796 | 95.6 | 81.5 | 0.936 | 38.5 | 90.7 | 0.9551 | ablacion |
| B | AU_AL | 42 | 1024 | 75.4 | 0.735 | 95.8 | 78.0 | 0.911 | 45.8 | 88.1 | 0.9617 | ablacion |
| B | AU_AL | 43 | 640 | 80.1 | 0.779 | 95.6 | 81.0 | 0.934 | 32.0 | 88.6 | 0.9578 | ablacion |
| B | AU_AL | 44 | 640 | 76.2 | 0.745 | 94.6 | 80.0 | 0.928 | 36.9 | 86.8 | 0.9584 | ablacion |
| B | A_AL | 42 | 640 | 77.2 | 0.773 | 94.8 | 80.5 | 0.935 | 38.4 | 86.8 | 0.9701 | ablacion |
| B | E1 | 42 | 640 | 49.4 | 0.497 | 89.5 | 53.5 | 0.742 | 3.0 | 50.1 | 0.995 | previo |
| B | E2 | 42 | 640 | 82.6 | 0.829 | 96.8 | 82.8 | 0.937 | 32.4 | 89.4 | 0.992 | previo |
| B | E3 | 42 | 640 | 78.7 | 0.803 | 97.0 | 82.8 | 0.945 | 32.6 | 87.6 | 0.9739 | previo |
| B | E3 | 43 | 640 | 82.1 | 0.820 | 95.8 | 84.0 | 0.944 | 23.9 | 88.9 | 0.9719 | ablacion |
| B | E3 | 44 | 640 | 79.7 | 0.796 | 95.4 | 83.5 | 0.939 | 31.2 | 87.7 | 0.9715 | ablacion |

## 3. Lo que falta

### Dentro de la cola actual (cola.csv)

- (nada: la cola actual terminó)

### Aún NO en la cola (por decidir)

- **Paso 3 del profe:** resoluciones 384 / 720 / 1024 px sobre la mejor configuración de cada arquitectura (1024 puede requerir batch 8 en la RTX A2000 de 12 GB).
- Semillas 43 y 44 para los datasets del Paso 1 (hoy solo semilla 42) — necesarias para decidir si una diferencia supera el ruido (A: ±4.8 pts acc, B: ±1.8 pts).
- E1 y E2 re-entrenados con el split de E3 (hoy las referencias previas usan un split ligeramente distinto).
- Ablaciones del plan inicial no pedidas por el profe: preentrenado vs desde cero, tamaño del modelo (n/s/m), aumentos, negativos, umbral/calibración del orquestador.
