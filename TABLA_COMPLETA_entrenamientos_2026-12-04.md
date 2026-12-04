# Tabla completa de entrenamientos — 4-dic-2026

Exactitud (%) en natarulis (3448 fotos), YOLO26s. Fuente: `resumen_ablacion.csv` (solo corridas de la ablación; mismas particiones). Alcance del artículo: 224 y 640 px con semillas 42/43/44 y 384 px con semilla 42, en las dos arquitecturas y las siete composiciones de datos (2 × 7 × 7 = 98 corridas). CSV: `TABLA_COMPLETA_entrenamientos_2026-12-04.csv`.

## 0. Estado

**98 de 98 corridas hechas; no falta ninguna.** Respecto a la tabla del 1-dic se cerraron: A·E1/E2 a 640 px (s42-44), A·E3 y B·E3 s42 a 640 px con el pipeline de la ablación, y las 13 corridas de 384 px. B·AU_AL a 720 y 1024 px (s42: 79,9 y 75,4) existen pero quedan fuera del alcance.

## 224 px (s42 / s43 / s44)

| Dataset | Arq. A | Arq. B |
|---|---|---|
| E1 | 31.6 / 49.3 / 40.5 → media 40.5 ± 8.8 | 47.8 / 50.2 / 48.5 → media 48.8 ± 1.2 |
| E2 | 71.2 / 72.1 / 68.2 → media 70.5 ± 2.1 | 71.9 / 68.9 / 72.2 → media 71.0 ± 1.8 |
| E3 | 76.5 / 74.2 / 77.2 → media 76.0 ± 1.6 | 75.2 / 78.6 / 78.6 → media 77.4 ± 2.0 |
| AU | 65.6 / 59.7 / 57.9 → media 61.0 ± 4.0 | 68.2 / 67.6 / 67.3 → media 67.7 ± 0.5 |
| AL | 68.0 / 65.1 / 70.1 → media 67.8 ± 2.5 | 74.8 / 75.4 / 65.4 → media 71.8 ± 5.6 |
| AU_AL | 70.2 / 70.5 / 75.3 → media 72.0 ± 2.8 | 71.1 / 70.5 / 73.5 → media 71.7 ± 1.6 |
| A_AL | 73.1 / 76.3 / 75.1 → media 74.8 ± 1.6 | 77.5 / 74.0 / 77.9 → media 76.5 ± 2.1 |

## 640 px (s42 / s43 / s44)

| Dataset | Arq. A | Arq. B |
|---|---|---|
| E1 | 57.2 / 58.8 / 58.2 → media 58.1 ± 0.8 | 60.0 / 62.3 / 58.0 → media 60.1 ± 2.2 |
| E2 | 75.9 / 73.2 / 72.8 → media 74.0 ± 1.7 | 76.7 / 76.7 / 77.5 → media 76.9 ± 0.5 |
| E3 | 79.6 / 73.7 / 83.1 → media 78.8 ± 4.8 | 78.7 / 82.1 / 79.7 → media 80.2 ± 1.8 |
| AU | 60.1 / 69.6 / 71.7 → media 67.2 ± 6.2 | 76.7 / 80.7 / 78.1 → media 78.5 ± 2.0 |
| AL | 72.2 / 68.0 / 67.9 → media 69.4 ± 2.4 | 78.5 / 79.4 / 74.1 → media 77.3 ± 2.8 |
| AU_AL | 75.5 / 71.6 / 74.1 → media 73.7 ± 2.0 | 83.8 / 80.1 / 76.2 → media 80.0 ± 3.8 |
| A_AL | 77.3 / 77.4 / 77.5 → media 77.4 ± 0.1 | 77.2 / 78.7 / 79.8 → media 78.6 ± 1.3 |

## 384 px (solo semilla 42)

| Dataset | Arq. A | Arq. B |
|---|---|---|
| E1 | 40.1 | 57.9 |
| E2 | 77.4 | 76.1 |
| E3 | 80.1 | 80.6 |
| AU | 60.0 | 66.6 |
| AL | 70.1 | 75.2 |
| AU_AL | 74.2 | 78.9 |
| A_AL | 79.1 | 79.4 |

## Corridas previas (otra partición, no comparables)

A·E1 s42 640: 44,6 · A·E2: 74,1 · A·E3: 79,6 (idéntica a la de la ablación) · B·E1: 49,4 · B·E2: 82,6 · B·E3: 78,7 (idéntica a la de la ablación).
