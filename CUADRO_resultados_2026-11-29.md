# Cuadro de resultados actualizado — 29-nov-2026

Exactitud (%) en natarulis (3448 fotos), YOLO26s. Fuente: resumen_ablacion.csv (solo corridas de la ablación; 'previo' excluidas). En 224 px solo semilla 42 (cola5 terminada); semillas 43/44 a 224 px (cola5b.csv) no se han lanzado.

## 640 px (s42 / s43 / s44, media)

| Config | Arq. A | Arq. B |
|---|---|---|
| E1 | — / — / — (—) | 60 / 62,3 / 58 (60.1) |
| E2 | — / — / — (—) | 76,6 / 76,7 / 77,5 (76.9) |
| E3 | — / 73,7 / 83,1 (78.4) | — / 82,1 / 79,7 (80.9) |
| AU | 60,1 / 69,6 / 71,7 (67.1) | 76,7 / 80,7 / 78,1 (78.5) |
| AL | 72,2 / 68 / 67,9 (69.4) | 78,4 / 79,4 / 74,1 (77.3) |
| AU_AL | 75,5 / 71,6 / 74,1 (73.7) | 83,8 / 80,1 / 76,2 (80) |
| A_AL | 77,3 / 77,4 / 77,5 (77.4) | 77,2 / 78,7 / 79,8 (78.6) |

## 224 px, semilla 42

| Config | A | B | A (acc. solo detectadas) | B (acc. solo detectadas) |
|---|---|---|---|---|
| E1 | 31.6 | 47.8 | 33 | 50.8 |
| E2 | 71.2 | 71.9 | 91.6 | 81.6 |
| E3 | 76.5 | 75.1 | 90.8 | 82.2 |
| AU | 65.6 | 68.2 | 90.9 | 78.8 |
| AL | 68 | 74.8 | 89.5 | 80.5 |
| AU_AL | 70.2 | 71.1 | 88.2 | 77 |
| A_AL | 73.1 | 77.5 | 87.2 | 84.7 |

## Otras resoluciones (B · AU_AL · s42)

- 224 px: 71.1
- 384 px: 78.9
- 640 px: 83.8
- 720 px: 79.9
- 1024 px: 75.4
