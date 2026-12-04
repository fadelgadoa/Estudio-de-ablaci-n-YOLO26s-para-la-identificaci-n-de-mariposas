# Tabla completa de entrenamientos — 1-dic-2026

Exactitud (%) en natarulis (3448 fotos), YOLO26s. Fuente: `resumen_ablacion.csv` (solo corridas `ablacion`), cruzada con las carpetas de `runs\A` y `runs\B`, las `cola*.csv` y los `logs`. **P** = corrida previa (otra partición, no comparable). Versión CSV completa: `TABLA_COMPLETA_entrenamientos_2026-12-01.csv`.

## 0. Resumen de faltantes (17 de 96 combinaciones)

Verificado: las 79 corridas "hecho" existen en `runs\` y en el CSV; todo lo que figura en `cola`, `cola2`, `cola3`, `cola4`, `cola5` y `cola5b` tiene resultado. **No queda nada en cola**: lo que falta no está lanzado.

| # | Falta | Cantidad | Bloque del plan | GPU-h aprox. (auditoría 21-nov) |
|---|---|---|---|---|
| 1 | Arq. A a 384/720/1024 px (con la mejor config de A, una semilla; hay que decidirla primero) | 3 | 3 Resolución (paso del profe) | 23–26 |
| 2 | Arq. B · AU_AL a 384/720/1024, semillas 43 y 44 | 6 | 3 Resolución | ≈ 9 |
| 3 | A · E3 s42 a 640 con el pipeline de la ablación (hoy solo previa 79,6) | 1 | 2 Baseline E3 | 5–7 |
| 4 | B · E3 s42 a 640 con el pipeline de la ablación (hoy solo previa 78,7) | 1 | 2 Baseline E3 | ≈ 1,5 |
| 5 | A · E1 y E2 a 640, semillas 42/43/44 (s42 solo previa) | 6 | Referencia (opcional) | ≈ 20 |

Lo que **no** falta: AU, AL, AU_AL y A_AL en A y B, 3 semillas, a 640 y a 224 px; B completa (E1–A_AL) a 640 y 224; E3 a 224 en A y B con 3 semillas; B·AU_AL s42 a 384/720/1024.

Notas: (a) los puntos 3 y 4 solo cambian la semilla 42 de E3, por lo que la media de E3 a 640 hoy mezcla una corrida previa con dos de la ablación. (b) 224 px es un extra que no está en el plan del profe (plan: 384/640/720/1024). (c) Las GPU-h son las estimaciones de `AUDITORIA_estado.md`, no mediciones nuevas. (d) No pude comprobar desde aquí si hay un proceso entrenando ahora; el último log (`cola5b.log`) se escribió el 1-dic 12:25 UTC y terminó 28/28.

## 1. Bloque 1 — Configuraciones (AU, AL, AU_AL, A_AL) × arquitectura × semilla

### 640 px (s42 / s43 / s44)
| Dataset | Arq. A (s42 / s43 / s44) | Arq. B (s42 / s43 / s44) |
|---|---|---|
| AU | 60.1 / 69.6 / 71.7 → media 67.1 | 76.7 / 80.7 / 78.1 → media 78.5 |
| AL | 72.2 / 68.0 / 67.9 → media 69.4 | 78.5 / 79.4 / 74.1 → media 77.3 |
| AU_AL | 75.5 / 71.6 / 74.1 → media 73.7 | 83.8 / 80.1 / 76.2 → media 80.0 |
| A_AL | 77.3 / 77.4 / 77.5 → media 77.4 | 77.2 / 78.7 / 79.8 → media 78.6 |

### 224 px (extra; s42 / s43 / s44)
| Dataset | Arq. A (s42 / s43 / s44) | Arq. B (s42 / s43 / s44) |
|---|---|---|
| AU | 65.5 / 59.7 / 57.9 → media 61.0 | 68.2 / 67.5 / 67.3 → media 67.7 |
| AL | 68.0 / 65.1 / 70.1 → media 67.7 | 74.8 / 75.4 / 65.4 → media 71.9 |
| AU_AL | 70.2 / 70.5 / 75.3 → media 72.0 | 71.1 / 70.5 / 73.5 → media 71.7 |
| A_AL | 73.1 / 76.2 / 75.1 → media 74.8 | 77.5 / 74.0 / 77.9 → media 76.5 |

Estado: 48 de 48 hechas (A y B, 4 configs × 3 semillas × 2 resoluciones).

## 2. Bloque 2 — Baseline E3 con 3 semillas

| Arq. | 640 px (s42 / s43 / s44) | 224 px (s42 / s43 / s44) |
|---|---|---|
| A | **falta** (P 79.6) / 73.7 / 83.1 | 76.5 / 74.2 / 77.1 → media 75.9 |
| B | **falta** (P 78.7) / 82.1 / 79.7 | 75.1 / 78.6 / 78.6 → media 77.4 |

Estado: faltan A·E3·s42·640 y B·E3·s42·640 con el pipeline de la ablación (existe solo la previa, entre paréntesis).

## 3. Bloque 3 — Resoluciones (plan del profe, paso 3)

| Arq. · config | Semilla | 384 | 640 | 720 | 1024 |
|---|---|---|---|---|---|
| B · AU_AL | 42 | 78,9 | 83,8 | 79,9 | 75,4 |
| B · AU_AL | 43 | **falta** | 80,1 | **falta** | **falta** |
| B · AU_AL | 44 | **falta** | 76,2 | **falta** | **falta** |
| A · mejor config (por decidir) | 42 | **falta** | (ver §1) | **falta** | **falta** |

(224 px de B·AU_AL: 71,1 / 70,5 / 73,5 en s42/43/44.) El 1024 de B se entrenó con batch 8.

## 4. Referencia — E1 y E2 (no son parte de los pasos 1–3 del plan, sirven como contexto)

### 640 px (s42 / s43 / s44)
| Dataset | Arq. A (s42 / s43 / s44) | Arq. B (s42 / s43 / s44) |
|---|---|---|
| E1 | **falta** (P 44.6) / **falta** / **falta** | 60.0 / 62.3 / 58.0 → media 60.1 |
| E2 | **falta** (P 74.1) / **falta** / **falta** | 76.6 / 76.7 / 77.5 → media 76.9 |

### 224 px (s42 / s43 / s44)
| Dataset | Arq. A (s42 / s43 / s44) | Arq. B (s42 / s43 / s44) |
|---|---|---|
| E1 | 31.6 / 49.3 / 40.5 → media 40.5 | 47.8 / 50.1 / 48.5 → media 48.8 |
| E2 | 71.2 / 72.1 / 68.2 → media 70.5 | 71.9 / 68.9 / 72.2 → media 71.0 |

Aclaración: en B·E1 y B·E2 s42 a 640 hay además una corrida previa (49,4 y 82,6) con otra partición; la tabla muestra la de la ablación (60,0 y 76,6). En A, E1/E2 a 640 solo existe la previa s42 (44,6 y 74,1).

## 5. Leyenda del CSV

`estado`: hecho / falta / falta (solo previa). `acc_corrida_previa`: valor de la corrida previa cuando existe. Total 96 filas (84 de la cuadrícula arquitectura × dataset × {640, 224} × semilla, más 12 de resoluciones 384/720/1024).
