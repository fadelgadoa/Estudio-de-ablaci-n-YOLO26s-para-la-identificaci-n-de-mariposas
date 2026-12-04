# Cuadro de estado de la ablación YOLO — 25-nov-2026

Exactitud (%) en natarulis (3448 fotos), 640 px, YOLO26s. Fuente: `resumen_ablacion.csv`.
✓ = hecha con el pipeline de la ablación · P = solo corrida previa (otra partición, no comparable) · **—** = falta.

## 1. Resultados a 640 px (semillas 42 / 43 / 44, media)

| Config | Arq. A | Arq. B |
|---|---|---|
| E1 | P 44,6 / — / — | ✓ 60,0 / 62,3 / 58,0 (60,1) |
| E2 | P 74,1 / — / — | ✓ 76,6 / 76,7 / 77,5 (77,0) |
| E3 (baseline) | P 79,6 / ✓ 73,7 / ✓ 83,1 (78,8) | P 78,7 / ✓ 82,1 / ✓ 79,7 (80,2) |
| AU | ✓ 60,1 / 69,6 / 71,7 (67,1) | ✓ 76,7 / 80,7 / 78,1 (78,5) |
| AL | ✓ 72,2 / 68,0 / 67,9 (69,4) | ✓ 78,4 / 79,4 / 74,1 (77,3) |
| AU_AL | ✓ 75,5 / 71,6 / 74,1 (73,7) | ✓ 83,8 / 80,1 / 76,2 (80,0) |
| A_AL | ✓ 77,3 / 77,4 / 77,5 (77,4) | ✓ 77,2 / 78,7 / 79,8 (78,6) |

Notas: las medias de E3 mezclan una corrida previa (s42) con dos de la ablación. En B, E1 y E2 s42 hay además una corrida previa (49,4 y 82,6) con otra partición.

## 2. Resolución (plan del profe, paso 3)

| Config | Arq. | 384 | 640 | 720 | 1024 |
|---|---|---|---|---|---|
| AU_AL s42 | B | ✓ 78,9 | ✓ 83,8 | ✓ 79,9 | ✓ 75,4 |
| Mejor config de A (por decidir) | A | **—** | ✓ | **—** | **—** |
| Otras configs de B / semillas 43-44 | B | **—** | ✓ | **—** | **—** |

## 3. Qué falta

**Cómputo**
| Pendiente | GPU-h aprox. | Prioridad |
|---|---|---|
| Decidir la mejor config de A (y de B); sin GPU | 0 | 1 |
| A a 384/720/1024 con esa config, una semilla | 23–26 | 2 (plan del profe) |
| B a 384/720/1024 con semillas 43 y 44 (AU_AL) | ≈9 | 3, opcional |
| B·E3·s42 con el pipeline de la ablación (reemplaza la previa) | ≈1,5 | 4, opcional |
| A·E3·s42 con el pipeline de la ablación | 5–7 | 4, opcional |
| A·E1 y A·E2 con la partición de E3, 3 semillas | ≈20 | 5, opcional |
| B·E1/E2 s42 con la partición vieja (test de causa) | ≈1,7 | 6, opcional |

Cumplido ya: AU, AL, AU_AL y A_AL en A y B; baseline E3 con 3 semillas en A y B (la s42 es previa); B completa a 640 px.

**Escritura** (`main_reescrito.tex`)
- Resultados, Discusión y Conclusión (no existen).
- Regenerar `CUADRO_COMPARATIVO_ABLACION.md`, `METODOLOGIA_ABLACION.md` y `analisis/` con las 41 corridas actuales (están al 18-nov).
- Figura de resultados (la Figura 1 de flujo ya existe en TikZ).
- Fechas y licencias de iNaturalist (no hay registro en disco).
- Parámetros de aumentado2 (script y `fondos_nuevos` no están en el equipo).
- Protocolo estadístico (prueba y criterio de «mejor configuración»).
- Marcas «POR CONFIRMAR»: semillas de A, resoluciones de A, financiación.
