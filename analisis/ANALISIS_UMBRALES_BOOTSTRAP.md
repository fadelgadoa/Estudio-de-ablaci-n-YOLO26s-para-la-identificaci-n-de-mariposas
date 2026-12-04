# Bloque 1 — Análisis posterior sin entrenar (umbral, bootstrap, calibración)

Todo calculado sobre las 23 corridas ya hechas (natarulis, 3448 fotos, 5 especies presentes). Sin reentrenar: se usaron las confianzas guardadas (`confianzas.npy`) y, para la calibración, inferencia en la **validación de laboratorio** (nunca natarulis). Script: `scripts/analisis_post.py`. Datos: `analisis/umbrales_cobertura.csv`, `bootstrap_ic.csv`, `calibracion.csv`, figura `riesgo_cobertura.png`.

## 1. Umbral de detección (cobertura vs. exactitud)
La accuracy global usa siempre la especie de mayor confianza; el umbral solo decide cuántas fotos se «responden». Cobertura = % de fotos con confianza máxima ≥ umbral; Acc.det. = accuracy en esas fotos.

| Corrida | Umbral | Cobertura % | Acc. det. % | Acc. estricta % (sin detección = error) |
|---|---|---|---|---|
| A · E3 (s42) | 0.05 | 69.5 | 91.1 | 63.3 |
| | 0.10 | 60.4 | 93.2 | 56.3 |
| | **0.25** | 46.6 | 95.9 | 44.7 |
| | 0.50 | 31.1 | 97.4 | 30.3 |
| B · E3 (s42) | 0.05 | 86.0 | 82.6 | 71.1 |
| | 0.10 | 80.5 | 84.1 | 67.7 |
| | **0.25** | 67.4 | 87.6 | 59.0 |
| | 0.50 | 49.7 | 91.1 | 45.2 |
| B · AU+AL (s42) | 0.05 | 88.4 | 87.0 | 76.9 |
| | 0.10 | 82.7 | 88.0 | 72.8 |
| | **0.25** | 69.2 | 90.7 | 62.8 |
| | 0.50 | 51.8 | 93.3 | 48.3 |

**Lectura:** el umbral de 0.25 es muy conservador para fotos naturales: bajarlo a 0.10 recupera ~13 puntos de cobertura (B) con ~3 puntos menos de exactitud en las respondidas. B ofrece más cobertura que A a cualquier umbral, y AU+AL sube la exactitud respecto a E3 manteniendo la cobertura (ver `riesgo_cobertura.png`).

## 2. Intervalos de confianza bootstrap (1000 remuestreos de fotos) y comparación pareada contra E3 s42
IC95 % de la accuracy de cada corrida: ≈ ±1.4 puntos (p. ej. B·E3 s42: 78.7 % [77.3, 80.0]). Diferencia pareada contra E3 s42 de la misma arquitectura (extracto):

| Corrida | Acc | Dif. vs E3 s42 [IC95 %] | ¿Distinta? |
|---|---|---|---|
| B · AU (s42) | 76.7 % | −2.0 [−3.5, −0.5] | sí (peor) |
| B · AL (s42) | 78.5 % | −0.3 [−1.7, +1.2] | no |
| B · A+AL (s42) | 77.2 % | −1.5 [−2.8, +0.1] | no |
| B · AU+AL (s42) | 83.8 % | +5.1 [+3.7, +6.6] | sí (mejor) |
| B · AU+AL (s43) | 80.1 % | +1.4 [−0.1, +3.0] | no |
| B · AU+AL (s44) | 76.2 % | −2.6 [−4.0, −1.1] | sí (peor) |
| B · E3 (s43) / (s44) | 82.1 / 79.7 % | +3.4 / +1.0 | s43 sí, s44 no |
| A · AU (s42) | 60.1 % | −19.5 [−21.4, −17.7] | sí (mucho peor) |
| A · AL (s42) | 72.2 % | −7.5 [−9.1, −5.9] | sí (peor) |
| A · AU+AL (s42) | 75.5 % | −4.1 [−6.0, −2.5] | sí (peor) |
| A · A+AL (s42) | 77.3 % | −2.4 [−3.7, −1.0] | sí (peor) |
| A · E3 (s43) / (s44) | 73.7 / 83.1 % | −5.9 / +3.5 | ambas «distintas» de s42 |

**Advertencia importante:** el bootstrap solo mide la incertidumbre por *fotos* de una corrida, no la variabilidad por *semilla de entrenamiento*, que es mayor. La prueba: E3 con distinta semilla difiere de E3 s42 en ±3 a ±6 puntos de forma «significativa» según el bootstrap. Por eso la comparación entre configuraciones debe hacerse con medias de semillas (ya hecho: A ±4.8, B ±1.8 con E3, ±3.8 con AU+AL), y el bootstrap sirve para el ancho de incertidumbre dentro de una misma corrida.

**Qué se puede afirmar con respaldo:**
- Una sola base (AU o AL) empeora, sobre todo en A (confirmado por bootstrap y consistente en 2 arquitecturas).
- En B, AU+AL tiene una semilla muy buena (+5.1) y dos regulares (+1.4 y −2.6): la media 80.0 ± 3.8 no se distingue de E3 (80.2 ± 1.8).
- En B, 384/720/1024 px: 384 y 720 no difieren de 640-s42 en términos de ruido de semilla; 1024 es peor (−3.3 contra E3, −8.4 contra AU+AL 640 s42).

## 3. Calibración de confianzas (Platt por detector, ajustada solo con validación de laboratorio)
Accuracy en natarulis, sin calibrar → calibrada:

| Arq. | Cambio por corrida (puntos de acc) | Promedio |
|---|---|---|
| A (7 corridas) | −8.9 a +2.3 (E3 s43: −8.9; E3 s42: −4.0; AL +1.3; AU+AL +2.3; AU +1.8; A+AL −1.6; E3 s44 −1.1) | ≈ −1.5 pts |
| B (12 corridas) | −1.8 a +1.9 (AU +1.9; A+AL +1.9; E3 s42 +1.7; AL −1.8; ...) | ≈ +0.3 pts |

**Lectura:** calibrar con validación de laboratorio **no mejora de forma consistente** en natarulis (en A empeora en promedio; en B queda en ruido). Las confianzas de laboratorio no se transfieren a fotos naturales: el problema es la brecha de dominio, no la escala de las confianzas.

## 4. Punto 5 (otra base natural independiente)
No se pudo hacer: en este PC solo existe `D:\mariposa\natarulis`; no hay `natarulis_nuevo` ni otra base natural. Si se dispone de ella, el análisis se repite solo con inferencia (~10 min por configuración).

## 5. Conclusiones del bloque 1
1. Bajar el umbral de 0.25 a 0.10 aumenta la cobertura ~13 puntos con ~3 puntos menos de exactitud: el 24–64 % «sin detección» es en gran parte un efecto del umbral conservador, no solo del modelo.
2. El bootstrap por fotos da IC ≈ ±1.4 puntos, pero la variabilidad por semilla (±2 a ±5) es mayor: las comparaciones entre configuraciones deben apoyarse en semillas, no en el IC de una corrida.
3. La calibración con validación de laboratorio no ayuda en natarulis.
4. Con lo anterior, sigue pendiente el bloque 2 (semillas 43/44 de AU, AL, A+AL, E1/E2 con el nuevo split y resolución con más semillas) para conclusiones sobre datasets y resolución.
