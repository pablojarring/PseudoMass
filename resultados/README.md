# Resultados que sostienen el documento

Copia pequeña (4,5 MB) de las salidas de los experimentos que cita el documento final. La genera
`scripts/documento/reunir_resultados.py` y la lee `scripts/documento/verificar_documento.py`, que recalcula las tablas sin imágenes,
pesos ni GPU.

| Qué | Dónde |
|---|---|
| Evaluación final por masa y por imagen, validación y prueba, en las cuatro bases | `experiments/exp064_e4_saml/**/dice_por_masa_*.npz` |
| Tablas de la evaluación final | `experiments/exp064_e4_saml/{val,test}/tabla.{json,md}` y lo mismo en `inbreast/` |
| Fase 2 sola y HD95 | `experiments/exp064_e4_saml/dice_condicionado{,_test}.json` |
| El conjunto de diez detectores | `experiments/exp057_prueba_unica_saml`, `experiments/exp059_inbreast` |
| Estudios de diseño | las demás carpetas de `experiments/` (cuál es cuál: `docs/reproducir.md`, sección 8) |
| Umbrales y `sha256` de los pesos congelados antes de la prueba | `estado/congelado_e4*.json` |
| Origen de cada archivo y `sha256` del original | `origen.csv` |
| Reentrenamiento desde cero del 12/12/2026 (anexo de la tesis; `docs/reproducir.md`, sección 5): cifras de cada modelo, tablas de validación, comparación con la tesis y ensayo general de `evaluar_prueba.sh` | `reentrenamiento/` (con su propio `origen.csv`; lo escribe `reunir_resultados.py --reentrenamiento`) |

En los `.npz`, los identificadores de paciente son números correlativos y solo se guardan las falsas alarmas de mayor puntuación (10
por imagen; la curva FROC del documento llega a 4). Ninguna de las dos cosas cambia las cifras.

En las carpetas, `ev10` quiere decir «detectores propuestos» (en `exp064` son cuatro, aunque el nombre venga de cuando eran diez),
`campeon` es la línea base y `propio` / `cbis` es la regla del umbral: el de 1 FP/img de la validación de cada base, o el de
CBIS-DDSM trasladado a todas.
