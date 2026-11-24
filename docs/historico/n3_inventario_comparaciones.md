# N3: inventario de las comparaciones de diseño en `val_ext` y corrección por comparaciones múltiples (solo validación)

Respuesta a la objeción M11 de `docs/revision_metodos.md`: sobre TOMPEI `val_ext` (y CDD-CESM `val_ext`) se hicieron más de 30 comparaciones de diseño y Holm solo se aplicó a la familia registrada de 9 contrastes de `docs/r1_contrastes.md`. Aquí se reconstruye la lista completa desde el 12/11/2026, se aproxima un p por comparación y se aplican Holm y Benjamini-Hochberg (BH) a toda la familia. **No elige nada y no cambia el sistema** (candidato E_V10 + `c_saml`, congelado). Solo validación (CBIS `val` no entra, como se pidió; TOMPEI y CDD-CESM `val_ext`; INbreast `val_ext` [INbreast: permiso en trámite]). No se calculó ni se leyó nada de `test`, `test_ext` ni VinDr `test`.

Archivos: tabla `docs/n3_comparaciones_val_ext.csv` (una fila por comparación, con cifra, IC y archivo de origen), `scripts/n3_inventario_comparaciones.py` (p, Holm, BH, resumen) y `tests/test_n3_inventario.py`. Para reproducir: `python scripts/n3_inventario_comparaciones.py [--modo ic] [--md --a-favor]`.

## 1. Método

**Qué cuenta como una comparación.** Un contraste brazo − control de dos variantes del sistema (conjunto de detectores, receta del segmentador, posproceso, regla de umbral, intervención sobre la imagen), medido sobre una base de validación externa con su métrica principal y con un IC 95 % escrito en un archivo. Una fila por contraste y base. Se cuentan los puntos de un barrido (cada valor de gamma, de margen de recorte, de ventana, de dosis) porque cada uno tuvo su IC y pudo elegirse. Las versiones sucesivas del mismo contraste (2, 4, 6 semillas; detecciones del campeón y de E_V10) cuentan una vez, con la versión más potente; las demás quedan en el CSV con `en_familia = 0`.

**De dónde salen las cifras.** De los logs y JSON de `outputs/experiments/exp0xx` (columna `origen`), extraídos con un guion auxiliar de un solo uso que copia la estimación y el IC de la línea correspondiente (no están copiados de memoria ni de los resúmenes). Excepciones, marcadas en la columna `solo_diario` y en `origen`: 13 filas cuya cifra solo está en un diario (las series por masa existen en los `.npz` de la carpeta citada, pero no hay un log que imprima el contraste) y 3 filas en el diario y recalculadas en `docs/resultados_tesis.md` §5 (H-3 en TOMPEI). Otras 7 filas copian la cifra de documentos generados desde archivos: los 4 contrastes de 60 detectores y los 2 de 4 frente a 4 Ultralytics (`resultados_tesis.md` §3a-3b, desde `exp041_factores_digital/tabla.csv` y `exp048_ultra_digital/tabla_ultra.json`; IC por bootstrap sobre detectores, no sobre pacientes) y una fila de R2 (§8.1). En 5 filas (dosis y MedSAM en TOMPEI) la estimación sale del log y el IC con semillas de `resultados_tesis.md` §4 (el de pacientes del log está en `ic_pac_inf`/`ic_pac_sup`).

**p aproximado desde el IC (no exacto).** ee = (sup − inf) / (2 · 1,96), z = estimación / ee, p bilateral = 2 · (1 − Φ(|z|)). Supuestos y sesgos: (i) normalidad; un IC de bootstrap percentil no es simétrico y la cola puede ser más pesada o más ligera; (ii) en las filas cuyo IC incluye la varianza entre semillas (analítico con cuantil t, 4-6 semillas, 4-10 grados de libertad) dividir por 1,96 en lugar de por el cuantil t usado deja un ee mayor y un p **más conservador** que el de la t; (iii) con IC de bootstrap que toca exactamente 0 (A13: [0,000; +0,027]) el p queda cerca de 0,05 por construcción; (iv) los IC de la mayor parte de las filas son por paciente con los modelos fijos y no incluyen la variación de entrenamiento (ni para los detectores, ni en los segmentadores con 2 semillas): sus p son optimistas. Cuando hay un p exacto de permutación por paciente de `exp060_r1_contrastes/r1.json` (contrastes del candidato; E_V10 − campeón es el contraste (i) de R1 con la regla (b)), se usa ese (modo `mixto`, el principal; con 10⁶ permutaciones el mínimo alcanzable es 1·10⁻⁶ y es una cota). El modo `ic` usa siempre el aproximado y da las mismas conclusiones.

**Corrección.** Holm (control de la tasa de error por familia; válido con cualquier dependencia) y BH (control de la tasa de falsos descubrimientos al 5 %; válido bajo dependencia positiva), sobre la familia completa («global») y por base. Las comparaciones comparten masas y pacientes y están correlacionadas, así que Holm es conservador y BH solo aproximado. Familias: **principal** (235: una fila por contraste y base con la métrica principal), **elegir** (190: las anteriores cuyo resultado se usó para adoptar o descartar un diseño) y **todas** (264, con las duplicadas y las de métrica secundaria; sensibilidad).

## 2. Inventario

**Número de comparaciones por base** (desde el 12/11 hasta el 18/11; familia principal; entre paréntesis, filas totales del CSV):

| Base | Comparaciones | de ellas: adopta un diseño / descarta un diseño / ningún uso | Filas del CSV |
|---|---|---|---|
| TOMPEI `val_ext` | **168** | 10 / 137 / 21 | 186 |
| CDD-CESM `val_ext` | **63** | 6 / 37 / 20 | 73 |
| INbreast `val_ext` [INbreast: permiso en trámite] | **4** | 0 / 0 / 4 | 5 |
| Total | **235** | 16 / 174 / 45 | 264 |

«Se usó para elegir algo» = el resultado sirvió para adoptar un diseño (16) o para descartarlo (174; incluye los barridos en los que no se adoptó ningún valor). Las 45 restantes son diagnósticos (A15, controles, réplicas, auditorías) y análisis posteriores a la congelación (R1, R1.4, exp058, D4, E3). Por tipo: 104 filas de barrido (X1 22, A5-A7 34, A11 14, X2 12, H-3 8, A9 6, A8 5, X4 3), 98 de diseño, 17 de diagnóstico y 16 posteriores a la congelación. **Lectura:** casi la mitad de la familia (104 de 235) son barridos de un parámetro y se deben leer como tales; sin ellos y sin los diagnósticos, las comparaciones de diseño propiamente dichas son 98 (TOMPEI y CDD-CESM juntas). Aun así, la cifra de «más de 30» del plan era un recuento por defecto: el recuento real es de 235, y 168 solo en TOMPEI.

**Inventario por experimento** (familia principal; fechas de 2026; el detalle fila por fila, con brazo, control, métrica, estimación, IC, uso y origen, está en el CSV):

| Id | Fechas | TOMPEI | CDD-CESM | INbreast | Adopta / descarta / ninguno | Origen principal |
|---|---|---|---|---|---|---|
| X1 | 12/11 | 22 | 0 | 0 | 0 / 22 / 0 | `exp031_diagnostico_digital/log.txt` |
| X2 | 12/11 | 12 | 0 | 0 | 0 / 12 / 0 | `exp032_reventana/log.txt (+1)` |
| H1 | 12/11 | 3 | 0 | 0 | 0 / 3 / 0 | `exp034_seg_escala_hd/eval_2semillas.log` |
| X3 | 12/11 | 4 | 0 | 0 | 0 / 4 / 0 | `exp034_seg_escala_hd/eval_conjuntos.log` |
| A1 | 12/11 | 1 | 0 | 0 | 0 / 1 / 0 | `exp035_estilo_anotacion/estilo_anotacion.json` |
| H2 | 12/11–13/11 | 4 | 0 | 0 | 0 / 4 / 0 | `exp036_caja_digital/eval.log (+1)` |
| H3 | 13/11 | 4 | 0 | 0 | 0 / 4 / 0 | `exp038_contraste/eval_4semillas.log` |
| X4 | 12/11 | 3 | 0 | 0 | 0 / 3 / 0 | `exp039_fusion_mascaras/log.txt` |
| H-4 | 13/11 | 2 | 0 | 0 | 0 / 2 / 0 | `exp040_verificador/dice.log` |
| H4/H-5 (detector) | 13/11 | 7 | 0 | 0 | 3 / 0 / 4 | `exp041_factores_digital/conjuntos.log (+2)` |
| H-6 | 13/11 | 0 | 3 | 0 | 1 / 0 / 2 | `exp047_cdd_cesm/conjuntos.log` |
| H-7 | 14/11 | 5 | 5 | 0 | 0 / 2 / 8 | `exp048_ultra_digital/cesm/conjuntos.log (+2)` |
| A5-A7 | 13/11 | 34 | 0 | 0 | 0 / 34 / 0 | `exp043_apuestas_dominio/tabla.log` |
| A8 | 13/11 | 5 | 0 | 0 | 0 / 5 / 0 | `exp044_umbral_imagen/dice.log` |
| A9 | 13/11 | 6 | 0 | 0 | 0 / 6 / 0 | `exp045_seg_detector/analizar.log` |
| A10a | 13/11 | 2 | 2 | 0 | 0 / 4 / 0 | `exp046_trasplante/eval_4semillas.log` |
| A10b | 13/11 | 2 | 2 | 0 | 0 / 4 / 0 | `exp046_trasplante/eval_negativos.log` |
| A11 | 13/11 | 7 | 7 | 0 | 0 / 14 / 0 | `exp049_recorte_caja/cascada.log` |
| A13 | 14/11 | 10 | 10 | 0 | 4 / 14 / 2 | `exp050_codificador/eval.log (+3)` |
| A14 | 14/11 | 10 | 10 | 0 | 0 / 20 / 0 | `exp051_sam_control/sam.log` |
| A15 | 14/11 | 1 | 1 | 0 | 0 / 0 / 2 | `exp052_techo_digital/techo.log` |
| H-8 | 14/11 | 1 | 1 | 0 | 0 / 2 / 0 | `exp053_tamano_ev10/tamano_conjunto.json` |
| A16 | 14/11–16/11 | 13 | 12 | 0 | 8 / 6 / 11 | `exp054_pseudo_sam/eval2_ev10/incertidumbre_sam_ev4.json (+9)` |
| H-3 | 14/11 | 4 | 4 | 0 | 0 / 8 / 0 | `diario 2026-11-14.md` |
| R1 | 17/11 | 2 | 2 | 0 | 0 / 0 / 4 | `exp060_r1_contrastes/r1.json` |
| INbreast (D4) | 16/11 | 0 | 0 | 3 | 0 / 0 / 3 | `exp059_inbreast/val/tabla.json` |
| exp058 | 16/11 | 2 | 2 | 0 | 0 / 0 / 4 | `exp058_auditoria_exp022/val/auditoria.json (+1)` |
| R1.4 | 17/11 | 1 | 1 | 0 | 0 / 0 / 2 | `exp062_r1_sin_vindr/r1.json` |
| E3 | 18/11 | 1 | 1 | 1 | 0 / 0 / 3 | `exp064_e4_saml/inbreast/val/tabla.json (+1)` |

**Qué falta en el recuento (y empuja en los dos sentidos).** Por exceso: la mayoría de los barridos son intervenciones sin intención de adoptarlas (X1, A5-A7). Por defecto: (1) no se cuentan los contrastes entre dos brazos que no son el control declarado (p. ej. `mitad` − `sam`, `todos` − `base3`); (2) solo se cuenta la métrica principal de cada contraste (no los otros niveles de FP/img de A5-A7, ni «mejor detección», ni «caja anotada» cuando no era la principal); (3) no se cuentan las versiones intermedias de un mismo contraste (2 semillas → 4 → 6) ni las dos reglas de umbral; (4) no se cuentan los análisis por subgrupo (tamaño, densidad, malignidad; descriptivos, `resultados_tesis.md` §6 y `r1_equipo_densidad.md`) ni las 8 filas restantes de R2; (5) exp056 (cabezas de descripción en TOMPEI, fuera de `autonomo`) no es una comparación de detección o segmentación. El número real de miradas a TOMPEI `val_ext` es, por tanto, mayor que 168.

## 3. Qué sobrevive

p < 0,05 sin ajustar en 118 de 235; con **Holm** (alfa = 0,05) sobreviven 66 con la familia global (59 en TOMPEI, 7 en CDD-CESM, 0 en INbreast) y 70 con Holm por base (59 / 11 / 0); con **BH** (q = 0,05) sobreviven 105 en global (87 / 18 / 0) y 104 por base (87 / 17 / 0). Ojo: «distinguirse de 0» no es mejorar. De los 66 que pasan Holm global, **31 son a favor** y 35 empeoran (los casos con efecto grande y negativo: FDA, atenuación, re-ventaneo, negativos digitales de A10b, re-puntuado de A9, etc.). Con la familia `elegir` quedan 51 con Holm (18 a favor) y 84 con BH (31 a favor).

### 3.1 Afirmaciones principales

p aproximado desde el IC; entre paréntesis, el tipo de IC de la fila. «p exacto»: permutación con cambio de signo por paciente (`exp060_r1_contrastes/r1.json`; ≤ 1·10⁻⁶ es la cota de 10⁶ permutaciones). Holm y BH con la familia principal (235).

| Afirmacion | Est. [IC 95 %] (tipo de IC) | p (IC) | p exacto | Holm global | Holm base | BH global | BH base |
|---|---|---|---|---|---|---|---|
| H4 detector: E_V10 - campeon (TOMPEI) (n=63) | +0.091 [+0.067; +0.117] (pacientes) | 1.2e-12 | 1.0e-06 | 0.0002 | 0.0001 | 6.0e-06 | 4.3e-06 |
| H4 detector: E_V10 - campeon (CDD-CESM) (n=67) | +0.035 [+0.018; +0.055] (pacientes) | 0.0002 | 8.2e-05 | 0.0146 | 0.0049 | 0.0003 | 0.0013 |
| Total: candidato `c_saml` - campeon (TOMPEI) (n=238) | +0.120 [+0.094; +0.147] (pacientes) | 2.5e-19 | 1.0e-06 | 0.0002 | 0.0001 | 6.0e-06 | 4.3e-06 |
| Total: candidato `c_saml` - campeon (CDD-CESM) (n=241) | +0.059 [+0.029; +0.095] (pacientes) | 0.0004 | 0.0004 | 0.0711 | 0.0236 | 0.0015 | 0.0030 |
| Total: candidato `c_saml` - campeon (INbreast) (n=250) | +0.035 [+0.009; +0.070] (pacientes) | 0.0245 | — | 1.000 | 0.0980 | 0.0543 | 0.0564 |
| (ii) segmentador: `c_saml` - E_V10+seg. campeon (TOMPEI) (n=240) | +0.029 [+0.021; +0.037] (pacientes) | 3.6e-13 | 1.0e-06 | 0.0002 | 0.0001 | 6.0e-06 | 4.3e-06 |
| (ii) segmentador: `c_saml` - E_V10+seg. campeon (CDD-CESM) (n=243) | +0.024 [-0.001; +0.054] (pacientes) | 0.0906 | 0.0926 | 1.000 | 1.000 | 0.161 | 0.182 |
| A16: `sam` - `ev4`, 6 semillas (TOMPEI) (n=197) | +0.013 [+0.004; +0.021] (semillas) | 0.0040 | — | 0.601 | 0.393 | 0.0109 | 0.0095 |
| A16: `sam` - `ev4`, 6 semillas (CDD-CESM) (n=198) | +0.001 [-0.016; +0.019] (semillas) | 0.886 | — | 1.000 | 1.000 | 0.917 | 0.930 |
| A16 con c_saml: `saml` - `ev4`, 6 semillas (TOMPEI) (n=203) | +0.009 [-0.001; +0.019] (semillas) | 0.0759 | — | 1.000 | 1.000 | 0.142 | 0.132 |
| A16 con c_saml: `saml` - `ev4`, 6 semillas (CDD-CESM) (n=205) | -0.011 [-0.031; +0.009] (semillas) | 0.286 | — | 1.000 | 1.000 | 0.387 | 0.402 |
| A16 control: `sam` - `elipse` (TOMPEI) (n=201) | +0.045 [+0.030; +0.060] (semillas) | 1.2e-09 | — | 2.6e-07 | 1.7e-07 | 1.0e-08 | 7.4e-09 |
| A13: `ev4` - `in`, 4 semillas (TOMPEI) (n=165) | +0.013 [+0.000; +0.027] (semillas) | 0.0491 | — | 1.000 | 1.000 | 0.0987 | 0.0917 |

- **H4 (detector, E_V10 − campeón): sobrevive** en las dos bases a Holm global y por base, y a BH. TOMPEI +0,091 [+0,067; +0,117]: Holm global 2·10⁻⁴ con el p exacto, y 3·10⁻¹⁰ con el aproximado. CDD-CESM +0,035 [+0,018; +0,055]: Holm global 0,015 con el p exacto (8,2·10⁻⁵; con el aproximado 0,039); es el más justo: con 42 masas y 22 pacientes un cambio de familia lo acerca a 0,05. Repetido con conjuntos y familias distintas, también pasa en TOMPEI (E_V, E_V6n, H14, U4V − U4P, 60 detectores, 30 conjuntos sin VinDr); en CDD-CESM pasan Holm global E_V, E_V10 y H14, y E_V6n pasa Holm por base (0,024) y BH.
- **Candidato total (`c_saml` − campeón): TOMPEI sobrevive a todo; CDD-CESM pasa Holm por base (0,024) y BH, pero no Holm global (0,071); INbreast no pasa Holm (nominal 0,0245; Holm por base de 4: 0,098) y queda en el borde de BH (q = 0,054).** La parte (ii) segmentador sobrevive en TOMPEI (+0,029; p exacto ≤ 10⁻⁶) y no en CDD-CESM (ya no pasaba Holm en R1).
- **A16 (pseudo-máscaras de SAM): no sobrevive a Holm.** `sam` − `ev4`, 6 semillas, TOMPEI: +0,013 [+0,004; +0,021] con el IC que incluye las semillas, p ≈ 0,004; **Holm 0,60 (global) y 0,39 (por base)**; BH 0,011 (global): pasa BH. Con el maestro del candidato oficial (`saml` − `ev4`, 6 semillas): +0,009 [−0,001; +0,019], p ≈ 0,076: no pasa ni sin ajustar. En CDD-CESM, +0,001 (sam) y −0,011 (saml): nada. El control de la elipse (`sam` − `elipse`, +0,045) sí pasa todo: el contorno del maestro importa más que el hecho de añadir parches digitales, pero eso no demuestra que A16 mejore a `ev4`.
- **A13 (`ev4` − `in`, 4 semillas, TOMPEI): no sobrevive.** +0,013 [0,000; +0,027], p ≈ 0,049 sin ajustar, Holm 1, BH 0,099.
- **Es robusto al cambio de familia.** Con la familia `elegir` (en la que solo entran H4, A16 y A13, porque el resto no se usó para elegir), con `todas` y con el p solo desde el IC, los veredictos de estas filas no cambian; en CDD-CESM el Holm global de H4 va de 0,012 a 0,042 según la variante y el del total, de 0,069 a 0,075 (siempre sobre 0,05 en global y bajo 0,05 por base).

### 3.2 Positivas que pasan Holm global (familia principal, 235)

Las 31 de estimación positiva (solo se ha acortado el texto del brazo; el detalle en el CSV):

| n | Base | Id | Brazo - control | Est. [IC 95 %] | p (IC) | p exacto | Holm global | Holm base | BH global |
|---|---|---|---|---|---|---|---|---|---|
| 1 | TOMPEI | X1 | normalización en inferencia: multiescala_5 - sin normalización | +0.004 [+0.002; +0.006] | 3.7e-05 |  | 0.0067 | 0.0043 | 0.0002 |
| 4 | TOMPEI | X1 | normalización en inferencia: umbral_bin_0.6 - sin normalización | +0.003 [+0.001; +0.004] | 8.9e-05 |  | 0.0157 | 0.0101 | 0.0003 |
| 5 | TOMPEI | X1 | normalización en inferencia: multiescala_2.5_3_3.6 - sin normali… | +0.002 [+0.001; +0.003] | 7.5e-06 |  | 0.0014 | 0.0009 | 3.8e-05 |
| 39 | TOMPEI | X3 | promedio de segmentadores: mixto2 - segmentador del campeón | +0.008 [+0.005; +0.010] | 3.2e-10 |  | 6.8e-08 | 4.7e-08 | 3.3e-09 |
| 55 | TOMPEI | H-4 (exp040) | reordenar candidatos por tamaño (umbral propio) - campeón sin re… | +0.048 [+0.027; +0.071] | 1.8e-05 |  | 0.0033 | 0.0022 | 8.3e-05 |
| 57 | TOMPEI | H-4 (exp040) | reordenar candidatos por tamaño y aspecto (umbral propio) - camp… | +0.046 [+0.028; +0.069] | 1.1e-05 |  | 0.0021 | 0.0014 | 5.5e-05 |
| 58 | TOMPEI | H4 (exp041) | E_V: 4 Mammo-CLIP con VinDr (hallazgo H4) - campeón (12 detector… | +0.091 [+0.064; +0.119] | 7.1e-11 |  | 1.5e-08 | 1.0e-08 | 7.9e-10 |
| 60 | TOMPEI | H4 (exp041) | E_V18: 18 detectores con VinDr - campeón (12 detectores + U-Net … | +0.085 [+0.059; +0.114] | 1.2e-09 |  | 2.6e-07 | 1.7e-07 | 1.0e-08 |
| 63 | TOMPEI | H-5 (exp041) | E_V10: 10 Faster R-CNN con VinDr (+ segmentador del campeón) - c… | +0.091 [+0.067; +0.117] | 1.2e-12 | 1.0e-06 | 0.0002 | 0.0001 | 6.0e-06 |
| 64 | TOMPEI | H-5 (exp041) | E_V6n: réplica, 6 detectores nuevos con VinDr - campeón | +0.089 [+0.066; +0.115] | 1.6e-12 |  | 3.5e-10 | 2.5e-10 | 2.1e-11 |
| 65 | CDD-CESM | H-6 (exp047) | E_V: 4 Mammo-CLIP con VinDr - campeón | +0.035 [+0.017; +0.054] | 0.0003 |  | 0.0453 | 0.0153 | 0.0010 |
| 67 | CDD-CESM | H-6 (exp047) | E_V10 + segmentador del campeón - campeón | +0.035 [+0.018; +0.055] | 0.0002 | 8.2e-05 | 0.0146 | 0.0049 | 0.0003 |
| 68 | TOMPEI | H-7 (exp048) | H14: E_V10 + 4 Ultralytics con VinDr - campeón | +0.088 [+0.063; +0.116] | 6.4e-11 |  | 1.4e-08 | 9.6e-09 | 7.6e-10 |
| 69 | CDD-CESM | H-7 (exp048) | H14: E_V10 + 4 Ultralytics con VinDr - campeón | +0.052 [+0.027; +0.082] | 0.0002 |  | 0.0366 | 0.0124 | 0.0008 |
| 70 | TOMPEI | H-7 (exp048) | H14p: E_V10 + 4 Ultralytics sin VinDr - campeón | +0.071 [+0.050; +0.095] | 4.2e-10 |  | 8.8e-08 | 6.0e-08 | 4.1e-09 |
| 77 | TOMPEI | H4 (60 detectores) | VinDr aspecto digital (15) − sin VinDr (42) - detectores sin Vin… | +0.191 [+0.171; +0.211] | 3.5e-78 |  | 8.2e-76 | 5.9e-76 | 2.8e-76 |
| 80 | TOMPEI | H-7 (Ultralytics 4 vs 4) | 4 Ultralytics con VinDr - 4 Ultralytics iguales sin VinDr | +0.198 [+0.115; +0.312] | 8.2e-05 |  | 0.0146 | 0.0094 | 0.0003 |
| 81 | CDD-CESM | H-7 (Ultralytics 4 vs 4) | 4 Ultralytics con VinDr - 4 Ultralytics iguales sin VinDr | +0.190 [+0.107; +0.280] | 1.7e-05 |  | 0.0031 | 0.0010 | 7.8e-05 |
| 99 | TOMPEI | A5 | adabn aplicado a detectores solo película (SV) - mismos detector… | +0.088 [+0.049; +0.130] | 2.1e-05 |  | 0.0038 | 0.0024 | 9.1e-05 |
| 168 | TOMPEI | A13 (sistema) | ev4 (4 semillas) con cajas de E_V10 - segmentador del campeón (m… | +0.016 [+0.010; +0.023] | 4.1e-07 |  | 8.3e-05 | 5.5e-05 | 2.7e-06 |
| 172 | TOMPEI | A14 | sam_l con la caja anotada como indicación - segmentador del camp… | +0.057 [+0.043; +0.071] | 1.2e-14 |  | 2.6e-12 | 1.8e-12 | 2.0e-13 |
| 173 | TOMPEI | A14 | sam21_l con la caja anotada como indicación - segmentador del ca… | +0.072 [+0.057; +0.087] | 1.7e-21 |  | 3.9e-19 | 2.7e-19 | 5.0e-20 |
| 174 | TOMPEI | A14 | medsam con la caja anotada como indicación - segmentador del cam… | +0.045 [+0.030; +0.060] | 7.9e-09 |  | 1.6e-06 | 1.1e-06 | 6.2e-08 |
| 191 | TOMPEI | A15 | CBIS + ~256 máscaras digitales (CV por paciente dentro de val_ex… | +0.041 [+0.033; +0.049] | 1.8e-23 |  | 4.2e-21 | 3.0e-21 | 8.5e-22 |
| 201 | TOMPEI | A16 (control elipse) | sam - elipse | +0.045 [+0.030; +0.060] | 1.2e-09 |  | 2.6e-07 | 1.7e-07 | 1.0e-08 |
| 228 | TOMPEI | A16 (aditividad) | insam (ImageNet sin congelar + pseudo-máscaras) - in (ImageNet s… | +0.015 [+0.008; +0.023] | 8.9e-05 |  | 0.0157 | 0.0101 | 0.0003 |
| 238 | TOMPEI | R1 total | E_V10 + c_saml - campeón (total) | +0.120 [+0.094; +0.147] | 2.5e-19 | 1.0e-06 | 0.0002 | 0.0001 | 6.0e-06 |
| 240 | TOMPEI | R1 (ii) segmentador | (ii) segmentador: c_saml - (E_V10 + seg. campeón) | +0.029 [+0.021; +0.037] | 3.6e-13 | 1.0e-06 | 0.0002 | 0.0001 | 6.0e-06 |
| 257 | TOMPEI | R1.4 (sin VinDr) | E_V10 - conjunto mediano de 30 conjuntos de 10 EfficientNet-B5 s… | +0.141 [+0.098; +0.188] | 1.0e-09 |  | 2.2e-07 | 1.5e-07 | 9.4e-09 |
| 261 | TOMPEI | E3 (E_4 + `c_saml`) | E_4 + c_saml (4 detectores con VinDr no expuestos a CBIS test) -… | +0.115 [+0.091; +0.139] | 1.8e-20 |  | 4.1e-18 | 2.9e-18 | 4.7e-19 |
| 262 | CDD-CESM | E3 (E_4 + `c_saml`) | E_4 + c_saml (4 detectores con VinDr no expuestos a CBIS test) -… | +0.067 [+0.035; +0.106] | 0.0003 |  | 0.0454 | 0.0153 | 0.0010 |

### 3.3 Positivas que pasan BH pero no Holm global

| n | Base | Id | Brazo - control | Est. [IC 95 %] | p (IC) | Holm global | Holm base | BH global |
|---|---|---|---|---|---|---|---|---|
| 2 | TOMPEI | X1 | normalización en inferencia: multiescala_2_3_4.5 - sin normaliza… | +0.003 [+0.001; +0.006] | 0.0121 | 1.000 | 1.000 | 0.0290 |
| 35 | TOMPEI | H1 | H1: fluctuación de escala (eschd) - control basehd, mismo segmen… | +0.007 [+0.002; +0.012] | 0.0039 | 0.585 | 0.383 | 0.0107 |
| 38 | TOMPEI | X3 | promedio de segmentadores: todos - segmentador del campeón | +0.004 [+0.002; +0.007] | 0.0008 | 0.129 | 0.0842 | 0.0026 |
| 40 | TOMPEI | X3 | promedio de segmentadores: esc2 - segmentador del campeón | +0.008 [+0.003; +0.013] | 0.0018 | 0.281 | 0.185 | 0.0054 |
| 42 | TOMPEI | A1 | dilatar/erosionar máscara (radio elegido por CV) - máscara sin t… | +0.003 [+0.001; +0.005] | 0.0035 | 0.537 | 0.353 | 0.0099 |
| 47 | TOMPEI | H3 | atenuación de contraste conhd - control basehd | +0.005 [+0.001; +0.008] | 0.0100 | 1.000 | 0.896 | 0.0244 |
| 61 | TOMPEI | H4 (exp041) | E_F8: 8 Faster R-CNN del campeón - campeón (12 detectores + U-Ne… | +0.024 [+0.009; +0.042] | 0.0035 | 0.532 | 0.351 | 0.0098 |
| 66 | CDD-CESM | H-6 (exp047) | E_V6n: 6 detectores nuevos con VinDr - campeón | +0.037 [+0.017; +0.058] | 0.0004 | 0.0732 | 0.0240 | 0.0015 |
| 71 | CDD-CESM | H-7 (exp048) | H14p: E_V10 + 4 Ultralytics sin VinDr - campeón | +0.033 [+0.014; +0.058] | 0.0034 | 0.528 | 0.168 | 0.0098 |
| 100 | TOMPEI | A5 | adabn_0.5 aplicado a detectores solo película (SV) - mismos dete… | +0.047 [+0.009; +0.083] | 0.0128 | 1.000 | 1.000 | 0.0303 |
| 104 | TOMPEI | A6 | s_1.6_0.35 aplicado a detectores solo película (SV) - mismos det… | +0.053 [+0.015; +0.093] | 0.0077 | 1.000 | 0.719 | 0.0197 |
| 128 | CDD-CESM | A10a | trasplante aditivo traa - basehd (misma receta sin trasplante), … | +0.010 [+0.004; +0.017] | 0.0020 | 0.320 | 0.103 | 0.0061 |
| 170 | CDD-CESM | A13 (sistema) | ev4 (4 semillas) con cajas de E_V10 - segmentador del campeón (m… | +0.029 [+0.013; +0.050] | 0.0021 | 0.336 | 0.107 | 0.0064 |
| 181 | CDD-CESM | A14 | elipse con la caja anotada como indicación - segmentador del cam… | +0.081 [+0.008; +0.142] | 0.0186 | 1.000 | 0.858 | 0.0417 |
| 197 | TOMPEI | A16 | sam (pseudo-máscaras de SAM 2.1 en VinDr) - ev4 (misma receta si… | +0.013 [+0.004; +0.021] | 0.0040 | 0.601 | 0.393 | 0.0109 |
| 202 | CDD-CESM | A16 (control elipse) | elipse - ev4 | +0.038 [+0.017; +0.062] | 0.0008 | 0.138 | 0.0446 | 0.0027 |
| 214 | TOMPEI | A16 (dosis) | mitad: pseudo-máscaras de 478 cajas (mitad A) - ev4 | +0.016 [+0.005; +0.027] | 0.0049 | 0.716 | 0.468 | 0.0129 |
| 241 | CDD-CESM | R1 total | E_V10 + c_saml - campeón (total) | +0.059 [+0.029; +0.095] | 0.0004 | 0.0711 | 0.0236 | 0.0015 |

Es la zona «exploratoria»: efectos de 0,003 a 0,016 de Dice (o algo mayores con n pequeño), cuyo p cae entre 10⁻³ y 10⁻² y no sobrevive a 235 comparaciones; incluye A16 con SAM 2.1 en TOMPEI, H1, A1, H3, X3 (`todos`, `esc2`), A13 en el sistema para CDD-CESM, `mitad` (dosis) y el resultado total de CDD-CESM (global). Con BH al 5 %, se espera como máximo un 5 % de falsos descubrimientos entre las 105 que pasan (49 a favor).

### 3.4 Lo que no es de efecto pequeño y no depende de la corrección

Entre las que pasan Holm global (3.2) hay efectos que no son del tamaño del ruido: el detector con cajas digitales (+0,09 en TOMPEI; +0,035 en CDD-CESM), el reordenado por tamaño sobre el campeón (+0,05, que desaparece con E_V10: H-8), SAM con caja anotada (+0,045 a +0,072; no desplegable), A15 (+0,041, diagnóstico con máscaras de `val_ext`) y los controles de A16. Son los mismos resultados que el capítulo ya presenta con IC amplios.

## 4. Limitaciones del cálculo

1. El p desde el IC no es exacto (supuesto normal; véase §1). Para las afirmaciones principales hay p exactos de permutación solo en los contrastes de R1 (candidato total, (i) detector, (ii) segmentador), no en A16 ni en A13.
2. La familia mezcla comparaciones de objetivos distintos (diagnóstico, descarte, adopción); Holm global es muy exigente con las poco numerosas que importan. Por eso se dan también Holm por base y BH, y los resultados por familia (`principal`, `elegir`, `todas`).
3. Los IC de pacientes no incluyen la variación de entrenamiento en los contrastes de detectores ni en los segmentadores de 2 semillas. Los p de esas filas son optimistas y A16/A13 son justo las filas que sí lo incluyen.
4. Las comparaciones no son independientes (mismas 320 y 42 masas, mismos detectores). Holm no necesita independencia; BH sí asume dependencia positiva, plausible aquí pero no demostrada.
5. El recuento es un límite inferior (véase §2). Que 13 cifras estén solo en un diario (columna `solo_diario`) no cambia las conclusiones: ninguna de ellas es una de las afirmaciones principales.
6. E3 (`exp064`): el +0,083 del diario es la comparación «registrada» (candidato con la regla (b) frente al campeón con la (a)); aquí se usa la misma regla en los dos (+0,115 en TOMPEI), como en el resto de la tabla. Las filas del 14/11 de «sistema completo» (E_V10 + `ev4`, E_V10 + `sam`, E_V10 + `c_sam`) mezclan reglas o son versiones previas del contraste total; están en el CSV con `en_familia = 0`.
7. «Se usó para elegir» es una clasificación mía a partir del diario y de `PLAN.md`; está en las columnas `uso` y `uso_detalle` y puede discutirse fila por fila.

## 5. Conclusión para el capítulo (propuesta de texto)

> Sobre TOMPEI `val_ext` se hicieron 168 comparaciones de diseño (63 en CDD-CESM y 4 en INbreast) entre el 12 y el 18/11/2026, más del quíntuple de la cifra de 30 que se había citado; 190 de las 235 sirvieron para adoptar o descartar un diseño. Con corrección de Holm sobre toda la familia (p aproximado desde el IC, exacto de permutación donde existe) **sobreviven** el efecto del detector con cajas digitales (+0,091 en TOMPEI, +0,035 en CDD-CESM) y la mejora total del candidato en TOMPEI (+0,120); en CDD-CESM la mejora total pasa Holm por base y BH pero no Holm global, y en INbreast no pasa Holm. **Pasan a «exploratorias»**: la ganancia del segmentador con pseudo-máscaras de SAM (A16: +0,013 con SAM 2.1, que pasa BH pero no Holm; con SAM ViT-L, el maestro del candidato, no llega a significación nominal), la del codificador del detector (A13), la parte (ii) en CDD-CESM, la de INbreast y todas las demás ablaciones y barridos con p entre 10⁻³ y 10⁻². Las 168 comparaciones se citan como amenaza a la validez; la confirmación independiente sigue siendo la prueba única.
