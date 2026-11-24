# N5. Validación cruzada anidada de la regla de umbral (b)

Solo validación (`val` de CBIS, `val_ext` de las tres bases externas); sin GPU; no se leyó `test`, `test_ext` ni VinDr `test`. Código `scripts/n5_cv_regla_b.py`, prueba `tests/test_n5_cv_regla_b.py`, salida `outputs/experiments/exp068_n5_cv_regla_b/n5.json` (y `n5_tablas.md`).

## Método

- **Qué se reusa.** De las corridas oficiales (`exp057_prueba_unica_saml/val`; `exp059_inbreast/val`, donde la clave `cesm_val_ext` es INbreast) se leen, por imagen, las puntuaciones de los falsos positivos (criterio de centro), por masa la mayor puntuación que la acierta y el Dice de la detección de mayor puntuación. La detección de mayor puntuación que acierta una masa no depende del umbral (solo si pasa o no), así que el Dice de mayor puntuación con otro umbral `u` se recalcula sin GPU: es el Dice guardado si la mejor detección tiene puntuación `>= u`, y 0 si no.
- **Cifra en muestra.** El umbral de 1 FP/img de todas las imágenes de la base reproduce los umbrales oficiales (diferencia 0) y el Dice de mayor puntuación de `tabla.json` con diferencia máxima 5·10⁻⁸ en los 12 casos (tolerancia pedida 5·10⁻⁴); la sensibilidad en el umbral coincide exactamente.
- **Validación cruzada.** 5 pliegues por paciente (todas las imágenes de un paciente en el mismo pliegue, con pacientes sin masa incluidos) × 20 repeticiones (semilla `[0, rep]`). El umbral de 1 FP/img se elige con los 4 pliegues de entrenamiento con la regla oficial (puntuación del FP número ⌊n_img⌋, imágenes con y sin masa) y se aplica (`score >= u`) al reservado. Los tres sistemas usan los mismos pliegues; las diferencias son pareadas masa a masa. IC 95 % de la diferencia fuera de pliegue: bootstrap de pacientes (5.000 réplicas) sobre la serie por masa promediada en las 20 repeticiones.
- **Bases.** TOMPEI `val_ext` (320 masas), CDD-CESM `val_ext` (42), INbreast `val_ext` (32), con la regla (b); y CBIS `val` (202) con la regla (a) para los tres sistemas (el campeón ya estaba en `auditoria.md`, con otra métrica y 5 repeticiones).

## Resultados

Dice de mayor puntuación (masa no hallada = 0). «Fuera de pliegue»: media de las 20 repeticiones y rango entre repeticiones. Optimismo = en muestra − fuera de pliegue (positivo = la cifra oficial estaba inflada). FP/img reservado: FP por imagen del pliegue reservado con el umbral elegido fuera (100 pliegues).

| Base | Sistema | En muestra | Fuera de pliegue (media [min; max]) | Optimismo | Sens. en muestra / fuera | FP/img reservado (media [min; max]) | Masas desconocidas por rep. |
|---|---|---|---|---|---|---|---|
| TOMPEI val_ext | campeon | 0,593 | 0,592 [0,588; 0,595] | +0,001 | 0,822 / 0,821 | 1,00 [0,78; 1,27] | 0.0 |
| TOMPEI val_ext | intermedio | 0,683 | 0,683 [0,682; 0,683] | +0,000 | 0,906 / 0,906 | 1,00 [0,77; 1,39] | 0.0 |
| TOMPEI val_ext | candidato | 0,713 | 0,712 [0,711; 0,713] | +0,000 | 0,906 / 0,906 | 1,00 [0,77; 1,39] | 0.0 |
| CDD-CESM val_ext | campeon | 0,556 | 0,558 [0,556; 0,571] | -0,002 | 0,881 / 0,883 | 1,02 [0,43; 2,00] | 0.1 |
| CDD-CESM val_ext | intermedio | 0,591 | 0,591 [0,591; 0,591] | +0,000 | 0,881 / 0,881 | 1,03 [0,36; 2,36] | 0.0 |
| CDD-CESM val_ext | candidato | 0,615 | 0,615 [0,615; 0,615] | +0,000 | 0,881 / 0,881 | 1,03 [0,36; 2,36] | 0.0 |
| INbreast val_ext | campeon | 0,805 | 0,805 [0,805; 0,805] | +0,000 | 0,969 / 0,969 | 1,01 [0,38; 1,86] | 0.0 |
| INbreast val_ext | intermedio | 0,819 | 0,819 [0,819; 0,819] | +0,000 | 0,969 / 0,969 | 1,02 [0,15; 2,12] | 0.0 |
| INbreast val_ext | candidato | 0,840 | 0,840 [0,840; 0,840] | +0,000 | 0,969 / 0,969 | 1,02 [0,15; 2,12] | 0.0 |
| CBIS val (regla a) | campeon | 0,690 | 0,690 [0,687; 0,690] | +0,000 | 0,871 / 0,871 | 1,01 [0,55; 1,42] | 0.0 |
| CBIS val (regla a) | intermedio | 0,685 | 0,684 [0,680; 0,685] | +0,002 | 0,871 / 0,869 | 1,00 [0,53; 1,46] | 0.0 |
| CBIS val (regla a) | candidato | 0,688 | 0,687 [0,684; 0,688] | +0,001 | 0,871 / 0,869 | 1,00 [0,53; 1,46] | 0.0 |

| Base | Diferencia | En muestra [IC 95 %] | Fuera de pliegue [IC 95 %] | Por repeticion (media [min; max]) | Optimismo de la diferencia |
|---|---|---|---|---|---|
| TOMPEI val_ext | candidato - campeon | +0,120 [+0,094; +0,147] | +0,121 [+0,094; +0,147] | +0,121 [+0,118; +0,124] | -0,001 |
| TOMPEI val_ext | intermedio - campeon | +0,091 [+0,066; +0,116] | +0,091 [+0,066; +0,117] | +0,091 [+0,089; +0,095] | -0,001 |
| CDD-CESM val_ext | candidato - campeon | +0,059 [+0,029; +0,095] | +0,058 [+0,027; +0,094] | +0,058 [+0,044; +0,059] | +0,002 |
| CDD-CESM val_ext | intermedio - campeon | +0,035 [+0,018; +0,055] | +0,034 [+0,015; +0,054] | +0,034 [+0,020; +0,035] | +0,002 |
| INbreast val_ext | candidato - campeon | +0,035 [+0,009; +0,070] | +0,035 [+0,009; +0,070] | +0,035 [+0,035; +0,035] | +0,000 |
| INbreast val_ext | intermedio - campeon | +0,015 [-0,006; +0,038] | +0,015 [-0,006; +0,038] | +0,015 [+0,015; +0,015] | +0,000 |
| CBIS val (regla a) | candidato - campeon | -0,002 [-0,020; +0,016] | -0,003 [-0,021; +0,013] | -0,003 [-0,006; -0,002] | +0,001 |
| CBIS val (regla a) | intermedio - campeon | -0,005 [-0,023; +0,012] | -0,006 [-0,023; +0,009] | -0,006 [-0,010; -0,005] | +0,001 |

## Conclusión

1. Elegir el umbral (b) con 4/5 de `val_ext` y medir en el 1/5 restante no cambia el Dice: el optimismo es de +0,001 como máximo en las tres bases externas (−0,002 a +0,001), e igual de pequeño con la regla (a) en CBIS (+0,000 a +0,002). La cifra en muestra de la regla (b) no está inflada por elegir el umbral donde se mide.
2. La diferencia pareada fuera de pliegue no cambia: candidato − campeón +0,121 (TOMPEI), +0,058 (CDD-CESM), +0,035 (INbreast), −0,003 (CBIS); intermedio − campeón +0,091, +0,034, +0,015, −0,006; con IC y signo prácticamente iguales a los de en muestra (diferencias ≤ 0,002).
3. Lo que sí varía es el punto de operación: con el umbral elegido fuera, «1 FP/img» da en el reservado entre 0,78 y 1,39 (TOMPEI), 0,36 y 2,36 (CDD-CESM), 0,15 y 2,12 (INbreast) y 0,53 y 1,46 (CBIS), con media 1,00 a 1,03. En las bases pequeñas el umbral de 1 FP/img es una media, no una garantía.

## Límites

- Solo se repite la elección del umbral; Platt, `alfa`/`beta`, miembros y pesos de WBF, épocas y receta del segmentador y el maestro (`c_saml`) siguen elegidos con CBIS `val`/`val_ext` a la vista y no se repiten (el efecto del maestro y de E_V10 sobre `val_ext` no entra aquí).
- El Dice casi no depende del umbral porque las masas halladas tienen puntuaciones muy por encima del umbral (la sensibilidad fuera de pliegue difiere de la de en muestra en ≤ 0,002); por eso el resultado vale para este rango de umbrales (≈ 0,09–0,19), no para umbrales muy distintos.
- Con `u` por debajo del umbral de la corrida de referencia, una masa cuya mejor detección tiene puntuación entre `u` y el umbral de referencia no tiene Dice guardado. Se contaron (media por repetición: 0,1 masas en CDD-CESM del campeón, 0 en las demás celdas; 1 masa en cada una de 2 de las 20 repeticiones) y se acotaron (cota inferior 0 / central = Dice medio de las halladas / superior 1); el JSON lleva las tres cotas, que difieren en ≤ 0,003. Las masas que solo tocan detecciones ya asignadas a otra masa (2 en CDD-CESM) se dejan en 0, como en la cifra oficial.
- El Dice guardado de una misma detección difiere ≤ 8·10⁻⁵ entre las corridas `cbis` y `propio` (ruido de GPU); se usa el de la corrida de umbral más bajo.
- Las 20 repeticiones no son independientes (mismas imágenes): el rango entre repeticiones mide la variación por la partición, no la incertidumbre de muestreo (para eso están los IC de bootstrap de pacientes). CDD-CESM (42 masas) e INbreast (32) son pequeñas.
- `val_ext` sigue siendo validación: esto no sustituye la prueba cerrada ni dice nada sobre `test_ext`.
