# Auditoría: detectores de E_V10 con métrica de CBIS test en disco (16/11/2026)

Pregunta (hallazgo de P8): `exp022_top3_s2` y `exp022_top3_s3` se entrenaron en octubre con `skip_test: false` y sus `summary.json` guardan una métrica
de CBIS test. (a) ¿Influyó esa cifra en elegirlos? (b) ¿Cuánto depende el resultado de ellos? Solo validación: no se calculó ni se leyó ninguna cifra de
prueba (de los archivos de prueba solo se constató que existen). Código: `scripts/auditoria_exp022.sh`, `scripts/auditoria_exp022_ev7.sh`,
`src/massfeat/autonomo/auditoria_exp022.py`. Salida: `$E/exp058_auditoria_exp022/val/` (`auditoria.md/json` para E_V8, `auditoria_ev7.md/json` para E_V7).

## (a) Cómo se eligieron los miembros de E_V10

**Hechos documentados** (`$E` = `BreastMassFeatureExtraction/outputs/experiments`; `D` = `TESIS/AUTONOMO/diario`):

1. **La búsqueda que dio origen a `exp017_g2_05` y a la configuración `top3` fue sobre validación.** `$E/exp022_final_driver.log`, línea `ganadores:`
   lista las tres configuraciones de exp017 con su sensibilidad media de validación (0,8386; 0,8307; 0,8277, es decir `best_val_mean_sens_center`);
   `top3` = la tercera (`exp017_g2_05`), repetida con las semillas 2 y 3. `docs/estado_del_arte_experimentos.md` (sección 8): "se repiten los tres mejores con
   dos semillas más y se miden en prueba; el conjunto final se elige en validación". Es decir, **medir en prueba fue un diseño de octubre, no una selección**.
   El mejor punto de cada detector (`best.pt`) es la mejor época en validación (`history.csv`).
2. **La regla de E_V se fijó por diseño de entrenamiento antes de ver resultados de conjunto.** `docs/diseno_detector_digital.md`, "Predicciones registradas el
   13/11 a las 08:18, antes de tener la tabla", P4: "E_V = los EfficientNet-B5 Mammo-CLIP con VinDr sin transformación (regla de diseño)". Son exactamente los cuatro
   detectores de esa clase en disco (`exp017_g2_05`, `exp017_g3_07`, `exp022_top3_s2`, `exp022_top3_s3`; `D/2026-11-13.md` 08:36: "Mammo-CLIP con VinDr (4)").
   No hay elección entre ellos por rendimiento: entran todos. El texto del diseño dice "la regla de formación del conjunto se fija por diseño de entrenamiento
   (no por rendimiento en TOMPEI)".
3. **Los otros seis miembros se entrenaron con `skip_test: true`** (`configs/experiments/exp042_det_digital/*.yaml`; sus `summary.json` dicen `"test": "no medida (corrida de busqueda)"`, igual que
   `exp017_g3_07`). `E_V10 = E_V + exp042` (`$E/exp041_factores_digital/conjuntos_v10.json`, clave `conjuntos`; `D/2026-11-13.md` 15:15).
4. **Las búsquedas de conjunto leen solo validación.** `D/2026-11-10.md` (`pool.py`: "solo lee las claves `val|`, nunca la prueba"); `estado/leaderboard.csv` y
   `estado/motor.json` no tienen columnas de prueba. `$E/exp048_ultra_digital/conjuntos.json` y `$E/exp041_factores_digital/conjuntos*.json`: solo `cbis_val`, `tompei_val_ext`, `cesm_val_ext`.
5. No hay en ningún diario del 10 al 16/11, en `diseno_detector_digital.md`, `mapa_tesis.md` ni `protocolo_prueba.md` una frase que use una cifra de prueba para elegir, ordenar
   o descartar un miembro. La primera mención del hecho es el hallazgo de P8 (`D/2026-11-16.md`, "Importante, para la validez de la prueba"), y el criterio de elegir con TOMPEI val_ext
   sí se declara como riesgo de selección en validación (`diseno_detector_digital.md`, "Confusores conocidos").

**Conclusión (a):** no hay rastro documental de que la métrica de prueba influyera en la elección. La ausencia de rastro no es una prueba (las sesiones de octubre no
dejaron registro de cada decisión), pero el criterio escrito es de validación y la composición de E_V es una clase cerrada por diseño, sin selección individual.

**Corrección al hallazgo de P8: son tres, no dos.** `exp017_g2_05_5a29ab1d` (miembro de E_V10) también tiene prueba de CBIS en disco:
`$E/exp017_g2_05_5a29ab1d/faster_rcnn_r50_fpn/eval_best/` (`summary.json` con `test_images` y `test_masses`, `test_froc.csv`, `test_predictions.csv`; 23/10/2026 05:27, creado por la evaluación
de los tres ganadores de exp017 antes de exp022). Su `summary.json` de entrenamiento sí dice "no medida". Además `exp022_top3_s2/s3` tienen `faster_rcnn_r50_fpn/test_*.csv` y
`cascade/summary_r1_enc_convnext_t_exp022_top3_s*_fp1.json` (cascada en prueba, octubre). Es decir, **3 de los 10 miembros de E_V10 ya midieron CBIS test**
(`exp017_g2_05`, `exp022_top3_s2`, `exp022_top3_s3`); los otros 7 no (`exp017_g3_07` y `exp042_*` sin ningún archivo de prueba).

**Experimentos de `$E` con métrica de prueba en `summary.json` o en `eval_best/summary.json`** (no se leyeron los valores):

| Grupo | Experimentos | ¿En E_V10? | ¿En el campeón (12)? |
|---|---|---|---|
| Detectores con `test_images/test_masses` | `exp010_d1..d4`, `exp011_*` (7), `exp012_*` (2), `exp013_*` (2), `exp021_base_s3`, `exp024_cbis_a_vindr` | no | no (ninguno es miembro) |
| Detectores `exp022_top{1,2,3}_s{2,3}` (los seis, `skip_test: false`) | `top3_s2`, `top3_s3` | **sí (2)** | `top1_s2`, `top1_s3`, `top2_s2`, `top2_s3`, `top3_s2` (5) |
| `exp017_*/eval_best/summary.json` con prueba | `g0_09`, `g2_05`, `g2_07`, `g3_03` | **`g2_05` (1)** | `g2_05`, `g2_07`, `g3_03` (3) |
| `exp017_*` (40) y `exp042_*` (6) | `"test": "no medida"` | `g3_07` y los 6 `exp042` | `g2_05`, `g2_07`, `g3_03` (su `summary.json`; ver fila anterior) |
| Conjuntos con prueba | `exp020_conjunto_final`, `exp020_conjunto_previos`, `exp020_conjunto_previos_sinvolteo`, `exp022_final/summary.json` (ensamble y cascada en prueba) | no | los 8 Faster R-CNN del campeón son miembros |
| Segmentadores `exp002`, `exp005` (`test_dice`, ...), atributos `exp008` | | no | `exp005/r1_enc_convnext_t` (segmentador del campeón) |
| Familias Ultralytics (TESIS/DETECTOR) | `predict_ultra` y `fuse.run` predicen val y test (`reproducir.md` sec. 9); `campeon.json` guarda `prueba_reportada` desde el 26/10 | no | los 4 |

Los experimentos posteriores al 10/11 (`exp033`..`exp057`) no guardan prueba (`summary.json` sin claves de test; las predicciones de E_V10 en `exp041/exp048` son de val/val_ext).
El **campeón entero** ya tiene su prueba de CBIS medida y reportada en octubre; no es el tema de esta auditoría (la prueba única lo reevalúa sin elegir con ella), pero el contraste
candidato − campeón en CBIS test no es "ciego" para el lado del campeón. Hay que decirlo igual.

## (b) Sensibilidad en validación: E_V8 y E_V7 frente a E_V10

E_V8 = E_V10 sin `exp022_top3_s2` y `exp022_top3_s3`. E_V7 = E_V8 sin `exp017_g2_05_5a29ab1d` (los tres con prueba en disco). Mismo procedimiento que `scripts/prueba_unica.sh val`
(Platt por miembro en CBIS val, WBF, caja reajustada con la máscara, segmentador `c_saml` = `saml_s1..s4`, umbral a 1 FP/img de cada base). E_V10 es el de `exp057_prueba_unica_saml/val/ev10_propio` (sin recalcular).
Diferencias pareadas masa a masa, IC 95 % por bootstrap de pacientes (5.000 réplicas; FROC: 2.000, mismos pacientes en ambos sistemas).

**Regla (b) = umbral propio de cada base (1 FP/img propio).** Dice de mayor puntuación y sensibilidad al umbral (= sensibilidad a 1 FP/img propio):

| Base (masas, pacientes) | Dice E_V8 | Dice E_V10 | E_V8 − E_V10 [IC 95 %] | Sens. E_V8 / E_V10 | E_V8 − E_V10 [IC 95 %] |
|---|---|---|---|---|---|
| CBIS val (202, 104) | 0,686 | 0,688 | −0,003 [−0,005; −0,000] | 0,866 / 0,871 | −0,005 [−0,015; +0,000] |
| TOMPEI val_ext (320, 300) | 0,712 | 0,713 | −0,001 [−0,009; +0,008] | 0,903 / 0,906 | −0,003 [−0,015; +0,006] |
| CDD-CESM val_ext (42, 22) | 0,615 | 0,615 | −0,000 [−0,009; +0,011] | 0,881 / 0,881 | +0,000 [+0,000; +0,000] |

Con el umbral de CBIS val trasladado (regla `cbis`): CBIS val igual; TOMPEI Dice 0,741 / 0,740 (+0,001 [−0,006; +0,009]); CDD-CESM igual.
Sensibilidad por FROC a 1 FP/img exactos (acierto por centro; `auditoria.md`): CBIS −0,005 [−0,014; +0,011], TOMPEI −0,003 [−0,015; +0,010], CDD-CESM +0,000.

**E_V7 (sin los tres miembros con prueba en disco), regla propio:**

| Base | Dice E_V7 | E_V7 − E_V10 [IC 95 %] | Sens. E_V7 / E_V10 | E_V7 − E_V10 [IC 95 %] |
|---|---|---|---|---|
| CBIS val | 0,689 | +0,001 [−0,003; +0,007] | 0,871 / 0,871 | +0,000 [+0,000; +0,000] |
| TOMPEI val_ext | 0,712 | −0,001 [−0,010; +0,008] | 0,897 / 0,906 | −0,009 [−0,025; +0,003] |
| CDD-CESM val_ext | 0,621 | +0,006 [−0,004; +0,019] | 0,881 / 0,881 | +0,000 [+0,000; +0,000] |

**Lectura.** Quitar los dos detectores (o los tres) cambia el Dice de mayor puntuación en menos de 0,01 en las tres bases; los IC contienen 0 salvo CBIS val en E_V8
(−0,003, IC que roza 0 por abajo, sin relevancia práctica). La sensibilidad baja como mucho 0,009 (TOMPEI, E_V7) con IC que incluye 0. Frente al efecto de H4 (candidato − campeón
+0,089 en TOMPEI, +0,059 en CDD-CESM, protocolo sección 4), la dependencia de esos miembros es ≤ 0,01 de Dice. Coherente con P4 (`cuantos_detectores`): con 4-6 miembros el resultado apenas cambia.
Limitaciones: las diferencias de 0,001-0,003 están dentro del ruido de las semillas del segmentador; CDD-CESM tiene 42 masas, así que su IC (±0,01) es ancho; solo se ha medido con `c_saml`.

## Recomendación para el protocolo (decide Pablo)
1. Declarar en `docs/protocolo_prueba.md` y en el capítulo que **3** (no 2) de los 10 miembros midieron CBIS test en octubre (`exp017_g2_05`, `exp022_top3_s2`, `exp022_top3_s3`) y que el campeón completo lo hizo.
2. Reportar en la prueba, como control exploratorio fijado ahora, E_V8 o E_V7 junto a E_V10 (las órdenes están en los guiones; en prueba habría que predecir sus 8 o 7 miembros, que ya se predicen para E_V10; la fusión es barata).
3. No hay motivo para cambiar el candidato congelado: la validación no depende de esos miembros.
