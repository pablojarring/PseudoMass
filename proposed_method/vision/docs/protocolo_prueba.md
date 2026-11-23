# Protocolo para abrir las pruebas una sola vez (versión del 16/11/2026, candidato `c_saml`; pendiente de Pablo)

Este documento fija **antes** de leer ninguna prueba qué sistema se evalúa, con qué umbrales, qué cifras se reportan y qué
resultado confirmaría o refutaría el aporte. Nada de lo que aquí se fija se puede cambiar después de abrir las pruebas. Las
pruebas siguen bloqueadas (regla 1 y 2 de `REGLAS.md`); solo Pablo crea `estado/PRUEBA_DESBLOQUEADA`.

## 1. Sistemas que se comparan (congelados)
- **Campeón** (`estado/campeon.json`, 26/10): 12 detectores, Platt por miembro, WBF, caja reajustada; segmentador
  U-Net ConvNeXt-T `exp005 r1_enc_convnext_t`; umbral del detector fijado en CBIS val a 1 FP/img, el mismo en todas las bases.
- **Candidato**: detector **E_V10** (10 Faster R-CNN EfficientNet-B5 Mammo-CLIP entrenados con CBIS + cajas de VinDr:
  `exp017_g2_05_5a29ab1d`, `exp017_g3_07_db1f1c00`, `exp022_top3_s2`, `exp022_top3_s3`, `exp042_vd_cut_s11/12/13`,
  `exp042_vd_top3_s4/5/6`; fusión y reajuste de `factores_digital.fundir_conjunto` + `C.reajustar`) + segmentador **`saml`**
  (A16 con el maestro SAM ViT-L, Kirillov et al., ICCV 2023, 10.1109/ICCV51070.2023.00371; `exp054_pseudo_sam/saml_s1..s4`; se reporta la media de
  las 4 semillas y, aparte, el conjunto **`c_saml`**). **Decisión de Pablo del 15/11 (recongelado el 16/11)**: el candidato oficial es
  **E_V10 + `c_saml`** = conjunto de `saml_s1..s4`, porque SAM ViT-L sí tiene fuente citable (regla 11) y rinde igual en validación que SAM 2.1.
  **`c_sam`** (maestro SAM 2.1, `sam_s1..s4`) queda como **ablación**: se calcula en validación (`SEGP=sam`), no en prueba, y las predicciones de la
  sección 4 ya no son las suyas. La réplica de A16 (semillas 5-6 con `sam`, `eval2.log`, 14/11 17:00) confirmó el efecto con SAM 2.1.
- Umbral del candidato: en CBIS, el de CBIS val a 1 FP/img. En cada base externa, el que da 1 FP/img en **su `val_ext`**
  (ya calculado en `eval_ev10/evaluar_seg.json`, claves `umbral_*`), aplicado sin cambios a `test_ext`. Se reporta también
  el candidato con el umbral de CBIS val en todas las bases (sin ninguna información de la base externa).

## 2. Datos que se abren
CBIS-DDSM prueba oficial; TOMPEI-CMMD `test_ext` (70 % de pacientes); CDD-CESM `test_ext` (70 %). Una sola pasada.

## 3. Cifras (por base y sistema)
- **Principal**: Dice de cascada con la detección de **mayor puntuación** (una masa no hallada cuenta 0).
- Secundarias: Dice con la mejor detección; Dice de las masas halladas; sensibilidad a 0,25 / 0,5 / **0,75** / 1 / 2 / 4 FP/img con tres criterios
  de acierto (centro dentro de la caja; **IoU ≥ 0,1**, convención de Garrucho et al. 2022, 10.1016/j.artmed.2022.102386; IoU ≥ 0,5); mAP50-95 y
  mAP50; F1 de borde.
- Añadidas el 16/11 (D2, antes de abrir; ninguna cambia las cifras anteriores): **AUC de la FROC normalizada** en FP/img ∈ [0, 1] (área bajo
  sensibilidad frente a FP/img entre 0 y 1; exacta, la sensibilidad es una escalera; criterios centro, IoU ≥ 0,1 e IoU ≥ 0,5); **IoU de máscaras** y
  **distancia de Hausdorff al 95 % (HD95)** de las masas halladas con la detección de mayor puntuación que acierta (en **píxeles de la ventana de
  evaluación**: 512 × 512 px = 3 veces el lado de la caja detectada, no píxeles de la mamografía; predicción vacía = diagonal, 724 px). Todas con
  IC 95 % por bootstrap de pacientes (FROC: 2.000 réplicas; el resto 5.000). Implementación y pruebas: `tests/test_autonomo_metricas_d2.py`.
- Diferencia candidato − campeón pareada por masa, IC 95 % por bootstrap de pacientes (5.000 réplicas).

## 4. Predicciones registradas (con el candidato `c_saml`; reescritas el 16/11 con la validación de `exp057_prueba_unica_saml/val/tabla.md`)
Las predicciones del 14/11 eran las de `c_sam` (SAM 2.1; −0,005 / +0,092 / +0,069 en CBIS / TOMPEI / CDD-CESM). Con el candidato oficial `c_saml` la
validación da lo siguiente (comparación registrada: candidato con su regla (b) frente a campeón con la regla (a)):

| Base | Candidato `c_saml` − campeón en validación | Predicción en prueba | Se confirma si |
|---|---|---|---|
| CBIS prueba | −0,002 [−0,020; +0,016] | entre −0,02 y +0,01 | el IC incluye 0 o es positivo |
| TOMPEI `test_ext` | +0,089 [+0,065; +0,113] | entre +0,05 y +0,10 | IC por encima de 0 |
| CDD-CESM `test_ext` | +0,059 [+0,029; +0,095] | entre +0,02 y +0,09 | IC por encima de 0 |

Los intervalos de predicción no cambian respecto a los del 14/11: las cifras de `c_saml` caen dentro de ellos (las diferencias con respecto a
`c_sam` son +0,003 / −0,003 / −0,010). Refutación: IC que cruza 0 en TOMPEI `test_ext`, o pérdida en CBIS prueba con IC por debajo de −0,02. Se reporta igual.

## 5. Lo que NO se hace después de abrir
No se reentrena, no se cambia de miembros, de umbral ni de segmentador, y no se elige entre variantes con las cifras de prueba.
Cualquier análisis posterior sobre la prueba se etiqueta como exploratorio.

## 6. Pendiente antes de abrir (tareas para Opus/Sonnet; no requieren diseño)
1. `evaluar_seg` y `factores_digital` leen hoy solo `val`/`val_ext`. Añadir `--rol test` protegido por
   `estado/PRUEBA_DESBLOQUEADA` (el patrón de la guarda está en `externas/evaluar_campeon.py`); prueba unitaria de que sin el
   archivo lanza error.
2. Predecir los 10 miembros de E_V10 en los tres conjuntos de prueba (`factores_digital predecir`, `externas/cdd_cesm.py`).
3. Un solo guion `scripts/prueba_unica.sh` que produzca la tabla de la sección 3 y la guarde con la fecha y el `git rev-parse HEAD`.
4. Comparación con la literatura en la misma prueba de CBIS (MassSeg 0,700; ver `docs/novedad.md`), indicando en cada cifra
   si usa región anotada (ayuda geométrica, A14) o cascada completa.

## 7. Enmiendas propuestas por el planificador semanal (15/11/2026; pendientes de Pablo, como todo el documento)
Ninguna usa datos de prueba. Se proponen **antes** de abrir para que el resultado no admita dos lecturas.
1. **Un solo sistema principal.** La sección 1 nombra dos versiones del segmentador (media de 4 semillas y conjunto `c_sam`). El sistema del
   candidato es **E_V10 + `c_saml`** (SAM ViT-L, conjunto de `saml_s1..s4`; redactado el 15/11 con `c_sam`, corregido el 16/11 tras D1; `c_sam`, SAM 2.1,
   queda como ablación); las predicciones de la sección 4 son las de `c_saml`. La media de semillas sueltas
   se reporta solo como secundaria (dispersión entre semillas).
2. **Misma regla de umbral para los dos sistemas.** Hoy el campeón va con el umbral de CBIS val y el candidato con el de cada `val_ext`. Se
   reportan los dos sistemas con las dos reglas (tabla 2 × 2 por base externa): (a) umbral de CBIS val trasladado, sin información de la base
   externa; (b) umbral que da 1 FP/img en la `val_ext` de esa base. La comparación de la sección 4 (candidato con (b) frente a campeón con (a)) se
   mantiene como está registrada; **antes de abrir** hay que añadir a la sección 4 la diferencia en validación a igualdad de regla (b) con la métrica
   principal (con mejor detección ya se midió: +0,086 [+0,063; +0,111] en TOMPEI, H-5) y su predicción.
3. **Descomposición registrada (para poder atribuir el resultado).** Además de candidato − campeón, en cada base:
   (i) *efecto del detector* = E_V10 + segmentador del campeón − campeón (validación, mayor puntuación: TOMPEI +0,059; CDD-CESM +0,036; CBIS −0,005);
   (ii) *efecto del segmentador (A16)* = E_V10 + `c_saml` − E_V10 + segmentador del campeón (las cifras de validación citadas aquí, TOMPEI ≈ +0,03; CBIS ≈ 0;
   CDD-CESM ≈ +0,03, son de la **ablación `c_sam` (SAM 2.1)**, calculadas el 15/11; las de `c_saml` están en `exp057_prueba_unica_saml/val/tabla.md`).
   Predicción para `test_ext` de TOMPEI: (i) entre +0,03 y +0,08 con IC por encima de 0; (ii) entre 0 y +0,03, **puede cruzar 0** (se eligió
   tras siete intentos sobre las mismas 320 masas de `val_ext`; es el contraste con más riesgo de optimismo). El aporte del detector (H4) se
   confirma o refuta con (i); A16 con (ii). Se reportan los dos aunque salgan distintos.
4. **Base primaria y secundaria.** La confirmación se decide en TOMPEI `test_ext`. CDD-CESM `test_ext` (176 masas) es secundaria para el detector y
   **no** sirve para juzgar contornos (en validación la elipse inscrita en la caja supera a cualquier segmentador: el Dice allí premia el trazo
   redondeado). CBIS prueba es la comprobación de no pérdida en película.
5. **Congelado demostrable.** Antes de crear `estado/PRUEBA_DESBLOQUEADA`: fichero `estado/congelado.json` con el `sha256` de los 10 `best.pt` de
   E_V10, de `sam_s1..s4`, de los parámetros de Platt/fusión y de los umbrales, y el `git rev-parse HEAD`; `scripts/prueba_unica.sh` se niega a correr
   si algún `sha256` no coincide. Ensayo general obligatorio: el mismo guion sobre `val`/`val_ext` debe reproducir las cifras de validación de la
   sección 4 (±0,001) antes de pedir el desbloqueo.
6. **Fuente del maestro.** SAM 2.1 no tiene hoy fuente que cumpla la regla 11 (`docs/novedad.md`, 15/11). Pablo/Noel deciden antes de abrir si se
   acepta, o si el candidato pasa a usar el maestro SAM ViT-L (`saml`, ICCV 2023) **solo si** `eval6b.log` muestra que rinde igual en validación.
   Ese cambio, si se hace, se hace antes de abrir y se anota aquí; después no.
   **Dato para decidir (15/11, `exp054_pseudo_sam/eval6b.log`, 4 semillas, validación)**: `saml` − `ev4` en TOMPEI cascada +0,011 [+0,005; +0,017],
   igual que `sam` (+0,011 [+0,006; +0,017]); `saml` − `sam` −0,000 en TOMPEI, +0,002 en CBIS, −0,011 en CDD-CESM (42 masas). Rinden igual donde se
   puede medir. Si se cambia de maestro, el candidato sería E_V10 + conjunto de `saml_s1..s4` y habría que recalcular en validación las cifras de la
   sección 4 antes de abrir.
   **Resuelto el 16/11 (D1): Pablo decidió el 15/11 adoptar SAM ViT-L; el candidato oficial es `c_saml`** y las cifras de la sección 4 están recalculadas
   en validación. SAM 2.1 queda como ablación.

## 8. Estado al 16/11/2026: candidato recongelado con `c_saml`, todo listo salvo el desbloqueo
*(Lo escrito el 15/11 sigue más abajo como historia; donde difiere, vale este bloque.)*

**Actualización del 16/11 (D1 y D2)**
- **Candidato oficial = E_V10 + `c_saml`** (decisión de Pablo, 15/11). `scripts/prueba_unica.sh` usa `SEGP=saml` por defecto; `SEGP=sam` ensaya la
  ablación `c_sam` y `OUT=<carpeta>` elige la salida (por defecto `exp057_prueba_unica_$SEGP`; el guion se niega a repetir un `val` que ya tiene `tabla.json`).
  `prueba_unica.py` trae `OFICIAL = "saml"`: `SEG`, `CONJUNTO` y el congelado oficial (`estado/congelado.json`) salen de ahí; la ablación congela en
  `<out>/congelado.json`.
- **Ensayo general nuevo** (`exp057_prueba_unica_saml/val/tabla.md`, copia en `docs/ensayo_prueba_val.md`; `SEGP=saml` por defecto, 08:07-08:32): reproduce a
  cuatro decimales las cifras de `exp055_prueba_unica_saml` (candidato `c_saml` 0,6884 / 0,7125 / 0,6155 y campeón 0,6903 / 0,6238 / 0,5562 en CBIS / TOMPEI /
  CDD-CESM; Dice de mayor puntuación con la regla de cada caso) y las 231 cifras comunes de `tabla.json` coinciden dentro de 5·10⁻⁵. Las tres bases están en
  el log (`grep -c "c_saml *cascada todas"` = 3 en las cuatro corridas). Ablación `c_sam`: `exp057_prueba_unica_sam/val/tabla.md`.
- **`estado/congelado.json` regenerado** (16/11 08:32, git `f59fa753`, código de las métricas en `f53564a`): 43 archivos, ahora con `c_saml/saml_s1..s4/best.pt`;
  umbrales idénticos a los del 15/11 (no dependen del segmentador): campeón 0,1372 / 0,1712 / 0,1174, E_V10 0,1234 / 0,1847 / 0,1139. `prueba_unica verificar`
  dice "congelado: todo coincide". El congelado anterior (`c_sam`) queda en `estado/congelado_c_sam_exp055.json`. **Referencia de código vigente: el `git_head` de `estado/congelado.json`
  (`f59fa753`).** Entre ese commit y HEAD (16/11) `git diff f59fa753 HEAD --stat -- src scripts` solo muestra documentación aparte y: `src/massfeat/autonomo/auditoria_exp022.py`
  (nuevo), `scripts/auditoria_exp022.sh`, `scripts/auditoria_exp022_ev7.sh`, `scripts/saml56.sh` (nuevos) y `scripts/tablas_tesis.py` (modificado); la prueba no importa
  ninguno (ni `prueba_unica.sh` ni `prueba_unica.py`). El día de la prueba, `git diff f59fa753 HEAD -- src scripts/prueba_unica.sh` debe seguir sin tocar nada que ella use.
- **Métricas D2 nuevas** (sección 3): sensibilidad a 0,75 FP/img, acierto por IoU ≥ 0,1, AUC de la FROC en [0, 1] FP/img, IoU y HD95 de las masas halladas, con IC 95 %
  por paciente. Todas se calculan en la misma corrida (`evaluar_seg` guarda los insumos en los `dice_por_masa_*.npz`); no cambian ninguna cifra anterior.
- **Cómo se ejecuta la prueba (P5)**: igual que más abajo (donde la salida citada del 15/11 era `exp055_prueba_unica/test`, hoy `exp057_prueba_unica_saml/test`); la tabla queda en `exp057_prueba_unica_saml/test/tabla.md` y el `val` que se congela es el de
  `exp057_prueba_unica_saml`.

### Estado al 15/11/2026 08:35 (ronda Fable de las 08:00; con el candidato `c_sam`, histórico)
La sección 6 (puntos 1 a 3) y las enmiendas 1, 2, 3 y 5 están implementadas y ensayadas **en validación**. Ninguna prueba se ha leído.

**Qué hay**
- Guarda única: `massfeat/autonomo/roles.py`. `--rol test` existe en `evaluar_seg`, `factores_digital predecir`, `cdd_cesm predecir`,
  `evaluar_campeon` y `prueba_unica tabla`; sin `estado/PRUEBA_DESBLOQUEADA` todos lanzan `ErrorPruebaBloqueada` antes de leer nada
  (`tests/test_autonomo_roles.py`). En prueba no se ajusta nada: umbrales y Platt se leen de la corrida de validación (`--congelado`).
- `scripts/prueba_unica.sh val|test` y `massfeat/autonomo/prueba_unica.py` (`congelar`, `verificar`, `tabla`).
- `estado/congelado.json` (15/11 08:32, git `a014ee24`): `sha256` de 43 archivos (10 detectores de E_V10 con su YAML, `sam_s1..s4`, segmentador y 12
  miembros del campeón, `summary.json` y `final_predictions.npz` del campeón, y los 4 `evaluar_seg.json` de validación con umbrales y Platt).
  Umbrales congelados: campeón 0,1372 (CBIS val), 0,1712 (TOMPEI `val_ext`), 0,1174 (CDD-CESM `val_ext`); E_V10 0,1234 / 0,1847 / 0,1139.
- **Ensayo general** (`exp055_prueba_unica/val/tabla.md`, copia en `docs/ensayo_prueba_val.md`): reproduce las cifras del 14/11 con cuatro decimales
  (candidato 0,6854 / 0,7157 / 0,6251; campeón 0,6903 / 0,6238 / 0,5562; diferencias registradas −0,005 / +0,092 / +0,069).

**Sección 4 completada (enmienda 2): diferencias en validación a igualdad de regla, métrica principal, y su predicción** (propuesta, pendiente de Pablo)

*Esta tabla conserva las cifras de la **ablación `c_sam` (SAM 2.1)** del 15/11; con el candidato oficial `c_saml` valen las de la sección 4 y las de
`exp057_prueba_unica_saml/val/tabla.md`.*

| Base | Contraste (ablación `c_sam` (SAM 2.1)) | Validación | Predicción en prueba | Se confirma si |
|---|---|---|---|---|
| TOMPEI | candidato − campeón, regla (b) (1 FP/img en `val_ext` los dos) | +0,123 [+0,097; +0,149] | entre +0,07 y +0,13 | IC por encima de 0 |
| TOMPEI | candidato − campeón, regla (a) (umbral de CBIS val los dos) | +0,120 [+0,096; +0,144] | entre +0,07 y +0,13 | IC por encima de 0 |
| TOMPEI | (i) detector, regla (b) | +0,091 [+0,066; +0,116] | entre +0,05 y +0,10 | IC por encima de 0 |
| TOMPEI | (ii) segmentador, regla (b) | +0,033 [+0,025; +0,040] | entre 0 y +0,035; puede cruzar 0 | se reporta tal cual |
| CDD-CESM | candidato − campeón, cualquiera de las dos reglas | +0,069 [+0,038; +0,107] | entre +0,02 y +0,09 | IC por encima de 0 |
| CBIS | candidato − campeón (una sola regla) | −0,005 [−0,023; +0,013] | entre −0,02 y +0,01 | el IC incluye 0 o es positivo |

Lo que el ensayo enseña sobre la comparación registrada en la sección 4 (candidato con (b) frente a campeón con (a)): **era conservadora**. Con el
umbral de CBIS val trasladado, el campeón trabaja en TOMPEI a 1,38 FP/img y E_V10 a 1,85; con (b) los dos a 1,00. A igualdad de regla la diferencia en
TOMPEI es +0,12, no +0,09, y el efecto del detector +0,09, no +0,06 (las cifras "+0,059 del detector" de la enmienda 3 mezclaban reglas). La
comparación principal que se propone para la tesis es la de **regla (b)**: mismos FP/img, umbral fijado sin mirar la prueba. La registrada se reporta igual.
El contraste (ii) de esta tabla (ablación `c_sam`) es `c_sam` frente al segmentador del campeón (receta nueva + A13 + A16 + conjunto de 4), no el efecto propio de las
pseudo-máscaras, que es +0,013 [+0,004; +0,021] con semillas (`docs/mapa_tesis.md`, sección 11) y no se puede medir en prueba sin evaluar más modelos.

**Avisos**
- F1 de borde (tolerancia 3 px en la ventana de 512, detección de mayor puntuación): en CBIS val el candidato queda **por debajo** del campeón
  (0,158 frente a 0,193) con el mismo Dice; en TOMPEI por encima (0,224 frente a 0,138). Es secundaria, pero se reportará: en película `c_sam` traza
  bordes algo peores.
- El camino `--rol test` no se puede ensayar de punta a punta sin leer la prueba. Está cubierto por pruebas unitarias con archivos simulados y el
  guion se puede relanzar si se corta (las predicciones quedan en disco; solo se niega a repetir cuando ya existe `test/tabla.json`).
- `congelado.json` guarda el `git rev-parse HEAD` del ensayo; el día de la prueba `procedencia.txt` guarda el de ese momento. Entre ambos no debe
  haber cambios en `src/massfeat` (`git diff a014ee24 HEAD -- src` debe salir vacío o solo con documentación; vale hoy la referencia `f59fa753` de `estado/congelado.json`, ver arriba).
- Si Pablo/Noel cambian el maestro a SAM ViT-L (enmienda 6), hay que editar `SEG` en `prueba_unica.py` y los `sam_s*` del guion, y repetir
  `scripts/prueba_unica.sh val` (25 min) para rehacer el congelado **antes** de desbloquear.

**Cómo se ejecuta (P5, una sola vez, tras crear Pablo `estado/PRUEBA_DESBLOQUEADA`)**: `tmux new-session -d -s prueba_unica "bash
scripts/prueba_unica.sh test > /tmp/prueba_unica.out 2>&1"`. Pasos: verifica los `sha256`; predice E_V10 y el campeón en CBIS `test`, TOMPEI y
CDD-CESM `test_ext` (unas 2-3 h de GPU); cuatro corridas de `evaluar_seg`; tabla en `exp057_prueba_unica_saml/test/tabla.md` (salida por defecto de `scripts/prueba_unica.sh`; el 15/11 era `exp055_prueba_unica/test`). Terminado cuando la última
línea de `test/tabla.log` es `TERMINADO_OK test ...`.

**Dato para la enmienda 6 (histórico, 15/11 08:57; `SEGP=saml scripts/prueba_unica.sh val`, `exp055_prueba_unica_saml/val/tabla.md`; validación)**. El candidato
alternativo E_V10 + conjunto de `saml_s1..s4` (maestro SAM ViT-L, ICCV 2023) frente al del protocolo (E_V10 + `c_sam`, maestro SAM 2.1), Dice de mayor
puntuación:

| Base | `c_sam` (protocolo) | `c_saml` (alternativa) | `c_saml` − campeón, regla (b) |
|---|---|---|---|
| CBIS val | 0,685 | 0,688 | −0,002 [−0,020; +0,016] |
| TOMPEI val_ext, regla (b) / (a) | 0,716 / 0,744 | 0,713 / 0,740 | +0,120 [+0,094; +0,147] |
| CDD-CESM val_ext | 0,625 | 0,615 | +0,059 [+0,029; +0,095] |

Rinden igual donde se puede medir (diferencias de 0,003 en CBIS y TOMPEI; 0,010 en las 42 masas de CDD-CESM). **Si se cambia el maestro por el citable,
el aporte no cambia.** El congelado de la alternativa ya existe (`exp055_prueba_unica_saml/congelado.json`); para adoptarla basta lanzar la prueba con
`SEGP=saml` y decirlo aquí **antes** de desbloquear. No se ejecutan las dos variantes en prueba: una sola, la que Pablo/Noel elijan.

## 9. Enmienda 4 — decisiones finales de Pablo antes de abrir (21/11/2026, sesión interactiva)

Pablo ordenó abrir la prueba el 21/11/2026 ("Abre la prueba, nos vamos con esta versión de tesis"; Noel está al tanto). Lo siguiente se registra
**antes** de crear `estado/PRUEBA_DESBLOQUEADA` y de leer ninguna prueba. Las cifras de referencia son de validación (`exp064_e4_saml/val/tabla.md`,
`exp064_e4_saml/inbreast/val/tabla.md`, `exp064_e4_saml/dice_condicionado.json`).

1. **Sistema de la tesis: E_4 + `c_saml`.**
   - Los 4 detectores son `exp042_vd_cut_s11`, `exp042_vd_cut_s13`, `exp042_vd_cut_s12` y `exp042_vd_top3_s4`. El segmentador `c_saml` no cambia.
   - Pablo pidió 4 detectores el 18/11, por costo computacional, **antes** de que existiera ninguna cifra de E_4.
   - La regla de elección quedó escrita en `scripts/e4_saml_val.sh` antes de evaluar la cascada: los 4 mejores por la sensibilidad media de la FROC de CBIS val en `exp041/tabla.csv`, entre los 6 con VinDr que nunca midieron CBIS test.
   - Ninguno de los 4 tiene exposición previa a la prueba, lo que resuelve D5 para el sistema de la tesis.
   - Umbrales, Platt y fusión: los de `exp064_e4_saml/val/ev10_{cbis,propio}/evaluar_seg.json`, aplicados sin cambios.
   - Congelado: `estado/congelado_e4.json` y, para INbreast, `estado/congelado_e4_inbreast.json`.
2. **E_V10 + `c_saml`**, el candidato registrado el 16/11, se evalúa igual con `scripts/prueba_unica.sh test` (`estado/congelado.json`) y se reporta como **análisis secundario**.
   - Sus predicciones de la sección 4 se cotejan tal cual.
   - La exposición de 3 de sus miembros a CBIS test (D5) queda declarada.
3. **Análisis primario**: Dice de cascada con la detección de mayor puntuación (acierto por centro; masa no hallada = 0), con la **regla (b) en los dos sistemas**: umbral de 1 FP/img fijado en la validación de cada base.
   - Se reporta también la comparación registrada en la sección 4 (candidato con (b) frente a campeón con (a)) y la regla (a) en ambos.
   - Diferencia pareada por masa, IC 95 % por bootstrap de pacientes.
4. **CBIS: no inferioridad con δ = 0,02**, decidido sin mirar la prueba. Es la opción (iii) del punto 1 de `docs/sesion_apertura_prueba.md` §0.
   - Se confirma si el extremo inferior del IC de E_4 − campeón es > −0,02.
   - Se refuta si el IC completo está por debajo de −0,02.
   - Entre ambos, el resultado es no concluyente y se reporta tal cual.
5. **INbreast `test_ext`** (83 masas; partición por paciente del 16/11) entra como **cuarta base**, evaluada una sola vez con el sistema congelado y reportada sea cual sea el resultado.
   - Pablo indica que su uso en investigación no requiere un permiso adicional para la tesis; si se publica como artículo, el permiso se tramitará.
   - Evaluación: `scripts/inbreast_evaluar_seg.py --rol test`, con los umbrales de `exp059_inbreast/val` (E_V10) y `exp064_e4_saml/inbreast/val` (E_4).
6. **Predicciones registradas para E_4 + `c_saml`** (regla (b) en ambos):

| Base | E_4 − campeón en validación | Predicción en prueba | Se confirma si |
|---|---|---|---|
| CBIS prueba | +0,006 [−0,018; +0,030] | entre −0,02 y +0,02 | IC inferior > −0,02 (no inferioridad) |
| TOMPEI `test_ext` | +0,115 [+0,091; +0,139] | entre +0,05 y +0,13 | IC por encima de 0 |
| CDD-CESM `test_ext` | +0,067 [+0,035; +0,106] | entre +0,02 y +0,10 | IC por encima de 0 |
| INbreast `test_ext` | +0,034 [+0,008; +0,069] | entre 0 y +0,07 | IC por encima de 0 |

   **Refutación:** IC que cruza 0 en TOMPEI `test_ext`, o IC de CBIS completo por debajo de −0,02. Se reporta igual.

7. **Secundarias de la tesis**, todas calculables desde los `.npz` de `evaluar_seg` sin elegir nada (`scripts/e3_dice_condicionado.py --rol test`):
   - **Fase 1 sola:** sensibilidad a 0,75 y 1 FP/img (IoU ≥ 0,1 e IoU ≥ 0,5), AUC de la FROC en [0, 1], mAP50 y mAP50-95.
   - **Fase 2 sola:** Dice condicionado con las mismas cajas de E_4 y Dice con la caja anotada, más HD95.
   - **Reparto** entre Fase 1 y Fase 2.
8. **`exp056`**, la descripción en TOMPEI `test_ext` y fuera del sistema: excepción declarada, opción (i). No se escribirá que TOMPEI `test_ext` no se leyó nunca.
9. **Predicciones de las enmiendas 2 y 3** (formuladas con `c_sam`): cuentan como registradas, opción (i), y se cotejan contra los dos intervalos de (i).
10. **Redacción:** "otra base digital", opción (i). **Criterio principal:** acierto por centro, opción (i). El Dice de cascada por IoU (`r2_dice_iou.py`) **no** se ejecuta en prueba: queda sin registrar.
11. **Después de abrir** no se cambia nada (sección 5). Cualquier análisis no listado aquí es exploratorio.
12. **Incidencia de ejecución (21/11/2026, 23:02)**: la primera pasada de `scripts/prueba_unica.sh test` se detuvo al predecir el campeón en TOMPEI `test_ext`. Sus 3 miembros Ultralytics (YOLO11, RT-DETR) necesitan `ultralytics`, que solo está en `.venv-yolo`. En validación sus predicciones ya estaban guardadas en disco y nunca se cargó la librería.
    - **Antes del corte** solo se habían guardado predicciones: las de los 10 miembros de E_V10 y las de 8 miembros Faster R-CNN del campeón. No se calculó ninguna métrica ni se leyó ningún resultado.
    - **Corrección:** los pasos del campeón usan `.venv-yolo`, que tiene ultralytics 8.4.184, la misma versión con la que se entrenaron, y comparte el resto de paquetes con `.venv`.
    - **Qué no cambia:** sistema, pesos, umbrales y orden de los pasos. Las predicciones ya guardadas se reutilizan. Los congelados se verifican de nuevo al reanudar.
    - **Segunda parada, 23:24:** la misma falta de `ultralytics` en `cdd_cesm predecir --out $DET/cesm`, que además de los miembros de E_V10 calcula la fusión del campeón en esa carpeta. Se le aplicó la misma corrección. Tampoco se había calculado ninguna métrica.
