# N7: Dice de cascada de conjuntos de 10 Faster R-CNN sin VinDr (variabilidad del contraste (i) a nivel de sistema)

Cierra el marcador `[CÁLCULO PENDIENTE: Dice de cascada de conjuntos de 10 Faster R-CNN sin VinDr ...]` de `docs/capitulo_metodos.md` §4.1. **Solo validación** (CBIS val, TOMPEI `val_ext`, CDD-CESM `val_ext`); no se toca ninguna prueba, `test_ext` ni VinDr `test`; no cambia el sistema congelado ni elige nada. Código: `scripts/n7_sin_vindr_cascada.py`, prueba `tests/test_n7_sin_vindr_cascada.py`; cifras en `exp070_n7_sin_vindr_cascada/` (`n7.json`, `n7.md`, `res/<sistema>__<base>.{json,npz}`, `conjuntos.json`, `ejecutar.log`).

## Qué se calcula

Complementa R1.4 (`docs/r1_sin_vindr.md`, sensibilidad y FROC de los mismos conjuntos) a nivel de **sistema**. Para cada conjunto: fusión idéntica a la de E_V10 (`factores_digital.fundir_conjunto`: Platt por miembro ajustado en CBIS val, pesos uniformes, WBF IoU 0,55), reajuste de cada caja con la máscara del segmentador del campeón (`cascada_val.reajustar`), segmentador del campeón, Dice de la detección de mayor puntuación que acierta cada masa (no hallada = 0), umbral de 1 FP/img de la propia validación de cada base (regla (b) `propio`; en CBIS val coincide con la (a)). Es el camino de `evaluar_seg --detecciones --regla propio` (modelo `campeon`, serie `cascada_top`), es decir, el "intermedio" de `exp057_prueba_unica_saml/val/tabla.json` con otro detector.

**Conjuntos.** Los mismos 30 de R1.4 (`exp062_r1_sin_vindr`; 13 EfficientNet-B5 Mammo-CLIP con `vindr = 0` en `exp041_factores_digital/tabla.csv`, subconjuntos de 10, `numpy.default_rng(20261117)`). La regla se fijó antes de ver ningún Dice sin VinDr (`decision_conjuntos.txt`): usar los 30 si 30 veces el tiempo medido de E_V10 en las tres bases cabía en 2 h; si no, los 10 primeros (s00-s09). Medido en la reproducción de E_V10: 39 + 118 + 25 = 182 s por conjunto, 91 min para 30; se usaron los **30**. (El tiempo real fue algo mayor, 1 h 51 min en una H200, GPU 0, 08:08-09:59 del 20/11, porque los conjuntos nuevos no reutilizan las ventanas en caché; no cambió la decisión.) Ningún conjunto incluye miembros con `vindr = 1` (prueba unitaria sobre `tabla.csv`).

## Reproducción del intermedio oficial

Con este mismo código, E_V10 + segmentador del campeón da **exactamente** (diferencia 0,0000, tolerancia pedida ±0,001) el intermedio de la tabla oficial, regla `propio`: Dice de mayor puntuación 0,6854 (CBIS val), 0,6832 (TOMPEI), 0,5915 (CDD-CESM), y la sensibilidad al umbral 0,871 / 0,906 / 0,881 (`n7.json`, clave `reproduccion`).

## Resultado (Dice de mayor puntuación; masa no hallada = 0)

| Base | Campeón (oficial) | E_V10 (intermedio) | Sin VinDr: media ± DE (30) | Sin VinDr: rango | E_V10 − conjunto: media [mín.; máx.] | E_V10 supera a | Efecto (i) oficial [IC 95 %] | (conjunto sin VinDr) − campeón: media [mín.; máx.] |
|---|---|---|---|---|---|---|---|---|
| CBIS val (202 masas) | 0,690 | 0,685 | 0,679 ± 0,003 | 0,673-0,686 | +0,006 [−0,001; +0,013] | 28 de 30 | −0,005 [−0,023; +0,012] | −0,011 [−0,018; −0,004] |
| TOMPEI `val_ext` (320 masas) | 0,593 | 0,683 | 0,535 ± 0,012 | 0,509-0,558 | +0,148 [+0,125; +0,175] | 30 de 30 | +0,091 [+0,066; +0,116] | −0,058 [−0,084; −0,035] |
| CDD-CESM `val_ext` (42 masas) | 0,556 | 0,591 | 0,544 ± 0,005 | 0,532-0,555 | +0,047 [+0,036; +0,059] | 30 de 30 | +0,035 [+0,018; +0,055] | −0,012 [−0,024; −0,001] |

Campeón con regla (b) `propio` en TOMPEI (0,593; con la regla `cbis` serían 0,624) y CDD-CESM; en CBIS val las dos reglas coinciden. El "efecto (i) oficial" es intermedio − campeón de `exp057_prueba_unica_saml/val/tabla.json` (`(i) detector (propio)`). Sensibilidad al umbral (1 FP/img propio) de los conjuntos sin VinDr: CBIS 0,851-0,866 (E_V10 0,871); TOMPEI 0,725-0,791 (E_V10 0,906); CDD-CESM 0,881 en todos (E_V10 0,881). E_V10 − media de los 30 por masa, IC 95 % por paciente (2000 réplicas): CBIS +0,006 [−0,012; +0,025], TOMPEI +0,148 [+0,119; +0,178], CDD-CESM +0,047 [+0,023; +0,075].

## Interpretación

1. En TOMPEI el efecto (i) de +0,091 es unas siete veces la desviación entre conjuntos sin VinDr (DE 0,012; rango 0,049) y E_V10 supera a los 30 conjuntos, por 0,125 a 0,175 de Dice: la mejora no es una realización afortunada de E_V10 ni se explica por elegir 10 detectores cualquiera de los 13 sin VinDr. En CDD-CESM ocurre lo mismo (30 de 30; DE 0,005), con efecto menor. En CBIS val la diferencia es pequeña (+0,006; 28 de 30), como el efecto (i) oficial (−0,005, IC que incluye 0).
2. Ningún conjunto sin VinDr alcanza al campeón en las bases digitales (−0,058 en TOMPEI de media): sin cajas de VinDr, 10 Faster R-CNN EfficientNet-B5 quedan por debajo de los 12 detectores del campeón (que ya incluye 2 miembros con VinDr). Por eso E_V10 − sin VinDr (+0,148 en TOMPEI) es mayor que el efecto (i) (+0,091): el campeón (0,593) está por encima de los conjuntos sin VinDr (0,535).
3. La dispersión por la elección de miembros no cuestiona H4 en ninguna base digital, y el efecto (i) no es un contraste de VinDr contra "sin VinDr" a igual conjunto de miembros; esa comparación es esta tabla (E_V10 − sin VinDr).

## Límites

- Los 30 conjuntos salen de solo 13 detectores (cada par comparte al menos 7 miembros), por lo que su DE subestima la variabilidad de reentrenar; es la variabilidad de la elección de miembros entre los guardados, no de las semillas de entrenamiento. E_V10 es un único conjunto (no se reentrenó nada: sin GPU de entrenamiento).
- Las predicciones de los 13 detectores sin VinDr en CDD-CESM se hicieron en CPU, fp32 (R1.4, `exp062_r1_sin_vindr/cesm`), y las de E_V10 en GPU; R1.4 midió que cambia una masa a 1 FP/img y ~0,003-0,005 de AUC en un miembro de E_V10, y aquí la sensibilidad al umbral es idéntica (0,881) en todos los conjuntos. CDD-CESM tiene 42 masas (22 pacientes con masa): la DE entre conjuntos es mucho menor que la incertidumbre de la base.
- Los miembros de los conjuntos sin VinDr se eligieron mirando CBIS val (como todos los de `exp041`); E_V10 también. No hay comparación en prueba.
- Los umbrales y el Platt se recalculan en validación para cada conjunto (no hay "congelado" para estos sistemas); el sistema congelado no se tocó (`prueba_unica verificar`: "congelado: todo coincide").
