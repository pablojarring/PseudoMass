# Sesión de apertura de la prueba única (P5): guía para Pablo (16/11/2026)

Documento de trabajo para la sesión interactiva. **No modifica** `docs/protocolo_prueba.md` (congelado) ni `estado/`. Todo lo que aquí se propone como
texto del protocolo vale solo si Pablo lo aprueba **antes** de crear `estado/PRUEBA_DESBLOQUEADA`. Nada de lo de abajo se ha ejecutado sobre la prueba;
las cifras citadas son de validación (`docs/auditoria_prueba_exp022.md`, `exp057_prueba_unica_saml/val/tabla.json`).

Orden sugerido de la sesión: (1) decidir D5 y pegar la enmienda; (2) decidir INbreast; (3) resolver las incoherencias de la sección 5; (4) recorrer la lista
de la sección 3; (5) tener a mano las predicciones de la sección 4.

*Actualización del 18/11:* la sección 0 (abajo) reúne las decisiones pendientes con una recomendación por punto; las secciones 1 a 5 siguen como estaban el 16/11, salvo que en la sección 2 los datos de D4 están desactualizados (ver el punto 4 de la sección 0).

---

## 0. Decisiones pendientes antes de abrir (estado al 18/11)

Resumen de lo que Pablo tiene que contestar en la sesión. Cada punto: la pregunta exacta, las opciones, la recomendación del agente (es una recomendación, no una decisión), el documento de origen y el archivo que cambia según la respuesta. Nada de esto se ha ejecutado ni editado: `docs/protocolo_prueba.md`, `REGLAS.md`, `PLAN.md` y `estado/` no se han tocado, y ningún archivo de `estado/congelado.json` cambia con ninguna de las respuestas. **Bloquean la apertura:** 1 a 5 y 7 (si se elige registrar IC o código nuevo). **No la bloquean:** 6 y 8 (afectan solo a la redacción de la tesis). El punto 9 (erratas) se declara en la misma enmienda que los puntos 1 a 5 y no cambia ninguna predicción.

1. **a) Margen de no inferioridad δ en CBIS prueba.**
   - *Pregunta.* ¿Se sustituye el criterio registrado de CBIS ("se confirma si el IC incluye 0 o es positivo"; refutación: IC completo por debajo de −0,02) por una no inferioridad con margen explícito δ, fijado ahora, antes de abrir y sin mirar la prueba? ¿Con qué δ y sobre qué IC?
   - *Opciones.* (i) Dejar el criterio registrado, que confirmaría "no pérdida" aunque el IC llegara a −0,05. (ii) δ = 0,01 (la tolerancia del criterio de campeón). (iii) **δ = 0,02**. (iv) δ = 0,03 (el ejemplo de `docs/revision_capitulo.md` M8). Redacción tipo para (iii): confirmada si el extremo inferior del IC 95 % de candidato − campeón es > −0,02; refutada si el IC completo está por debajo de −0,02 (la refutación ya registrada); entre ambas, no concluyente y se reporta tal cual. Subpregunta: el IC de referencia, la diferencia pareada por masa con bootstrap de pacientes (la del protocolo) o la media por paciente; la otra se reporta como segunda lectura.
   - *Recomendación: (iii) δ = 0,02, IC pareado por masa y bootstrap de pacientes como primario.* Es el margen que el capítulo ya usa y coincide con el límite de refutación ya registrado, de modo que confirmar y refutar son los dos lados de la misma línea. 0,01 casi no se podría demostrar; 0,03 sería más laxo que la refutación ya registrada y permitiría un IC a la vez "confirmado" y "refutado" (por ejemplo [−0,028; −0,021]). Hay que decir en la enmienda que el margen no se eligió con la prueba y que la prueba de CBIS no es ciega (campeón completo y 3 miembros de E_V10 con métrica de prueba en disco, punto 2).
   - *Datos de validación (`docs/r1_contrastes.md` §1).* Candidato − campeón en CBIS val: por masa −0,002 [−0,020; +0,016]; por paciente −0,008 [−0,031; +0,011]; 56 pacientes a favor del campeón, 44 a favor del candidato y 4 empates. Es decir: con δ = 0,02 el extremo inferior por masa cae justo en el margen y el de la media por paciente queda por debajo.
   - *Potencia simulada (`docs/n1_potencia_ni.md`, exp065, solo validación; sustituye la estimación de M8).* Semiancho esperado del IC 95 % en la prueba (378 masas, 201 pacientes), mediana [P10; P90] de 4000 simulaciones: por masa 0,013 [0,010; 0,015]; por paciente 0,015 [0,011; 0,019]. Probabilidad de confirmar con δ = 0,02 si la diferencia real es 0 / −0,002 / −0,008: por masa 87 % / 79 % / 48 %; por paciente 68 % / 60 % / 37 %. Con δ = 0,01 no pasa de 36 %.
   - *Lectura.* La recomendación no cambia (δ = 0,02, por masa como primario). Con el análisis por paciente como primario, "no concluyente" sería lo más probable salvo efecto real ≈ 0 (32 %, 40 % y 63 % para esas tres diferencias). Pablo debe aceptar de antemano que "no concluyente" es un resultado posible, y el margen no se elige mirando la prueba.
   - *Origen.* `docs/r1_contrastes.md` §1; `docs/revision_capitulo.md` M8; `PLAN.md` R1 ("proponer a Pablo margen 0,02 antes de abrir").
   - *Cambia.* `docs/protocolo_prueba.md` §4 (fila de CBIS, sesión interactiva) y la nota de §7.4; después `docs/capitulo_resultados.md` (criterio de CBIS y amenaza 5, tarea P7). Ningún código.

2. **b) D5: exposición previa de tres miembros de E_V10 y análisis de sensibilidad E_V7.**
   - *Pregunta.* ¿Se pega la enmienda de la sección 1.1 de este documento (declarar que `exp017_g2_05`, `exp022_top3_s2` y `exp022_top3_s3` tienen CBIS test medido en octubre, y registrar E_V7 = E_V10 sin ellos como análisis de sensibilidad, con X = 0,01)? ¿Con registro previo (código antes de abrir) o como análisis posterior exploratorio?
   - *Opciones.* A: pegar la enmienda e implementar antes de abrir lo de 1.3 (`scripts/prueba_unica_ev7.sh`, `--rol` en `auditoria_exp022.py` con su prueba, `estado/congelado_ev7.json`). B: pegar solo la declaración y dejar E_V7 como exploratorio posterior, sin registro previo (menos fuerza). C: no declarar nada (no recomendable: el hecho ya consta en la auditoría).
   - *Recomendación: A.* La exposición solo puede inflar CBIS prueba; E_V7 con la regla de lectura fijada ahora contesta de antemano si hay ventaja por exposición, y en validación E_V7 se mueve ≤ 0,006 de Dice. El código toca solo `auditoria_exp022.py`, que la prueba no importa (sección 1.3, punto 4). Pablo debe además contestar la pregunta pendiente del texto: si en octubre vio las cifras de prueba de estos tres miembros por separado. **Corrección necesaria antes de pegar:** el texto de 1.1 dice que "TOMPEI-CMMD `test_ext` ... no se habían leído nunca"; hay que sustituirlo por "sin ninguna métrica de detección ni de segmentación" por lo que dice el punto 3 (`exp056`).
   - *Opción adicional (D): E_4 + c_saml como análisis de sensibilidad* (`exp064_e4_saml`, sesión interactiva del 18/11). 4 Faster R-CNN con VinDr que nunca vieron CBIS test (`cut_s11`, `cut_s13`, `cut_s12`, `top3_s4`), elegidos por la media de la sensibilidad de la FROC de CBIS val a 0,25/0,5/1/2 FP/img en `exp041/tabla.csv`. Validación, Dice de mayor puntuación, regla (b); E_4 (E_V10; campeón): CBIS 0,696 (0,688; 0,690), TOMPEI 0,707 (0,713; 0,593), CDD-CESM 0,623 (0,615; 0,556), INbreast 0,839 (0,840; 0,805) [INbreast: permiso en trámite]. Cifras leídas en `exp064_e4_saml/val/tabla.json` e `inbreast/val/tabla.json` (allí "candidato" y el rótulo "E_V10" son E_4; las de E_V10 salen de `docs/ensayo_prueba_val.md` y `docs/r2_dice_iou_tabla2.md`).
   - *Salvedad de D.* Es un análisis de sensibilidad a registrar antes de abrir, no un cambio de candidato: cambiar el candidato tras mirar `val_ext` otra vez sería elegir con `val_ext`. La regla de elección de los cuatro miembros está solo como comentario en `scripts/e4_saml_val.sh:3-10` y la lista va fijada a mano.
   - *Origen.* `docs/auditoria_prueba_exp022.md` (a) y (b); `PLAN.md` D5; sección 1 de este documento.
   - *Cambia.* `docs/protocolo_prueba.md` §7 (nuevo punto 7); con A, además `src/massfeat/autonomo/auditoria_exp022.py`, `tests/test_autonomo_auditoria.py`, `scripts/prueba_unica_ev7.sh` (nuevo), `estado/congelado_ev7.json` y `estado/registro.jsonl`, todo con commit antes de crear `PRUEBA_DESBLOQUEADA`. No cambia `prueba_unica.py` ni `congelado.json`.

3. **c) `exp056` y las filas `test_ext` de TOMPEI-CMMD.**
   - *Pregunta.* `exp056` (descripción de masas, 15/11, decisión de Pablo, fuera del candidato) leyó imágenes, máscaras y atributos de `test_ext` de TOMPEI-CMMD para entrenar cabezas lineales sobre DINOv2 congelado (675 filas; ningún detector ni segmentador, ninguna métrica, ningún peso guardado). La regla 2 de `REGLAS.md` dice que `test_ext` está "bloqueada" sin distinguir entre calcular métricas y entrenar. ¿Se acepta como excepción declarada, se rehace con particiones de `val_ext` o se excluye de la tesis?
   - *Opciones.* (i) Aceptarlo como excepción declarada a la regla 2, con la frase de `docs/r2_procedencia.md` §2 y sin evaluar nunca esas cabezas en `test_ext`. (ii) Rehacerlo solo con `val_ext` (295 filas: mucho menos entrenamiento). (iii) Excluir `exp056` de la tesis.
   - *Recomendación: (i).* No hay ninguna métrica de detección ni de segmentación sobre `test_ext`, `exp056` no aparece en `congelado.json` (0 apariciones), los pesos de `c_saml`, del campeón y de E_V10 son anteriores o ajenos a él, y rehacerlo pierde casi todo su valor. Coste: la prueba de detección y segmentación de TOMPEI sigue sin abrir, pero "`test_ext` no se leyó nunca" deja de ser cierto y no debe escribirse; ninguna cifra de descripción en TOMPEI cuenta como independiente. Conviene además versionar `desc_tompei.py` y `lanzar.sh` (hoy fuera de git) si se cita `exp056`.
   - *Origen.* `docs/r2_procedencia.md` §2; `docs/capitulo_resultados.md` (marcador de la sección 2.6 y punto 11 de las cifras pendientes); diario del 16/11 (pregunta sin respuesta).
   - *Cambia.* `docs/protocolo_prueba.md` §7 (nota de la excepción, junto a la enmienda del punto 2); `REGLAS.md` regla 2 (aclaración, Pablo); luego `docs/capitulo_resultados.md` sección 2.6 (tarea P7). Con (ii) o (iii), `docs/capitulo_resultados.md` (sección 2.6 y estratificación de §3.5, que usa solo las filas `val_ext` de `tabla_tompei.csv`).

4. **d) INbreast como cuarta base de la prueba [INbreast: permiso en trámite].**
   - *Pregunta.* ¿Se abre ya con las tres bases del protocolo (CBIS, TOMPEI, CDD-CESM) o se espera a tener INbreast como cuarta base? Y si se abre ya: ¿cómo se registra INbreast antes de abrir?
   - *Estado al 18/11 (cambia el diagnóstico de la sección 2).* D4 está hecha: copia de Kaggle descargada el 16/11, `externas/inbreast.py`, `exp059_inbreast/val/tabla.md` (`val_ext`: 32 masas, 15 pacientes con masa) y `test_ext` bloqueada (83 masas, 278 imágenes; `PLAN.md` D4). Sigue sin existir INbreast en `prueba_unica.py` (`BASES = ("cbis", "tompei", "cesm")`), el protocolo no lo menciona, la regla 4 de `REGLAS.md` impide cifras finales hasta confirmar el permiso, y el permiso de INESC Porto sigue en trámite.
   - *Opciones.* A: abrir con tres bases y no decir nada. B: esperar a cuatro bases (código en `prueba_unica.py`, ensayo, nuevo congelado, nueva enmienda y el permiso). **C: abrir con tres y registrar antes de abrir** que INbreast `test_ext` se evaluará una sola vez, con este mismo sistema congelado, solo después de confirmado el permiso, y se reportará sea cual sea el resultado, sin poder cambiar nada.
   - *Recomendación: C.* B retrasa P5 a P7 sin fecha, obliga a tocar código congelado (rompe "src igual al congelado") y depende de un permiso externo; con 83 masas aportaría IC anchos. A deja una segunda apertura con los resultados de las otras bases a la vista sin haberla declarado. C cuesta una frase.
   - *Origen.* Sección 2 de este documento; `PLAN.md` D4; `REGLAS.md` regla 4; `docs/r2_procedencia.md` §4.
   - *Cambia.* Con A o C: `docs/protocolo_prueba.md` (la frase de C, en la enmienda) y la línea 7 de las decisiones de `PLAN.md` ("no se abre hasta que D1-D4 estén hechas"; el agente no la edita sin orden). Con B: además `src/massfeat/autonomo/prueba_unica.py`, `scripts/prueba_unica.sh`, `estado/congelado.json` (regenerar) y el protocolo §2.

5. **e) Enmiendas 2 y 3: ¿cuentan como registradas sus predicciones, que se calcularon con `c_sam`?**
   - *Pregunta.* Las predicciones de las secciones 7 y 8 del protocolo (enmienda 3 con (i) y (ii) en 7.3, `fc1923a`, 15/11 06:19; enmienda 2 con su tabla, `08c4cc6`, 15/11 08:33) se escribieron con cifras de `c_sam`, antes de pasar al candidato oficial `c_saml` (`fdd23a3`, 16/11, con la validación a la vista, que reescribió solo la sección 4). ¿Cuentan como registradas?
   - *Opciones.* (i) Sí, marcadas como "formuladas con `c_sam`; los intervalos no se modificaron al pasar a `c_saml` y las cifras de `c_saml` caen dentro" (sección 4.2 de este documento). (ii) No: solo vale la sección 4; el resto pasa a exploratorio. (iii) Reformularlas ahora para `c_saml`, con fecha nueva.
   - *Recomendación: (i), con una decisión añadida sobre (i) detector en TOMPEI.* Tienen sello de git anterior a cualquier lectura de prueba y los intervalos son los mismos. Hay dos intervalos para (i) en TOMPEI: +0,03 a +0,08 (7.3) y +0,05 a +0,10 (sección 8); la validación da +0,091 con `c_sam` y con `c_saml`, que cae fuera del primero. Se propone declarar que (i) se coteja con los dos y se reporta contra ambos, en lugar de borrar uno. La sección 4 de este documento ya copia las tablas.
   - *Origen.* `docs/capitulo_resultados.md` (sección 8 del capítulo, línea ~710, marcador y punto 11); sección 4.2 y puntos 1-2 de la sección 5 de este documento.
   - *Cambia.* `docs/protocolo_prueba.md` §7.1, §7.3 y §8 (marcas y la nota "sustituido por `c_saml` el 16/11"); después el marcador de `docs/capitulo_resultados.md`.

6. **f) Redacción "otra base digital" frente a "otro fabricante".**
   - *Pregunta.* ¿Cómo se describe en la tesis a TOMPEI-CMMD y CDD-CESM frente a VinDr (entrenamiento)? CDD-CESM usa GE Senographe DS y Hologic Selenia Dimensions (Khaled 2022; sin Siemens). CMMD usa GE Senographe DS y Siemens Mammomat Inspiration (Cui 2023, dos hospitales; TCIA dice solo GE); TOMPEI-CMMD hereda esa incertidumbre. VinDr es 75 % Siemens Mammomat Inspiration. Ninguna base trae el fabricante por imagen.
   - *Opciones.* (i) "Otra base digital, con otro procesado y profundidad de bits" para ambas (la redacción del capítulo, fila 27). (ii) "Otro fabricante" solo para CDD-CESM y a nivel de base, con la cita de Khaled. (iii) "Otro fabricante" para ambas (no sostenible para CMMD).
   - *Recomendación: (i) en el texto principal*, y los datos de fabricante como hecho con su salvedad ("según el artículo; no consta por imagen en los archivos") en la sección de amenazas. Es la única que no depende de asignar un equipo a cada imagen, cosa que ninguna fuente permite, y no se puede estratificar por fabricante.
   - *Origen.* nota "Corrección del 18/11" de `docs/r1_equipo_densidad.md`; `docs/capitulo_resultados.md` línea ~67 y fila 27.
   - *Cambia.* `docs/diseno_detector_digital.md` línea 21 ("otro fabricante y país") y cualquier formulación de H4; `docs/capitulo_resultados.md` ya usa (i). El protocolo congelado no contiene la expresión.

7. **g) Nombre del criterio de acierto principal: centro frente a IoU ≥ 0,1.**
   - *Pregunta.* El Dice de cascada de la prueba se calcula con acierto por **centro** (la detección de mayor puntuación entre las que aciertan por centro). ¿Se mantiene ese como principal y se rotula así, o pasa a principal el IoU ≥ 0,1 (convención de Garrucho)? ¿Y se dan IoU ≥ 0,1 e IoU ≥ 0,5 como secundarios?
   - *Datos (validación, `docs/r2_dice_iou_tabla2.md` A.4, regla (b), campeón → candidato).* TOMPEI: centro 0,593 → 0,713; IoU ≥ 0,1 0,579 → 0,704; IoU ≥ 0,5 0,423 → 0,587. CDD-CESM: 0,556 → 0,615; 0,460 → 0,531; 0,342 → 0,405. CBIS: 0,690 → 0,688; 0,690 → 0,688; 0,615 → 0,613. La ventaja del candidato se mantiene o crece; el nivel de Dice baja mucho en las externas con IoU ≥ 0,5.
   - *Opciones.* (i) Centro principal; IoU ≥ 0,1 y ≥ 0,5 secundarios. (ii) IoU ≥ 0,1 principal. (iii) Solo centro.
   - *Recomendación: (i).* Es lo que se registró y con lo que se escribieron las predicciones; en CBIS el IoU ≥ 0,1 da idéntico resultado; llamar al criterio por su nombre ("Dice de cascada con acierto por centro") evita que un lector lo tome por el criterio estricto.
   - *Compruebo `prueba_unica.py tabla`: NO calcula el Dice de cascada con acierto por IoU.* Sobre la prueba solo produce el Dice por centro, la sensibilidad y el AUC de la FROC con los tres criterios (centro, IoU ≥ 0,1, IoU ≥ 0,5; `tabla_base`, línea ~175), y el IoU y HD95 de máscaras de las masas halladas. El Dice por IoU de caja lo calcula `src/massfeat/autonomo/r2_dice_iou.py` (más `scripts/r2_dice_iou.sh`), que hoy solo funciona en validación (`roles.activar("val")` fijo) y necesita rehacer las detecciones en GPU, porque los `.npz` no guardan la caja ni el IoU. Con (i), "en la misma tabla de la prueba" exige código nuevo: una variante `--rol test` de `r2_dice_iou` y un guion aparte, con commit antes de crear `PRUEBA_DESBLOQUEADA` y lanzado una sola vez tras `TERMINADO_OK`, o declarar los secundarios como análisis posterior. **No se ha tocado `prueba_unica.py` ni ninguna ruta del congelado.**
   - *Origen.* `docs/r2_dice_iou_tabla2.md` A.4; `src/massfeat/autonomo/prueba_unica.py`; sección 5, punto 8, de este documento.
   - *Código ya escrito para los secundarios (18/11, commit posterior a `6041dc5`; su hash es el de `git log -1 --format=%h -- src/massfeat/autonomo/r2_dice_iou.py scripts/r2_dice_iou.sh`).* `r2_dice_iou.py calcular|resumir` acepta ahora `--rol test`, y `scripts/r2_dice_iou.sh` un tercer argumento `test`. Pasa por la misma guarda que `evaluar_seg` y `prueba_unica` (`roles.activar`, que exige `estado/PRUEBA_DESBLOQUEADA`) como primera instrucción: sin el archivo, aborta antes de crear carpetas o leer datos (prueba unitaria en `tests/test_r2_dice_iou.py`, con el archivo desviado a una ruta temporal; no se creó el real ni se ejecutó nada sobre la prueba). En prueba no se ajusta nada: umbrales y Platt salen de `--congelado` (el `evaluar_seg.json` de validación de `exp057`/`exp059`), y la comprobación de `cascada_top` se hace contra la corrida de prueba de `evaluar_seg` (`--ref`, obligatorio).
   - *Orden exacta (solo después de `PRUEBA_DESBLOQUEADA` y de que terminen las corridas de prueba de `exp057` y `exp059`; en tmux, una sola vez):* `tmux new-session -d -s r2t "scripts/r2_dice_iou.sh GPU_CAMPEON GPU_EV10 test && echo TERMINADO_OK || echo FALLO"`; después, en CPU: `$PY -m massfeat.autonomo.r2_dice_iou resumir --rol test --inbreast $E/exp063_r2_dice_iou/test/inbreast` (con `PYTHONPATH=$REPO/src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src`). Escribe en `exp063_r2_dice_iou/test/` (`r2.json`, `r2_tablas.md`).
   - **Aviso: es código POSTERIOR al congelado** (`estado/congelado.json`, `git_head` `f59fa75`; ese archivo no lista `r2_dice_iou.py`, `scripts/r2_dice_iou.sh` ni ningún `.md`). Debe registrarse con el hash de su commit en `docs/protocolo_prueba.md` **antes** de crear `PRUEBA_DESBLOQUEADA`, o declararse como análisis no registrado (posterior a la prueba) en el capítulo. Ninguna ruta del congelado se ha tocado.
   - *Cambia.* `docs/protocolo_prueba.md` §3 (rótulo del criterio principal; sesión interactiva); si se quieren los secundarios con registro previo, `src/massfeat/autonomo/r2_dice_iou.py` (`--rol`) y un `scripts/` nuevo (como el de E_V7, punto 2); `docs/capitulo_resultados.md` Tabla 1c.

8. **h) Texto completo de Yan 2021 y YOLO-LOGO 2022.**
   - *Pregunta.* ¿Puede Pablo conseguir con el acceso de la USFQ los dos textos completos (Yan et al. 2021, 10.1016/j.bbe.2021.03.005; Su et al. 2022, 10.1016/j.cmpb.2022.106903)? El 18/11 no hay copia legal accesible (OpenAlex "closed", ScienceDirect 403).
   - *Opciones.* (i) Pablo los descarga y los deja en una carpeta, y se tabulan (partición, definición del acierto, si el F1/Dice cuenta las masas no halladas). (ii) Seguir como "solo resumen" y no comparar cifras.
   - *Recomendación: (i), sin urgencia para abrir.* Sin esos textos la comparación de Yan (Dice 0,804 en INbreast) y de YOLO-LOGO (TPR 95,7 %, F1 74,5 % en CBIS) no es defendible y la fila de la prueba de `docs/comparacion_literatura.md` queda incompleta; no afecta a la prueba, solo a P6/P7.
   - *Origen.* `docs/comparacion_literatura.md` (filas de YOLO-LOGO y Yan, pendiente 1); `PLAN.md` D3 y P6.
   - *Cambia.* `docs/comparacion_literatura.md` y `docs/capitulo_resultados.md` (sección 5 y punto 9 de las cifras pendientes). Ningún archivo de la prueba.

9. **Erratas a declarar en la enmienda** (revisión del capítulo de métodos del 19/11; `docs/protocolo_prueba.md` no se edita aquí: la enmienda las declara con su fecha y sin tocar ninguna predicción ni cifra).
   - *Línea 33 (sección 3, HD95 y ventana).* Dice "512 × 512 px = 3 veces el lado de la caja detectada". Es inexacto: se recorta **3 veces** el lado de la caja, se reescala a 768 px y la red ve (y se evalúa en) los 512 px centrales, que son **2 veces** el lado (`cascada_val.py:37-41, 143-160`; `evaluar_seg.py:291`). Corregido ya en `docs/capitulo_metodos.md` §3.3 y en `docs/capitulo_resultados.md`.
   - *Línea 78 (sección 7.3, predicción (i) para TOMPEI `test_ext`).* El intervalo "entre +0,03 y +0,08" queda superado por el de la sección 8, "entre +0,05 y +0,10" (la validación da +0,091, fuera del primero); sigue la decisión del punto 5 (`e`) de esta sección sobre cotejar con los dos o solo con el de la sección 8.
   - *Descripción del campeón como "solo película".* **No aparece en el protocolo** (la línea 8 dice solo "12 detectores"; la única "película" es la de la línea 83, sobre CBIS prueba, que es correcta), así que no hay errata que declarar ahí. El error estaba en otros documentos (`docs/capitulo_resultados.md`, `docs/mapa_tesis.md`, `docs/comparacion_literatura.md`, `scripts/tablas_tesis.py`), ya corregidos el 19/11: el campeón son 12 detectores y **2 de ellos** (`exp017_g2_05` y `exp022_top3_s2`, Faster R-CNN con `vindr` = 1 y razón 1,0 en `exp041_factores_digital/tabla.csv` y en sus YAML) se entrenaron también con cajas de VinDr; los otros 10 solo con CBIS. Conviene que la enmienda lo diga con una frase, porque el contraste candidato − campeón no es "solo película frente a película + VinDr".
   - *Origen.* `docs/revision_metodos.md` (M5 y los arreglos de texto); `docs/mammoclip_preentreno.md`. *Cambia.* Solo `docs/protocolo_prueba.md` (nota de la enmienda, sesión interactiva). Ningún código y ningún archivo de `estado/congelado.json`.

10. **i) PROPUESTA (20/11): registrar el Dice sin recortar como análisis de sensibilidad secundario.**
   - *Pregunta.* El Dice de cascada de la prueba se mide en el cuadro de 2 veces el lado de la caja detectada, con la máscara anotada recortada a ese cuadro. En validación, sin recortar (máscara completa de la masa) baja −0,023 el campeón y −0,007 el candidato en TOMPEI y −0,090 y −0,076 en CDD-CESM, casi nada en CBIS e INbreast, y candidato − campeón sube (TOMPEI +0,089 → +0,105; CDD-CESM +0,059 → +0,073) (`docs/n6_recorte_gt.md`, `exp069_n6_recorte_gt`). ¿Se registra antes de abrir la prueba que se dará también el Dice sin recortar?
   - *Propuesta.* Registrarlo como análisis de sensibilidad **secundario**, calculado con `scripts/n6_recorte_gt.py`, sin cambiar la métrica principal (el Dice recortado y su rótulo, punto 7) ni el protocolo congelado.
   - *Aviso.* El guion hoy solo lee `val` y `val_ext` (y sus guardas lanzan error con otro rol); para la prueba haría falta una variante `--rol test` que pase por la guarda de `PRUEBA_DESBLOQUEADA`, con su commit registrado antes de abrir, o declararlo análisis posterior no registrado (como el punto 7). No se ha tocado ningún archivo del congelado ni `docs/protocolo_prueba.md`.
   - *Origen.* `docs/n6_recorte_gt.md`; `docs/capitulo_metodos.md` §3.3; `docs/capitulo_resultados.md`, sección 6, amenaza 19. *Cambia.* Solo `docs/protocolo_prueba.md` (nota de enmienda, sesión interactiva) si se aprueba.

11. **j) PROPUESTA (20/11): registrar el Dice por imagen con todas las detecciones (N8) como métrica secundaria.**
   - *Pregunta.* El Dice principal no cuenta las falsas alarmas (`docs/capitulo_metodos.md` §4.2, marcador de Pablo; M8 de `docs/revision_metodos.md`). N8 calcula, solo en validación, un Dice por imagen con la unión de todas las detecciones que pasan el umbral frente a la unión anotada (0 si no hay detección; en imágenes sin masa, la fracción con alguna detección). ¿Se registra antes de abrir que se dará también ese Dice por imagen?
   - *Propuesta.* Registrarlo como métrica **secundaria**, calculada con `scripts/n8_dice_imagen.py`, sin cambiar la métrica principal ni el protocolo congelado. Cifra de validación como referencia (candidato − campeón con la regla registrada de cada sistema): CBIS +0,026 [+0,000; +0,051], TOMPEI +0,076 [+0,051; +0,100], CDD-CESM +0,087 [+0,047; +0,132], INbreast +0,081 [+0,043; +0,124] [INbreast: permiso en trámite]; única inversión, intermedio − campeón en INbreast −0,035 [−0,060; −0,009] (oficial +0,015) (`docs/n8_dice_imagen.md`, `exp071_n8_dice_imagen`).
   - *Aviso.* El guion hoy solo lee validación (`val` y `val_ext`; sus guardas fallan con otro rol); para la prueba haría falta una variante `--rol test` que pase por la guarda de `PRUEBA_DESBLOQUEADA`, con su commit registrado antes de abrir, o declararlo análisis posterior no registrado. No se ha tocado `docs/protocolo_prueba.md` ni ningún archivo del congelado.
   - *Origen.* `docs/n8_dice_imagen.md`; `docs/capitulo_metodos.md` §4.2; `docs/capitulo_resultados.md`, sección 6, amenaza 20. *Cambia.* Solo `docs/protocolo_prueba.md` (nota de enmienda, sesión interactiva) si se aprueba.

---

## 1. Propuesta de enmienda D5: exposición previa de tres miembros y análisis de sensibilidad E_V7

### 1.1 Texto listo para pegar en `docs/protocolo_prueba.md`, sección 7 (como punto 7)

> 7. **Exposición previa a la prueba de CBIS y análisis de sensibilidad E_V7 (enmienda del 16/11/2026, antes de abrir).**
>    *Hecho.* Tres de los 10 detectores de E_V10 tienen en disco una métrica de la prueba oficial de CBIS medida en octubre, antes del bloqueo de la prueba
>    (`docs/auditoria_prueba_exp022.md`): `exp017_g2_05_5a29ab1d` (`faster_rcnn_r50_fpn/eval_best/summary.json`, `test_froc.csv`, `test_predictions.csv`,
>    23/10/2026 05:27), `exp022_top3_s2` y `exp022_top3_s3` (entrenados con `skip_test: false`: `summary.json` con la métrica de prueba,
>    `faster_rcnn_r50_fpn/test_*.csv` y `cascade/summary_r1_enc_convnext_t_exp022_top3_s*_fp1.json`). Los otros siete (`exp017_g3_07_db1f1c00` y los seis
>    `exp042_*`, con `skip_test: true`) no tienen ningún archivo de prueba. Además, el campeón completo tiene su prueba de CBIS medida y reportada desde el
>    26/10 (`estado/campeon.json`, `prueba_reportada`), de modo que el contraste candidato − campeón en CBIS prueba **no es ciego** ni para el campeón ni
>    para estos tres miembros. TOMPEI-CMMD `test_ext` y CDD-CESM `test_ext` no se habían leído nunca. **[Pablo confirma antes de pegar: si en octubre vio
>    las cifras de prueba de estos tres miembros por separado, o solo la del campeón y la de `exp022_final`.]**
>    *Evidencia de que no se eligieron con la prueba (no la agota).* Los tres entran por una regla de diseño y no por rendimiento individual:
>    `exp017_g2_05` es la tercera de las tres configuraciones ganadoras ordenadas por sensibilidad media de **validación** (`exp022_final_driver.log`, línea
>    `ganadores:`; 0,8386 / 0,8307 / 0,8277), y las semillas 2 y 3 de esa configuración se repitieron "y se miden en prueba; el conjunto final se elige en
>    validación" (`docs/estado_del_arte_experimentos.md`, sección 8: medir en prueba fue diseño de octubre, no selección). E_V se fijó el 13/11 08:18 como "los
>    EfficientNet-B5 Mammo-CLIP con VinDr sin transformación (regla de diseño)", antes de tener la tabla (`docs/diseno_detector_digital.md`, P4), y son los
>    cuatro de esa clase en disco; E_V10 = E_V + los seis `exp042` (`conjuntos_v10.json`). Las búsquedas de conjunto leen solo claves de validación
>    (`pool.py`; `exp041/conjuntos*.json` y `exp048/conjuntos.json` solo traen `cbis_val`, `tompei_val_ext`, `cesm_val_ext`). Ningún diario ni documento del 10 al
>    16/11 usa una cifra de prueba para elegir, ordenar o descartar un miembro. La ausencia de rastro no es prueba de ausencia: las sesiones de octubre no
>    registraron cada decisión.
>    *Predicción registrada (validación, `exp058_auditoria_exp022/val/auditoria_ev7.md`, `c_saml`, regla (b)).* **E_V7** = E_V10 sin esos tres miembros (7
>    detectores: `exp017_g3_07_db1f1c00`, `exp042_vd_cut_s11/12/13`, `exp042_vd_top3_s4/5/6`; mismas reglas de fusión, Platt por miembro, caja reajustada,
>    segmentador `c_saml` y umbrales fijados en la validación de E_V7). Dice de mayor puntuación, E_V7 − E_V10: CBIS +0,001 [−0,003; +0,007]; TOMPEI
>    −0,001 [−0,010; +0,008]; CDD-CESM +0,006 [−0,004; +0,019]. Sensibilidad al umbral: −0,000 / −0,009 [−0,025; +0,003] / +0,000. Se predice, por tanto,
>    **|E_V7 − E_V10| ≤ 0,01 de Dice en las tres bases de prueba**.
>    *Regla de lectura, fijada ahora (X = 0,01 de Dice de mayor puntuación, regla (b), diferencia pareada por masa con IC 95 % por bootstrap de pacientes):*
>    (a) si |E_V7 − E_V10| ≤ 0,01 en las tres bases, el resultado no depende de los miembros expuestos y no se hace nada más; (b) si en **CBIS prueba**
>    E_V10 − E_V7 > 0,01 con IC por encima de 0, la cifra de CBIS del candidato es compatible con una ventaja por exposición (o con una dependencia real de
>    esos tres miembros): se reporta junto a la de E_V7 y la conclusión de no pérdida en CBIS (sección 4) se exige **a las dos variantes**; (c) si en TOMPEI o
>    CDD-CESM `test_ext` (sin exposición) |E_V7 − E_V10| > 0,01, no es exposición sino dependencia del conjunto: se reporta tal cual, y H4 se declara
>    "confirmada con E_V10, no robusta a quitar tres miembros" solo si el IC de E_V7 − campeón en TOMPEI cruza 0 y el de E_V10 − campeón no; (d) si E_V7
>    supera a E_V10 por más de 0,01 se reporta y no se adopta. En todos los casos **el sistema evaluado sigue siendo E_V10**; E_V7 es un análisis
>    exploratorio registrado antes de abrir y no sirve para elegir.
>    *Declaraciones que acompañan, sin cambiar el sistema.* (1) A16 con SAM ViT-L a 6 semillas no se demuestra en cascada en TOMPEI (`saml` − `ev4`
>    +0,009 [−0,001; +0,019]) y sí con caja anotada (+0,018 [+0,002; +0,034]); (2) con caja anotada en CBIS val, `c_saml` pierde −0,021 [−0,033; −0,009]
>    frente al segmentador del campeón (intercambio película ↔ digital); en cascada la diferencia es −0,002 [−0,020; +0,016].

### 1.2 Por qué X = 0,01 (razonamiento con los IC de validación)

- La dependencia medida en validación es ≤ 0,006 de Dice (CBIS +0,001, TOMPEI −0,001, CDD-CESM +0,006), con semiancho del IC de ±0,005 / ±0,009 / ±0,012, es
  decir, error típico ≈ 0,003 / 0,005 / 0,006. En prueba hay más masas (70 % de las bases externas frente a 30 %; CDD-CESM 176 frente a 42), así que el error típico bajará y 0,01 queda en unos 2-3 errores típicos en TOMPEI y más de 3 en CBIS: es difícil superarlo por azar si la
  dependencia sigue siendo la de validación.
- 0,01 es la misma tolerancia que el criterio de campeón ("no pierde más de 0,01 en CBIS") y es una décima parte del efecto que se defiende (+0,09 a +0,12 en
  TOMPEI): una diferencia mayor ya sería material para H4, y una menor no cambia ninguna conclusión.
- Asimetría deliberada: la exposición solo puede inflar **CBIS prueba**, y solo en el sentido E_V10 > E_V7. TOMPEI y CDD-CESM actúan como control negativo
  (si E_V7 difiere ahí, no es exposición).
- Límite honesto: el IC de CDD-CESM (±0,012 en validación, 42 masas) casi llena la banda; con 176 masas en prueba bajará a ±0,006 aproximadamente, pero un
  salto de 0,01 allí se leerá con cautela.

### 1.3 Qué cambio hace falta para que se calcule E_V7 en prueba (solo descrito; nada implementado)

Hoy `scripts/prueba_unica.sh test` solo evalúa `campeon` y `ev10` (`cadena()`, líneas 34-45). **No hay que tocarlo** (ni `prueba_unica.py`): así el
congelado, `verificar` y la ruta oficial quedan intactos. Se necesita:

1. **Guion nuevo `scripts/prueba_unica_ev7.sh test`** (patrón de `scripts/auditoria_exp022_ev7.sh`, que ya hace esto en validación). Exige
   `estado/PRUEBA_DESBLOQUEADA`, que exista `$OUT/test/tabla.json` con `TERMINADO_OK` (la prueba oficial va primero) y que no exista `$OUT/test/ev7_propio`.
   Para `regla` en `cbis propio`: `evaluar_seg --rol test --regla $regla --borde --exp $X --modelos saml_s1..s4 --conjuntos c_saml=saml_s1,..,saml_s4 --grupos
   saml=... --cesm $CESM --gpu <libre> --out $OUT/test/ev7_$regla --detecciones $DET --miembros $M7 --congelado
   $E/exp058_auditoria_exp022/val/ev7_$regla/evaluar_seg.json`, con `M7="exp017_g3_07_db1f1c00 exp042_vd_cut_s11 exp042_vd_cut_s12 exp042_vd_cut_s13
   exp042_vd_top3_s4 exp042_vd_top3_s5 exp042_vd_top3_s6"` (el mismo orden que en validación: `evaluar_seg` compara `regla`, `miembros` y `detecciones` con el
   congelado y se niega si difieren). **No hay que predecir nada nuevo**: los `pred_test/<miembro>.npz` de los 7 ya los genera el paso de predicción de E_V10.
   Dos corridas en paralelo, unos 6-11 min cada una.
2. **`src/massfeat/autonomo/auditoria_exp022.py`** (hoy solo validación): añadir `--rol {val,test}` (por defecto `val`). `main()` llama a
   `roles.activar(rol)`; `calcular(ref, out, sis, rol)` toma `BASES` según el rol (`cbis_val`/`tompei_val_ext`/`cesm_val_ext` frente a
   `cbis_test`/`tompei_test_ext`/`cesm_test_ext`), lee `out/<rol>/<sis>_<regla>/dice_por_masa_<base>.npz` y `ref` apunta a `$OUT/test` (E_V10 oficial); escribe
   `auditoria_ev7.{json,md}` en `out/<rol>/`. Añadir una prueba a `tests/test_autonomo_auditoria.py` con `.npz` sintéticos y comprobar que sin
   `PRUEBA_DESBLOQUEADA` el modo `test` lanza `ErrorPruebaBloqueada`. La salida de prueba conviene escribirla en carpeta nueva
   (`$OUT/test/ev7/`) para no mezclarla con `exp058/.../val`.
3. **Congelado de E_V7**: los dos `evaluar_seg.json` de validación (`exp058.../val/ev7_propio` y `ev7_cbis`) no están entre los 43 archivos de
   `estado/congelado.json`. Añadirlos a `archivos_congelados()` obligaría a regenerar el congelado; es más limpio un archivo aparte `estado/congelado_ev7.json`
   (`sha256sum` de esos dos archivos, creado por Pablo o por el agente antes de abrir) que el guion nuevo comprueba al empezar.
4. **Código ya congelado**: `git diff f53564a HEAD -- src` hoy no sale vacío: contiene solo el archivo nuevo `auditoria_exp022.py` (+115 líneas), que la prueba
   no importa. Modificarlo para el modo `test` no altera ningún camino de la prueba oficial; la comprobación del día debe decir "solo `auditoria_exp022.py`".
   Los commits de estos cambios deben hacerse **antes** de crear el archivo de desbloqueo (para que `git status` esté limpio al abrir).
5. Después de abrir, el guion se lanza una vez, tras `TERMINADO_OK` de la prueba oficial, y su resultado se etiqueta "exploratorio registrado en la enmienda 7".

Si Pablo prefiere no tocar código: la alternativa es declarar E_V7 como análisis **posterior** exploratorio (sin registro previo). Pierde fuerza
(no se registró antes) pero el resultado de la prueba oficial queda igual. La enmienda 1.1 está escrita para la opción con registro previo.

---

## 2. Decisión INbreast

Datos que condicionan: D4 está bloqueada (sin credenciales de Kaggle ni copia en `/home/pdjarrin/Datasets`; la descarga pública da 404); no existe
`externas/inbreast.py`; `prueba_unica.py` solo conoce tres bases (`BASES = ("cbis", "tompei", "cesm")`); `REGLAS.md` regla 4 limita INbreast a **validación**
con la marca "[INbreast: permiso en trámite]" y sin cifras en documentos finales hasta que Pablo confirme el permiso; el protocolo congelado (sección 2) no
menciona INbreast; INbreast tiene unas 115 masas, así que su `test_ext` del 70 % serían unas 80 con IC anchos.

**Opción A: abrir ahora con las tres bases (CBIS, TOMPEI, CDD-CESM).**
- Pro: es exactamente lo registrado y ensayado (sección 2 del protocolo, congelado verificado); no depende de credenciales ni de código sin escribir; respeta el
  plan del 25/11 y deja avanzar P6 y P7 con cifras de prueba.
- Pro: ninguna de las tres bases cambia si después llega INbreast; el sistema ya está congelado y el protocolo ya fija que INbreast no sirve para elegir.
- Contra: la comparación con la literatura queda débil: INbreast es la base que comparten Garrucho (1,000), Ribli, Yan, MassSeg (0,721) y Manolakis.
- Contra: si INbreast llega después y se abre su `test_ext` aparte, es una segunda apertura con los resultados de las otras bases ya conocidos: hay que declarar
  ahora, en el protocolo, que se evaluará **una sola vez, con este mismo sistema congelado** y se reportará sea cual sea el resultado.

**Opción B: esperar a D4 y abrir con cuatro bases.**
- Pro: una sola apertura, sin escalonar; un resultado comparable con la literatura en INbreast y una tabla de prueba completa.
- Contra: depende de Pablo (credenciales o ZIP) y de un formato desconocido; exige código nuevo (`externas/inbreast.py`, cuarta base en `prueba_unica.py`,
  `--rol test`), nuevo ensayo en validación (≈ 25 min), **nuevo congelado**, predicción registrada nueva y una enmienda; cualquier cambio en `src` rompe la
  comprobación "src igual al congelado" y obliga a rehacer toda la verificación.
- Contra: la regla 4 hoy **no autoriza** usarla en prueba (permiso en trámite): aunque llegara la copia, la apertura de su `test_ext` quedaría bloqueada hasta el
  permiso, y esperar puede no resolver nada. Retrasa P5-P7 más allá del 25/11 sin fecha. Con unas 80 masas aportaría poco poder estadístico.

**Opción C (intermedia, recomendada si Pablo quiere conservar la posibilidad): abrir ahora con tres bases y registrar en el protocolo antes de abrir** que
INbreast, cuando exista y con permiso, se evalúa una vez, con este sistema, y que su resultado se reporta como segunda lectura sin poder cambiar nada. Combina la
ventaja de A con la honestidad de B; el coste es una frase en la enmienda.

*Nota de coherencia:* `PLAN.md` (D4) dice que INbreast "entra como cuarta base de la prueba única" y la línea 7 de las decisiones dice "no se abre hasta que D1-D4
estén hechas"; el protocolo y la regla 4 no dicen eso. Si se elige A o C, hay que editar esa línea del plan (el agente no la modifica sin orden).

---

## 3. Lista de comprobación de la apertura

Variables (todas las órdenes salen de `docs/protocolo_prueba.md` §8 y `scripts/prueba_unica.sh`; los nombres son los del guion):

```bash
REPO=/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/repo
B=/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction; E=$B/outputs/experiments; PY=$B/.venv/bin/python
ESTADO=/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/estado
OUT=$E/exp057_prueba_unica_saml
cd $REPO; export PYTHONPATH=$REPO/src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src
```

**A. Antes de desbloquear (no lee la prueba)**

1. Estado de la sesión: ¿D5 decidida y pegada (o descartada)? ¿INbreast decidido? ¿Incoherencias de la sección 5 resueltas? Si se editó el protocolo o se
   añadió código, **hacer commit ahora** (paso 3).
2. Rama y árbol limpio: `git branch --show-current` (debe decir `autonomo`) y `git status --short` (debe salir **vacío**). El guion no lo comprueba: solo
   guarda `git status --short` en `procedencia.txt`; hay que exigirlo a mano.
3. Hash y código congelado: `git rev-parse HEAD` (anotarlo) y `git diff f53564a HEAD --stat -- src`. Debe salir vacío o solo `auditoria_exp022.py` (y, si se
   aprobó la enmienda E_V7, ese mismo archivo modificado). `estado/congelado.json` guarda el HEAD de su regeneración (`f59fa753`, 16/11 08:32) como
   referencia; el protocolo manda comparar con `f53564a` (código de las métricas).
4. Congelado: `$PY -m massfeat.autonomo.prueba_unica verificar --out $OUT --seg saml 2>/dev/null; echo "salida=$?"` → debe imprimir
   `congelado: todo coincide` y `salida=0` (43 archivos). Si imprime `cambio ...` o `falta ...`: **no abrir**.
5. La prueba no se ha ejecutado: `ls $OUT/test 2>&1` debe decir que no existe (o sin `tabla.json`), y `ls $ESTADO/PRUEBA_DESBLOQUEADA` debe fallar.
6. Si se aprobó E_V7: crear `estado/congelado_ev7.json` con
   `sha256sum $E/exp058_auditoria_exp022/val/ev7_propio/evaluar_seg.json $E/exp058_auditoria_exp022/val/ev7_cbis/evaluar_seg.json` y anotar en
   `estado/registro.jsonl` la línea de la enmienda (fecha, hash de git, X = 0,01).
7. Anotar la hora con `date` y poner en `estado/en_curso.json` el trabajo `prueba_unica` (nota del diario: usar la hora real).

**B. Desbloqueo (lo hace Pablo; el agente no)**

8. `touch /home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/estado/PRUEBA_DESBLOQUEADA` — **irreversible en la práctica**: desde aquí nada del sistema se toca.

**C. Lanzamiento (una sola vez)**

9. `tmux new-session -d -s prueba_unica -c $REPO "bash scripts/prueba_unica.sh test > /tmp/prueba_unica.out 2>&1"`
   (el protocolo da la orden sin `-c`; el guion hace `cd $REPO` solo después de resolver su ruta relativa, así que hay que lanzarlo desde `$REPO`).
   Qué hace: sale con 2 si falta el archivo de desbloqueo, con 3 si ya existe `$OUT/test/tabla.json`; ejecuta `verificar`; escribe
   `$OUT/test/procedencia.txt` (inicio, `git rev-parse HEAD`, `git status --short`); predice E_V10 (`factores_digital predecir --rol test`), campeón en TOMPEI
   (`evaluar_campeon --rol test`) y CDD-CESM (`cdd_cesm predecir --rol test`, dos veces: campeón y E_V10); sale con 4 si falta la predicción de algún
   miembro; cuatro corridas de `evaluar_seg --rol test` (`campeon_cbis`, `campeon_propio`, `ev10_cbis`, `ev10_propio`) con los umbrales y Platt de
   `$OUT/val/<sistema>_<regla>/evaluar_seg.json`; `prueba_unica tabla --rol test`. Unas 2-3 h de GPU (protocolo §8).
10. `tmux ls` debe mostrar `prueba_unica`. Mirar sin intervenir: `tmux attach -t prueba_unica` (salir con Ctrl-b d) o `tail -f /tmp/prueba_unica.out`.

**D. Qué comprobar en el log mientras corre y al terminar**

11. `cat $OUT/test/procedencia.txt`: el HEAD debe ser el del paso 3 y `git status` vacío. Si no, anotarlo (no repetir).
12. `$OUT/test/errores.log` y `$OUT/test/*/err.txt`: solo avisos conocidos (ruido de ddtrace); cualquier `Traceback` se anota antes de actuar.
13. Predicciones: existen `$E/exp048_ultra_digital/pred_test/<miembro>.npz` y `.../cesm/pred_test/<miembro>.npz` para los 10 miembros (el guion ya lo exige).
14. En cada `$OUT/test/{campeon,ev10}_{cbis,propio}/log.txt`: línea `TERMINADO` y `grep -c "c_saml *cascada todas" log.txt` = 3 (las tres bases).
15. Fin: la última línea de `$OUT/test/tabla.log` es `TERMINADO_OK test <fecha>`. Si no está, la prueba **no** ha terminado bien.
16. Umbrales usados = congelados (lectura solo de umbrales, no de resultados):

```bash
$PY -I - <<'EOF'
import json
E="/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments/exp057_prueba_unica_saml"
c=json.load(open("/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/estado/congelado.json"))["umbrales"]
for s in ("campeon","ev10"):
  for r in ("cbis","propio"):
    j=json.load(open(f"{E}/test/{s}_{r}/evaluar_seg.json"))
    print(s, r, [abs(j[f"umbral_{n}"]-c[f"{s}_{r}"][g])<1e-12 for g,n in (("cbis","cbis_test"),("tompei","tompei_test_ext"),("cesm","cesm_test_ext"))])
EOF
```

   (las 12 comparaciones deben dar `True`; el mismo fragmento con `val` en lugar de `test` se comprobó el 16/11 y da todo `True`). Los umbrales esperados
   son campeón 0,1372 / 0,1712 / 0,1174 y E_V10 0,1234 / 0,1847 / 0,1139 (CBIS / TOMPEI / CDD-CESM).
17. Número de masas y pacientes de la cabecera de cada base en `tabla.md`: CDD-CESM `test_ext` debe tener 176 masas (protocolo §7.4); si algo es muy distinto
    de lo esperado, anotarlo antes de interpretar.

**E. Dónde queda y cómo leerlo**

18. Tabla: `$OUT/test/tabla.md` (y `tabla.json`, con todos los IC); series por masa en `$OUT/test/<sistema>_<regla>/dice_por_masa_*.npz`; resúmenes en
    `.../evaluar_seg.json`; log del paso en `tabla.log`.
19. **Antes de interpretar**, congelar el resultado: `cp $OUT/test/tabla.md $REPO/docs/resultado_prueba_test.md`, `sha256sum $OUT/test/tabla.json`, commit con
    el hash de git de `procedencia.txt`. Después, comparar con la sección 4: la fila de `tabla.md` `registrada: candidato(propio) - campeon(cbis)` en cada
    base (`cbis_test`, `tompei_test_ext`, `cesm_test_ext`) es la que se coteja con la tabla de predicciones de la sección 4 de abajo. Las filas
    `(i) detector` y `(ii) segmentador` y las de "igual regla" se cotejan con la sección 4.2.
20. Reportar tal cual: lo confirme o lo refute (sección 4, "Refutación"). Después: `docs/resultados_tesis.md`, `docs/mapa_tesis.md`, columna de prueba de
    `docs/comparacion_literatura.md` (P6) y sección 8 de `docs/capitulo_resultados.md` (P7).
21. Solo si se aprobó E_V7: `scripts/prueba_unica_ev7.sh test` (descrito en 1.3), una vez, tras el paso 15; se etiqueta "exploratorio registrado antes".

**F. Qué NO hacer después de abrir** (protocolo §5 y `REGLAS.md`)

- No reentrenar, no cambiar miembros, umbrales, Platt, fusión, caja reajustada ni segmentador; no elegir entre variantes con cifras de prueba; no usar `SEGP=sam`
  ni E_V8/E_V7 como sustitutos. Cualquier análisis posterior sobre la prueba se etiqueta como exploratorio.
- **No relanzar `scripts/prueba_unica.sh val`** (reescribe `estado/congelado.json` con `SEGP=saml`) ni regenerar el congelado después de abrir.
- No repetir `test`: el guion se niega (código 3) si existe `$OUT/test/tabla.json`. Si la corrida se corta antes (sin `tabla.json`), no se cambia nada
  y se relanza el mismo guion con la misma versión del código; la causa se anota en el diario. No se lee ningún archivo de prueba "para ver si salió bien" fuera
  de la tabla.
- No tocar `docs/protocolo_prueba.md` salvo para anotar el resultado; no cambiar `campeon.json` hasta después de P5 y solo si Pablo lo pide.
- No abrir VinDr `test` (regla 1b) ni ninguna base nueva con este resultado a la vista. Sugerencia: al terminar P5 y E_V7, Pablo retira o renombra
  `estado/PRUEBA_DESBLOQUEADA`; la guarda lo vuelve a comprobar en cada consulta y así ningún proceso posterior puede leer la prueba por descuido.

---

## 4. Predicciones registradas (copiadas tal cual de `docs/protocolo_prueba.md`, sección 4)

### 4.1 Sección 4 (con el candidato `c_saml`; reescritas el 16/11 con la validación de `exp057_prueba_unica_saml/val/tabla.md`)

Las predicciones del 14/11 eran las de `c_sam` (SAM 2.1; −0,005 / +0,092 / +0,069 en CBIS / TOMPEI / CDD-CESM). Con el candidato oficial `c_saml` la
validación da lo siguiente (comparación registrada: candidato con su regla (b) frente a campeón con la regla (a)):

| Base | Candidato `c_saml` − campeón en validación | Predicción en prueba | Se confirma si |
|---|---|---|---|
| CBIS prueba | −0,002 [−0,020; +0,016] | entre −0,02 y +0,01 | el IC incluye 0 o es positivo |
| TOMPEI `test_ext` | +0,089 [+0,065; +0,113] | entre +0,05 y +0,10 | IC por encima de 0 |
| CDD-CESM `test_ext` | +0,059 [+0,029; +0,095] | entre +0,02 y +0,09 | IC por encima de 0 |

Los intervalos de predicción no cambian respecto a los del 14/11: las cifras de `c_saml` caen dentro de ellos (las diferencias con respecto a
`c_sam` son +0,003 / −0,003 / −0,010). Refutación: IC que cruza 0 en TOMPEI `test_ext`, o pérdida en CBIS prueba con IC por debajo de −0,02. Se reporta igual.

### 4.2 Predicciones de las enmiendas 2 y 3 (secciones 7 y 8 del protocolo): hay que confirmar que cuentan como registradas

Están en la sección 8 como "propuesta, pendiente de Pablo" y con cifras de la época `c_sam`. Copiadas tal cual (cifras `c_sam`):

| Base | Contraste | Validación | Predicción en prueba | Se confirma si |
|---|---|---|---|---|
| TOMPEI | candidato − campeón, regla (b) (1 FP/img en `val_ext` los dos) | +0,123 [+0,097; +0,149] | entre +0,07 y +0,13 | IC por encima de 0 |
| TOMPEI | candidato − campeón, regla (a) (umbral de CBIS val los dos) | +0,120 [+0,096; +0,144] | entre +0,07 y +0,13 | IC por encima de 0 |
| TOMPEI | (i) detector, regla (b) | +0,091 [+0,066; +0,116] | entre +0,05 y +0,10 | IC por encima de 0 |
| TOMPEI | (ii) segmentador, regla (b) | +0,033 [+0,025; +0,040] | entre 0 y +0,035; puede cruzar 0 | se reporta tal cual |
| CDD-CESM | candidato − campeón, cualquiera de las dos reglas | +0,069 [+0,038; +0,107] | entre +0,02 y +0,09 | IC por encima de 0 |
| CBIS | candidato − campeón (una sola regla) | −0,005 [−0,023; +0,013] | entre −0,02 y +0,01 | el IC incluye 0 o es positivo |

Las mismas cifras de validación recalculadas con `c_saml` (`exp057_prueba_unica_saml/val/tabla.json`, comprobadas el 16/11; no son una predicción nueva, solo
muestran que **los intervalos de predicción de arriba siguen conteniéndolas**):

| Base | Contraste (`c_saml`) | Validación |
|---|---|---|
| TOMPEI | candidato − campeón, regla (b) | +0,120 [+0,094; +0,147] |
| TOMPEI | candidato − campeón, regla (a) | +0,117 [+0,093; +0,141] |
| TOMPEI | (i) detector, regla (b) | +0,091 [+0,066; +0,116] |
| TOMPEI | (ii) segmentador, regla (b) | +0,029 [+0,022; +0,037] |
| CDD-CESM | candidato − campeón, cualquiera de las dos reglas | +0,059 [+0,029; +0,095] |
| CDD-CESM | (i) detector / (ii) segmentador | +0,035 [+0,018; +0,055] / +0,024 [−0,001; +0,055] |
| CBIS | candidato − campeón | −0,002 [−0,020; +0,016] |

Nota de la sección 7.3 (cifras de la época `c_sam`): predicción de (ii) en TOMPEI "entre 0 y +0,03, **puede cruzar 0** (se eligió tras siete intentos sobre las
mismas 320 masas de `val_ext`; es el contraste con más riesgo de optimismo)". El aporte del detector (H4) se confirma o refuta con (i); A16 con (ii). Se
reportan los dos aunque salgan distintos. La sección 7.4 fija la base primaria: **la confirmación se decide en TOMPEI `test_ext`**; CDD-CESM `test_ext` (176
masas) es secundaria y **no** sirve para juzgar contornos; CBIS prueba es la comprobación de no pérdida en película.

### 4.3 Predicción añadida si se aprueba la enmienda 1.1

E_V7 − E_V10, Dice de mayor puntuación, regla (b): CBIS +0,001, TOMPEI −0,001, CDD-CESM +0,006; esperado |diferencia| ≤ 0,01 en las tres; X = 0,01.

---

## 5. Incoherencias del protocolo y de los documentos de apoyo (para resolver antes de abrir)

1. **`c_sam` en el cuerpo de la sección 7**: el punto 1 dice "El sistema del candidato es **E_V10 + `c_sam`** ... las predicciones de la sección 4 ya son las de
   `c_sam`" y el punto 3 (ii) define el efecto del segmentador con `c_sam`. El punto 6 y la sección 8 lo corrigen (candidato `c_saml`), pero el punto 1 no se
   reescribió: leídos solos se contradicen con la sección 1 y la 4. Conviene una nota "sustituido por `c_saml` el 16/11" en 7.1 y 7.3 al pegar la enmienda.
2. **Tabla de la enmienda 2 en la sección 8 con cifras `c_sam`** (+0,123 / +0,120 / +0,091 / +0,033 / +0,069 / −0,005) que no se reescribieron con `c_saml`; las
   predicciones siguen conteniendo las cifras de `c_saml` (sección 4.2), pero hay que decidir si cuentan como registradas (y marcarlas).
3. **"Cómo se ejecuta" desactualizado** (sección 8, bloque del 15/11): dice que la tabla sale en `exp055_prueba_unica/test/tabla.md`; la salida correcta es
   `exp057_prueba_unica_saml/test/tabla.md` (lo corrige el bloque del 16/11 de más arriba, pero la orden de tmux del bloque histórico no lo hace). También
   "Si Pablo/Noel cambian el maestro ... hay que editar `SEG`" ya está hecho y es histórico.
4. **Referencia del congelado**: la sección 8 dice "`git diff a014ee24 HEAD -- src` debe salir vacío" en el bloque del 15/11, `docs/historico/reproducir_noviembre.md` §6 repite
   `a014ee24`, y el bloque del 16/11 dice `f53564a`; `congelado.json` guarda `f59fa753` como HEAD de la regeneración. Vale `f53564a` (código de las métricas).
   Además, **ese diff ya no sale vacío**: incluye `src/massfeat/autonomo/auditoria_exp022.py` (nuevo, no importado por la prueba).
5. **INbreast**: el protocolo no lo menciona (la sección 2 fija tres bases), pero `PLAN.md` (D4) dice que "entra como cuarta base de la prueba única" y que la
   apertura espera a D1-D4, y `REGLAS.md` (regla 4) lo restringe a validación mientras el permiso esté en trámite. No hay base obligatoria que falte en el
   protocolo, pero plan y regla se contradicen entre sí.
6. **El guion no comprueba lo que el protocolo promete**: la sección 7.5 habla de `git rev-parse HEAD` y el ensayo general, pero `prueba_unica.sh test` solo
   verifica los `sha256`; ni exige árbol limpio ni compara el HEAD con el del congelado (`procedencia.txt` solo los guarda). Por eso los pasos 2-3 de la lista
   son manuales.
7. **Sección 6 del protocolo (pendientes)** sigue titulada como tareas por hacer aunque los puntos 1-3 están hechos (sección 8) y el 4 está preparado en
   `docs/comparacion_literatura.md`. Menor.
8. **Criterio de IoU**: el código usa IoU ≥ 0,1 y Garrucho usa > 0,1 (nota del diario del 16/11); el protocolo §3 dice "IoU ≥ 0,1, convención de Garrucho". Escribirlo
   con el signo correcto en la tesis.
9. **Fecha del título**: el protocolo sigue titulado "borrador del 14/11/2026, pendiente de Pablo" aunque tiene secciones del 15 y el 16/11; no es incoherencia
   de cifras, pero conviene que Pablo anote en el propio documento la fecha de su aprobación.
