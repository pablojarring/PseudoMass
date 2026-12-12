# Revisión crítica del capítulo de materiales y métodos (19/11/2026; revisor exigente, tipo Medical Image Analysis)

**Alcance.** Se leyó `docs/capitulo_metodos.md` entero (borrador del 19/11, 452 líneas). Se contrastó con `docs/capitulo_resultados.md` §2, `docs/protocolo_prueba.md`,
`docs/revision_capitulo.md` (la revisión del 16/11 del capítulo de resultados) y `docs/referencias_metodos.md`. Para dos puntos se abrió además el código
(`src/massfeat/autonomo/cascada_val.py`) y `docs/diseno_detector_digital.md`, `docs/auditoria.md`, `docs/r2_procedencia.md`, `docs/sesion_apertura_prueba.md`.
Sin GPU y sin métricas nuevas: no se abrió ninguna prueba ni se calculó nada. Las cifras de FP/img por tipo de imagen se citan de `docs/revision_capitulo.md` §2 (M3), donde se
marcaron como calculadas allí; aquí no se recalcularon. «Línea» = línea de `docs/capitulo_metodos.md`.

Tipo de arreglo: **texto** (solo redactar), **cálculo** (hay que correr o escribir un guion), **decisión de Pablo** (no lo resuelve el texto ni un guion).

---

## 1. Problemas mayores (15)

### M1. El detector y el campeón no se pueden rehacer con lo escrito (tipo: texto; hay que copiar de los YAML)

- **El texto dice.** L96: «Entrada de 1.536 px, 24 épocas, lote 2 con acumulación 2, EMA 0,998 y 200 pasos de calentamiento». L98-109: tabla con «Razón VinDr» y «Cutout» sin definir.
  L116: «mejor época por sensibilidad en CBIS `val`». L120: «Cada miembro predice la imagen original y su espejo». L122: WBF con IoU 0,55. L123: reajuste de las 10 cajas de mayor puntuación. L187: el campeón en una fila de tabla.
- **Por qué lo rechazaría.** Faltan: optimizador, planificador de la tasa, aumentos, anclas, NMS interna, qué roles de CBIS entran al entrenamiento (L96 solo da los de VinDr), a qué FP/img se mide «la sensibilidad» que elige la época.
  Faltan en la fusión: cómo se combinan imagen y espejo (¿20 listas en el WBF?), `conf_type`, `skip_box_thr`, máximo de detecciones. Falta qué pasa con las cajas de la 11.ª en adelante tras el reajuste (¿se descartan?).
  El campeón es la mitad de la comparación y no se describe: 12 detectores (8 Faster R-CNN, 2 YOLOv11-L, YOLOv11-X, RT-DETR-X), sus recetas, sus pesos de fusión. Un lector no puede rehacer ni el candidato ni su referencia.
- **Falta.** Una tabla de hiperparámetros por familia (de los YAML de `configs/experiments/` y de `TESIS/DETECTOR`), la descripción de la fusión con todos sus argumentos, y una subsección del campeón.

### M2. Código, pesos, listas de pacientes y licencias: reproducible solo en este servidor (tipo: decisión de Pablo + texto)

- **El texto dice.** L27: «Las particiones se recalculan con semillas fijas en el código; no se descargan». L127: `detmax` está en `TESIS/DETECTOR/src` y entra por `PYTHONPATH` con ruta absoluta.
  L344: «Muchos módulos llevan rutas absolutas de esta máquina, así que el procedimiento es para el servidor del proyecto». L320: el código de `exp056` «no está en ningún repositorio git».
  L96 y L428: pesos de Mammo-CLIP con licencia CC BY-NC-SA y Ultralytics con AGPL-3.0.
- **Por qué lo rechazaría.** MedIA pide declaración de disponibilidad de código y datos. Aquí no se dice si se publica el código, los pesos, las listas de identificadores por partición ni las pseudo-máscaras.
  Dos de los paquetes del sistema (`detmax`, `exp056`) no están (o no consta que estén) bajo el mismo control de versiones que el resto. Las particiones dependen de la versión de numpy (`default_rng`, L65): conviene publicar las listas.
  Las licencias de los pesos de partida limitan qué se puede liberar (CC BY-NC-SA obliga a compartir igual y excluye uso comercial; AGPL afecta a los pesos YOLO).
- **Falta.** Decidir qué se libera (código, pesos de E_V10 y `saml`, listas de pacientes por partición, pseudo-máscaras) y, según eso, redactar la sección de disponibilidad. Fijar el commit de `TESIS/DETECTOR` (el `congelado.json` guarda el `git_head` del repositorio de la tesis, no el de ese paquete: L300; comprobar).
  Licencia de SAM ViT-L: buscar fuente.

### M3. Se usó CBIS `val` (188 imágenes) para casi todo, y el capítulo no lo dice en un solo sitio (tipo: texto + cálculo)

- **El texto dice.** L290: «Platt y umbral se ajustan en CBIS `val` o en la `val_ext` de cada base; una validación cruzada anidada no mostró optimismo (−0,001) … pero no cubre la selección de miembros». L287: «Todo diseño, ablación y umbral se eligió con ellas».
- **Qué se ajustó con qué (reconstruido de las líneas indicadas; no hay tabla en el capítulo).**

| Qué se elige o ajusta | Con qué datos | Línea | ¿Lo cubre la CV anidada de `docs/auditoria.md` §3? |
|---|---|---|---|
| Época de cada detector | sensibilidad en CBIS `val` | 116 | No |
| Parámetros de Platt `(a, b)` de cada miembro | CBIS `val` (todas las cajas, imagen y espejo) | 121 | Sí (solo el del campeón) |
| Umbral (a) | CBIS `val` | 208 | Sí |
| Umbral (b) | `val_ext` de cada base, que es también donde se mide | 209 | No (la CV es de CBIS) |
| `alfa` y `beta` del reajuste | «validación» del campeón; no dice cuál | 124 | No |
| Época del segmentador del campeón | Dice con ventana desplazada, validación sin precisar | 141 | No |
| Época de `saml_s1..s4` | Dice en 202 parches de CBIS `val` | 162 | No |
| Miembros y configuraciones (`top3`, `cut`, ratio 2,0) | no consta en el capítulo | 113 | No |
| Maestro (`c_sam` a `c_saml`) y receta del segmentador (siete intentos) | TOMPEI `val_ext` a la vista | 288-289 | No |

- **Por qué lo rechazaría.** Todas las cifras de CBIS `val` (por ejemplo `c_saml` − campeón = −0,002) son de muestra de ajuste. La CV anidada es del campeón, de Platt y umbral solo, y `docs/auditoria.md` §3 muestra que
  el punto de operación en la parte reservada varía mucho (1,01 FP/img, rango 0,54-1,54): el capítulo dice «no mostró optimismo» y omite esa dispersión.
- **Falta.** (i) Esta tabla en el capítulo. (ii) Decir de qué conjunto sale `alfa`/`beta` y la época del segmentador del campeón. (iii) Una CV anidada con E_V10 y con la regla (b) (cálculo; sin GPU si se reusan las predicciones guardadas), o declarar que no existe. **(iii) Resuelto por N5 (20/11):** `docs/n5_cv_regla_b.md` (5 × 20, por paciente, solo el umbral; optimismo ≤ 0,002; no cubre Platt, `alfa`/`beta`, WBF, época ni maestro).

### M4. «Por regla de diseño y no por rendimiento»: la elección de miembros de E_V10 es defendible solo en parte (tipo: texto + decisión de Pablo)

- **El texto dice.** L113: «Por regla de diseño y no por rendimiento individual … E_V10 es E_V más los seis `exp042`, entrenados después de registrar la predicción».
- **Por qué lo rechazaría.** (a) `top3` es el nombre de una configuración de una búsqueda anterior (`exp022_top1/2/3`; el campeón usa `top1`, `top2` y `top3` en L392 de `docs/historico/reproducir_noviembre.md`): se eligió por rendimiento, con datos que el capítulo no nombra.
  (b) Los tres `cut` (tasa 0,01, cutout 0,1) y el miembro `exp017_g3_07` (ratio 2,0) no tienen en el capítulo ningún criterio de inclusión; `docs/diseno_detector_digital.md` anunciaba «más semillas de `top3` y variantes de dosis», no variantes de cutout.
  (c) E_V10 se definió después de «descubrir el efecto mirando TOMPEI `val_ext`» (`docs/diseno_detector_digital.md`, confusores). (d) El análisis E_4 (opción D) elige 4 de los 10 por la sensibilidad media en CBIS `val` (`docs/sesion_apertura_prueba.md` L32): ese criterio sí existe y no está aquí.
  «Registrar la predicción» el 13/11 a las 08:18 fija E_V (4 miembros), no E_V10.
- **Falta.** Escribir por qué cada familia de miembros se entrenó y con qué datos se decidió (Pablo debe confirmar la intención de los `cut`). Retirar «no por rendimiento».

### M5. Preentrenamientos externos: «solo película» y «ninguna imagen de evaluación» pueden no cumplirse (tipo: texto; hay que leer la fuente)

- **El texto dice.** L187: campeón «12 detectores solo de película (8 Faster R-CNN Mammo-CLIP …)». L96: codificador inicializado con Mammo-CLIP. L25: «Ninguna imagen de las bases de evaluación entra en el entrenamiento del sistema».
- **Por qué lo rechazaría.** El capítulo no dice con qué datos se preentrenó Mammo-CLIP (ni, aunque sea más lejano, SAM, DINOv2 o el codificador ImageNet del segmentador del campeón, L141). Si el preentrenamiento vio mamografías digitales
  (VinDr-Mammo u otras) o imágenes de CBIS-DDSM, el campeón no es «solo película» y la historia película → digital cambia. Además los 12 del campeón y los 10 de E_V10 comparten ese preentrenamiento, así que no se cancela del todo.
- **Falta.** Leer la fuente de Mammo-CLIP y escribir sus datos de preentrenamiento (buscar fuente). Si incluye bases de evaluación, declararlo como amenaza. Cambiar «solo película» por «ajustados solo con película».

### M6. La comparación campeón / candidato no aísla lo que se dice aislar (tipo: cálculo + texto)

- **El texto dice.** L188-192: la descomposición (i) efecto del detector = intermedio − campeón y (ii) efecto del segmentador = candidato − intermedio.
- **Por qué lo rechazaría.** (i) cambia a la vez: cajas de VinDr, conjunto homogéneo de 10 frente a heterogéneo de 12 (con YOLO y RT-DETR), calendario de entrenamiento y reserva de Platt. No hay en el capítulo el control de un conjunto de 10 Faster R-CNN EfficientNet-B5 Mammo-CLIP sin VinDr.
  (ii) cambia a la vez: pseudo-máscaras, inicialización desde el detector, alta resolución, conjunto de 4 U-Net con 12 pasadas por ventana frente a una sola red ConvNeXt-T con 3 pasadas (L177). Compara capacidad y cómputo, no solo datos.
  El reajuste de caja usa el segmentador del campeón en los dos sistemas (L123): el campeón tiene ventaja de diseño ahí. Dos miembros de E_V10 son miembros del campeón (L121): los sistemas no son independientes.
  Campeón y E_V10 son una sola realización cada uno, y el IC por paciente no incluye la variación entre entrenamientos (L257).
- **Falta.** Describir en el capítulo los controles que ya existen (conjunto pareado sin VinDr, `ev4`, brazos de la Tabla 3 del capítulo de resultados) o añadirlos; muestrear conjuntos de 10 entre los detectores sin VinDr guardados para tener la variabilidad del contraste (cálculo a nivel de detección; sin GPU; propuesto ya en `docs/revision_capitulo.md` §5, análisis 4).

### M7. Definiciones de métrica incompletas y una contradicción numérica sobre la ventana (tipo: texto + comprobar código)

- **El texto dice.** L124: ventana de 3,0 veces el lado, remuestreada a 768 px, y la red recibe «solo los 512 px centrales, o sea 2 veces el lado de la caja». L175, L235, L240: ventana de «3 veces el lado» y «512 × 512 px, que equivalen a 3 veces el lado de la caja detectada».
- **Contradicción.** Con 768 px = 3 veces el lado, 512 px = 2 veces. El código lo confirma (`cascada_val.py`: `VENTANA = 768`, recorte central de `CROP`=512 en `cortar_ventanas`). Dice, IoU, HD95 y F1 de borde se calculan en el recorte de 2 veces el lado de la caja detectada, no de 3.
  Consecuencias: la verdad terreno se recorta a ese cuadro (si la caja detectada es menor que la mitad de la masa, el Dice sale favorecido), y HD95 en «píxeles de la ventana» tiene una escala distinta en cada masa (no se pueden promediar entre masas de distinto tamaño sin decirlo).
- **Otras definiciones que faltan.**
  1. La verdad terreno de cada ventana es la unión de **todas** las máscaras de la imagen (`_ventanas_imagen`, `cascada_val.py`), no la de la masa; el capítulo no lo dice.
  2. Cómo se obtiene la «caja anotada» de bases con máscara (L226: ¿caja envolvente de la máscara?; en CDD-CESM, elipses y círculos).
  3. Emparejamiento: qué pasa con varias detecciones sobre la misma masa (no son FP si el centro cae dentro, L223; ¿cuentan una vez?); en los criterios de IoU, ¿uno a uno y en qué orden?
  4. TPR a FP/img fijos: interpolación entre puntos de la escalera (L224); AUC cuando la curva termina antes de 1 FP/img (L230).
  5. mAP50 y mAP50-95 (L231): clases, interpolación, qué puntuaciones.
  6. «Hallada» depende del umbral, y el umbral depende de la regla (a) o (b): una masa «no hallada» cuenta 0 distinto según la regla (L235).
  7. La puntuación que se umbraliza es la final, tras Platt, WBF y el producto por la confianza de la máscara (L123): no se dice.
- **Falta.** Corregir 3 por 2 (o explicar si hay dos ventanas: una de referencia a 3 veces para el reajuste y otra a 2 veces para el Dice). Medir el efecto del recorte (Dice con verdad terreno completa; cálculo, requiere GPU para volver a segmentar o los `.npz` si guardan las probabilidades). **Resuelto por N6 (20/11, `docs/n6_recorte_gt.md`, `exp069_n6_recorte_gt`): sin recortar el Dice baja −0,023 (campeón) y −0,007 (candidato) en TOMPEI y −0,090 y −0,076 en CDD-CESM, casi nada en CBIS e INbreast [INbreast: permiso en trámite]; candidato − campeón +0,089 → +0,105 (TOMPEI) y +0,059 → +0,073 (CDD-CESM); ya en `docs/capitulo_metodos.md` §3.3.** Añadir un cuadro de definiciones operativas.

### M8. El Dice de cascada «principal» usa la anotación y no es el de un sistema desplegado (tipo: decisión de Pablo + cálculo con GPU)

- **El texto dice.** L199 y L202: la detección que se segmenta es «de mayor puntuación entre las que aciertan por centro» y «condiciona la elección al acierto, que usa la anotación». L236: «Dice con mejor detección … solo es una cota, no es desplegable».
- **Por qué lo rechazaría.** El texto declara honestamente la dependencia, pero la frase de L236 sugiere que el principal sí es desplegable, y no lo es: el selector mira la anotación, las máscaras de falsas alarmas no se penalizan y el recorte es de 2 veces la caja (M7).
  El número mezcla además sensibilidad a 1 FP/img y calidad de contorno (L235: «tasa de hallazgo × Dice de las halladas»): el lector no ve qué eslabón mueve el resultado salvo por la descomposición (i)/(ii).
- **Falta.** Añadir una métrica sin oráculo, como secundaria y exploratoria: segmentar la detección de mayor puntuación de cada imagen (o todas las que pasan el umbral) y puntuar con la anotación después, con las falsas alarmas contando. No se puede cambiar la métrica principal ya registrada (protocolo §3); Pablo decide el rótulo. Reformular L236.
- **Cifra para decidir (N8, 20/11; no resuelto: falta la decisión de Pablo).** `docs/n8_dice_imagen.md` (`exp071_n8_dice_imagen`, solo validación) calcula el Dice por imagen con todas las detecciones que pasan el umbral y las falsas alarmas dentro (también la variante con solo la de mayor puntuación). Baja el nivel absoluto (CBIS candidato 0,688 → 0,546), candidato − campeón se mantiene en las cuatro bases (CBIS +0,026 [+0,000; +0,051], TOMPEI +0,076, CDD-CESM +0,087, INbreast +0,081 [INbreast: permiso en trámite]) y la única inversión es intermedio − campeón en INbreast (−0,035 [−0,060; −0,009] frente a +0,015 oficial). Queda el marcador de `docs/capitulo_metodos.md` §4.2; propuesta de registro en `docs/sesion_apertura_prueba.md` §0, punto 11.

### M9. «1 FP/img» no significa lo mismo en las tres bases, y el capítulo no da la composición (tipo: texto + cálculo ya hecho en `docs/revision_capitulo.md`)

- **El texto dice.** L223: «los FP/img se cuentan sobre todas las imágenes de la partición (CBIS `val` 188; TOMPEI `val_ext` 614; CDD-CESM `val_ext` 121)». L208-211: reglas (a) y (b), E_V10 a 1,85 FP/img con la regla (a) en TOMPEI.
- **Por qué lo rechazaría.** (1) El capítulo nunca dice que las 188 imágenes de CBIS `val` tienen todas masa (L33: 202 masas en 188 imágenes; L79). Las bases digitales sí traen imágenes sin masa: 159 de 614 (26 %) en TOMPEI y 69 de 121 en CDD-CESM (L65-66; solo CDD-CESM lleva el aviso «sin masa no es sana», L66).
  Para TOMPEI el capítulo (L51) solo dice «109 no tienen masa». La revisión del 16/11 (M3) midió 1,47 y 1,23 FP/img en esas imágenes frente a 0,84 y 0,71 en las de pacientes con masa, con la regla (b); si esas imágenes tienen lesiones no anotadas, algunos FP son lesiones reales.
  (2) Un umbral que da 1 FP/img en una base de imágenes todas positivas (a) no es el mismo punto de operación en otra con 26-57 % de imágenes sin masa: por eso (a) da 1,38 y 1,85 FP/img en TOMPEI (L211). (3) La regla (b) se ajusta y se mide en la misma `val_ext`: da 1,00 FP/img por construcción.
  La estabilidad del umbral (b) (50 particiones, semilla 12345, L260) se cita en la estadística pero nunca se describe como método ni se da su resultado.
- **Falta.** Tabla de composición por base (imágenes, imágenes de pacientes sin masa, naturaleza de las negativas) en el capítulo; decir que el estudio es de masas ya diagnosticadas y no de cribado; describir el análisis de estabilidad del umbral. Todo con los datos de validación.

### M10. La estadística está descrita a medias (tipo: texto + cálculo menor)

- **El texto dice.** L257: «bootstrap percentil (Efron, 1979) … con IC al 95 %». L258: 2.000, 5.000 y 10.000 réplicas. L264: bootstrap jerárquico «y da un intervalo analítico: varianza de pacientes más varianza entre semillas, con cuantil t». L269: permutación y t por paciente.
- **Problemas.**
  1. Con 22 pacientes con masa en CDD-CESM (L65) el percentil bootstrap cubre mal; el capítulo no dice cuál de los tres intervalos (percentil, t, permutación) es el que se reporta en esa base.
  2. No se dice qué estimador es el oficial: media por masa o por paciente (L269 da las dos). En CBIS 66 de 104 pacientes tienen 2 masas (`docs/revision_capitulo.md` M4); la diferencia entre ambas medias no es nula.
  3. Los 5.000 remuestreos no tienen semilla declarada (L260 da semillas solo de R1, R2, densidad y estabilidad). Los tres números de réplicas no se justifican.
  4. El bootstrap jerárquico (L264): cuántas semillas por brazo (4 o 6), cómo se remuestrean, fórmula del intervalo analítico: no consta. «Con menos de 4 semillas no se afirma nada» es un umbral sin base.
  5. El IC «por detectores» de los 60 (L265) trata como independientes detectores que comparten datos y a veces semilla; el capítulo de resultados lo reconoce y aquí solo se enuncia.
  6. En la diferencia pareada por masa, los pacientes sin masa no aportan masas (L259): se remuestrean, pero su efecto en el Dice no se explica; en el FROC sí cuentan.
- **Falta.** Escribir la fórmula de cada intervalo, fijar cuál se reporta en cada base y declarar las semillas. Citar una fuente del bootstrap por conglomerados (buscar fuente).

### M11. Hipótesis primaria, comparaciones múltiples y «registro previo» (tipo: decisión de Pablo + cálculo de recuento)

- **El texto dice.** L279: «Las mismas 320 masas de TOMPEI `val_ext` sirvieron en más de 30 comparaciones de diseño (el recuento exacto no está listado)». L270: Holm sobre 9 contrastes. L313: «La confirmación se decide en TOMPEI `test_ext`». L311: «Predicciones registradas antes de abrir».
  L312 y L319: dos intervalos para (i); δ de no inferioridad pendiente.
- **Por qué lo rechazaría.**
  1. No consta cuál es la hipótesis primaria: ¿candidato − campeón (con qué reglas) o (i)? L213 propone (b)-(b); L311 mantiene (b)-(a) (protocolo §4) y (b)-(b) (§8). Dos contrastes principales sin reparto de α.
  2. Holm sobre 9 no corrige las más de 30 comparaciones de diseño; el capítulo reconoce que el recuento no existe.
  3. El criterio de CBIS («el IC incluye 0 o es positivo») no es de no inferioridad y confirmaría con un IC hasta −0,05 (`docs/revision_capitulo.md` M8).
  4. «Registradas» se apoya en fechas de commit, sin sello externo. Las predicciones de `c_saml` se reescribieron el 16/11 con la validación a la vista (L311: «formuladas con `c_sam`, intervalos sin cambio»). L9 admite que la validez de las enmiendas 2 y 3 está pendiente.
  5. La comparación «(b) frente a (a), que es conservadora» (L213) se sostiene en TOMPEI (el campeón trabaja a 1,38 FP/img) pero no es obvia en CDD-CESM: el umbral de CBIS (0,1372) es mayor que el de su `val_ext` (0,1174), de modo que el campeón con (a) trabajaría con menos de 1 FP/img (deducido del orden de los umbrales de L211; comprobar con la FROC).
- **Falta.** Decisión de Pablo antes de abrir: una hipótesis primaria, un contraste (regla), el margen δ de CBIS, y qué se llama «registrado». Cálculo: reconstruir la lista de comparaciones (diario y `exp0xx/*.json`) y reportar Holm sobre la familia completa o declarar el resto exploratorio.

### M12. `val_ext` y `test_ext` son del mismo centro: la prueba confirma el ajuste, no la generalización a centros nuevos (tipo: texto)

- **El texto dice.** L21 y L51: TOMPEI-CMMD, `val_ext` 30 % y `test_ext` 70 % «por paciente». L65: igual en CDD-CESM. L209: umbral (b) fijado en `val_ext` y aplicado a `test_ext`.
- **Por qué lo rechazaría.** Las dos particiones salen de la misma colección, los mismos equipos y los mismos hospitales (TOMPEI-CMMD: dos, L52). Todo lo elegido con `val_ext` (umbral (b), receta y maestro del segmentador, L288) viaja a `test_ext` sin cambio de dominio.
  La prueba única puede mostrar que no hubo sobreajuste a 320 masas; no demuestra rendimiento en un centro que no se ha visto. La pregunta del capítulo de resultados habla de «otros centros» (revisión del 16/11, frase 12).
- **Falta.** Decirlo en 1.4, 1.5 y 7.2: «validación y prueba del dominio de destino». Evitar «externa» sin matiz o definirla: externa respecto al entrenamiento, no respecto a lo elegido. VinDr `test` tampoco sirve (la misma fuente del entrenamiento).

### M13. Procedencia, calidad de la verdad terreno y selección de casos; licencias de uso (tipo: texto; una decisión de Pablo)

- **El texto dice.** L34: máscaras de CBIS generadas por algoritmo con Dice de 0,792 frente a contornos a mano. L50: TOMPEI dibujada por tecnólogos «con conocimiento del resultado patológico». L59: CDD-CESM, un solo lector, 50 % elipses o círculos. L61-64: regla de selección y 370 + 153 + 22 + 5 + 1 imágenes excluidas.
- **Por qué lo rechazaría.**
  1. En CDD-CESM la mitad de la verdad terreno es una elipse: el Dice mide parecido a una forma geométrica (en resultados la elipse inscrita supera a los segmentadores). El capítulo no dice que ese Dice no mide contorno, ni sobre qué imagen (baja energía o sustraída) se dibujaron las regiones.
  2. La regla excluye las masas con otros hallazgos (153) y las de varios hallazgos: el conjunto es más limpio que la clínica real, y lo favorece. Tampoco consta que baja energía sea equivalente a una mamografía convencional (buscar fuente).
  3. Ninguna base trae variabilidad entre lectores, salvo la comparación de CBIS (118 imágenes).
  4. Ninguna licencia ni condición de uso: VinDr exige acceso con credenciales en PhysioNet (L39); las colecciones de TCIA (CBIS, CMMD, TOMPEI, CDD-CESM) tienen sus condiciones (buscar fuente en la página de cada colección). Tampoco se dice si las pseudo-máscaras (derivadas de VinDr) y las cachés se pueden redistribuir.
  5. L58: la vía de descarga de CDD-CESM por Aspera con una clave tomada de un gist comunitario sigue pendiente de aceptación; un revisor lo leerá como procedencia dudosa aunque el dato sea público.
  6. Fechas y versiones de descarga solo constan para INbreast (L71); CBIS, CMMD, TOMPEI y CDD-CESM no llevan versión ni hash del archivo bajado.
- **Falta.** Párrafo de limitaciones de la verdad terreno por base; tabla de procedencia (versión, fecha, licencia, acceso); decisión de Pablo sobre la vía Aspera.

### M14. INbreast: marca de permiso, copia de origen incierto y encaje en el protocolo (tipo: decisión de Pablo)

- **El texto dice.** L23 y L69-74: copia de Kaggle de quien subió y licencia desconocidos (L71, `docs/r2_procedencia.md` L140), «permiso en trámite». L294: la parte de prueba no está en el protocolo registrado (opción A, B o C pendiente). L7: toda cifra lleva la marca.
- **Por qué lo rechazaría.** (1) Se usan y publican cifras con datos de procedencia y licencia no resueltas. (2) La marca `[INbreast: permiso en trámite]` es un recurso de borrador y no puede quedar en un capítulo de tesis. (3) La integridad de la copia no está comprobada frente a la del INESC Porto; se citó como «la misma que cita MassSeg», que no es una verificación.
  (4) INbreast es la única base compartida con los trabajos de la literatura (revisión del 16/11 M5): sin ella la comparación con otros trabajos cae; con ella, el capítulo depende de un permiso que no existe todavía. (5) Marca aplicada de forma desigual: L78 nombra INbreast sin marca y L25 la incluye en una frase general.
- **Falta.** Decidir: obtener el permiso o la copia original, o aislar todo lo de INbreast en un apéndice que se pueda quitar sin tocar el resto, y fijar la opción A, B o C para su prueba antes de abrir.

### M15. Contradicciones internas y con resultados o protocolo (tipo: texto; algunas con cálculo de recuento)

1. L27 («Las particiones se recalculan con semillas fijas») frente a L33 (`split.csv` «ya existe y no se vuelve a generar» porque la orden que lo genera evalúa la prueba) y L382. Las particiones de CBIS no son recalculables sin leer la prueba.
2. L124 (512 px = 2 veces el lado) frente a L175, L235, L240 y `docs/protocolo_prueba.md` L33 (3 veces). Ver M7.
3. L5 («Nada de este capítulo se calculó sobre … `test_ext` de TOMPEI-CMMD») frente a L320 (exp056 leyó imágenes, máscaras y atributos de `test_ext`) y L247 (la estratificación por densidad, malignidad y margen sale de la tabla de ese experimento, cuyo código no está en git).
4. L313: «CDD-CESM `test_ext` (176 masas)» frente a L61 (129 imágenes con masa en toda la base, una masa por imagen). Con un 70 % saldrían unas 87. Verificar de dónde sale 176 (también en `mapa_tesis.md` L56 y `protocolo_prueba.md` L81).
5. L65: `val_ext` de CDD-CESM con «42 masas» y 121 imágenes, de las cuales 86 son normales (L58 de resultados): quedan 35 imágenes con masa. Definir la unidad «masa» en esa base (¿región? ¿hallazgo con varias regiones?).
6. L211 presenta como «umbrales congelados» los de la regla (b) de cada base (campeón 0,1712 y 0,1174), y `docs/protocolo_prueba.md` §1 (L8-9, L18-20) dice que el campeón usa el umbral de CBIS «el mismo en todas las bases». La regla (a) del campeón es 0,1372 en todas; decirlo.
7. L213 («Comparación principal propuesta: regla (b) en los dos sistemas») frente a L311 (predicciones de la sección 4 con (b)-(a) y de la sección 8 con (b)-(b)). Ver M11.
8. L25 («Ninguna imagen de las bases de evaluación entra en el entrenamiento») frente a L116 y L121 (CBIS `val` elige la época y ajusta Platt). Ver sobreafirmación S1.
9. L41: «La caché de VinDr tiene 6.394 imágenes y 1.113 con masa; de ellas, 2.149 son de `train` y 245 de `val`». «De ellas» no corresponde: 2.149 + 245 = 2.394 son las que se usan, y 1.113 incluye imágenes de la prueba reservada (894 + 219).
10. L148 y L170: «maestro» es SAM ViT-L (o SAM 2.1) y L150 llama «maestro» a `eschd_s1`, un U-Net que prepara los parches de VinDr. No queda claro qué papel tiene en el sistema final ni con qué datos se entrenó (¿alguno de la prueba de CBIS?). Cambiar el nombre y describirlo.
11. L96 dice que los miembros entrenan con VinDr «roles `train` y `val`»: el `val` de VinDr es entrenamiento y no validación (L42). Renombrar.

---

## 2. Problemas menores (25)

1. **Marcas de borrador** en el cuerpo (`[PENDIENTE DE PABLO]`, `[INCOHERENCIA]`, `[DISCREPANCIA código/documento]`, `[fuente no admitida de inicio: por presentar a Noel]`, `[INbreast: permiso en trámite]`): más de 30 apariciones. Hay que resolverlas o moverlas a un anexo de pendientes antes de la entrega.
2. **Citas `archivo:línea` en el cuerpo.** Cambian con cada edición y un tribunal no tiene el repositorio. Pasarlas a un apéndice de trazabilidad.
3. **Reglas internas sin explicar:** «regla 1b», «regla 4», «regla 8», «regla 11» de `REGLAS.md` (L41, L74, L334, L170). Explicar en una línea o quitar.
4. **Siglas y nombres sin definir:** A13 y A16 (L156-157), E_4, «opción D», «enmienda D5» (L9, L365), `eschd_s1`, «ablación», «campeón», «candidato», «hallada». Falta un glosario.
5. **Orden.** E_V10 aparece en L42 antes de definirse (L96); el campeón se usa en L123 antes de L187; «Dice de cascada» se usa en §3.3 y se define en §5.2. Definir sistemas y métrica antes de describir el flujo.
6. **Duplicación.** El flujo del sistema está en §2.2 y en §4.2; §2.3 casi no tiene contenido (remite a §4.2). Unificar.
7. **Numeración de referencias** sin orden de aparición ([7] antes que [6] en L49; [17] en L96 antes de [9] en L147). Fijar un estilo único.
8. **Títulos paráfrasis en español** en las referencias [13] a [16] («Generalización de dominio en detección de masas», «SAM como generador de pseudo-etiquetas…»), mientras L388 dice que se copian «tal cual constan». Poner el título original verificado.
9. **Técnicas y software sin referencia:** `segmentation_models_pytorch` (el U-Net de `saml`), timm, torchvision, scikit-learn, OpenCV, pydicom, albumentations; AdamW, OneCycle, EMA, pérdida BCE + Dice, TTA, cutout. Buscar fuente de cada una (L452 solo admite la permutación).
10. **JAFROC [28]** se cita (L223) para respaldar la FROC, pero no se usa JAFROC. Aclararlo o citar solo la fuente de FROC.
11. **Efron [26]** respalda el bootstrap, no el intervalo percentil ni el remuestreo por conglomerados (L257). Buscar fuente.
12. **Holm** (L270): «conservador pero no independiente» es confuso; Holm no exige independencia. Reescribir.
13. **Cifras sin origen claro:** 0,47 s por mamografía (L363, de un README de otro paquete); 12.861 MiB (L111); «detector de centelleador» y 0,094 mm de TOMPEI (L52); 197 pruebas pasadas (L295); «31 a 47 s» por detector (L120).
14. **VinDr:** cómo se hizo la partición `train`/`val` propia (por estudio; ¿semilla?) y cómo se eligieron las 2.394 imágenes de las 16.000 de entrenamiento oficial (L41-42; se explica solo «1.500 negativas» en `docs/datasets.md`). Escribirlo en 1.3.
15. **Misma semilla `20260922`** para la partición de CBIS (L33), el segmentador del campeón (L141) y dos detectores (L100-101). Si es intencional, decirlo.
16. **Tabla L98-109:** «Razón VinDr» y «Cutout» sin definición; los tiempos de cuatro detectores son de GPU compartida y no sirven como coste. Quitar la columna o anotarla.
17. **Comentarios meta sobre los documentos** («`docs/datasets.md` ya está corregido», «`docs/historico/reproducir_noviembre.md` ya está corregido», «ya distinguen los dos valores»; L42, L148, L301). Quitarlos del capítulo.
18. **Detalles de repositorio en el cuerpo:** `massfeat` apunta a `master`, orden de `PYTHONPATH` (L340). Al apéndice.
19. **GPU:** L334 dice que solo se usan las GPU 0 a 3 por la regla 8, pero no cuántas ni cuáles se usaron por experimento (varía entre 0 y 3). Decirlo o quitar la regla.
20. **L223:** la lista de FP/img omite INbreast (122 imágenes) y la nota de la composición de cada base (ver M9).
21. **Réplicas y semillas** sin justificar (M10); «menos de 4 semillas no se afirma nada» (L264) sin base.
22. **Huella de cómputo (L365-378):** es de E_4 y no de E_V10; el valor de 10 detectores es una estimación; las 2 mamografías de CPU son muy pocas; y se menciona `gmacs_*`, que el propio texto dice que no se usa. Dar la huella del sistema evaluado o quitar la tabla.
23. **Bunch et al. [30]:** 1977 en L223 y fecha sin resolver en L448 (Crossref 27/12/1977, cita habitual 1978). Elegir y anotar.
24. **L248:** «con masa» y «sin masa» se refieren al paciente porque el archivo no guarda la imagen: redactar con otra palabra para evitar confundir con L65. Además la tabla de atributos (L247) viene de `exp056`; describir cómo se construyó (M15, punto 3).
25. **Terminología:** «prueba» se usa para el conjunto de prueba y para las pruebas unitarias (L295); `val`, `val_ext`, «validación» y «prueba oficial» alternan. Un glosario y un término por concepto.

---

## 3. Frases que sobreafirman (11)

| n.º | Línea | Texto literal | Cambio propuesto |
|---|---|---|---|
| S1 | 25 | «Ninguna imagen de las bases de evaluación entra en el entrenamiento del sistema.» | «Ninguna imagen de las bases de evaluación se usa para actualizar los pesos de los modelos. Las 188 imágenes de CBIS `val` sí se usan para elegir la época de cada detector, ajustar Platt y fijar el umbral (L116, L121, L208).» |
| S2 | 5 | «Nada de este capítulo se calculó sobre CBIS-DDSM `test`, ni sobre `test_ext` de TOMPEI-CMMD, CDD-CESM o INbreast, ni sobre VinDr `test`» | «Ninguna métrica de detección ni de segmentación se calculó sobre esas particiones. El experimento exploratorio `exp056` leyó imágenes, máscaras y atributos de `test_ext` de TOMPEI-CMMD (§7.6), y el campeón y tres miembros de E_V10 tienen métrica de CBIS prueba de octubre (§7.6).» |
| S3 | 113 | «Por regla de diseño y no por rendimiento individual.» | «La configuración `top3` salió de una búsqueda anterior por rendimiento [datos por precisar]; la composición de E_V (4 miembros) se fijó el 13/11 antes de ver la tabla de 60 detectores; E_V10 se definió después de ver TOMPEI `val_ext`.» |
| S4 | 88 | «por eso lo que prueba que la función no cambió es la coincidencia con la caché, no el historial» | «La coincidencia exacta con la caché en 2 imágenes (una de VinDr y una de CBIS) es compatible con que la función no haya cambiado; no se comprobó en las demás bases.» |
| S5 | 290 | «una validación cruzada anidada no mostró optimismo por ajustarlos en las mismas imágenes (−0,001)» | «Una validación cruzada anidada (5 × 5, por paciente, solo CBIS `val`, solo el campeón) dio un optimismo de −0,001 en el Dice; el FP/img en la parte reservada varió entre 0,54 y 1,54. No cubre la regla (b), ni `alfa`/`beta`, ni la época, ni la elección de miembros.» |
| S6 | 125 | «`C.reajustar` (bf16, TTA, lotes de 32) es determinista si la composición de los lotes es la misma.» | «En esta GPU y con lotes de 32 se reprodujeron las cifras a 5·10⁻⁵ (§7.4). No se comprobó con otra GPU ni con otras versiones de las librerías; la GPU no es determinista (L116).» |
| S7 | 187 | «12 detectores solo de película (8 Faster R-CNN Mammo-CLIP, 2 YOLOv11-L, YOLOv11-X, RT-DETR-X)» | «12 detectores ajustados solo con película (8 Faster R-CNN inicializados con Mammo-CLIP, cuyos datos de preentrenamiento son [buscar fuente] …).» |
| S8 | 53 | «TOMPEI-CMMD se describe como **otra base digital, con otro procesado y otra profundidad de bits**.» | «…otra base digital, con archivos de presentación de 8 bits; el procesado de fábrica no consta en los metadatos.» |
| S9 | 311 | «**Predicciones registradas antes de abrir** (formuladas con `c_sam`, intervalos sin cambio con `c_saml`)» | «Predicciones escritas en el protocolo antes de abrir (fechas de commit, sin sello externo). Se formularon con `c_sam`; las de `c_saml` se reescribieron el 16/11 con la validación a la vista y su validez como «registradas» está pendiente (§7.6).» |
| S10 | 213 | «candidato con (b) frente a campeón con (a), que es conservadora; se reporta igual» | «…que favorece al campeón en TOMPEI (1,38 FP/img frente a 1,00); en CDD-CESM el sentido no es evidente [comprobar con la FROC]; se reporta igual.» |
| S11 | 236 | «**Dice con mejor detección.** Elige la caja mirando la anotación; solo es una cota, no es desplegable» | Añadir: «El Dice de cascada principal también usa la anotación para elegir entre las detecciones que aciertan por centro (§4.2): condiciona al acierto y no es el de un sistema desplegado.» |

---

## 4. Tabla final

Gravedad: A = alta (un revisor rechazaría o exigiría rehacer), M = media (exigiría aclarar), B = baja.

| n.º | Gravedad | Sección / línea | Arreglo propuesto | Tipo |
|---|---|---|---|---|
| M1 | A | §2.1-2.2, §4.1; L96-123, L187 | Tabla de hiperparámetros por familia, fusión con todos sus argumentos, subsección del campeón | texto |
| M2 | A | §1.1, §2.2, §8.1; L27, L127, L320, L344 | Declaración de disponibilidad (código, pesos, listas de pacientes, pseudo-máscaras); commit de `TESIS/DETECTOR` | decisión de Pablo + texto |
| M3 | A | §7.1, §2.2; L116-124, L141, L162, L287-290 | Tabla «qué se ajustó con qué»; decir de qué conjunto salen `alfa`/`beta` y la época; CV anidada de E_V10 y de (b) o declarar que falta | texto + cálculo |
| M4 | A | §2.1; L113 | Explicar el criterio de `top3`, `cut` y ratio 2,0 y con qué datos; retirar «no por rendimiento» | texto + decisión de Pablo |
| M5 | A | §2.1, §4.1; L25, L96, L187 | Datos de preentrenamiento de Mammo-CLIP (buscar fuente); declarar amenaza | texto |
| M6 | A | §4.1; L188-192, L123, L177 | Describir o añadir controles pareados (10 sin VinDr, `ev4`); variabilidad por muestreo de conjuntos | cálculo + texto |
| M7 | A | §3.3, §5.1-5.2; L124, L175, L226-240 | Corregir 3 veces / 2 veces; cuadro de definiciones; efecto del recorte sobre el Dice (resuelto por N6, 20/11) | texto + cálculo |
| M8 | A | §4.2, §5.2; L199-202, L235-236 | Métrica secundaria sin oráculo con FP contando; reformular L236 | decisión de Pablo + cálculo (GPU) |
| M9 | A | §4.3, §5.1; L33, L51, L65-66, L208-211, L223 | Tabla de composición por base; alcance «no cribado»; método y resultado de la estabilidad del umbral | texto + cálculo |
| M10 | A | §6; L257-269 | Fórmula y elección del IC por base; semillas; estimador oficial; fuente del bootstrap por conglomerados | texto + cálculo |
| M11 | A | §6.5, §7.5-7.6; L9, L213, L279, L311-319 | Hipótesis primaria única, contraste y regla, margen δ; lista de comparaciones y Holm sobre la familia completa | decisión de Pablo + cálculo |
| M12 | M | §1.4-1.5, §7.2; L21, L51, L65, L209 | Renombrar y acotar el alcance de `test_ext` | texto |
| M13 | M | §1.2-1.5; L34, L50, L58-64 | Limitaciones de verdad terreno por base; tabla de procedencia, versión y licencia; vía Aspera | texto + decisión de Pablo |
| M14 | A | §1.6, §7.2; L23, L69-74, L294 | Permiso o copia original, o aislar INbreast en apéndice; opción A, B o C | decisión de Pablo |
| M15 | M | varias (ver lista de 11 puntos) | Conciliar las 11 contradicciones | texto (+ cálculo de recuento en 4 y 5) |
| m1 | B | todo | Quitar marcas de borrador | texto |
| m2 | B | todo | `archivo:línea` a apéndice | texto |
| m3 | B | L41, L74, L170, L334 | Explicar o quitar reglas de `REGLAS.md` | texto |
| m4 | M | L9, L156-157, L365 | Glosario de siglas | texto |
| m5 | M | L42, L123, §3.3 | Reordenar definiciones | texto |
| m6 | B | §2.2, §2.3, §4.2 | Unificar el flujo | texto |
| m7 | B | L49, L96, L147 | Numeración por orden de aparición | texto |
| m8 | M | L388, [13]-[16] | Títulos originales verificados | texto (buscar fuente) |
| m9 | M | §3.2, §8.1 | Referencias de librerías y técnicas | texto (buscar fuente) |
| m10 | B | L223 | Aclarar uso de JAFROC | texto |
| m11 | B | L257 | Fuente de percentil y conglomerados | texto (buscar fuente) |
| m12 | B | L270 | Reescribir la frase de Holm | texto |
| m13 | M | L52, L111, L120, L295, L363 | Dar origen a cada cifra | texto |
| m14 | M | L41-42 | Describir la partición y la elección de imágenes de VinDr | texto |
| m15 | B | L33, L100, L141 | Declarar si la semilla repetida es intencional | texto |
| m16 | B | L98-109 | Definir columnas o quitarlas | texto |
| m17 | B | L42, L148, L301 | Quitar comentarios meta | texto |
| m18 | B | L340 | Al apéndice | texto |
| m19 | B | L334 | GPU por experimento | texto |
| m20 | B | L223 | Añadir INbreast y composición | texto |
| m21 | M | L258, L260, L264 | Justificar réplicas y semillas | texto |
| m22 | M | L365-378 | Huella del sistema evaluado o quitar | texto + cálculo (GPU) |
| m23 | B | L223, L448 | Fijar la fecha de Bunch | texto |
| m24 | B | L247-248 | Redactar «con masa/sin masa»; describir la tabla de `exp056` | texto |
| m25 | B | L295, todo | Terminología | texto |
| S1 | A | L25 | Reescribir (ver §3) | texto |
| S2 | A | L5 | Reescribir (ver §3) | texto |
| S3 | A | L113 | Reescribir (ver §3) | texto + decisión de Pablo |
| S4 | B | L88 | Reescribir (ver §3) | texto |
| S5 | M | L290 | Reescribir (ver §3) | texto |
| S6 | B | L125 | Reescribir (ver §3) | texto |
| S7 | M | L187 | Reescribir (ver §3) | texto (buscar fuente) |
| S8 | B | L53 | Reescribir (ver §3) | texto |
| S9 | M | L311 | Reescribir (ver §3) | texto |
| S10 | M | L213 | Reescribir (ver §3) | texto + cálculo |
| S11 | M | L236 | Reescribir (ver §3) | texto |

---

## 5. Aplicado el 19/11

Aplicado en `docs/capitulo_metodos.md` (sin GPU, sin métricas nuevas, sin leer predicciones de `test_ext`). «Aplicado» = el texto está escrito con su origen `archivo:línea`; «marcador» = queda en el capítulo una marca `[DECISIÓN DE PABLO]`, `[CÁLCULO PENDIENTE]` o `[buscar fuente]` (el texto que sí se podía escribir está aplicado); «no aplicado» = se dice por qué. Las secciones citadas son las del capítulo ya editado (la numeración de líneas de arriba es la de la versión revisada).

**Mayores**
- **M1** — aplicado: receta común de los diez (datos, arquitectura, optimización, aumentos, selección de época), los doce del campeón con sus recetas y su fusión, y la fusión WBF con todos sus argumentos (2.1, 2.2). La versión de Ultralytics de los pesos de YOLO sigue sin constar (declarado).
- **M2** — marcador: sección 8.4 escrita (el paquete `detmax` no es un repositorio git; el congelado no guarda su código; licencias; rutas) y `[DECISIÓN DE PABLO: qué se libera ...]`; licencia de SAM ViT-L con `[buscar fuente]`.
- **M3** — marcador: tabla «qué se ajustó con qué» (7.1) con `alfa`/`beta` en CBIS `val` y la época del segmentador del campeón en los 202 parches de CBIS `val`; dispersión 0,54-1,54 FP/img declarada; el cálculo pendiente de la CV anidada con E_V10 y con la regla (b) quedó resuelto por N5 (`docs/n5_cv_regla_b.md`) y su marcador se retiró de 7.1.
- **M4** — marcador: criterio de `top3`, `cut`, `exp017_g3_07`, E_V, E_V10 y E_4 escrito con su origen; «no por rendimiento» retirado; `[DECISIÓN DE PABLO: confirmar por qué se entrenaron los cut y exp017_g3_07]` (2.1).
- **M5** — marcador: «solo película» sustituido por «ajustados con CBIS» y se declara que dos de los 8 Faster R-CNN del campeón (`exp017_g2_05`, `exp022_top3_s2`) se entrenaron con cajas de VinDr (YAML y `search.py:38, 56, 90-92`); datos de preentrenamiento de Mammo-CLIP con `[buscar fuente]` (el código solo dice UPMC).
- **M6** — marcador: se describen en 4.1 lo que cambia a la vez en (i) y (ii) y los controles que ya existen (`r1_sin_vindr.md`, `ev4`, Tablas 3 y 4); **parte de cálculo resuelta por N7 (20/11)**: Dice de cascada de 30 conjuntos de 10 sin VinDr escrito en 4.1 y en resultados (`docs/n7_sin_vindr_cascada.md`); marcador retirado. Sin otras partes de cálculo pendientes en M6; lo que sigue abierto es la composición (YOLO/RT-DETR, calendario, Platt) y el segmentador (ii), que N7 no separa.
- **M7** — marcador: ventana corregida a «recorte de 3,0 veces el lado, red con los 512 px centrales = 2,0 veces» en 2.2, 3.3, 4.2, 5.2 (`cascada_val.py:37-41, 143-160`, `evaluar_seg.py:291`); definiciones operativas (verdad terreno = unión de máscaras, caja anotada, emparejamiento, escalera de la FROC, AUC, mAP, puntuación final, «hallada») en 3.3 y 5.1; `[CÁLCULO PENDIENTE: efecto del recorte sobre el Dice]` (resuelto por N6 el 20/11: efecto medido y escrito en 3.3, sin recalcular nada aquí).
- **M8** — marcador: emparejamiento por centro, mayor puntuación entre las que pasan el umbral, sin elegir por Dice, falsas alarmas fuera del Dice y medidas con FP/img (4.2, 5.2); métrica principal sin cambios; `[DECISIÓN DE PABLO: ¿métrica secundaria por imagen con falsas alarmas? requiere GPU]`.
- **M9** — aplicado: tabla de composición por base (1.8, con INbreast), alcance «masas diagnosticadas, no cribado», FP/img por tipo de imagen (5.1) y análisis de estabilidad del umbral (b) con método y resultado (6.1; `r1_contrastes.md` §3 y §4). El cálculo menor de `other_findings` de las 159 imágenes de TOMPEI de pacientes sin masa quedó resuelto el 20/11 (N2, `n2_calculos_menores.md`; 110 con otro hallazgo, 49 normales) y se escribió en 1.8.
- **M10** — marcador: fórmula del bootstrap percentil por razón de sumas, estimador oficial (media por masa), IC t, IC que se reporta en CDD-CESM, semillas (todas `default_rng(0)`), bootstrap jerárquico y pacientes sin masa (6.1, 6.2); `[buscar fuente]` para el percentil y el bootstrap por conglomerados; el cálculo de 2.000 frente a 10.000 réplicas quedó resuelto el 20/11 (N2) y se escribió en 6.1 (la tabla de `exp057` usa 5.000 réplicas y la tercera cifra de los extremos varía 0,001-0,002 entre semillas).
- **M11** — marcador: criterio de CBIS no es de no inferioridad (declarado), «registradas» reescrito, Holm sobre 9 frente a más de 30 comparaciones declarado; `[DECISIÓN DE PABLO: hipótesis primaria única]`, `[DECISIÓN DE PABLO: margen δ y qué es «registrado»]`; el inventario y el Holm sobre la familia completa quedaron resueltos el 20/11 (N3, `n3_inventario_comparaciones.md`: 235 comparaciones, 168 TOMPEI, 63 CDD-CESM, 4 INbreast) y se escribieron en 6.5.
- **M12** — aplicado: «validación y prueba del dominio de destino» en 1.1, 1.4, 1.5 y 7.2, con el alcance de la prueba externa.
- **M13** — marcador: tabla de procedencia (acceso, versión, fecha) y limitaciones de la verdad terreno por base (1.9); licencias de las colecciones y equivalencia de la baja energía con `[buscar fuente]`; la vía Aspera sigue como `[PENDIENTE DE PABLO]`.
- **M14** — marcador: `[DECISIÓN DE PABLO]` de INbreast en 1.6 y marca `[INbreast: permiso en trámite]` añadida donde faltaba (1.7, 1.8, 5.1); opción A, B o C sigue pendiente (7.2).
- **M15** — aplicado: las 11 contradicciones resueltas con su fuente primaria (ver abajo); el punto 7 ((b)-(b) frente a (b)-(a)) queda como decisión dentro de M11.

**Resolución de M15 (fuente primaria)**
1. L27/L33: las particiones de TOMPEI, CDD-CESM e INbreast se recalculan; la de CBIS se lee de `split.csv` (`reproducir.md:121`); la de VinDr sale de `GroupShuffleSplit` (`detector.py:84-89`).
2. 3 frente a 2 veces: 2 veces en la red, 3 veces en el recorte (`cascada_val.py:39-41, 143-160`).
3. L5 frente a `exp056`: ver S2.
4. 176 masas en CDD-CESM `test_ext`: es correcto. El índice (`cdd_cesm_1536/index.csv`, columnas `role` y `n_masses`; `preparar.json`) da 94 imágenes con masa, 176 masas y 50 pacientes con masa; «masa» = componente conexa de la máscara de la imagen (`cdd_cesm.py:151`), no una masa por imagen. Las 129 imágenes con masa de la base llevan 218 masas (42 + 176).
5. `val_ext` de CDD-CESM: 35 imágenes con masa (42 masas, 22 pacientes) y 86 normales (69 de pacientes sin masa y 17 de pacientes con masa).
6. Umbrales: el del campeón en CBIS (0,1372) es la regla (a) en las tres bases; 0,1712 y 0,1174 son la regla (b) (`congelado.json`, clave `umbrales`).
7. (b)-(b) frente a (b)-(a): se declara y queda como decisión de Pablo.
8. «Ninguna imagen entra en el entrenamiento»: reescrito (S1).
9. VinDr: 6.394 imágenes (1.113 con masa) = 2.394 usadas (894 con masa) + 4.000 reservadas; las 1.500 negativas se eligen y luego se parten en 1.340 (`train`) y 160 (`val`).
10. «Maestro»: solo SAM; `eschd_s1` es un segmentador auxiliar entrenado con CBIS `train`/`val` y no interviene en el sistema final (`parches.npz` lo escribió otra corrida y A16 no usa `pseudo.npz`).
11. El `val` de VinDr pasa a entrenamiento (`detector.py:538`): se dice y se deja de llamar validación.

**Menores**
- **m1** — no aplicado: las marcas son los pendientes con Pablo y Noel y no se pueden resolver sin ellos; se añadió el anexo A con el índice de marcas.
- **m2** — no aplicado: el encargo exige el origen `archivo:línea` en el cuerpo y moverlo a un apéndice es reescribir todo el capítulo; se deja una nota en el anexo B.
- **m3** — aplicado: glosario (sección 0) con las reglas 1b, 4, 8 y 11 de `REGLAS.md`.
- **m4** — aplicado: glosario con A13, A16, E_4, E_V7, opción D, enmienda D5, ablación, campeón, candidato, hallada.
- **m5** — aplicado: el glosario define sistemas y métricas antes de la sección 1; no se reordenaron las secciones.
- **m6** — aplicado: se eliminó §2.3 y su contenido pasó a §4.3; §2.2 (piezas) y §4.2 (flujo) se mantienen separadas.
- **m7** — aplicado: referencias renumeradas por orden de primera aparición (script con verificación de que cada cita tiene entrada).
- **m8** — marcador: títulos de [13], [15] y [16] (ahora [28], [21], [22]) con `[buscar fuente: título original]`.
- **m9** — marcador: lista de librerías y técnicas sin referencia con `[buscar fuente]`.
- **m10** — aplicado: JAFROC aclarado (se cita como fuente del paradigma; no se usa).
- **m11** — marcador: `[buscar fuente]` para el intervalo percentil y el bootstrap por conglomerados.
- **m12** — aplicado: Holm no exige independencia; es conservador porque no usa la dependencia.
- **m13** — aplicado: origen de 0,47 s (`DETECTOR/README.md:20`), 12.861 MiB (`summary.json`, `peak_gpu_mib`), 0,094 mm y centelleador (`r1_equipo_densidad.md:29`), 197 tests y 31 a 47 s (`reproducir.md:376-378, 308`).
- **m14** — aplicado: partición y elección de las imágenes de VinDr (semilla, `GroupShuffleSplit`, 1.500 negativas) en 1.3.
- **m15** — aplicado: la semilla 20260922 es la por defecto del proyecto (`splits.py:24`) y se declara que no es independiente entre usos (1.2).
- **m16** — aplicado: columnas «Razón VinDr» y «Cutout» definidas; los cuatro tiempos de GPU compartida marcados con asterisco.
- **m17** — aplicado: quitados los comentarios sobre «ya está corregido» y «ya distinguen».
- **m18** — aplicado: detalles de `massfeat` editable y `PYTHONPATH` en el anexo B.
- **m19** — aplicado: columna GPU por detector (2.1) y GPU de `saml` (8.1).
- **m20** — aplicado: INbreast en la lista de FP/img y composición en 1.8 y 5.1.
- **m21** — aplicado: semillas declaradas, «menos de 4 semillas» explicado como cautela y estabilidad del IC con 2.000, 5.000 y 10.000 réplicas (resuelta el 20/11 con N2, en 6.1).
- **m22** — aplicado: se retiró la mención de los GMACs y la huella de E_V10 + c_saml en GPU (resuelta el 20/11 con N4, `n4_huella_ev10.md`) está en 8.2.
- **m23** — aplicado: Bunch se cita 1977 (fecha de Crossref) y se anota que la cita habitual dice 1978.
- **m24** — aplicado: «paciente con masa / sin masa» en lugar de «imagen»; origen de la tabla de atributos de `exp056` (5.3).
- **m25** — aplicado: «tests automáticos» para el código y glosario para `val`, `val_ext`, prueba.

**Frases que sobreafirman**
- **S1** — aplicado (1.1). **S2** — aplicado (cabecera). **S3** — marcador (la decisión de Pablo de M4). **S4** — aplicado (1.7). **S5** — aplicado (7.1). **S6** — aplicado (2.2, punto 5). **S7** — marcador (`[buscar fuente]` del preentrenamiento; además la frase era falsa para dos miembros del campeón). **S8** — aplicado (1.4). **S9** — aplicado (7.5). **S10** — aplicado (4.3; en CDD-CESM se comprobó con `r1_contrastes.md:22-23, 111-114`: el campeón con (a) trabaja a 0,79 FP/img y su Dice no cambia). **S11** — aplicado (4.2 y 5.2).

**Contradicciones que viven en otros documentos (no editados)**
- «512 px = 3 veces el lado»: `docs/protocolo_prueba.md:33`, `docs/capitulo_resultados.md:104, 168-169, 230` (el código dice 2 veces la caja detectada en la red; 3 veces solo en el recorte).
- «Campeón de 12 detectores solo de película»: dos de sus 8 Faster R-CNN se entrenaron con VinDr (`docs/diseno_detector_digital.md:34` ya lo dice): `docs/mapa_tesis.md:7`, `docs/comparacion_literatura.md:42`, `docs/resultados_tesis.md:161`, `docs/revision_capitulo.md:87`, `docs/prototipo_noel.md:28` (sin seguimiento en git).
- «Mayor puntuación = desplegable»: `docs/mapa_tesis.md:18, 64, 79, 147, 151` y `docs/capitulo_resultados.md:229` (el Dice usa la anotación para emparejar).
- «En `train` solo hay 1.340 sin masa»: `docs/datasets.md:104-106` (se eligen 1.500 y se parten 1.340/160).
- «Holm conservador pero no independiente»: `docs/capitulo_resultados.md:219-220`, `docs/r1_contrastes.md:135`.
- «Otro procesado» de TOMPEI-CMMD: `docs/capitulo_resultados.md:67, 637`, `docs/diseno_detector_digital.md:22`, `docs/sesion_apertura_prueba.md:61`.
