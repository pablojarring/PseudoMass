# Comparación con la literatura (P6, preparación; 16/11/2026; textos completos revisados el 18/11/2026)

**Estado: borrador de preparación.** La prueba oficial sigue bloqueada (regla 1). Toda cifra de "Este trabajo" es de **validación**
(CBIS `val`, TOMPEI-CMMD y CDD-CESM `val_ext`) y se marca así; la columna "nuestra prueba" queda vacía hasta P5. Con esto no se
afirma "mejor que el estado del arte" (ver "Qué es comparable y qué no").

**Reglas aplicadas.** Regla 11: solo revistas con revisión por pares, sin preprints, cifras solo de lo leído (nunca de memoria). Las
siete revistas son de editoriales admitidas (Elsevier, IEEE, Nature, Springer, MDPI), de modo que ninguna fila lleva la marca
"[fuente no admitida de inicio: por presentar a Noel]". Todos los DOI se comprobaron en Crossref el 16/11/2026 (título, autores, año).
Qué se leyó de cada trabajo está en la columna "Lectura". **Revisión del 18/11:** Nguyen 2026 pasa a **texto completo** (IEEE Access, acceso abierto CC BY 4.0); Yan 2021 y YOLO-LOGO 2022 **siguen en "solo resumen"** (no hay copia legal accesible; ver sus filas). Los tres DOI se volvieron a comprobar en Crossref el 18/11 (título, autores, revista, volumen, páginas y año coinciden).

**Cómo leer las tablas.** Para que quepan, las columnas pedidas van en dos tablas con la misma clave de fila: A (diseño del estudio) y
B (acierto, métrica y tipo de Dice). Cuando algo no se leyó se escribe "no leído" y no se rellena.

## Tabla A. Diseño: tarea, datos, partición, resolución, código

| Trabajo y DOI | Lectura | Tarea | Bases de entrenamiento | Base de evaluación | ¿Datos del destino en el entrenamiento? | Partición (por paciente; ¿pública?) | Resolución | Código público |
|---|---|---|---|---|---|---|---|---|
| **MassSeg-Framework**, Zambrano et al., *Life* 16(4):653, 2026 (MDPI). 10.3390/life16040653 | Texto completo (PDF local) | Cascada: YOLOv11-nano detecta, contorno activo de Chan-Vese segmenta | `dCBIS` (1.686 masas, 1.582 imágenes de CBIS-DDSM, copia Kaggle `cheddad/miniddsm2`) y `dINbreast` (115 masas, 106 imágenes, copia Kaggle `ramanathansp20/inbreast-dataset`); un modelo por base (§3.3.1) | Su propio 30 % de CBIS (`dCBIS`) y su propio 10 % de INbreast; MIAS solo cualitativo (§4.4, sin Dice) | **Sí**: entrenan y evalúan dentro de la misma base | 90/10 (INbreast) y 70/30 (CBIS) "según el número de imágenes"; el texto no dice que sea por paciente; **lista de la partición no publicada**; validación cruzada estratificada de 10 partes dentro del entrenamiento (§3.3.3). Datos: copias de Kaggle | 640 × 640 (§3.3.2); Chan-Vese con radio 40 y 436 iteraciones, también a 640 × 640 (§3.3.5) | No: la Declaración de disponibilidad solo enlaza los datos |
| **Garrucho et al.**, *Artif. Intell. Med.* 132:102386, 2022 (Elsevier). 10.1016/j.artmed.2022.102386 | Texto completo (PDF, 15/11; `novedad.md`) | Solo detección (8 detectores, incluidos transformers) | OPTIMAM, solo Hologic (**acceso restringido**) | OPTIMAM Siemens, GE y Philips; INbreast; BCDR | **No** (sin ajuste fino); con ajuste fino en BCDR aparte (tabla 8) | No anotada en `novedad.md` | No anotada | No anotado |
| **Ribli et al.**, *Sci. Rep.* 8:4165, 2018 (Nature). 10.1038/s41598-018-22437-z | Texto completo (PDF Nature, 7 págs.; `novedad.md`, D3) | Detección y clasificación (Faster R-CNN VGG16); **sin segmentación** | DDSM (**película digitalizada**, 2.620 exámenes, anotación a píxel) **más** un conjunto digital propio (Semmelweis, 847 imágenes Hologic, 174 pacientes, **no público**) (p. 2, Data) | INbreast (115 casos, se excluyen 8; solo lesiones **malignas**, convertidas a cajas) (p. 2, Data); además AUC 0,85 en el DREAM Challenge, sin anotación de lesión | **No**: INbreast solo en prueba, sin ajuste ni validación cruzada. Matiz: el entrenamiento incluye un conjunto digital de otro centro | No aplica: INbreast entera es prueba; el remuestreo es por imagen, sin decir si agrupa por paciente | Lado largo < 2.100 y corto < 1.700 px (p. 3, Methods) | **Sí**: https://github.com/riblidezso/frcnn_cad (p. 1, resumen) |
| **Yan et al.**, *Biocybern. Biomed. Eng.* 41(2):746-757, 2021 (Elsevier). 10.1016/j.bbe.2021.03.005 | **Solo resumen** (revisado 18/11): ScienceDirect devuelve 403, también en la URL de la versión aceptada (`/science/article/am/pii/S0208521621000334`, que OpenAlex lista); la copia de HAL (hal-03165824, versión 1) sigue tras un reto antirrobot (no se eludió); Unpaywall rechazó el correo de prueba (HTTP 422) y no se usó otro; la versión arXiv es preprint y no vale | Cascada: detector multiescala + codificador-decodificador anidado, mamografía completa sin intervención | INbreast **y** CBIS-DDSM (reparto: no leído) | INbreast, partes de prueba | **Sí** (INbreast en el entrenamiento; prueba separada dentro de INbreast) | No leída | No leída ("alta resolución", resumen) | No leído |
| **YOLO-LOGO**, Su et al., *Comput. Methods Programs Biomed.* 221:106903, 2022 (Elsevier). 10.1016/j.cmpb.2022.106903 | **Solo resumen** (PubMed 35636358; Crossref sin resumen). Revisado 18/11: OpenAlex da `oa_status: closed` sin repositorio, Europe PMC "Subscription required" y ScienceDirect 403; no hay copia legal accesible. Texto completo no leído | Cascada de dos pasos: YOLOv5L6 detecta y recorta; ramas global y local de transformadores segmentan | No leído | "Dos bases independientes": CBIS-DDSM e INbreast (resumen) | No leído | No leída | No leída (el resumen dice "alta resolución" para el detector) | No leído |
| **Manolakis et al.**, *J. Imaging Inform. Med.* 38(6):3852-3867, 2025 (Springer). 10.1007/s10278-025-01471-0 | Resumen (Crossref) y texto completo en PMC (PMC12701095), leído el 16/11 | Cascada ligera: YOLOv5 nano detecta, SegNet con convoluciones separables (20 k parámetros) segmenta | CBIS-DDSM (1.592 imágenes con máscara: 1.231 de entrenamiento y 361 de prueba, la partición oficial) | CBIS-DDSM prueba oficial; INbreast (107 imágenes con máscara) **solo como prueba** | CBIS: sí (misma base). INbreast: **no** (solo prueba; el artículo no dice si hay ajuste en INbreast) | CBIS: partición oficial (por paciente, pública). Validación: no se da el tamaño. INbreast: toda es prueba | Detección: 640 × 640; segmentación: recortes de 128 × 128 | **No**: "Data sharing is not applicable"; sin enlace a código |
| **Nguyen et al.**, *IEEE Access* 14:121182-121194, 2026 (IEEE, acceso abierto CC BY 4.0). 10.1109/access.2026.3718017 | **Texto completo** (PDF de IEEE Xplore, 13 págs., leído el 18/11; las páginas citadas son las de la revista, 121182-121194) | Solo detección de masas (EfficientDet-D0, 4,0 M de parámetros) con adaptación de dominio **no supervisada**: aumento DehazeBlend y discriminadores de dominio "mutuamente excluyentes" (fondo/instancia) (p. 121184-121186) | **Origen con cajas**: CBIS-DDSM (970 imágenes de entrenamiento) o VinDr-Mammo (922), según la dirección. Solo imágenes con masas (1.521 de CBIS y 1.439 de VinDr tras filtrar). Mitad de cada lote viene del destino **sin etiquetas** (p. 121187-121188) | Test del destino: VinDr-Mammo (297 imágenes) en CBIS → VinDr; CBIS-DDSM (307) en VinDr → CBIS. Supervisado de referencia: entrenado y evaluado en la misma base (Tablas 1-2) | **Sin etiquetas del destino, pero con sus imágenes** durante el entrenamiento ("annotations of the target datasets are not used in training", p. 121187). El texto no precisa qué partición de imágenes del destino se usa | **Por paciente**, 64/16/20 con estratificación iterativa por BI-RADS, densidad y categoría de hallazgo, siguiendo el procedimiento de VinDr-Mammo; CBIS-DDSM se parte de nuevo (970/244/307; el texto no menciona la partición oficial). Listas de la partición: no consta que se publiquen (p. 121187) | Recorte de la mama y relleno a 1.600 × 1.600; entrada del detector 1.280 × 1.280 (p. 121188) | **No consta**: el texto no trae enlace a código propio ni declaración de disponibilidad de datos (búsqueda de "github", "code" y "availab" en el PDF); la implementación se adapta de `rwightman/efficientdet-pytorch` [34] |

## Tabla B. Acierto, métrica y cifra, tipo de Dice

| Trabajo | Definición de acierto | Métrica y cifra exacta (ubicación) | Tipo de Dice |
|---|---|---|---|
| **MassSeg-Framework** | Detección: IoU 0,5 y confianza 0,4 (§3.3.4-3.3.6) | **Dice medio 0,700 en `dCBIS`** (§4.3, p. 18, y Tabla 5, p. 20) y **0,721 en `dINbreast`** (§4.3, p. 17). HD95 mediana 132,85 px y media 991,33 px (CBIS); 45,83 y 535,77 px (INbreast). mAP50 0,709 (CBIS) y 0,862 (INbreast) con confianza 0,4 (Tablas 1-2; resumen) | **No definido**: el texto no dice cómo cuentan las masas no halladas. Es cascada automática (detección en la imagen redimensionada, Tabla 5: "Automatic detection: yes *"); la propia Tabla 5 la contrasta con trabajos de recortes anotados. No se puede decir que sea cascada completa con 0 para las no halladas |
| **Garrucho et al.** | Acierto si IoU > 0,1 (`novedad.md`) | TPR a 0,75 FP/img con IC 95 %. Sin datos del destino (mejor modelo, tabla 5): **INbreast 1,000** (AUC de la FROC 0,98-0,99); **BCDR 0,765 [0,704; 0,825]** (AUC 0,68). Con ajuste fino en BCDR (tabla 8): 0,873 [0,821; 0,925]. AUC de la FROC con FP/img en [0, 1] | No aplica (solo detección) |
| **Ribli et al.** | Centro de la caja propuesta dentro de la caja anotada; sin IoU (p. 4, FROC analysis) | Sensibilidad 0,9 con 0,3 FP/img (p. 5, Discussion; la p. 4 escribe ".09 y .03", errata evidente); con 3 FP/img se detectan todas (p. 4, Fig. 3). **AUC 0,95 por mama** en INbreast, IC percentil 0,91-0,98 (p. 3, Fig. 2). Reto DREAM: AUC 0,85 (p. 1) | No aplica (sin segmentación) |
| **Yan et al.** | No leído | **Dice medio 80,44 %** en las imágenes de prueba de INbreast (resumen; el plan lo cita como 0,804) | Cascada completa desde la mamografía nativa (resumen: "without any user intervention"). **Masas no halladas en el 80,44 %: no leído** (no leído: cifra pendiente de texto completo) |
| **YOLO-LOGO** | No leído | CBIS-DDSM: **TPR 95,7 %** y **mAP 65,0 %** (detección); **F1 74,5 %** e **IoU 64,0 %** (segmentación) (resumen; sin ubicación en el artículo). El resumen dice que la tendencia es similar en INbreast, sin cifras. No se da Dice | No leído; el resumen da F1 (que para máscaras binarias equivale a Dice, pero no se verificó en el texto) e IoU. Si cuenta las masas no halladas: no leído (no leído: cifra pendiente de texto completo) |
| **Manolakis et al.** | Detección: mAP@0,5. Segmentación: Dice e IoU "con umbral 0,5" (texto: "we report the Dice coefficient and IoU (with a threshold of 0.5)") | CBIS-DDSM: **Dice 89,4 %**, IoU 81,0 %, mAP@50 50,3 %; INbreast: **Dice 87,0 %**, IoU 77,3 %, mAP@50 68,2 % (resumen; Tabla 3 y Tabla 5 del texto, variante SegDSC4_90) | **No evaluada de extremo a extremo**: el segmentador se entrena con recortes de la caja anotada y el artículo no describe cómo se evalúa cuando el detector falla. Lo más probable es Dice con región anotada, pero el texto no lo declara: tratar como "no comparable con cascada" |
| **Nguyen et al.** | Verdadero positivo si IoU > 0,5 con la caja anotada; métrica AP:50 (COCO, igual al mAP de PASCAL VOC 2012) y AR con 100 detecciones por imagen. **No da FP/imagen ni curva FROC** (p. 121187) | **AP50 en test 0,439** en CBIS-DDSM → VinDr-Mammo y **0,403** en VinDr-Mammo → CBIS-DDSM (resumen, p. 121182; Tabla 5 y texto, p. 121189). Referencias del propio artículo: línea base sin componentes de adaptación 0,353 y 0,015 (Tabla 5, p. 121189; el texto no dice literalmente que sea "solo origen"); entrenado **con etiquetas del destino** (Tabla 2, p. 121188): 0,605 en VinDr test y 0,657 en CBIS test. Un solo modelo por celda; no se reportan IC ni semillas | No aplica (solo detección) |

## Este trabajo (validación; **no es prueba**)

Candidato oficial desde el 15/11: **E_V10 + `c_saml`** (10 Faster R-CNN entrenados con CBIS más cajas de VinDr-Mammo; segmentador con
pseudo-máscaras de SAM ViT-L, Kirillov et al., ICCV 2023; 4 semillas, conjunto). Campeón: 12 detectores (2 de ellos con cajas de VinDr en el entrenamiento; el resto solo con película) + U-Net
ConvNeXt-T. Entrada del detector: caché a 1.536 px. Partición por paciente: CBIS oficial (train/val/test; "val" sale del
entrenamiento oficial), TOMPEI-CMMD y CDD-CESM 30 % `val_ext` / 70 % `test_ext` por paciente (`docs/historico/reproducir_noviembre.md`). Código: este
repositorio (rama `autonomo`); TOMPEI-CMMD y CDD-CESM no se usan para entrenar (VinDr-Mammo aporta solo cajas de entrenamiento). **Matiz**: las
decisiones de diseño del candidato se tomaron mirando TOMPEI `val_ext` (comparaciones múltiples, `docs/mapa_tesis.md` §9), así que
esa partición no es "no tocada"; la prueba (`test_ext`) sí lo es.

### Detección en la convención de Garrucho (TPR a 0,75 FP/img, acierto IoU ≥ 0,1, AUC de la FROC con FP/img en [0, 1])

Todas las cifras de esta sección son de **validación**. Origen: `exp057_prueba_unica_saml/val/tabla.json` (`detector.<det>.froc_ic`, métricas de D2;
`docs/resultados_tesis.md` §2c; el detector es idéntico en `exp057_prueba_unica_sam`). IC 95 % por bootstrap de pacientes (2.000 réplicas). Diferencia de convención: aquí
IoU ≥ 0,1 (Garrucho: > 10 %); FP/img calculado sobre las imágenes de la partición (CBIS 188, TOMPEI 614, CDD-CESM 121). El AUC es el área de la
sensibilidad frente a FP/img en [0, 1].

| Base (validación) | Detector | TPR a 0,75 FP/img, IoU ≥ 0,1 [IC 95 %] | AUC de la FROC (IoU ≥ 0,1) [IC 95 %] | Con centro (criterio de Ribli) a 0,75 FP/img | Nuestra prueba |
|---|---|---|---|---|---|
| CBIS val (202 masas) | campeón | 0,851 [0,794; 0,900] | 0,763 [0,691; 0,828] | 0,851 | (vacía hasta P5) |
| CBIS val | E_V10 | 0,847 [0,784; 0,899] | 0,763 [0,694; 0,826] | 0,837 | (vacía hasta P5) |
| TOMPEI val_ext (320 masas) | campeón | 0,741 [0,675; 0,790] | 0,610 [0,559; 0,659] | 0,759 | (vacía hasta P5) |
| TOMPEI val_ext | E_V10 | **0,859 [0,810; 0,903]** | **0,772 [0,727; 0,813]** | 0,875 | (vacía hasta P5) |
| CDD-CESM val_ext (42 masas) | campeón | 0,810 [0,681; 0,939] | 0,680 [0,521; 0,844] | 0,929 | (vacía hasta P5) |
| CDD-CESM val_ext | E_V10 | 0,857 [0,690; 0,974] | 0,751 [0,600; 0,897] | 0,929 | (vacía hasta P5) |
| INbreast val_ext (32 masas, 15 pacientes con masa) [INbreast: permiso en trámite] | campeón | 0,969 [0,895; 1,000] | 0,905 [0,819; 0,993] | 0,969 | (vacía hasta P5) |
| INbreast val_ext [INbreast: permiso en trámite] | E_V10 | 0,969 [0,909; 1,000] | 0,957 [0,887; 1,000] | 0,969 | (vacía hasta P5) |

Ribli mide 0,9 a 0,3 FP/img con criterio de centro en INbreast (solo malignas). Lo más cercano nuestro es el centro a 0,25 FP/img (E_V10:
CBIS 0,748; TOMPEI 0,762; CDD-CESM 0,905; `docs/resultados_tesis.md` §2). Son bases distintas: se pone como orden de magnitud, no como
comparación. **INbreast** (D4) se evalúa solo en su `val_ext` [INbreast: permiso en trámite]: filas añadidas arriba (origen: `exp059_inbreast/val/tabla.json`, `detector.<det>.froc_ic`, clave
`cesm_val_ext` = INbreast; 122 imágenes; las columnas de centro salen de `tabla.md` de la misma carpeta), y es la base que comparten Garrucho, Ribli, Yan, MassSeg,
YOLO-LOGO y Manolakis. Con 32 masas de 15 pacientes los IC llegan a 1,000 y la sensibilidad cambia de 0,969 a 1,000 con una sola masa.

### Segmentación y cascada (candidato `c_saml`, regla (b): umbral de 1 FP/img en la validación de cada base)

Origen: `exp057_prueba_unica_saml/val/tabla.json` y `ev10_propio/evaluar_seg.json` (es la fuente de `docs/resultados_tesis.md` §1-2c; igual a `exp055_prueba_unica_saml`). El Dice
con caja anotada es `oraculo_3` (ventana de 3 veces el lado de la caja anotada, la misma que usa el sistema desplegado).

| Base (validación) | Dice de cascada, mayor puntuación (masa no hallada = 0) | Dice de masas halladas | Dice con caja anotada (región anotada, ayuda geométrica) | Cota: mejor detección (mira la anotación) | Nuestra prueba |
|---|---|---|---|---|---|
| CBIS val (202 masas) | **0,688** [campeón 0,690] | 0,805 [campeón 0,807] | 0,821 | 0,702 | (vacía hasta P5) |
| TOMPEI val_ext (320 masas) | **0,713** [campeón 0,593] | 0,814 [campeón 0,758] | 0,811 | 0,738 | (vacía hasta P5) |
| CDD-CESM val_ext (42 masas) | **0,615** [campeón 0,556] | 0,747 [campeón 0,707] | 0,706 | 0,658 | (vacía hasta P5) |

Diferencia candidato − campeón (mayor puntuación, misma regla, IC 95 % por paciente): CBIS −0,002 [−0,020; +0,016]; TOMPEI +0,120
[+0,094; +0,147]; CDD-CESM +0,059 [+0,029; +0,095]. Definiciones: "halladas" = masas con una detección sobre el umbral cuyo centro cae
en la caja anotada; se segmenta la de mayor puntuación entre las que aciertan. Dice de cascada = tasa de hallazgo × Dice de halladas
(`docs/resultados_tesis.md` §6b).

IoU de máscaras y HD95 de las masas halladas (validación, regla (b), media con IC 95 % por paciente; HD95 en **píxeles de la ventana de evaluación** de
512 px, que mide 3 veces el lado de la caja detectada; una masa no hallada no entra; `exp057_prueba_unica_saml/val/tabla.json`, `docs/resultados_tesis.md` §2c):

| Base (validación) | IoU de halladas, campeón | IoU de halladas, `c_saml` | HD95 de halladas, campeón (px) | HD95 de halladas, `c_saml` (px) |
|---|---|---|---|---|
| CBIS val (176 de 202 halladas) | 0,671 [0,645; 0,697] | 0,670 [0,643; 0,695] | 55,5 [47,9; 64,8] | 56,3 [48,5; 65,3] |
| TOMPEI val_ext (263 / 290 de 320) | 0,587 [0,565; 0,611] | 0,673 [0,651; 0,695] | 95,5 [87,3; 103,6] | 69,7 [62,7; 77,0] |
| CDD-CESM val_ext (37 de 42) | 0,483 [0,421; 0,537] | 0,560 [0,486; 0,632] | 117,2 [91,0; 145,9] | 99,4 [70,6; 130,4] |

El HD95 de MassSeg (mediana 132,85 px en CBIS) está en sus píxeles (otra ventana y otro remuestreo) y **no es comparable** con estas cifras, cuya unidad
es el píxel de una ventana de 512 px; solo se podría comparar con la misma ventana, que no se conoce.

### Emparejamiento fila a fila con la literatura

| Fila comparable | Convención que se copia | Nuestra cifra de validación en esa convención | ¿Se puede poner al lado? |
|---|---|---|---|
| MassSeg, Dice 0,700 en CBIS | Dice de cascada automática; no define las masas no halladas | CBIS val: 0,688 (mayor puntuación, no halladas = 0); 0,805 (solo halladas); 0,821 (caja anotada) | Solo con las tres cifras y la advertencia de que la convención de MassSeg no está definida. Su 30 % de prueba no está publicado; el nuestro es la prueba oficial (P5) |
| Garrucho, TPR a 0,75 FP/img, IoU > 0,1 | Detección, sin datos del destino | Tabla de detección de arriba (TOMPEI 0,859; CDD-CESM 0,857; CBIS 0,847) | Sí en la métrica; **no** en la base (su destino es OPTIMAM, INbreast y BCDR, no las nuestras) y entrenamos con película más cajas de VinDr |
| Ribli, sensibilidad 0,9 a 0,3 FP/img (centro) | Detección en INbreast malignas | INbreast val_ext [INbreast: permiso en trámite]: centro a 0,25 FP/img, campeón 0,875 y E_V10 0,969 (`exp059_inbreast/val/tabla.md`); nuestras masas no son solo malignas | No: otra partición y otras masas; solo orden de magnitud |
| MassSeg, Dice 0,721 en INbreast (`dINbreast`, §4.3) | Dice de cascada automática, un modelo entrenado en INbreast; masas no halladas sin definir; partición 90/10 por imagen no publicada | INbreast val_ext [INbreast: permiso en trámite]: candidato `c_saml` 0,840 (mayor puntuación, no halladas = 0), 0,876 (solo halladas); campeón 0,805 y 0,840 (`exp059_inbreast/val/tabla.json`, regla b) | Se puede poner al lado **solo con las advertencias**: ellos entrenan con INbreast y evalúan en otra parte de INbreast (otra partición, 10 % de 115 masas); nosotros **sin datos de INbreast en el entrenamiento** y sobre 32 masas de 15 pacientes. Sin esas diferencias en el pie de la tabla no se compara |
| Garrucho, INbreast TPR 1,000 a 0,75 FP/img (mejor modelo, tabla 5) | Detección, sin datos del destino, acierto IoU > 0,1 | INbreast val_ext [INbreast: permiso en trámite]: TPR a 0,75 FP/img (IoU ≥ 0,1) 0,969 [0,909; 1,000] E_V10 y 0,969 [0,895; 1,000] campeón; AUC FROC 0,957 y 0,905 (`exp059_inbreast/val/tabla.json`) | Sí en la convención (también sin datos del destino); **no** en la partición (la suya es otra; la nuestra es el 30 % por paciente `val_ext`), el origen (OPTIMAM Hologic frente a película y cajas de VinDr) ni la segmentación. Con 32 masas, 0,969 es una masa fallada de 32; **no** se concluye diferencia con su 1,000 |
| Yan, Dice 0,8044 en INbreast | Cascada en INbreast, con INbreast en el entrenamiento | INbreast val_ext [INbreast: permiso en trámite]: candidato 0,840 / campeón 0,805 (como arriba) | No (distinta partición y usa datos del destino; su manejo de no halladas no leído) |
| YOLO-LOGO, TPR 95,7 % y F1 74,5 % en CBIS | Sin definir el acierto ni el F1 | CBIS val: sensibilidad con centro 0,871 a 1 FP/img; Dice de halladas 0,805 | No hasta leer el texto completo |
| Manolakis, Dice 89,4 % en CBIS | Región anotada probable | CBIS val con caja anotada: 0,821 | Solo con "caja anotada"; aun así, su segmentador usa recortes de 128 × 128 y nosotros ventana de 3× en 1.536 px |
| Nguyen, AP50 0,439 (CBIS → VinDr, test, IoU > 0,5) | Detección con adaptación no supervisada (imágenes del destino sin etiquetas); sin cajas del destino | Sin equivalente: no medimos AP50 en VinDr (reservado, regla 1b) y VinDr no es destino sino fuente de cajas. Referencia propia: AP50 de E_V10 en TOMPEI val_ext 0,541 y en CBIS val 0,651 | No: otras bases de destino, otra métrica, otros detectores, otra partición de CBIS (ellos la parten de nuevo) y sin Dice. Ver la sección "Nguyen 2026 y H4" |

## Qué es comparable y qué no

- **Dónde se mide nuestro Dice de cascada (N6, solo validación; `docs/n6_recorte_gt.md`).** El Dice de cascada de este documento se calcula en el cuadro de 512 px, 2 veces el lado de la caja detectada, con la máscara anotada recortada a ese cuadro, no en la imagen entera. Con la máscara completa de la masa, sin recortar, el Dice cambia así (cada sistema con su regla registrada): CBIS +0,002 (campeón y candidato); TOMPEI −0,023 el campeón (0,624 → 0,601) y −0,007 el candidato (0,713 → 0,706); CDD-CESM −0,090 el campeón (0,556 → 0,466) y −0,076 el candidato (0,615 → 0,539); INbreast −0,000 y +0,001 (0,805 → 0,804; 0,840 → 0,841) [INbreast: permiso en trámite]. Candidato − campeón pasa de +0,089 a +0,105 en TOMPEI y de +0,059 a +0,073 en CDD-CESM: la mejora no se infla. Consecuencia para la comparación: nuestras cifras de TOMPEI y sobre todo de CDD-CESM quedan por encima de lo que daría una medida en la imagen entera, y lo hacen menos en CBIS e INbreast. Un trabajo que mida el Dice en la imagen entera no es comparable con la cifra recortada sin este ajuste; en cuáles lo hace no se afirma aquí, porque ningún documento de esta comparación lo da y los textos pendientes (Yan, YOLO-LOGO) no se han leído.
- **MassSeg (Zambrano et al. 2026).** Es la comparación que más importa para la defensa (el trabajo agradece financiación de la USFQ; si es el grupo del tutor, el tribunal la conoce). La cifra de CBIS (0,700) sale de una
  partición propia 70/30 por imagen, no publicada, de una copia de Kaggle, con el detector y el segmentador entrenados en la misma base. Nuestro
  CBIS val y la prueba oficial no son su 30 %. La definición de Dice con masas no halladas no está en el artículo: hay que pedir a Noel o a los autores el protocolo
  exacto antes de la tabla final. Por eso ponemos las tres cifras (cascada con 0, solo halladas, caja anotada) y no una sola.
  **INbreast (0,721, `dINbreast`).** Comparable en la tarea (cascada automática de masas en INbreast) y en la base, **no** en el diseño: su modelo de INbreast se entrena con INbreast
  (90/10 por imagen, partición no publicada, copia de Kaggle) y el nuestro no ve nada de INbreast; nuestra cifra sale de `val_ext` (30 % por paciente, 32 masas, 15 pacientes con masa; [INbreast: permiso en trámite]), con IC anchos
  por pocos pacientes (candidato − campeón +0,035 [+0,009; +0,070]). Si el tribunal pregunta, la lectura honesta es "mismo orden de magnitud, sin ventaja demostrable en ningún sentido".
- **Garrucho et al. 2022.** Referencia de la **métrica de detección** (TPR a 0,75 FP/img, IoU > 0,1, AUC de la FROC) y de la generalización
  de dominio sin datos del destino, pero en digital con OPTIMAM Hologic como origen (acceso restringido) y sin segmentación. Su INbreast
  (1,000) está saturada. No es comparable en bases; sí en la convención. Nuestro caso añade película en el entrenamiento.
  Con INbreast `val_ext` [INbreast: permiso en trámite] nuestro TPR a 0,75 FP/img es 0,969 (una masa de 32 no hallada); su partición de INbreast no se conoce a partir de `novedad.md`.
- **Ribli et al. 2018.** Antecedente directo de "película (más algo digital) → INbreast sin ajuste fino" (ver la frase de H4 abajo). Mide
  detección con criterio de centro, solo malignas y en una base; sin segmentación. No sirve para comparar Dice.
- **Yan et al. 2021.** Cascada con Dice 80,44 % en INbreast, pero con INbreast en el entrenamiento, por lo que no es generalización a base
  externa. La fila queda "no leído: cifra pendiente" para partición, resolución, acierto y manejo de las no halladas hasta tener el PDF del
  editor (Pablo o Noel, acceso institucional). Existe una versión arXiv (2002.12079), que es preprint y no se usa. **Revisado el 18/11:** sigue sin haber copia legal accesible (ver Tabla A).
- **YOLO-LOGO (Su et al. 2022).** Solo resumen. Reporta detección y segmentación en CBIS-DDSM, pero no se sabe cómo parte los datos, qué
  cuenta como acierto ni si el F1 se calcula sobre masas halladas. No se compara con nuestras cifras hasta leer el texto completo. Revisado el 18/11: acceso cerrado y sin copia en repositorio. (Nguyen 2026, p. 121182-121183, cita de segunda mano un mAP de YOLO-LOGO en INbreast; no se transcribe aquí por no venir del original.)
- **Manolakis et al. 2025.** Texto leído. Los Dice de 89,4 % y 87,0 % corresponden a un segmentador entrenado y evaluado con recortes
  de la caja anotada (128 × 128), sin evaluación de extremo a extremo. Es comparable, como mucho, con nuestro Dice con caja anotada, no con el de cascada.
  Sin código ni datos publicados.
- **Nguyen et al. 2026.** Texto completo leído el 18/11. Antecedente más cercano **en el par de bases y la modalidad** (CBIS-DDSM película y VinDr digital, detección de masas), con
  adaptación no supervisada (ve imágenes del destino, no etiquetas ni cajas). Solo detección, AP50 con IoU > 0,5, un modelo por celda sin IC. No comparable con nuestro Dice; se cita para acotar H4 (sección siguiente).
  Nuestra línea base de adaptación sin etiquetas es A5 (AdaBN, exp043; `docs/resultados_tesis.md` §5).

## Nguyen 2026 y H4: qué hace, en qué se parece y en qué no (texto completo, 18/11)

**Qué hace Nguyen.** Entrena un EfficientDet-D0 con las cajas de una base (origen) y, en el mismo entrenamiento, con **imágenes sin etiquetas** de la otra (destino), alineando
las características con discriminadores adversariales (p. 121184-121186). Dos direcciones: CBIS-DDSM → VinDr-Mammo (AP50 0,439) y VinDr-Mammo → CBIS-DDSM (0,403), IoU > 0,5, test por paciente
(p. 121187, Tabla 5 p. 121189). Aporta también dos referencias útiles: la línea base sin adaptación (0,353 y 0,015) y el modelo entrenado con etiquetas del destino (0,605 en VinDr, 0,657 en CBIS; Tabla 2).

**La descripción del plan ("detector entrenado con película + cajas digitales → mejora en digital externa") no coincide con el artículo.** En ninguna dirección entrena con película **y** cajas digitales a la vez: la
dirección CBIS → VinDr usa solo cajas de película, y la dirección VinDr → CBIS usa solo cajas digitales y evalúa en película. Las cajas del destino no se usan ("annotations of the target datasets are not used in training", p. 121187).

| | Nguyen 2026 | H4 de esta tesis |
|---|---|---|
| Supervisión del destino digital | Ninguna (solo imágenes sin etiquetas del destino) | **Cajas** de VinDr-Mammo en el entrenamiento |
| Mezcla película + cajas digitales | No; cada entrenamiento tiene un solo origen con cajas | Sí: CBIS (película) + VinDr (cajas) |
| Base de destino de la evaluación | VinDr-Mammo (y CBIS-DDSM en la otra dirección); el destino **es** la base de las imágenes vistas | TOMPEI-CMMD y CDD-CESM, que no aportan nada al entrenamiento |
| Tarea y métrica | Detección, AP50 con IoU > 0,5; sin FP/imagen | Cascada detector → segmentador, **Dice de la cascada**; además detección con FROC |
| Diseño | Un EfficientDet-D0, un modelo por celda, sin IC ni réplicas | Ablación con y sin cajas de VinDr, réplicas y contrastes pareados por paciente |
| Qué se mide | Cuánto recupera la adaptación sin etiquetas | El efecto de **añadir cajas digitales** (supervisión débil) |

**En qué se parece.** Mismo par de modalidades (película digitalizada frente a digital), mismas dos bases públicas, detección de masas, partición por paciente y la misma motivación (brecha película → digital sin anotación a píxel en el destino).
**Qué sí respalda de nuestra premisa (de forma indirecta):** su detector entrenado solo con CBIS alcanza AP50 0,353 en VinDr frente a 0,605 si se entrena con VinDr (Tablas 5 y 2; la línea base se entiende "solo origen", el texto no lo declara literalmente): hay una brecha grande de dominio que las etiquetas digitales cierran. **Qué no mide:** si añadir las cajas digitales a un detector de película mejora algo, ni nada sobre segmentación.

**Frase acotada para la tesis (no afirma novedad):** "Nguyen et al. (2026) estudian el mismo par de modalidades, película digitalizada (CBIS-DDSM) y digital (VinDr-Mammo), en detección de masas. Con un detector ligero (EfficientDet-D0) sin etiquetas del destino, la adaptación no supervisada alcanza AP50 0,439 en VinDr-Mammo (línea base sin adaptación 0,353; con etiquetas de VinDr, 0,605). No emplean cajas de la base digital en el entrenamiento ni evalúan segmentación. Nuestra H4 plantea otra pregunta: si añadir solo las cajas de una base digital (VinDr-Mammo) al entrenamiento de un detector de película mejora el Dice de la cascada en bases digitales terceras (TOMPEI-CMMD y CDD-CESM) que no participan en el entrenamiento."

Cautela al citar: no escribir "antecedente directo de H4" (es antecedente del problema, no del diseño ni de la medida); sí "antecedente más cercano en el par de bases". Sus cifras de AP50 no se ponen en la misma tabla que nuestro Dice.

## Frase para acotar H4 frente a Ribli (de `docs/novedad.md`, sección D3)

"Entrenar con mamografía digitalizada de película un detector que se usa en mamografía digital sin datos del destino no es nuevo (Ribli et al. 2018 lo hicieron con DDSM más un conjunto digital propio, evaluando en INbreast). Nuestra aportación es medir, con una ablación controlada, cuánto mejora la cascada de segmentación de masas al añadir solo las cajas de una base digital (VinDr-Mammo) a un detector entrenado en película, evaluada sin ajuste fino en bases digitales externas que no participan en el entrenamiento."

Evitar: "primer detector entrenado en película y evaluado en digital sin ajuste" y "el primer trabajo que mezcla película y digital". Citar también
Kallenberg 2008, Agarwal 2019 y 2020, Garrucho 2022 y Nguyen 2026 (`docs/novedad.md`, secciones del 13/11 y 15/11). Matiz sobre Ribli: no hay
ablación "solo película" frente a "película + digital" en su artículo, y el texto no aclara si el modelo evaluado en INbreast incluye el conjunto de
Semmelweis (la lectura natural es que sí).

## Pendientes

1. Texto completo de Yan 2021 y YOLO-LOGO 2022 (editor Elsevier, acceso institucional; sin copia legal accesible el 18/11). ~~Nguyen 2026~~ leído el 18/11. De Garrucho 2022
   falta anotar partición pública, resolución y código (el PDF se leyó el 15/11 y esos campos no quedaron en `novedad.md`).
2. ~~INbreast en validación~~ hecho en `val_ext` [INbreast: permiso en trámite] (`docs/resultados_tesis.md` §7); falta `test_ext` de INbreast (bloqueado hasta P5) y, para MassSeg, el protocolo exacto de las masas no halladas.
3. Columna "nuestra prueba": se llena tras P5 con la misma convención de cada fila; nada de esto cambia el sistema congelado.
