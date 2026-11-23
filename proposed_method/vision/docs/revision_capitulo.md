# Revisión crítica del capítulo de resultados (16/11/2026; revisor exigente, tipo Medical Image Analysis / IEEE TMI)

**Alcance.** Se leyó `docs/capitulo_resultados.md` y se contrastó con `resultados_tesis.md` (RT), `comparacion_literatura.md` (CL), `protocolo_prueba.md` (PP),
`auditoria_prueba_exp022.md` y `novedad.md` (NV). Solo validación: no se abrió ni se calculó nada con `role test`. Las cifras marcadas **[calculado en esta revisión]**
salen de los `dice_por_masa_*.npz` de validación de `$E/exp057_prueba_unica_saml/val/{ev10_propio,campeon_propio}/` (`$E` = `BreastMassFeatureExtraction/outputs/experiments`),
no están guardadas en ningún archivo y hay que convertirlas en un guion con prueba antes de citarlas (ver la sección 5). Estado de cada objeción: **R** = respondida con
evidencia en disco; **S** = falta análisis sin GPU; **G** = falta con GPU; **I** = imposible antes de diciembre.

Nota de procedimiento: al inspeccionar `exp056_descripcion_tompei/tabla_tompei.csv` (solo para contar filas por rol y atributos de `val_ext`) se imprimieron sin querer las primeras
filas, que son de rol `test_ext`: solo atributos de descripción (forma, margen, malignidad, densidad), ninguna métrica de detección ni de segmentación. Se declara aquí por transparencia.

---

## 1. El aporte, como lo entendería un revisor (3 líneas)

Una cascada detector + segmentador entrenada en película (CBIS-DDSM) pierde mucho en mamografía digital externa; añadir al detector las cajas de masa de una base digital
(VinDr-Mammo, sin máscaras) recupera la mayor parte (Dice de cascada +0,09 en TOMPEI-CMMD, +0,035 en CDD-CESM, sin pérdida demostrada en película), y pseudo-máscaras de SAM
para el segmentador añaden un efecto pequeño e incierto (+0,009 [−0,001; +0,019] en TOMPEI). El aporte no es un método nuevo sino una ablación controlada, con réplicas, controles
y negativos, de qué eslabón de la cascada falla al cambiar de dominio. Todo es de validación; la prueba única (P5) y INbreast aún no existen, así que hoy es una hipótesis bien
medida, no un resultado confirmado.

---

## 2. Objeciones mayores (8)

### M1. Optimismo por selección y comparaciones múltiples en TOMPEI `val_ext` (estado: R para el detector; I para el segmentador)

- **Objeción.** Las mismas 320 masas sirvieron para descubrir el efecto de VinDr (el propio `docs/diseno_detector_digital.md` dice "se usó para descubrir el efecto"), elegir
  receta del segmentador (siete intentos, PP §7.3), maestro (`c_sam` → `c_saml` tras ver la validación de ambos), ventana, dosis, etc. (>30 contrastes, sin listado ni corrección).
  Las "réplicas" con detectores nuevos (`exp042`) y con otras familias (YOLO, RT-DETR) se evalúan **sobre las mismas 320 masas**: replican la aleatoriedad de entrenamiento, no
  la de la muestra ni la de la selección. La única réplica con otra muestra es CDD-CESM (42 masas).
- **Por qué importa.** El IC por paciente no incluye la selección; es el ataque estándar contra un efecto "descubierto" y confirmado en la misma validación.
- **Evidencia en disco.** (a) El efecto del detector es enorme frente a cualquier corrección: de `exp057_prueba_unica_saml/val/tabla.json`, (i) = +0,091 [+0,066; +0,116], error estándar
  ≈ 0,0128; con Bonferroni para 30 contrastes (z ≈ 3,14) el extremo inferior sigue en ≈ +0,05 **[calculado en esta revisión, a partir de los IC publicados]**. (b) La regla de formación de E_V
  se fijó por diseño antes de ver resultados (`auditoria_prueba_exp022.md` (a), hechos 2-4; `docs/diseno_detector_digital.md`, "Predicciones registradas el 13/11 08:18"), no por rendimiento
  en TOMPEI. (c) El efecto aparece con 18 detectores de la ronda inicial, 6 posteriores, 4 Ultralytics y en CDD-CESM (Tabla 3). (d) La prueba `test_ext` de TOMPEI y CDD-CESM sigue sin abrirse.
  Para A16 (ii) no hay respuesta posible en validación: es el contraste con más selección y con 6 semillas y SAM ViT-L no se distingue de 0 en cascada (Tabla 4).
- **Respuesta propuesta.** Declarar en el capítulo y en el protocolo: **hipótesis primaria única = efecto del detector (i) y candidato − campeón en TOMPEI `test_ext`** (PP §7.4 ya lo hace);
  (ii) y todo lo de A16 como secundario/exploratorio; las pruebas de CDD-CESM y CBIS como secundarias; aplicar Holm a la familia registrada (≈ 9 contrastes: 3 bases × {total, (i), (ii)}).
  Reescribir "replicado" (sección 4 abajo). Listar los contrastes de val_ext con un recuento real (hoy "más de 30" no tiene listado; se puede reconstruir de los `diario/*.md` y de `exp0xx/*.json`).

### M2. "Digital" frente a fabricante, centro, país y población (estado: S para describirlo; G/I para separarlo)

- **Objeción.** VinDr-Mammo (Vietnam), TOMPEI-CMMD (China) y CDD-CESM (Egipto, mamografía espectral con contraste, imagen de baja energía) son digital, pero pueden compartir fabricante
  o procesado de fábrica. Si VinDr y TOMPEI comparten fabricante, la mejora sería "fabricante/procesado de VinDr", no "digital". En el repositorio **no consta el fabricante** de ninguna de las cuatro
  bases: `diseno_detector_digital.md` afirma que TOMPEI es "otro fabricante y país" sin fuente, y `novedad.md` solo cita el fabricante en un artículo ajeno (Ferreira 2026). Tampoco se sabe el escáner de
  CBIS (película digitalizada con escáneres distintos según el caso).
- **Por qué importa.** Es el eje de la afirmación (1) y de la pregunta del capítulo ("otros centros"); un revisor de MedIA lo pedirá primero.
- **Evidencia en disco.** Indirecta: (a) el control de estilo (VinDr convertido a aspecto de película: +0,071 frente a +0,191, Tabla 3) indica que la apariencia importa y que no es solo "más lesiones"; (b) AdaBN
  y curva tonal (+0,088 y +0,053 solo en detectores de película, ~0 con VinDr) apuntan a estadísticas de imagen, que es exactamente lo que cambia con el fabricante; (c) hay dos poblaciones/equipos
  distintos en destino (TOMPEI, CDD-CESM) con el mismo signo. Nada de esto separa "digital" de "fabricante".
- **Falta.** **S**: leer del encabezado DICOM (`Manufacturer`, `ManufacturerModelName`, `PhotometricInterpretation`, `BitsStored`, `PresentationLUTShape`, `PixelSpacing`) de VinDr train (no es rol de prueba), CMMD
  `val_ext` y CDD-CESM `val_ext`, y tabularlos por base; si alguna base tiene varios fabricantes, estratificar el Dice por fabricante en `val_ext` (descriptivo, sin elegir nada). **I** (antes de diciembre): un
  experimento que excluya del entrenamiento el fabricante de VinDr no es posible sin reentrenar y sin datos de otro fabricante con cajas.
- **Respuesta propuesta.** Hasta tener la tabla, reescribir "mamografía digital" como "dos bases digitales externas (TOMPEI-CMMD, MLO; CDD-CESM, baja energía), con fabricante `[POR VERIFICAR]`", y añadir la tabla
  de equipos a la sección 2.1. Si coinciden fabricantes, titular el hallazgo como "proximidad de dominio con VinDr" y decirlo en la amenaza 7.

### M3. Espectro de masas, ausencia de normales y significado de "1 FP/img" (estado: S; parte R con cifras calculadas hoy)

- **Objeción.** (1) TOMPEI son masas con biopsia: 260 de 295 con atributos en `val_ext` son malignas (88 %) y 222 de 295 tienen mama heterogéneamente o extremadamente densa (`exp056_descripcion_tompei/tabla_tompei.csv`,
  filas `val_ext`; no cubre las 320 masas). CDD-CESM solo usa masas "inequívocas". CBIS es diagnóstico. Ninguna base es de cribado. (2) El FP/img no mide lo mismo en las tres bases: **en CBIS val las 188 imágenes
  tienen masa** (sin negativas), mientras que en TOMPEI hay 159 de 614 imágenes (26 %) de 109 pacientes sin ninguna masa anotada, y en CDD-CESM 69 de 121 (57 %) de 37 pacientes
  sin masa **[calculado en esta revisión: pacientes de `grupos_imagen` ausentes de `grupos_cascada`]**. En el punto de operación de E_V10 (regla (b), 1,00 FP/img global) esas imágenes sin masa tienen **1,47 FP/img en TOMPEI y 1,23 en CDD-CESM**,
  frente a 0,84 y 0,71 en las imágenes de pacientes con masa **[calculado en esta revisión; umbrales 0,1847 y 0,1139 de `estado/congelado.json`; la suma reproduce 1,00 y 1,008]**. Es decir, a "1 FP/img" la
  mezcla de imágenes cambia entre bases; y esas imágenes "sin masa" no son mamografías normales (CMMD solo incluye pacientes con lesión; pueden tener calcificaciones u otra patología no anotada, y un FP puede ser una lesión real no anotada).
- **Por qué importa.** El texto del capítulo no dice cómo se calcula el FP/img más allá de "sobre las imágenes de cada partición" (CL), y la comparación de reglas (a)/(b) y con Garrucho depende de ello.
- **Evidencia en disco.** El FP/img de las bases externas sí incluye imágenes sin masa (lo que protege contra la objeción "solo imágenes con masa"), pero la composición se desconoce en el capítulo; la regla (a) pone al
  campeón a 1,38 FP/img y a E_V10 a 1,85 en TOMPEI (PP §8): por eso la comparación principal es la (b).
- **Falta.** **S**: tabla de composición por base (imágenes, imágenes de pacientes sin masa, fuente de las negativas) y FROC separada para imágenes de pacientes sin masa (FP/img sobre ellas) a partir de `froc_fp_*` del `.npz`. **I**:
  rendimiento en cribado real o con mamas normales de verdad (VinDr las tiene, pero su rol `test` está reservado; INbreast tiene pocas y no hay copia).
- **Respuesta propuesta.** Añadir 2.1 una frase y una tabla con la composición; decir que el estudio es de **detección/segmentación de masas ya diagnosticadas, no de cribado**, y que el FP/img en CBIS es sobre
  imágenes con masa. No usar "1 FP/img" como si fuera un punto clínico equivalente entre bases.

### M4. Independencia estadística y muestra pequeña de CDD-CESM (estado: S)

- **Objeción.** CDD-CESM: 42 masas en 22 pacientes (12 pacientes con 2 masas, 2 con 4; probablemente la misma lesión en dos vistas CC/MLO contada dos veces; el capítulo no lo dice), y el bootstrap percentil con 22
  conglomerados cubre mal. En CBIS (66 de 104 pacientes con 2 masas) la media por masa y la media por paciente difieren. TOMPEI tiene 289 de 300 pacientes con una sola masa (bien), pero hay imágenes de ambas mamas.
- **Evidencia en disco.** El bootstrap ya es por paciente (5.000 réplicas). Además, **[calculado en esta revisión; prueba de permutación con cambio de signo por paciente, 20.000 réplicas; `c_saml` − campeón, regla (b)]**:
  TOMPEI: 71 % de pacientes a favor de `c_saml` y 22 % en contra, p < 5·10⁻⁵; CDD-CESM: 19 de 22 pacientes (86 %) a favor, p = 0,0004; CBIS: 42 % a favor, 54 % en contra, p = 0,84.
  Atención: en CBIS la media **por paciente** de la diferencia es −0,008 y la media por masa −0,002 (con la media por masa, los pacientes con muchas masas pesan más). El IC por paciente del capítulo ya incluye ambos, pero
  la cifra principal no debería ser solo la por masa.
- **Respuesta propuesta.** (i) Reportar la prueba de signos/permutación por paciente al lado del IC en las tres bases y la media por paciente en CBIS; (ii) en CDD-CESM, IC por permutación o BCa y una nota de que son ~22-30 lesiones
  independientes; (iii) aclarar cuántas "masas" de CDD-CESM son la misma lesión en dos vistas. Mantener CDD-CESM como secundaria (ya lo está, PP §7.4).

### M5. Comparación "justa": línea base pareada, MassSeg, Garrucho, INbreast (estado: G; INbreast I)

- **Objeción.** (a) El campeón difiere del candidato en más que VinDr (12 detectores heterogéneos de solo película frente a 10 Faster R-CNN EfficientNet-B5 Mammo-CLIP; segmentador distinto). La Tabla 3 lo cubre a nivel
  de sensibilidad (60 detectores) pero no existe un contraste en **Dice de cascada** con un conjunto pareado sin VinDr (mismos 10 miembros/arquitectura y mismo segmentador). (b) MassSeg (Dice 0,700 en CBIS y 0,721 en INbreast) usa partición 70/30
  por imagen de una copia de Kaggle, en la misma base y sin definir las no halladas; Garrucho usa OPTIMAM Hologic (restringido), INbreast y BCDR y solo detección; ninguna se puede poner al lado de nuestras cifras de TOMPEI/CDD-CESM, y el revisor
  verá que 0,688 / 0,805 / 0,821 son tres "Dice" distintos para la misma base. (c) Sin INbreast, que comparten Garrucho, Ribli, Yan, MassSeg y Manolakis, el capítulo no tiene ninguna comparación directa.
- **Evidencia en disco.** El capítulo ya evita "mejor que el estado del arte" y lista tres Dice distintos (§5, CL). Las 42 detecciones sin VinDr son predicciones guardadas (`exp041_factores_digital/pred/*.npz`, 66 archivos) y U4P (4 Ultralytics sin VinDr)
  es un comparador "de la literatura" ya medido (+0,005 / −0,212 / −0,133 frente al campeón, Tabla 3).
- **Falta.** **S**: FROC (sensibilidad a FP/img fijos, AUC) de un conjunto pareado sin VinDr (10 EfficientNet-B5 Mammo-CLIP de solo película de los 13 disponibles) frente a E_V10, con IC por paciente; **G**: su Dice de cascada (requiere
  inferir el segmentador sobre las cajas) y la reimplementación de un pipeline tipo MassSeg (YOLOv11-nano + Chan-Vese) con nuestra partición por paciente en CBIS y en `val_ext`; **I** antes de diciembre: INbreast (permiso en trámite) y el protocolo exacto de MassSeg
  si los autores no responden.
- **Respuesta propuesta.** Presentar la comparación con la literatura solo como "métricas alineadas, bases distintas" (como ya hace CL) y añadir el conjunto pareado como control de la Tabla 3. Pedir el protocolo a Pérez-Pérez/Baldeon-Calisto (coautores en NV) antes de la tabla final.

### M6. Atribución causal: ¿"cajas digitales", "apariencia digital" o "más datos"? y qué enseña A16 (estado: parcialmente R; G para cerrar)

- **Objeción.** El control de estilo (n = 3 detectores, ajustado [0,000; +0,121]) es lo único que separa apariencia de cantidad de lesiones; con n = 3 y un IC que llega a 0 no sostiene "lo que protege es el aspecto digital" como frase categórica. VinDr añade
  989 cajas y un dominio completo (más imágenes, otro centro): no se separa "cajas" de "imágenes digitales" de "más datos". Para A16, la afirmación "lo que enseña es el contorno" se apoya en `sam − elipse` (+0,045), pero la elipse **empeora** (−0,034 frente a `ev4`); la comparación
  honesta es `saml − ev4` = +0,009 [−0,001; +0,019] (no distinguible de 0 en cascada).
- **Evidencia en disco.** Tabla 3 (control de estilo; AdaBN/curva tonal), Tabla 4 (elipse, dosis, MedSAM), `exp054_pseudo_sam/eval8_incertidumbre.txt`.
- **Falta.** **G**: más detectores con VinDr en estilo película (≥ 8-10) para estrechar el IC; control "VinDr con las imágenes pero sin las cajas" (no aplicable a detección) o con cajas aleatorias desplazadas (control de etiqueta). No hay análisis sin GPU que lo cierre.
- **Respuesta propuesta.** Reescribir (sección 4 abajo): "con tres detectores el efecto baja a ~un tercio-mitad, compatible con que parte importante sea la apariencia"; y en 3.4 comparar con `ev4`, no con la elipse, como cifra de aporte de SAM; dejar la elipse como control de que una máscara mala daña.

### M7. Tamaño del efecto frente a variabilidad entre semillas y entre detectores (estado: R)

- **Objeción.** ¿El +0,09 es mayor que la variación entre entrenamientos del detector y del segmentador? ¿La línea base (campeón) es una sola realización?
- **Evidencia en disco.** (a) Detector: 6 detectores nuevos dan 0,889 ± 0,010 de sensibilidad frente a 0,683 ± 0,062 de los 42 sin VinDr; los conjuntos E_V (4), E_V6n (6) y E_V10 (10) dan +0,091, +0,089 y +0,091 de Dice de cascada (Tabla 3).
  (b) Segmentador: **[calculado en esta revisión]** las cuatro semillas de `saml` dan Dice de cascada (mayor puntuación) 0,7087 / 0,7079 / 0,7080 / 0,7161 en TOMPEI (DE 0,004), 0,6849-0,6880 en CBIS (DE 0,002) y 0,608-0,620 en CDD-CESM (DE 0,005); la **peor** semilla frente al campeón da
  +0,115 en TOMPEI y +0,052 en CDD-CESM. El efecto (i) es ≈ 20 veces la DE de semillas; (ii), +0,029, es ≈ 7 veces; el efecto de A16 puro (+0,009) es del orden de 2 DE y por eso se reporta con 6 semillas. (c) Línea base: 42 detectores sin VinDr dan 0,683 ± 0,062 en TOMPEI, así que el campeón
  de 12 no es un detector débil escogido a propósito, pero sigue siendo una realización única.
- **Respuesta propuesta.** Añadir al capítulo el cuadro de semillas (es un `np.std` sobre `cascada_top__saml_s*` de los `.npz`) y la frase "el efecto del detector es ≥ 15 veces la variación entre semillas del segmentador". Para la línea base, ver análisis 4 (sección 5).

### M8. Coste en película y no-inferioridad; ceguera de la prueba de CBIS (estado: I antes de abrir la prueba; S para redactar el criterio)

- **Objeción.** "Sin pérdida demostrada" no es no-inferioridad: −0,002 [−0,020; +0,016] tiene el extremo inferior en el margen que el propio capítulo usa (0,02). Hay señales negativas consistentes: Dice con caja anotada −0,021 [−0,033; −0,009] en CBIS; F1 de borde 0,173 frente a 0,193 (−0,017 [−0,033; −0,002]
  a mismas cajas); los cinco brazos de A16 negativos en CBIS; media por paciente −0,008. El criterio registrado ("se confirma si el IC incluye 0 o es positivo", PP §4) confirmaría la no pérdida aunque el IC llegara a −0,05. Y la prueba de CBIS no es ciega: tres de los diez miembros de E_V10 y el campeón entero
  tenían métrica de prueba en disco (amenaza 5, `auditoria_prueba_exp022.md`).
- **Evidencia en disco.** E_V8 y E_V7 mueven el Dice ≤ 0,006 (`exp058_auditoria_exp022/val/auditoria*.json`); el IC de (ii) en CBIS incluye 0 (+0,003 [−0,003; +0,010]).
- **Respuesta propuesta.** Antes de abrir (no después), cambiar el criterio de CBIS a **no-inferioridad con margen explícito** (p. ej. δ = −0,03: confirmada si el extremo inferior del IC por paciente > −0,03; refutada si el IC completo < −0,02, que ya es la refutación del PP) y decir que el margen no se eligió con la prueba. Con ~378 masas el semiancho esperado
  es ~±0,015, de modo que un margen de −0,02 es alcanzable solo si el efecto real es ≈ 0. Declarar la prueba de CBIS como "confirmatoria, no ciega" y fijar la confirmación primaria en TOMPEI `test_ext`.

---

## 3. Objeciones menores (10)

1. **Recuento de pacientes ambiguo.** El capítulo dice "320 masas, 300 pacientes, 614 imágenes" (TOMPEI) y "42 masas, 121 imágenes" (CDD-CESM); las 614 imágenes pertenecen a **409** pacientes (109 sin masa) y las 121 a **59** (37 sin masa; 22 con masa) **[calculado en esta revisión, `grupos_imagen` frente a `grupos_cascada`]**. Decir "pacientes con masa" y "pacientes con imagen".
2. **CDD-CESM "solo imágenes con masa inequívoca" frente a 57 % de imágenes sin masa.** La sección 2.1 y la amenaza 3 dicen que solo se usan imágenes con masa inequívoca (129 de 310), pero 69 de las 121 imágenes de `val_ext` son de pacientes sin masa. Explicar cómo se escogieron esas imágenes (normales, benignas, otras lesiones) y qué fracción es de baja energía.
3. **Uso de `test_ext` por `exp056`.** `tabla_tompei.csv` etiqueta 675 filas como `test_ext` (partes `train` y `val` del experimento de descripción: 541 y 134) y 295 como `val_ext` (parte `test`). Aunque es otra tarea (atributos, no entra en el candidato), un revisor leerá "entrenó con test_ext". Documentarlo en el protocolo y confirmar que `REGLAS.md` lo permite; si no, rehacerlo con particiones de `val_ext`.
4. **Calidad de la verdad terreno.** En CDD-CESM la elipse inscrita (0,818) supera a cualquier segmentador (el propio capítulo lo dice), lo que indica anotaciones groseras; no hay variabilidad entre lectores ni descripción de cómo se generaron las máscaras de TOMPEI-CMMD. Tabla de procedencia y nota de límite.
5. **Definición del Dice de cascada.** Es por masa, dentro de una ventana de 3 veces la caja detectada; las máscaras de detecciones falsas no se penalizan, "hallada" usa un criterio de centro que es laxo (con IoU ≥ 0,5 la sensibilidad en TOMPEI baja de 0,906 a 0,756 a 1 FP/img) y se elige "la de mayor puntuación **entre las que aciertan**". No es un Dice por imagen ni por exploración. Reportar además el Dice con acierto por IoU ≥ 0,1 / 0,5 (**G**, la selección de la detección cambia).
6. **Tabla 2 sin IC en IoU ≥ 0,5 ni en centro**, y Tabla 3 mezcla tres tipos de IC (por paciente, por detector, por semillas). Poner IC por paciente en todas las celdas de la Tabla 2 (ya están en RT §2c) y un símbolo para el tipo de IC en cada tabla.
7. **Predicciones "registradas" auto-declaradas.** No hay sello externo más allá de las fechas de commit; las de `c_saml` se reescribieron el 16/11 con la validación a la vista. Hay además dos intervalos distintos para el efecto del detector (i): +0,03 a +0,08 (PP §7.3) y +0,05 a +0,10 (tabla de PP §8 y capítulo §8, ambos con cifras `c_sam`). Citar el hash de commit de cada registro y dejar un único intervalo (ya listado en `docs/sesion_apertura_prueba.md` §5, puntos 1-2).
8. **Caja anotada de `c_saml` frente a campeón.** Cesión en película (−0,021) frente a ganancia en digital (+0,030) con caja exacta; el capítulo la explica, pero la elección del candidato por lo que gana en digital debe aparecer como decisión de diseño en 2.2, no solo en la amenaza 11.
9. **"Techo".** Se habla de "cerca de su techo" para el segmentador (sección 4) y de "cercano al techo con máscaras digitales reales" (3.6); A15 muestra +0,041 con 256 máscaras digitales reales, así que no es un techo, y no se midió la variabilidad entre lectores.
10. **Densidad y subgrupos.** La densidad mamaria "no analizada" cuando existe en `tabla_tompei.csv` (`densidad_mama`, `malignant`, `margin`) para 295 de las 320 masas de `val_ext`; el análisis por tamaño es posterior y con cortes distintos por base. Una tabla descriptiva por densidad y malignidad cubre la crítica de espectro sin elegir nada (análisis 5).

---

## 4. Frases que sobreafirman (cita literal y versión corregida)

1. **Sección 1, afirmación (1):** "mejora la cascada de detección y segmentación en mamografía digital externa, sin ajuste fino: solo por cambiar el detector".
   → "mejora la cascada en **dos bases digitales externas** de validación (TOMPEI-CMMD, vista MLO; CDD-CESM, baja energía), con un umbral por base fijado en su validación (regla (b)), cambiando solo el detector; el efecto se confirmará o no en la prueba."
2. **Sección 1:** "el efecto del detector (frase 1) está replicado con modelos entrenados después de registrar la predicción, con otras dos familias de detectores y con una segunda base digital".
   → "replicado con detectores entrenados después de registrar la predicción y con otras dos familias, **sobre las mismas 320 masas de validación** (replica la aleatoriedad del entrenamiento, no la de la muestra), y en una segunda base (CDD-CESM, 42 masas) con efecto menor."
3. **Sección 2.1:** "Ninguna base externa interviene en el entrenamiento. Particiones por paciente, sin fugas."
   → "Ninguna imagen de las bases de evaluación (CBIS val/prueba, TOMPEI, CDD-CESM) interviene en el entrenamiento del sistema; VinDr-Mammo, otra base externa, aporta cajas. Particiones por paciente dentro de cada base; no se comprobó solapamiento entre bases."
4. **Sección 2.3:** "Dice de cascada con la detección de mayor puntuación (la que entregaría un sistema desplegado; una masa no hallada cuenta 0)".
   → "con la detección de mayor puntuación **entre las que aciertan por centro** (condiciona al acierto, que usa la anotación; no es un Dice por imagen ni incluye las máscaras de falsas alarmas)."
5. **Sección 3.3, lectura 3:** "Lo que protege es el aspecto digital de las cajas, no tener más lesiones."
   → "Con tres detectores (IC ajustado [0,000; +0,121]) el efecto baja a algo más de un tercio; es compatible con que una parte importante dependa de la apariencia digital, sin que se pueda descartar que dependa también de la cantidad de datos."
6. **Sección 3.3, final de P4:** "responde a «¿es desplegable?» sin entrenar nada: la ganancia no depende de tener diez modelos, sino de que hayan visto cajas digitales."
   → "con cuatro detectores el Dice queda a ≤ 0,003 del de diez (regla (b)); un solo detector queda unos 0,015 por debajo. No se evaluó despliegue."
7. **Sección 3.4:** "Lo que enseña es el contorno. La elipse inscrita ... *empeora* −0,034. SAM supera a la elipse en +0,045. No es tener tejido digital en el entrenamiento: es el contorno que dibuja el maestro."
   → "Una máscara mala (elipse) daña (−0,034); con SAM ViT-L el efecto respecto a no usar pseudo-máscaras es +0,009 [−0,001; +0,019] en cascada y +0,018 [+0,002; +0,034] con caja anotada. No se puede atribuir la ganancia al contorno del maestro con este diseño: el contraste con la elipse infla el aporte."
8. **Sección 3.1, lecturas:** "Con el maestro citable el aporte no cambia."
   → "Con SAM ViT-L las diferencias frente a SAM 2.1 son ≤ 0,003 en las dos bases grandes y −0,010 en CDD-CESM (42 masas), dentro del ruido."
9. **Sección 4, "Qué enseñan en conjunto":** "El segmentador dentro de la caja ya estaba cerca de su techo con las cajas del detector".
   → "casi todo lo que se probó sobre el segmentador mueve la cascada menos de 0,01 con estas cajas; con máscaras digitales reales (A15) la caja anotada sube +0,041, así que no es un techo."
10. **Sección 3.6:** "cercano al techo con máscaras digitales reales (0,82; A15), de modo que lo que falta está sobre todo en el detector".
    → "el Dice de las halladas (0,81) es cercano al obtenido con 256 máscaras digitales reales con caja anotada (0,82); la mayor parte de lo que falta en cascada son masas no halladas, pero el segmentador no está demostrado en su límite."
11. **Sección 3.2, CDD-CESM:** "una lectura posible es que las cajas ajustan mejor aunque no se hallen más masas".
    → mantener como hipótesis, y añadir que en CDD-CESM el Dice premia contornos redondos (la elipse gana), así que parte de la ganancia en esa base puede ser geometría de caja y no detección.
12. **Sección 1, pregunta:** "¿sigue funcionando en mamografía digital de otros centros sin reentrenarla con datos del centro de destino?"
    → mantener, pero añadir "con un umbral fijado con datos de validación del destino (regla (b)) o trasladado de CBIS (regla (a))" y "otros centros" = dos centros (uno por base) más VinDr como fuente.

---

## 5. Cinco análisis sin GPU, ya posibles con los `.npz` en disco (valor / esfuerzo, de mayor a menor)

Todos solo validación; ninguno elige nada con TOMPEI `val_ext`; todos se etiquetan "análisis de robustez, no selección".

1. **Contraste con la regla (a) y pruebas por paciente.** Con `ev10_cbis` y `campeon_cbis` (ya en `exp057_prueba_unica_saml/val/`): `c_saml` − campeón con IC pareado en la regla (a) (la cifra pendiente nº 1 del capítulo), media por masa y por paciente en las tres bases, prueba de permutación con cambio de signo por paciente (ya
   hecha en esta revisión: TOMPEI p < 5·10⁻⁵; CDD-CESM 19/22 pacientes, p = 0,0004; CBIS p = 0,84) y IC BCa o t para CDD-CESM; Holm sobre los contrastes registrados. Cierra M1, M4 y parte de M8. **Valor alto, esfuerzo bajo (horas).**
2. **Composición y FP/img por tipo de imagen.** Tabla por base de imágenes, pacientes con y sin masa, y FP/img y sensibilidad en las imágenes de pacientes sin masa (usa `froc_fp_*` y `grupos_*`; lo calculado hoy: TOMPEI 1,47 frente a 0,84; CDD-CESM 1,23 frente a 0,71 FP/img), más una estabilidad del umbral (b) por mitades de pacientes
   dentro de `val_ext` (umbral en una mitad, FP/img y sensibilidad en la otra). Cierra M3 y la regla (b). **Valor alto, esfuerzo bajo.**
3. **Metadatos de equipo.** Leer los encabezados DICOM (fabricante, modelo, fotometría, bits, `PixelSpacing`) de VinDr (entrenamiento), CMMD `val_ext` y CDD-CESM `val_ext`, y de CBIS (campo `ManufacturerModelName` si existe), y tabularlos; si alguna base mezcla fabricantes, estratificar el Dice de `val_ext` por fabricante.
   Cierra M2 (al menos describe). **Valor muy alto para el argumento, esfuerzo medio (hay que localizar las rutas crudas, que no están en este árbol).**
4. **Conjunto pareado sin VinDr, a nivel de detección.** Con las 13 detecciones EfficientNet-B5 Mammo-CLIP sin VinDr de `exp041_factores_digital/pred/*.npz` y la misma fusión (Platt por miembro + WBF), formar conjuntos de 10 (muestreados) y comparar FROC/AUC (IoU ≥ 0,1 y centro) con E_V10 en las tres bases, con IC por paciente y distribución sobre conjuntos. Da la línea base pareada y su
   variabilidad (M5, M7); el Dice de cascada de ese conjunto exigiría GPU. **Valor medio-alto, esfuerzo medio.**
5. **Estratificación descriptiva de TOMPEI `val_ext` por densidad, malignidad y margen.** Unir `exp056_descripcion_tompei/tabla_tompei.csv` (filas `val_ext`, 295 de las 320 masas; documentar las 25 sin atributos) con `dice_por_masa_tompei_val_ext.npz` (`cascada_top`, `hallada`) para campeón y `c_saml`: Dice, sensibilidad y diferencia pareada por estrato, con IC por paciente.
   Cubre "densidad no analizada" (menor 10) y la crítica de espectro (M3); es descriptiva, no se elige nada. **Valor medio, esfuerzo bajo.**

(Quedan fuera por requerir GPU o por ser exploraciones nuevas: Dice de cascada con acierto por IoU, reimplementación de MassSeg, más detectores en estilo película.)
