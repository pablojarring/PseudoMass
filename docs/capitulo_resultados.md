# Capítulo de resultados y discusión (primer borrador, 16/11/2026)

**Estado.** Borrador para revisión de Pablo y del tutor (Noel Pérez). **Todas las cifras de este documento son de validación**
(CBIS-DDSM `val`; TOMPEI-CMMD y CDD-CESM `val_ext`). Ninguna es de prueba: la prueba oficial sigue bloqueada (`REGLAS.md`, regla 1) y
donde irían sus cifras hay un marcador `[PENDIENTE P5: resultados de la prueba única]`. Mientras no existan, nada de lo que sigue es un
"aporte verificado": es evidencia de validación, parte de ella usada para elegir el sistema.

**Cómo se cita el origen.** Entre corchetes va el archivo. Abreviaturas de documentos del repositorio (`TESIS/AUTONOMO/repo/docs/`):
RT = `resultados_tesis.md` (generado por `scripts/tablas_tesis.py`), MT = `mapa_tesis.md`, CL = `comparacion_literatura.md`,
NV = `novedad.md`, PP = `protocolo_prueba.md`. Los experimentos (`expNNN_*`) están en
`BreastMassFeatureExtraction/outputs/experiments/`. Cuando una cifra no se encontró en ningún archivo se deja marcada con
`[NO ENCONTRADA]` o `[PENDIENTE ...]` y se lista al final.

---

## 1. Pregunta y afirmación

**Pregunta.** Una cascada que detecta masas y las segmenta, entrenada con mamografía de película digitalizada (CBIS-DDSM, con máscaras),
¿sigue funcionando en mamografía digital de otros centros sin reentrenarla con datos del centro de destino (con un umbral fijado con datos de
validación del destino, regla (b), o trasladado de CBIS, regla (a))? "Otros centros" son aquí dos centros (uno por base, TOMPEI-CMMD y CDD-CESM), con
VinDr-Mammo como fuente de cajas. Y, si falla, ¿qué eslabón conviene corregir: el detector o el segmentador?

**Afirmación (válida solo en validación).**

> **(1)** Añadir a un detector entrenado en película (CBIS-DDSM) las cajas de masa de una base digital (VinDr-Mammo, sin máscaras)
> mejora la cascada de detección y segmentación en **dos bases digitales externas** de validación (TOMPEI-CMMD, vista MLO; CDD-CESM, baja energía), con un umbral
> por base fijado en su validación (regla (b)); el efecto se confirmará o no en la prueba. En cifras, el Dice de
> cascada pasa de 0,593 (campeón) a 0,683 (E_V10 con el segmentador del campeón) en TOMPEI-CMMD (+0,091 [+0,066; +0,116]) y de 0,556 a 0,591 en CDD-CESM (+0,035 [+0,018; +0,055]).
> Esos +0,091 y +0,035 son el **efecto del detector (E_V10 frente al campeón)**, no el efecto de VinDr a igual conjunto: entre uno y otro cambian a la vez la composición (10 Faster R-CNN homogéneos frente a 8 Faster R-CNN y 4 Ultralytics),
> la fusión (WBF con pesos uniformes frente a WBF ponderado con una rejilla `alfa`/`beta` ajustada en CBIS `val`) y la proporción de miembros con cajas de VinDr (10 de 10 frente a 2 de 12).
> **El control limpio de VinDr es N7** (`docs/n7_sin_vindr_cascada.md`; solo validación): E_V10 frente a 30 conjuntos de 10 Faster R-CNN sin VinDr, con la misma fusión y el segmentador del campeón, da una diferencia media de
> +0,148 en TOMPEI (rango entre los 30 conjuntos [+0,125; +0,175]; E_V10 supera a los 30), +0,047 en CDD-CESM ([+0,036; +0,059]; 30 de 30) y +0,006 en CBIS ([−0,001; +0,013]; 28 de 30);
> a nivel de detección, lo mismo dicen R1.4 y `exp041` (sección 3.3).
> **(2)** En película (CBIS val, 202 masas) no se demuestra pérdida (−0,005 [−0,023; +0,012]), aunque ese intervalo tampoco descarta una
> pérdida de hasta unos 0,02. **(3)** Entrenar además el segmentador con pseudo-máscaras que SAM dibuja sobre esas mismas cajas añade una
> mejora menor y más incierta (+0,009 de Dice de cascada en TOMPEI con SAM ViT-L, el maestro citable, y 6 semillas, IC con semillas [−0,001; +0,019], es decir, no distinguible de cero en cascada, y en CDD-CESM con signo contrario, −0,011 [−0,031; +0,009]
> y +0,018 [+0,002; +0,034] con caja anotada en TOMPEI; +0,013 [+0,004; +0,021] en cascada con SAM 2.1 y 6 semillas), de modo que el sistema completo oficial (E_V10 + `c_saml`) queda +0,120 [+0,094; +0,147] sobre el campeón (diferencia entre sistemas, que mezcla detector, composición, fusión y segmentador, no un efecto de VinDr) en
> TOMPEI y +0,059 [+0,029; +0,095] en CDD-CESM, y −0,002 [−0,020; +0,016] en CBIS.

[Orígenes: RT §2b y §4; las frases (1) y (2) usan la descomposición (i) del mismo cuadro; `exp055_prueba_unica_saml/val/tabla.json`,
`exp054_pseudo_sam/eval2_ev10`, `eval8_ev10`, `eval8_incertidumbre.txt`.]

Dos precisiones que forman parte de la afirmación. Primera: el efecto del detector (frase 1) está replicado con detectores entrenados
después de registrar la predicción y con otras dos familias, **sobre las mismas 320 masas de validación** (replica la aleatoriedad del entrenamiento, no la de la muestra),
y en una segunda base (CDD-CESM, 42 masas) con efecto menor (sección 3.3); el del segmentador
(frase 3) es pequeño, se eligió tras varios intentos sobre las mismas 320 masas y es el contraste con más riesgo de encogerse en la prueba
(PP §7, enmienda 3). Segunda: el sistema se llama "candidato" y el campeón (12 detectores, 2 de ellos con cajas de VinDr en el entrenamiento y el resto solo con película, más un U-Net ConvNeXt-T,
fijado el 26/10) sigue siendo el campeón oficial hasta que la prueba y el criterio doble de campeón (REGLAS.md) digan otra cosa.

---

## 2. Protocolo de evaluación

### 2.1 Bases y particiones

- **CBIS-DDSM** (película digitalizada). Partición oficial; "val" sale del entrenamiento oficial, por paciente: 202 masas, 104 pacientes,
  188 imágenes [RT §6; CL]. Su prueba oficial está **bloqueada**.
- **TOMPEI-CMMD** (digital; solo vista MLO). 30 % de los pacientes como validación externa (`val_ext`: 320 masas en 300 pacientes con masa; 614 imágenes de 409 pacientes con imagen, 109 de ellos sin masa)
  y 70 % como prueba externa (`test_ext`, bloqueada) [RT §6; CL].
- **CDD-CESM** (digital, espectral con contraste, imagen de baja energía). Igual 30/70 por paciente. `val_ext`: 42 masas en 22 pacientes con masa; 121 imágenes de 59 pacientes con imagen, 37 de ellos sin masa
  [RT §1; CL; recuentos de pacientes con imagen: `docs/revision_capitulo.md` §3, nº 1]. Solo se usan las imágenes con masa inequívoca (sección 6), pero 69 de las 121 imágenes de `val_ext`
  son de pacientes sin masa. Las 121 imágenes de `val_ext` son de baja energía (JPG de 8 bits; no hay DICOM; `docs/r1_equipo_densidad.md` A.2); por paciente, 22 tienen masa y 37 no (`docs/r1_contrastes.md` §3).
  **Cómo se escogieron las imágenes sin masa** [`docs/r2_procedencia.md` §1]. No es una muestra: son **todas** las imágenes de baja energía con seguimiento "Normal" en la hoja de anotaciones, sin región dibujada y fuera de las hojas de otros hallazgos (323 en la base; 86 en `val_ext`: 69 de pacientes sin masa y 17 de pacientes con masa). El criterio es determinista, sin aleatoriedad en la selección; la única semilla (20261113) reparte pacientes entre `val_ext` y `test_ext`.
  De las 69 imágenes de pacientes sin masa (37 pacientes), **44 son de 23 pacientes que tienen otra lesión excluida** (calcificación, distorsión, masa con otros hallazgos, etc.) en otra imagen; 14 pacientes (25 imágenes) solo tienen imágenes normales. Por tanto "sin masa" significa "sin masa inequívoca", **no** "sana". Tampoco hay lectura independiente de esas mamas: "Normal" es la etiqueta de la hoja.
- **VinDr-Mammo** (digital). Aporta **solo cajas** al entrenamiento (las 989 cajas de masa del entrenamiento oficial de VinDr [`docs/datasets.md`], de las
  que 945 dan una pseudo-máscara aceptada con SAM ViT-L, el maestro de `c_saml`; con SAM 2.1, la ablación `c_sam`, fueron 956; `exp054_pseudo_sam/saml/pseudo_sam.json` y `exp054_pseudo_sam/pseudo_sam.json`, clave `aceptadas`) para el segmentador [MT §8]).
  Su rol `test` está reservado y no se usa para nada (REGLAS.md, regla 1b).
- **Equipo (solo encabezados DICOM de `train` y `val`/`val_ext`; `docs/r1_equipo_densidad.md` A).** VinDr es multiequipo: 75,0 % de las 2.394 imágenes de `train` + `val` son Siemens Mammomat Inspiration (12 bits, 0,085 mm),
  16,2 % Planmed Nuance (16 bits), 4,9 % IMS Giotto Image 3DL y 3,8 % Giotto Class. TOMPEI-CMMD no trae fabricante ni modelo (ni en el DICOM ni en el resumen NBIA de CMMD): es un archivo de presentación de 8 bits (613 de 614 imágenes), 0,094 mm,
  detector de centelleador. CDD-CESM no tiene DICOM (JPG de 8 bits; solo un código de máquina, 117 imágenes en la 1 y 4 masas de un paciente en la 2). **En los archivos de imagen ninguna de las dos bases dice el fabricante**; solo consta en los artículos de las bases (leídos el 18/11; `docs/r1_equipo_densidad.md`, nota «Corrección del 18/11»), a nivel de base y **no por imagen**:
  CDD-CESM, GE Healthcare Senographe DS y Hologic Selenia Dimensions, sin Siemens (Khaled et al., *Sci. Data* 9:122, 2022, 10.1038/s41597-022-01238-0); CMMD, y por tanto TOMPEI-CMMD, que deriva de ella, GE Senographe DS y Siemens Mammomat Inspiration, en dos hospitales (Cui et al., *Sci. Data* 10:123, 2023, 10.1038/s41597-023-02025-1); la página de TCIA dice solo GE Senographe DS, y la de TOMPEI repite esa versión.
  Ninguna fuente asigna el equipo a cada imagen. Consecuencia: "otro fabricante que VinDr (Siemens)" vale **solo para CDD-CESM y a nivel de base**; para TOMPEI-CMMD no vale, porque el Siemens Mammomat Inspiration, el equipo del 75 % de VinDr, figura entre los equipos de CMMD. Por eso TOMPEI-CMMD se describe como **otra base digital, con otro procesado y profundidad de bits**. INbreast, según su artículo (`inbreast.pdf`), es MammoNovation **Siemens**, el fabricante del 75 % de VinDr
  (el DICOM de la copia convertida no trae fabricante). CBIS es película digitalizada, sin fabricante en los metadatos. No se puede estratificar por fabricante en ninguna base de `val_ext` (TOMPEI sin variable; INbreast un equipo;
  la máquina 2 de CDD-CESM aporta 4 masas de 1 paciente, por debajo del mínimo de 15 masas fijado); no se calculó ningún Dice por fabricante.
- **INbreast** [INbreast: permiso en trámite]. Solo su `val_ext` (32 masas, 15 pacientes con masa, 122 imágenes), sin datos de INbreast en el entrenamiento ni en la elección del
  candidato; su parte de prueba sigue bloqueada (sección 3.7) [RT §7]. Es la base que comparten casi todos los trabajos con los que habría que compararse (sección 5).

Ninguna imagen de las bases de evaluación (CBIS val/prueba, TOMPEI, CDD-CESM, INbreast) interviene en el entrenamiento del sistema; VinDr-Mammo, otra base externa, aporta cajas.
Particiones por paciente dentro de cada base; no se comprobó solapamiento entre bases (`docs/auditoria.md`).

### 2.2 Sistemas

- **Campeón**: 12 detectores heterogéneos (8 Faster R-CNN, 2 YOLOv11-L, YOLOv11-X y RT-DETR-X), fusión con Platt por miembro y WBF, más U-Net ConvNeXt-T [PP §1]. Dos de los 8 Faster R-CNN (`exp017_g2_05` y `exp022_top3_s2`) se entrenaron también con cajas de VinDr (`vindr` = 1, `vindr_ratio` = 1,0, sin transformar: cada época muestrea con reemplazo tantas imágenes de VinDr como las 1.043 de CBIS `train`, tomadas de las 2.394 de VinDr con rol `train` o `val`: 894 con masa, 989 cajas y 1.500 sin masa); los otros 10 miembros, solo con CBIS [`estado/campeon.json`; `outputs/conjunto_heterogeneo/summary.json`, clave `members`; YAML de `exp017_g2_05` y `exp022_top3_s2`; `exp041_factores_digital/tabla.csv`, columnas `vindr` y `vindr_ratio`].
- **Intermedio** ("E_V10 + segmentador del campeón"): solo cambia el detector. Sirve para separar el efecto del detector del del segmentador.
- **Candidato oficial `c_saml`**: **E_V10** (10 Faster R-CNN con EfficientNet-B5 preentrenado con Mammo-CLIP, entrenados con CBIS y cajas de
  VinDr) más un segmentador U-Net EfficientNet-B5 de alta resolución con codificador heredado del detector, entrenado con CBIS y con
  pseudo-máscaras de **SAM ViT-L** (Kirillov et al., ICCV 2023, 10.1109/ICCV51070.2023.00371) sobre las cajas de VinDr; conjunto de 4
  semillas [PP §8; RT §2b; `docs/historico/reproducir_noviembre.md`].
- **Decisión de diseño de `c_saml`.** El candidato se eligió por lo que gana en digital, no por lo que hace en película. Con la caja anotada y la ventana estándar (3,0 veces el lado) el segmentador nuevo cede
  en película (−0,021 [−0,033; −0,009] en CBIS val) y gana en digital (+0,030 [+0,022; +0,040] en TOMPEI val_ext), pero con 2,5 y 3,6 veces el signo en CBIS se invierte (Tabla 1d; sección 3.1; amenaza 11); en cascada CBIS no se demuestra pérdida.
  La elección se hizo con validación a la vista, incluida la de TOMPEI `val_ext`.
- **Ablación `c_sam`**: lo mismo con SAM 2.1-L como maestro. Es el sistema para el que se registraron las predicciones (PP §4). Se reporta
  como ablación porque SAM 2 / 2.1 no tiene hoy una fuente que cumpla la regla 11 (solo consta como preprint; NV, 15/11).

### 2.3 Métricas

Principales (REGLAS.md, objetivo actualizado el 15/11):

1. **Detección**: curva FROC. Sensibilidad a 0,25 / 0,5 / 1 / 2 / 4 FP por imagen, con dos definiciones de acierto: **centro** de la caja
   dentro de la anotada y **IoU ≥ 0,5**; además la convención de Garrucho et al. 2022 (10.1016/j.artmed.2022.102386): **IoU ≥ 0,1**, TPR a
   0,75 FP/imagen y área bajo la FROC con FP/imagen en [0, 1]. IC 95 % por paciente.
2. **Sistema completo**: **Dice de cascada con la detección de mayor puntuación entre las que aciertan por centro** (condiciona al acierto, que usa la anotación; no es un Dice por
   imagen ni incluye las máscaras de las falsas alarmas; una masa no hallada cuenta 0), con el umbral de 1 FP/imagen. "Mejor detección" (que elige la caja mirando la anotación) se reporta solo como **cota**.

Secundarias: Dice de las masas halladas, Dice con caja anotada (ayuda geométrica; **no** es cascada), HD95 e IoU de masas halladas, mAP50 y
mAP50-95, F1 de borde. Una masa es **hallada** si una detección sobre el umbral tiene el centro dentro de la caja anotada; se segmenta la de
mayor puntuación entre las que aciertan. El Dice de cascada es, aproximadamente, tasa de hallazgo × Dice de las halladas [RT §6b].

**Definición exacta del Dice de cascada.** Se calcula por masa (no por imagen ni por exploración), dentro de una ventana que se recorta con 3 veces el lado de la caja detectada, se reescala a 768 px y de la que la red ve (y donde se evalúa) solo los 512 px centrales, 2 veces el lado de la caja (`cascada_val.py:37-41, 143-160`; `evaluar_seg.py:291`). Las máscaras de detecciones
falsas no se penalizan. "Hallada" usa un criterio de centro, que es laxo: con IoU ≥ 0,5 la sensibilidad de E_V10 en TOMPEI baja de 0,906 a 0,756 a 1 FP/img (Tabla 2), y se segmenta
la detección de mayor puntuación **entre las que aciertan**, de modo que la elección usa la anotación.

**Dice de cascada con acierto por IoU (R2; solo validación; Tabla 1c, sección 3.1).** Se mantiene la misma detección (la de mayor puntuación entre las que aciertan por centro, de modo que la anotación no interviene en la elección) y se añade un castigo geométrico: si el IoU de su caja con la caja anotada es menor que *t*, la masa cuenta 0. Se calculó con *t* = 0,1 (convención de Garrucho) y *t* = 0,5, con la regla (b) en ambos sistemas, el segmentador del campeón para el campeón y `c_saml` para el candidato, y las falsas alarmas sin penalizar, como antes.
IC 95 % por paciente (bootstrap de pacientes, 10.000 réplicas). Para hacerlo hubo que volver a ejecutar la cascada en GPU (los archivos guardados no traen el IoU de la detección segmentada), sin entrenar ni ajustar nada; con el criterio de centro se reproduce el Dice guardado de `exp057` con diferencia absoluta máxima 0 en todas las bases, reglas y sistemas [`docs/r2_dice_iou_tabla2.md` A.1-A.3; `exp063_r2_dice_iou/r2.json`].
Aparte se da una cota que elige la detección mirando la anotación (la de mayor puntuación entre las de centro con IoU ≥ *t*); no es desplegable.

### 2.4 Reglas de umbral

El umbral del detector decide cuántas falsas alarmas se aceptan. Se reportan siempre las dos reglas:

- **(a)** umbral que da 1 FP/imagen en CBIS val, **trasladado sin cambios** a las otras bases (no usa información de la base de destino).
  En TOMPEI el campeón trabaja con ello a 1,38 FP/img y E_V10 a 1,85 [PP §8].
- **(b)** umbral que da 1 FP/imagen en la **validación de cada base** (mismos FP/img para todos; usa cajas de esa base para fijar el umbral).

La comparación principal es la de la regla (b): mismos FP/img para los dos sistemas. La comparación que se registró antes (candidato con
(b) frente a campeón con (a)) era conservadora y se reporta igual (PP §8).

### 2.5 Estadística

Diferencias **pareadas por masa**; IC 95 % por **bootstrap de pacientes** † (5.000 réplicas). Para efectos de entrenamiento del segmentador se
añade la varianza **entre semillas** (bootstrap jerárquico e intervalo analítico con cuantil t; `massfeat/autonomo/incertidumbre_semillas.py`),
que es el que manda con 4-6 semillas [MT §11]. Para los 60 detectores ya entrenados el IC es por **bootstrap sobre detectores**, no sobre
pacientes (los detectores comparten datos y a veces semilla) [RT §3a].

**Rotulado de los tipos de IC** (R2; `docs/r2_dice_iou_tabla2.md` B.1). **†** IC 95 % por paciente: bootstrap percentil que remuestrea pacientes con todas sus masas e imágenes, con el modelo ya entrenado; no incluye la variación entre entrenamientos (Tablas 1, 1c, 2, 5, segundo bloque de la Tabla 3 y contrastes pareados). **‡** por paciente × semilla: remuestrea pacientes y semillas, e incluye la varianza entre semillas (Tabla 4). **§** t de Student sobre *n* unidades independientes, *n* − 1 grados de libertad (contrastes t de `docs/r1_contrastes.md` y t de semillas). **‖** bootstrap sobre detectores ya entrenados (primer bloque de la Tabla 3): un cuarto tipo, que remuestrea detectores. Número de réplicas: 2.000 en el FROC de las tablas de detección, 5.000 en las diferencias de 3.1 y 3.4 y 10.000 en R1 y R2.

### 2.6 Validación frente a prueba única

Todo lo anterior se calculó sobre particiones de validación, que sí se usaron para elegir (en particular TOMPEI `val_ext`, sección 6). La
prueba (CBIS prueba oficial, TOMPEI y CDD-CESM `test_ext`) se abre **una sola vez**, con el sistema congelado: huellas `sha256` de los
modelos, umbrales y parámetros de Platt/fusión (`estado/congelado.json`; el recongelado con `c_saml` estaba en curso el 16/11 y se comprobó por lectura el 18/11 que `congelado.json` ya lista los cuatro `c_saml/saml_s*`; no se recalcularon las huellas), ensayo general previo que reproduce las cifras de validación con cuatro
decimales y guarda de código `estado/PRUEBA_DESBLOQUEADA` que solo crea Pablo (PP §5, §7, §8). Después de abrir no se reentrena, no se
cambian miembros ni umbrales y todo análisis posterior se etiqueta como exploratorio.

**`exp056` y las filas `test_ext` de TOMPEI-CMMD** [`docs/r2_procedencia.md` §2]. El experimento de descripción de masas (`exp056`, decisión de Pablo del 15/11; no entra en el candidato) repite con TOMPEI el de CBIS: DINOv2 ViT-B/14 congelado, promedio de los tokens dentro de la máscara anotada y una cabeza lineal por atributo (forma, margen, malignidad).
Su partición es propia: **prueba de descripción = `val_ext`** (295 filas, 292 pacientes) y **entrenamiento y validación de las cabezas = filas `test_ext`**, 80/20 por paciente con semilla `20261115`: 541 y 134 filas, 675 en total; solo entran mamas con exactamente una masa y forma anotada.
Qué datos de `test_ext` tocó: **sí** imágenes (ventana de 3 veces la caja anotada), máscaras, cajas y atributos clínicos, para calcular embeddings y entrenar cabezas lineales y elegir época y temperatura; **no** se ejecutó ningún detector ni segmentador sobre `test_ext` (el paso de cascada solo carga `val_ext` y falla con otro rol), **no** se calculó ni se vio ninguna métrica de detección o segmentación sobre ella, y la carpeta no contiene pesos, solo embeddings, la tabla, `resumen.json` y registros.
Ninguna ruta ni huella de `estado/congelado.json` nombra `exp056`, y los pesos de `c_saml` (14/11) son anteriores al experimento (15/11). Incidente ya declarado (diario del 16/11): un subagente imprimió sin querer las primeras filas de `tabla_tompei.csv`, que son de `test_ext`; solo traían atributos de descripción, ninguna métrica ni imagen.
La prueba externa de detección y segmentación de TOMPEI sigue sin abrir, pero ninguna cifra de descripción en TOMPEI cuenta como prueba independiente. **Qué dice `REGLAS.md`:** la regla 1 prohíbe calcular métricas sobre CBIS test y la regla 2 declara `test_ext` "bloqueada, misma regla"; leída de forma estricta, no distingue entre calcular métricas y entrenar con esas filas. La pregunta a Pablo consta en el diario del 16/11 y no tiene respuesta registrada. El código (`desc_tompei.py`, `lanzar.sh`) no está en ningún repositorio git.
`[DECISIÓN DE PABLO: aceptar como excepción declarada a la regla 2, rehacer exp056 con val_ext o excluirlo]`

---

## 3. Resultados en validación

### 3.1 Sistema completo

**Tabla 1. Dice de cascada (detección de mayor puntuación, regla (b)) y descomposición detector / segmentador.** Diferencias pareadas con IC
95 % por paciente †. (i) = intermedio − campeón (efecto del detector); (ii) = `c_saml` − intermedio (efecto de la receta del segmentador, que
incluye pseudo-máscaras, codificador heredado, alta resolución y conjunto de 4 semillas); (i) + (ii) = `c_saml` − campeón. Regla de umbral (b) en campeón y candidato ((b)−(b)); métrica: Dice de la detección de mayor puntuación, por masa, recortado al cuadro, en muestra. La misma diferencia candidato − campeón en TOMPEI aparece en este capítulo con otras reglas y métricas: la Tabla 1e las reúne.

| Base de validación | Campeón | E_V10 + seg. del campeón | `c_saml` | `c_saml` − campeón | (i) detector | (ii) segmentador |
|---|---|---|---|---|---|---|
| CBIS val (película; 202 masas) | 0,690 | 0,685 | 0,688 | −0,002 [−0,020; +0,016] | −0,005 [−0,023; +0,012] | +0,003 [−0,003; +0,010] |
| TOMPEI val_ext (digital; 320 masas) | 0,593 | 0,683 | 0,713 | **+0,120 [+0,094; +0,147]** | **+0,091 [+0,066; +0,116]** | +0,029 [+0,022; +0,037] |
| CDD-CESM val_ext (digital; 42 masas) | 0,556 | 0,591 | 0,615 | **+0,059 [+0,029; +0,095]** | **+0,035 [+0,018; +0,055]** | +0,024 [−0,001; +0,055] |

Origen: `exp055_prueba_unica_saml/val/tabla.json` [RT §2b]; las columnas del campeón y del intermedio, `exp055_prueba_unica/val/tabla.json` [RT §1].
En CBIS las reglas (a) y (b) coinciden por construcción. (Desde el 16/11 la fuente es `exp057_prueba_unica_saml/val/tabla.json` y
`exp057_prueba_unica_sam/val/tabla.json`, que reproducen las cifras de `exp055_*` sin diferencia: máximo 0 en `tabla.json`.)

Nota sobre el nivel absoluto en CDD-CESM: este Dice se mide en el cuadro de 2 veces el lado de la caja detectada, con la máscara anotada recortada a ese cuadro. Con la máscara completa de la masa, sin recortar (N6, solo validación; `docs/n6_recorte_gt.md`), baja de 0,556 a 0,466 el campeón, de 0,591 a 0,518 el intermedio y de 0,615 a 0,539 `c_saml`, porque alrededor de un tercio de las masas halladas (12 de 37 con `c_saml`) tiene más del 5 % de su máscara fuera del cuadro. La diferencia `c_saml` − campeón no se infla: pasa de +0,059 a +0,073 (amenaza 19, sección 6). En TOMPEI y CBIS el cambio es menor: TOMPEI −0,023 el campeón y −0,007 `c_saml`, CBIS +0,002 (N6 mide cada sistema con su regla registrada, (a) el campeón y (b) `c_saml`, así que su campeón de TOMPEI es 0,624 y no el 0,593 de esta tabla, que usa (b) en ambos; con igual regla, (b)−(b), la diferencia pasa de +0,120 a +0,133).

**Tabla 1e. La diferencia candidato (`c_saml`) − campeón en TOMPEI `val_ext` con cada regla y métrica (solo validación).** Es el mismo contraste medido de formas distintas; ninguna cifra cambia. Regla = umbral del candidato − umbral del campeón: (b) = 1 FP/img propio de la base, (a) = 1 FP/img de CBIS `val` trasladado. La titular del capítulo es la primera fila (Tabla 1); la elección formal de la regla y la métrica titulares sigue pendiente (decisión de Pablo; métodos 4.2).

| Valor [IC 95 % por paciente] | Regla | Métrica | Dónde aparece | Origen |
|---|---|---|---|---|
| **+0,120 [+0,094; +0,147]** | (b)−(b) | Dice de mayor puntuación, por masa, recortado (oficial) | Tabla 1, resumen, Tabla 1c, R1 | `exp057_prueba_unica_saml/val/tabla.json` |
| +0,117 [+0,093; +0,141] | (a)−(a) | ídem | contrastes pareados (R1) | `docs/r1_contrastes.md` §1 (`r1.json`, `total_a`) |
| +0,120 [+0,096; +0,144] | (a)−(a), candidato `c_sam` | ídem | lecturas de 3.1 | PP §8 |
| +0,092 [+0,068; +0,116] | (b)−(a), candidato `c_sam` (la comparación registrada) | ídem | lecturas de 3.1 | `exp057_prueba_unica_sam`; RT §2 |
| +0,089 [+0,065; +0,113] | (b)−(a), registrada, `c_saml` | ídem | amenaza 19 (N6) | `exp057_prueba_unica_saml/val/tabla.json` (`registrada`); `docs/n6_recorte_gt.md` |
| +0,105 [+0,079; +0,130] | (b)−(a), registrada | sin recortar (máscara completa de la masa) | amenaza 19 (N6) | `docs/n6_recorte_gt.md` |
| +0,133 (sin IC en el texto de N6) | (b)−(b) | sin recortar (máscara completa de la masa) | nota de 3.1 (N6) | `docs/n6_recorte_gt.md` |
| +0,121 [+0,094; +0,147] | (b)−(b), umbral fuera de pliegue | Dice de mayor puntuación, por masa, recortado | amenaza 14 (N5) | `docs/n5_cv_regla_b.md` |
| +0,076 [+0,051; +0,100] | (b)−(a), registrada | Dice por imagen con todas las detecciones que pasan el umbral (0 si no hay detección) | amenaza 20 (N8) | `docs/n8_dice_imagen.md` |
| +0,094 [+0,067; +0,123] | (b)−(b) | ídem (Dice por imagen, todas las detecciones) | amenaza 20 (N8) | `docs/n8_dice_imagen.md` |

Con (b)−(b) el orden entre bases por Dice por imagen cambia respecto de (b)−(a) (N8, amenaza 20): TOMPEI +0,094, CDD-CESM +0,066 [+0,023; +0,113], INbreast +0,106 [+0,058; +0,157] [INbreast: permiso en trámite], frente a +0,076, +0,087 y +0,081 con (b)−(a).

**Tabla 1b. IoU y HD95 de las masas halladas (validación).** Medias sobre las masas halladas (la detección de mayor puntuación que acierta es la que se
segmenta; una masa no hallada no entra), regla (b), IC 95 % por paciente (5.000 réplicas). **HD95 está en píxeles de la ventana de evaluación**
(512 × 512 px, que equivalen a 2 veces el lado de la caja detectada: se recorta 3 veces el lado, se reescala a 768 px y la red ve los 512 centrales; no son milímetros ni píxeles de la imagen original). El conjunto de masas halladas
cambia con el detector, así que campeón y `c_saml` no se comparan sobre las mismas masas en TOMPEI (263 frente a 290 de 320).

| Base de validación | Sistema | Masas halladas | IoU de halladas [IC 95 %] | HD95 de halladas, px [IC 95 %] |
|---|---|---|---|---|
| CBIS val | campeón | 176 de 202 | 0,671 [0,645; 0,697] | 55,5 [47,9; 64,8] |
| CBIS val | `c_saml` | 176 de 202 | 0,670 [0,643; 0,695] | 56,3 [48,5; 65,3] |
| TOMPEI val_ext | campeón | 263 de 320 | 0,587 [0,565; 0,611] | 95,5 [87,3; 103,6] |
| TOMPEI val_ext | `c_saml` | 290 de 320 | 0,673 [0,651; 0,695] | 69,7 [62,7; 77,0] |
| CDD-CESM val_ext | campeón | 37 de 42 | 0,483 [0,421; 0,537] | 117,2 [91,0; 145,9] |
| CDD-CESM val_ext | `c_saml` | 37 de 42 | 0,560 [0,486; 0,632] | 99,4 [70,6; 130,4] |

Origen: `exp057_prueba_unica_saml/val/tabla.json` (`sistemas["campeon|propio"]` y `["candidato|propio"]`: `iou_halladas`, `hd95_halladas`) [RT §2c].
En CBIS no hay diferencia; en TOMPEI el contorno de `c_saml` es mejor y está más cerca (IoU +0,086, HD95 −25,8 px; los IC no se solapan). Estas son diferencias
de medias con IC separados, no diferencias pareadas, y mezclan detector y segmentador. La ablación con SAM 2.1-L (`c_sam`) da cifras casi iguales
(IoU de 0,665, 0,678 y 0,576 en CBIS, TOMPEI y CDD-CESM, regla (b); HD95 de 57,0, 69,2 y 97,7 px; `exp057_prueba_unica_sam/val/tabla.json`; RT §2c). El HD95 grande en CDD-CESM (IC de ±30 px con 37 masas) y el de la
literatura (MassSeg, 132,85 px de mediana, en sus propios píxeles) **no se comparan**: la unidad es otra.

**Tabla 1c. Dice de cascada según el criterio de acierto de la detección segmentada (validación, regla (b) en ambos sistemas).** † IC 95 % por paciente (10.000 réplicas); la diferencia candidato (`c_saml`) − campeón es pareada por masa. "Masas con acierto": fracción de masas cuya detección de mayor puntuación de centro cumple el criterio (con el criterio de centro es la sensibilidad de la cascada al umbral).

| Base | Criterio de acierto | Campeón † | Candidato † | Diferencia por masa † | Masas con acierto, campeón / candidato |
|---|---|---|---|---|---|
| CBIS val | Centro (vigente) | 0,690 [0,646; 0,732] | 0,688 [0,645; 0,729] | −0,002 [−0,020; +0,016] | 0,871 / 0,871 |
| CBIS val | IoU ≥ 0,1 | 0,690 [0,646; 0,732] | 0,688 [0,645; 0,729] | −0,002 [−0,020; +0,016] | 0,871 / 0,871 |
| CBIS val | IoU ≥ 0,5 | 0,615 [0,556; 0,669] | 0,613 [0,556; 0,667] | −0,001 [−0,017; +0,014] | 0,743 / 0,743 |
| TOMPEI val_ext | Centro (vigente) | 0,593 [0,557; 0,627] | 0,713 [0,680; 0,744] | +0,120 [+0,094; +0,147] | 0,822 / 0,906 |
| TOMPEI val_ext | IoU ≥ 0,1 | 0,579 [0,542; 0,616] | 0,704 [0,670; 0,737] | +0,125 [+0,098; +0,153] | 0,787 / 0,887 |
| TOMPEI val_ext | IoU ≥ 0,5 | 0,423 [0,377; 0,469] | 0,587 [0,541; 0,632] | +0,164 [+0,124; +0,204] | 0,516 / 0,691 |
| CDD-CESM val_ext | Centro (vigente) | 0,556 [0,460; 0,655] | 0,615 [0,507; 0,729] | +0,059 [+0,029; +0,095] | 0,881 / 0,881 |
| CDD-CESM val_ext | IoU ≥ 0,1 | 0,460 [0,311; 0,618] | 0,531 [0,379; 0,690] | +0,071 [+0,030; +0,118] | 0,667 / 0,714 |
| CDD-CESM val_ext | IoU ≥ 0,5 | 0,342 [0,207; 0,489] | 0,405 [0,257; 0,569] | +0,063 [+0,017; +0,122] | 0,452 / 0,500 |
| INbreast val_ext [INbreast: permiso en trámite] | Centro (vigente) | 0,805 [0,737; 0,866] | 0,840 [0,772; 0,898] | +0,035 [+0,009; +0,069] | 0,969 / 0,969 |
| INbreast val_ext [INbreast: permiso en trámite] | IoU ≥ 0,1 | 0,805 [0,737; 0,866] | 0,840 [0,772; 0,898] | +0,035 [+0,009; +0,069] | 0,969 / 0,969 |
| INbreast val_ext [INbreast: permiso en trámite] | IoU ≥ 0,5 | 0,789 [0,710; 0,863] | 0,803 [0,675; 0,898] | +0,013 [−0,090; +0,106] | 0,938 / 0,906 |

Origen: `exp063_r2_dice_iou/r2.json` [`docs/r2_dice_iou_tabla2.md` A.4]. Los IC de la diferencia por paciente y las otras combinaciones de regla en TOMPEI están en ese documento (A.4 y A.6).

Lectura: **al endurecer el criterio el Dice baja en todas las bases y más en las externas** (con IoU ≥ 0,5, en TOMPEI el campeón pasa de 0,593 a 0,423 y el candidato de 0,713 a 0,587; en CBIS, de 0,690 a 0,615 y de 0,688 a 0,613), porque la detección de mayor puntuación dentro de la caja anotada a menudo la cubre poco. **La ventaja del candidato se mantiene** en TOMPEI (+0,120 → +0,125 → +0,164) y en CDD-CESM (+0,059 → +0,071 → +0,063), con IC por encima de 0; en CBIS sigue sin diferencia (IC que incluye 0). Con la cota que elige con la anotación la diferencia es parecida (TOMPEI +0,121 con IoU ≥ 0,1 y +0,170 con IoU ≥ 0,5; CDD-CESM +0,073 y +0,106).
En INbreast la diferencia es +0,035 [+0,009; +0,069] con centro e IoU ≥ 0,1 (todas las masas halladas por centro ya cumplen IoU ≥ 0,1) y **con IoU ≥ 0,5 no es concluyente** (+0,013 [−0,090; +0,106], 32 masas) [INbreast: permiso en trámite]. CDD-CESM (42 masas, 22 pacientes con masa) tiene IC anchos. En TOMPEI, con IoU ≥ 0,5, la detección de mayor puntuación del candidato cumple el criterio en el 69,1 % de las masas frente al 51,6 % del campeón. Es descriptivo: no elige nada ni cambia el candidato.

Lecturas y cifras acompañantes:

- **Con la regla (a)** el candidato `c_sam` en TOMPEI da 0,744 frente a 0,624 del campeón ((a)−(a): +0,120 [+0,096; +0,144]); `c_saml` da 0,740
  [PP §8]; la diferencia pareada `c_saml` − campeón con la regla (a) en ambos, (a)−(a), es +0,117 [+0,093; +0,141] por masa en TOMPEI (0,740 frente a 0,624) y +0,059 [+0,029; +0,095] en CDD-CESM (0,615 frente a 0,556); en CBIS las reglas (a) y (b) coinciden (−0,002 [−0,020; +0,016]) [`docs/r1_contrastes.md` §1]. La comparación registrada antes de ver nada (candidato `c_sam` con
  (b) frente a campeón con (a), (b)−(a), Dice de mayor puntuación por masa) es +0,092 [+0,068; +0,116] [RT §2]. Todas las variantes con su regla y métrica: Tabla 1e.
- **Contraste pareado por paciente y permutación (R1; `docs/r1_contrastes.md` §1; solo validación; regla (b) salvo indicación).** Permutación con cambio de signo por paciente (10⁶; exacta si hay ≤ 22 pacientes con diferencia no nula) y Holm sobre 9 contrastes
  (3 bases × {total, (i) detector, (ii) segmentador}). Esos 9 son la familia registrada, no la familia completa de diseño: la de N3 (235 comparaciones) se da al final de este bullet y en la amenaza 1. **CBIS val: el candidato no supera al campeón, y el dato incómodo es que gana en menos pacientes**: en la media por paciente el campeón gana en 56 pacientes, el candidato en 44 y hay 4 empates; la diferencia
  por paciente es −0,008 [−0,031; +0,011] (p = 0,49) y por masa −0,002 [−0,020; +0,016] (p = 0,84); Holm = 1 en los tres contrastes de CBIS. **TOMPEI val_ext** ((b)−(b)): +0,120 [+0,094; +0,147] por masa y +0,123 [+0,097; +0,150] por paciente,
  p ≤ 10⁻⁶ y Holm ≤ 10⁻⁵ en los tres contrastes; pero no es uniforme: el candidato gana en 213 de 300 pacientes, el campeón en 65 y 22 empatan, y la media la arrastra una cola de pacientes con diferencias de +0,5 a +0,9 (con la regla (a): 222 / 67 / 11).
  **CDD-CESM val_ext:** +0,059 [+0,029; +0,095] por masa y +0,067 [+0,037; +0,102] por paciente; gana en 19 de 22 pacientes (2 en contra, 1 empate); p exacto 0,00042 (masa) y 5,1·10⁻⁵ (paciente), Holm 0,0021 y 0,00026.
  El segmentador (ii) en CDD-CESM no supera Holm (+0,024 [−0,001; +0,054]; p Holm 0,37 por masa y 0,11 por paciente). Límites: los IC y p tratan a los pacientes como independientes y dependen de una sola partición de validación; los 9 contrastes comparten masas, así que Holm es
  conservador pero no independiente; con 22 pacientes y 42 masas los IC son anchos.
  **Familia completa de diseño (N3; `docs/n3_inventario_comparaciones.md` §2-3; solo validación).** Los Holm de arriba son sobre los 9 contrastes registrados. Desde el 12/11 hasta el 18/11 se hicieron 235 comparaciones en la familia principal (168 en TOMPEI, 63 en CDD-CESM, 4 en INbreast); es un límite inferior. Con Holm sobre las 235, el efecto del detector (E_V10 − campeón) sobrevive en TOMPEI (+0,091; Holm 0,0002) y en CDD-CESM (+0,035; Holm 0,015), y la mejora total del candidato sobrevive en TOMPEI (+0,120; Holm 0,0002). En CDD-CESM la mejora total (+0,059) pasa Holm por base (0,024) y BH, pero no Holm global (0,071); en INbreast (+0,035) no pasa Holm (global 1,0; por base 0,098). El segmentador (ii) sobrevive en TOMPEI (+0,029; Holm 0,0002) y no en CDD-CESM. Los p de TOMPEI de 10⁻⁶ son la cota de 10⁶ permutaciones y no dicen nada de la familia de 235. Lo que no es una de estas afirmaciones principales (ablaciones, barridos, A16, A13) es exploratorio.
- **`c_saml` frente a `c_sam`**: 0,688 / 0,713 / 0,615 frente a 0,685 / 0,716 / 0,625 (CBIS / TOMPEI / CDD-CESM, regla (b)); diferencias de
  0,003 en las dos bases grandes y 0,010 en las 42 masas de CDD-CESM [PP §8; RT §1, §2b]. Con SAM ViT-L las diferencias frente a SAM 2.1 son ≤ 0,003 en las dos bases grandes y −0,010 en
  CDD-CESM (42 masas), dentro del ruido.
- **Masas halladas.** Tasa de hallazgo a la regla (b), campeón → E_V10: CBIS 0,871 → 0,871; TOMPEI 0,822 → 0,906; CDD-CESM 0,881 → 0,881
  [RT §1]. Dice de las masas halladas, campeón → `c_saml`: CBIS 0,807 → 0,805; TOMPEI 0,758 → 0,814; CDD-CESM 0,707 → 0,747 [RT §1; CL]. En
  TOMPEI el candidato gana por las dos vías: halla más masas (detector) y las contornea mejor (segmentador). En CDD-CESM la **sensibilidad de la cascada al umbral de la regla (b)** es
  idéntica (0,881 = 37 de 42 masas, en el campeón y en E_V10; Tabla 1c) y la ganancia de la cascada es de contorno y de ajuste de caja, no de masas recuperadas. **No es la sensibilidad de la FROC**: a 1 FP/img el detector solo da 0,929 (39 de 42) el campeón y 0,952 (40 de 42) E_V10 (Tabla 2; columna «Sens. (centro)» de la tabla de falsas alarmas, sección 3.5). La diferencia de 2 a 3 masas de 42 entre la FROC y la sensibilidad de la cascada al umbral aparece también en `exp058_auditoria_exp022/val/auditoria.md`; no se ha comprobado de dónde sale (hipótesis: el reajuste de la caja con la máscara que hace la cascada y que la FROC no aplica). En TOMPEI y CBIS las dos sensibilidades coinciden en el campeón y en E_V10.
- **Cota.** Con la mejor detección de cada masa (mira la anotación) `c_saml` da 0,702 / 0,738 / 0,658 [CL]. La diferencia entre la cota y la
  cifra principal es de unos 0,025 en TOMPEI: es lo que cuesta elegir por Dice la caja entre las que aciertan. La cifra principal no es la de un sistema desplegado: el emparejamiento es por centro con la anotación, como en toda evaluación por lesión; dentro de las detecciones por encima del umbral se toma la de mayor puntuación, sin elegir por Dice; y las falsas alarmas no bajan el Dice y se miden con FP/img (`docs/capitulo_metodos.md` §4.2).
- **Dice con caja anotada** de `c_saml` (recorte de 3 veces el lado de la caja anotada, de la que la red ve 2 veces): 0,821 / 0,811 / 0,706 [CL]. Con la misma ventana y las mismas
  masas, el segmentador del campeón da 0,841 / 0,780 / 0,737 [`exp055_prueba_unica_saml/val/ev10_propio/evaluar_seg.json`, `oraculo_3`; igual en `exp057_*`].
  No es una cifra de cascada. Como aviso, la elipse inscrita en la caja anotada, sin mirar la imagen, da 0,857 en CBIS, 0,775 en TOMPEI y 0,818 en CDD-CESM
  [`exp051_sam_control/sam_control.json`, `oraculo`; el borrador anterior daba 0,858 en CBIS, corregido a 0,857 con el archivo; MT §7]. Frente al segmentador del campeón (0,841 / 0,780 / 0,737) la elipse queda por encima en CBIS y en CDD-CESM y **no** en TOMPEI (0,775 frente a 0,780). Cualquier cifra obtenida con la región de interés anotada lleva esa ayuda.
- **Intercambio película ↔ digital del segmentador: depende de la ventana.** Con la caja exacta y la ventana de 3,0 veces el lado, el segmentador nuevo (`c_saml`) gana en digital lo que cede en película:
  en CBIS val (202 masas, las mismas con los dos segmentadores) 0,821 frente a 0,841, **−0,021 [−0,033; −0,009]**; en TOMPEI val_ext 0,811 frente a 0,780,
  **+0,030 [+0,022; +0,040]**; en CDD-CESM 0,706 frente a 0,737, −0,032 [−0,098; +0,025] (42 masas, no concluyente) [mismo `evaluar_seg.json`]. Pero 3,0 veces es la ventana de la cascada (`cascada_val.py:39`, `CONTEXTO_REPORTE`) y la de entrenamiento del campeón (recorte fijo, `entrenar_seg.py:7-8`), y por eso la que más le favorece. Con 2,5 y 3,6 veces (Tabla 1d) el signo en CBIS es el contrario, **+0,021 [+0,010; +0,031]** y **+0,033 [+0,018; +0,048]**: el campeón cae unos 0,05 fuera de su ventana (0,841 → 0,791 y 0,782) y `c_saml`, entrenado con escala variable, apenas cambia (0,812-0,821). En TOMPEI `c_saml` gana en las tres ventanas (+0,053 / +0,030 / +0,088) y en CDD-CESM ninguna es concluyente. **La ventaja del segmentador del campeón en película es propia de la ventana estándar, no una superioridad general**; no se afirma que el nuevo sea mejor en película, y la pérdida de `c_saml` con caja exacta en CBIS no es un resultado robusto. Es lectura del segmentador con
  ayuda geométrica, no del sistema: **en cascada CBIS no hay pérdida demostrable** (`c_saml` − intermedio, +0,003 [−0,003; +0,010], Tabla 1; `c_saml` − campeón,
  −0,002 [−0,020; +0,016]).

**Tabla 1d. Dice con caja anotada según la ventana (validación; segmentador del campeón frente a `c_saml`).** Recorte de 2,5 / 3,0 / 3,6 veces el lado de la caja anotada (`CONTEXTOS_ORACULO`, `evaluar_seg.py:37`); mismas masas con los dos segmentadores (CBIS 202, TOMPEI val_ext, CDD-CESM 42). Diferencia `c_saml` − campeón pareada por masa, IC 95 % por paciente † [`exp057_prueba_unica_saml/val/campeon_cbis/evaluar_seg.json`, `modelos.{campeon,c_saml}.oraculo_*`]. No es una cifra de cascada.

| Base | Ventana | Campeón | `c_saml` | `c_saml` − campeón [IC 95 %] † |
|---|---|---|---|---|
| CBIS val | 2,5× | 0,791 | 0,812 | +0,021 [+0,010; +0,031] |
| CBIS val | **3,0×** | 0,841 | 0,821 | −0,021 [−0,033; −0,009] |
| CBIS val | 3,6× | 0,782 | 0,814 | +0,033 [+0,018; +0,048] |
| TOMPEI val_ext | 2,5× | 0,762 | 0,815 | +0,053 [+0,042; +0,063] |
| TOMPEI val_ext | **3,0×** | 0,780 | 0,811 | +0,030 [+0,022; +0,040] |
| TOMPEI val_ext | 3,6× | 0,710 | 0,798 | +0,088 [+0,076; +0,100] |
| CDD-CESM val_ext | 2,5× | 0,705 | 0,700 | −0,005 [−0,062; +0,051] |
| CDD-CESM val_ext | **3,0×** | 0,737 | 0,706 | −0,032 [−0,098; +0,025] |
| CDD-CESM val_ext | 3,6× | 0,717 | 0,695 | −0,023 [−0,110; +0,051] |

- **Resultado secundario desfavorable.** El F1 de borde (tolerancia de 3 px) del candidato `c_sam` en CBIS val es 0,158 frente a 0,193 del
  campeón, con el mismo Dice; el de `c_saml` es 0,173 frente a 0,193 (frente a 0,190 con las mismas cajas de E_V10, −0,017 [−0,033; −0,002]). En TOMPEI es mayor
  (regla (a): `c_sam` 0,224 y `c_saml` 0,215 frente a 0,138 del campeón) [RT §1; `exp057_prueba_unica_saml/val/tabla.json`, `bf1_top`; `evaluar_seg.json`]. En película el segmentador nuevo
  traza bordes algo peores.

### 3.2 Detección sola (FROC)

**Tabla 2. Detector del campeón frente a E_V10.** Sensibilidad por criterio de centro a 0,25 / 1 / 4 FP/img; con IoU ≥ 0,5 a 1 / 4 FP/img;
TPR a 0,75 FP/img con IoU ≥ 0,1 (convención de Garrucho) y área bajo la FROC en [0, 1] con IoU ≥ 0,1; mAP50-95. **Validación.** Cada celda lleva su IC 95 % † por paciente (bootstrap de pacientes, 2.000 réplicas), salvo el mAP50-95, que es una media sobre umbrales de IoU, no tiene IC en `tabla.json` y va sin IC (no se calculó).

| Base | Detector | Centro 0,25 FP/img † | Centro 1 FP/img † | Centro 4 FP/img † | IoU ≥ 0,5 a 1 FP/img † | IoU ≥ 0,5 a 4 FP/img † | TPR 0,75 FP/img (IoU ≥ 0,1) † | AUC FROC [0, 1] (IoU ≥ 0,1) † | mAP50-95 |
|---|---|---|---|---|---|---|---|---|---|
| CBIS val | campeón | 0,743 [0,617; 0,825] | 0,871 [0,813; 0,913] | 0,936 [0,902; 0,968] | 0,757 [0,683; 0,827] | 0,896 [0,846; 0,934] | 0,851 [0,794; 0,900] | 0,763 [0,691; 0,828] | 0,265 |
| CBIS val | E_V10 | 0,748 [0,633; 0,820] | 0,871 [0,813; 0,915] | 0,936 [0,897; 0,967] | 0,757 [0,683; 0,835] | 0,876 [0,831; 0,920] | 0,847 [0,784; 0,899] | 0,763 [0,694; 0,826] | 0,257 |
| TOMPEI val_ext | campeón | 0,553 [0,485; 0,614] | 0,822 [0,769; 0,866] | 0,966 [0,939; 0,987] | 0,547 [0,483; 0,607] | 0,797 [0,749; 0,846] | 0,741 [0,675; 0,790] | 0,610 [0,559; 0,659] | 0,143 |
| TOMPEI val_ext | E_V10 | **0,762 [0,701; 0,815]** | **0,906 [0,864; 0,940]** | **0,969 [0,943; 0,990]** | **0,756 [0,698; 0,810]** | **0,878 [0,834; 0,918]** | **0,859 [0,810; 0,903]** | **0,772 [0,727; 0,813]** | 0,243 |
| CDD-CESM val_ext | campeón | 0,905 [0,786; 0,976] | 0,929 [0,861; 1,000] | 0,976 [0,914; 1,000] | 0,524 [0,340; 0,698] | 0,690 [0,538; 0,846] | 0,810 [0,681; 0,939] | 0,680 [0,521; 0,844] | 0,125 |
| CDD-CESM val_ext | E_V10 | 0,905 [0,800; 0,978] | 0,952 [0,872; 1,000] | 0,976 [0,914; 1,000] | 0,690 [0,500; 0,865] | 0,714 [0,556; 0,884] | 0,857 [0,690; 0,974] | 0,751 [0,600; 0,897] | 0,180 |

Pie: **† IC 95 % por paciente** (bootstrap percentil que remuestrea pacientes, con todas sus imágenes y masas; 2.000 réplicas); no incluye la varianza entre entrenamientos. **‡** IC 95 % por paciente × semilla (incluye la varianza entre semillas; Tabla 4). **§** IC 95 % t de Student sobre *n* unidades independientes (detectores, semillas o pacientes), *n* − 1 grados de libertad (contrastes t de `docs/r1_contrastes.md` y t de semillas de `incertidumbre_semillas.py`). La Tabla 2 solo usa †; los tres símbolos se definen aquí para todo el capítulo (sección 2.5).

Origen: valor e IC de cada celda de `exp057_prueba_unica_saml/val/tabla.json` (`bases.<base>.detector.<det>.froc_ic`; son las cifras de RT §2c, y los valores puntuales de las 6 filas × 8 columnas coinciden con los de la tabla anterior del capítulo, comprobado con `scripts/r2_tabla2.py`); mAP: RT §2 [`docs/r2_dice_iou_tabla2.md` B]. Todo es de **validación**. Convención de FP/img: sobre las imágenes de cada partición (CBIS 188, TOMPEI 614,
CDD-CESM 121) [CL]. Los IC de CDD-CESM (42 masas, 22 pacientes) son anchos (hasta ±0,18): en esa base no se distingue campeón de E_V10 con
esta métrica. En TOMPEI el AUC de E_V10 supera al del campeón por 0,162 y los IC (0,727-0,813 frente a 0,559-0,659) no se solapan; en CBIS
son iguales. Figura de la curva completa con IC en los puntos: `diario/2026-11-16/froc_validacion.png` (generada por `scripts/tablas_tesis.py`).

En TOMPEI el detector con cajas digitales sube la sensibilidad a 0,25 FP/img de 0,553 a 0,762 y el mAP50 de 0,358 a 0,541. En CBIS
no hay diferencia con el criterio de centro; con IoU ≥ 0,5 a 4 FP/img E_V10 queda 0,02 por debajo y a 2 FP/img 0,04 por encima (0,856 frente a
0,817) [RT §2]: sin diferencia consistente, y esta tabla no lleva IC pareado. En CDD-CESM la sensibilidad por centro apenas cambia; con
IoU ≥ 0,5 sube (0,524 → 0,690 a 1 FP/img): una lectura posible es que las cajas ajustan mejor aunque no se hallen más masas (se mantiene como hipótesis); con 42 masas
no se puede afirmar más. Además, en CDD-CESM el Dice premia contornos redondos (la elipse inscrita gana a cualquier segmentador, 3.1), así que parte de la ganancia
en esa base puede ser geometría de caja y no detección.

### 3.3 H4: cajas digitales (VinDr) en el entrenamiento del detector

Aquí "H4" es la hipótesis de trabajo: *añadir cajas de VinDr, sin máscaras, a un detector entrenado en película hace que la cascada se sostenga
en bases digitales externas*. La evidencia es de cuatro tipos.

**Tabla 3. Efecto de VinDr en el detector.** (Tres tipos de IC en la misma tabla, rotulados según la sección 2.5: ‖ bootstrap sobre detectores ya entrenados en el primer bloque; † por paciente en el segundo bloque (Dice de cascada); y en la fila "Otra familia" el IC se calcula sobre los 4 detectores por brazo, **sin que se haya verificado si es un IC t (§) o un bootstrap**: queda sin símbolo hasta comprobarlo en el código de `exp048`.) Primer bloque: sensibilidad a 1 FP/img (criterio de centro, umbral propio de cada base),
diferencia de medias entre grupos de detectores ya entrenados, IC 95 % por bootstrap **sobre detectores**. Segundo bloque: Dice de cascada
(mayor puntuación, regla (b)), diferencia pareada con el campeón, IC 95 % por paciente, con el segmentador del campeón en todas las filas.

| Evidencia | CBIS val | TOMPEI val_ext | CDD-CESM val_ext |
|---|---|---|---|
| *60 Faster R-CNN* — sin VinDr (n = 42): media ± DE | 0,819 ± 0,026 | 0,683 ± 0,062 | — |
| con VinDr, aspecto digital (n = 15) | 0,836 ± 0,015 | 0,874 ± 0,017 | — |
| con VinDr convertido a estilo película (n = 3; control) | 0,818 ± 0,010 | 0,754 ± 0,024 | — |
| Diferencia aspecto digital − sin VinDr | +0,017 [+0,006; +0,027] | **+0,191 [+0,171; +0,211]** | — |
| Ídem ajustada por arquitectura | +0,018 [+0,008; +0,027] | +0,192 [+0,172; +0,212] | — |
| Diferencia estilo película − sin VinDr | −0,000 [−0,013; +0,012] | +0,071 [+0,043; +0,101] | — |
| Ídem ajustada por arquitectura | +0,009 [−0,006; +0,021] | +0,088 [+0,000; +0,121] | — |
| *Réplica*: 6 detectores nuevos con VinDr (`exp042`, entrenados tras registrar la predicción) | 0,856 | 0,889 ± 0,010 (mín. 0,875; máx. 0,897) | — |
| *Otra familia* (YOLO11-L/X, RT-DETR-X; 4 con VinDr − 4 sin VinDr; IC sobre los 4) | +0,017 [−0,012; +0,057] | +0,198 [+0,115; +0,312] | +0,190 [+0,107; +0,280] |
| *Dice de cascada, diferencia con el campeón:* E_V10 (10 Faster R-CNN con VinDr) | −0,005 [−0,022; +0,011] | +0,091 [+0,066; +0,117] | +0,035 [+0,017; +0,055] |
| E_V6n (réplica, 6 detectores nuevos) | −0,002 [−0,020; +0,016] | +0,089 [+0,066; +0,115] | +0,037 [+0,017; +0,058] |
| U4V (4 Ultralytics con VinDr) | −0,027 [−0,051; −0,004] | +0,005 [−0,025; +0,035] | +0,020 [−0,042; +0,074] |
| U4P (los mismos 4 Ultralytics sin VinDr) | −0,030 [−0,061; −0,001] | −0,212 [−0,249; −0,175] | −0,133 [−0,228; −0,046] |
| H14 (E_V10 + U4V, conjunto heterogéneo) | −0,009 [−0,021; −0,000] | +0,088 [+0,063; +0,116] | +0,052 [+0,027; +0,082] |

Origen: `exp041_factores_digital/tabla.csv` (60 filas anteriores a la réplica; los `exp042_*` aparte) y `conjuntos_v10.json`;
`exp048_ultra_digital/{tabla_ultra.json,conjuntos.json,cesm/conjuntos.json}` [RT §3a, §3b].
Los IC de E_V10 frente al campeón de esta tabla (RT §3b) difieren en ±0,001 en algún extremo de los de la Tabla 1 (RT §2b), que son de otra tabla de RT (§2b); los valores puntuales coinciden.

Lecturas:

1. **El efecto es grande y está en digital.** Con 60 detectores ya entrenados, VinDr con aspecto digital sube la sensibilidad a 1 FP/img en
   TOMPEI en 0,19 y en CBIS en 0,02. Sin distinguir el aspecto, las 18 configuraciones con VinDr dan +0,171 [+0,141; +0,199] en TOMPEI y
   +0,014 [+0,003; +0,024] en CBIS [RT §3a]. (La ronda del 13/11 había publicado +0,202 con un modelo lineal con más factores que **no está
   guardado en ningún archivo**; este capítulo usa la cifra recalculada, que sale de un archivo, unas 0,01-0,03 menor.)
2. **Réplicas.** Seis detectores entrenados después de registrar la predicción dan 0,889 en TOMPEI (el menor, 0,875, queda a más de tres
   desviaciones típicas por encima de la media de los 42 sin VinDr, 0,683 ± 0,062), y su conjunto E_V6n reproduce a E_V10 (+0,089 frente a +0,091) [RT §3a, §3b]. El efecto se
   repite en dos familias distintas de las Faster R-CNN (YOLO11, RT-DETR): +0,198 en TOMPEI y +0,190 en CDD-CESM con 4 detectores por brazo,
   con IC indicativo porque los detectores no son independientes. En conjunto, U4V − U4P es +0,217 en TOMPEI y +0,153 en CDD-CESM (diferencia
   de dos conjuntos, sin IC pareado).
3. **Control de estilo.** Si las mismas lesiones digitales se convierten a aspecto de película, el efecto en TOMPEI baja a +0,071 (+0,088
   ajustado), algo más de un tercio de los +0,191 del aspecto digital. Es compatible con que una parte importante dependa de la apariencia digital, sin que se pueda descartar que dependa
   también de la cantidad de datos. Con n = 3 el intervalo es muy ancho (el ajustado va de 0,000 a +0,121).
4. **Mecanismo, sin entrenar** (negativos informativos, sección 4). Re-estimar las estadísticas de BatchNorm en digital (AdaBN) o aplicar una
   curva tonal en S sube la sensibilidad de los detectores de solo película (+0,088 y +0,053 en TOMPEI) y no mejora a los entrenados con
   VinDr (+0,006 y −0,025). Parte de la brecha película → digital es de estadísticas de activación y curva tonal, y las cajas digitales ya la
   absorben. Es lectura, no prueba.
5. **Lo que no se replica.** Los Ultralytics con VinDr no alcanzan a E_V10 en CBIS (−0,027) y juntarlos con E_V10 (H14) no mejora: sus miembros
   son más débiles en película (0,71-0,80 a 1 FP/img). Los Ultralytics sin VinDr se hunden en digital (−0,212 en TOMPEI), lo que subraya que
   el beneficio de VinDr depende de qué detector se trate.
6. **Línea base pareada sin VinDr, a nivel de detección (R1; `docs/r1_sin_vindr.md`; solo validación).** Frente a 30 conjuntos de 10 detectores elegidos entre 13 Faster R-CNN EfficientNet-B5 Mammo-CLIP sin VinDr (misma fusión que E_V10: Platt por miembro en CBIS val, pesos uniformes, WBF con IoU 0,55),
   E_V10 sale así (diferencia frente al conjunto sin VinDr mediano, IC 95 % por bootstrap de pacientes): **TOMPEI** supera a los 30 en todas las métricas; sensibilidad a 1 FP/img +0,141 [+0,098; +0,188] (0,912 frente a una banda sin VinDr de 0,731 a 0,800) y AUC de la FROC (centro) +0,195 [+0,159; +0,231]
   (0,786 frente a 0,568-0,609). **CBIS** no se distingue de cero: sensibilidad a 1 FP/img +0,015 [−0,016; +0,038] y AUC +0,013 [−0,003; +0,029], aunque E_V10 queda por encima de los 30 conjuntos en ambas; en TPR a 0,75 FP/img (IoU ≥ 0,1) gana 10, empata 11 y pierde 9 de los 30.
   **CDD-CESM**: mismo signo que TOMPEI, con los IC llegando a 0 (sensibilidad a 1 FP/img +0,024 [0,000; +0,073]; AUC (centro) +0,035 [+0,002; +0,075]; TPR a 0,75 FP/img (IoU ≥ 0,1) +0,119 [0,000; +0,222]); la banda sin VinDr a 1 FP/img es un único valor (0,929) porque la FROC avanza a saltos de una masa.
   Con reajuste de cajas por máscara (solo E_V10 y el mediano) da lo mismo en TOMPEI (+0,141 [+0,099; +0,188] a 1 FP/img). **Limitaciones:** es nivel de detección; el Dice de cascada de esos conjuntos se calculó después (N7, abajo); los 30 conjuntos salen de solo 13 detectores y comparten al menos 7 miembros entre cualquier par,
   así que la banda subestima la variabilidad entre entrenamientos y el IC por paciente no la recoge; los 13 no comparten receta con E_V10 (mismas arquitectura, preentrenamiento y fusión, distinta tasa de aprendizaje, EMA y semillas); y la reproducción de `tabla.json` por E_V10 con reajuste (CPU fp32) coincide a 3 decimales solo en CBIS
   (diferencia máxima 0,006 en TOMPEI y ≤ 0,0002 en CDD-CESM, por la inferencia en CPU fp32 frente a GPU bf16; sin reajuste, hasta 0,005, 0,012 y 0,024 en CBIS, TOMPEI y CDD-CESM). El efecto es del conjunto con VinDr y no del azar del muestreo de detectores sin VinDr en digital; en película, VinDr no se paga, aunque tampoco se demuestra que ayude.
   **A nivel de sistema (N7; `docs/n7_sin_vindr_cascada.md`; solo validación).** Con el segmentador del campeón y el Dice de la detección de mayor puntuación, E_V10 reproduce el intermedio oficial exactamente. TOMPEI `val_ext`: 0,683 frente a 0,535 ± 0,012 de los 30 conjuntos sin VinDr (rango 0,509-0,558); E_V10 − conjunto +0,148 [+0,125; +0,175], 30 de 30 (campeón, 0,593). CDD-CESM: 0,591 frente a 0,544 ± 0,005, +0,047 [+0,036; +0,059], 30 de 30. CBIS val: 0,685 frente a 0,679 ± 0,003, 28 de 30.
   El efecto (i) de +0,091 en TOMPEI es unas siete veces la DE entre conjuntos, de modo que N7 acota a nivel de sistema la amenaza de que (i) sea una sola realización afortunada de E_V10. Salvedad: los 30 conjuntos salen de 13 detectores con miembros compartidos y su DE no recoge la variación de reentrenar; en CDD-CESM (42 masas) la sensibilidad de la cascada al umbral es idéntica (0,881, 37 de 42) en todos los conjuntos; no es la de la FROC a 1 FP/img (0,929 campeón; 0,952 E_V10).

**Cuántos detectores hacen falta (P4).** Subconjuntos de los 10 de E_V10, sin entrenar nada, Dice de cascada con regla (b), media sobre
subconjuntos de cada tamaño [RT §3c; `exp048_ultra_digital/p4_resumen.txt`]:

| Detectores | CBIS val | TOMPEI val_ext | CDD-CESM val_ext |
|---|---|---|---|
| 1 | 0,672 ± 0,012 | 0,665 ± 0,010 | 0,587 ± 0,010 |
| 4 | 0,688 ± 0,009 | 0,680 ± 0,005 | 0,590 ± 0,003 |
| 10 (conjunto completo) | 0,685 | 0,683 | 0,592 |

Con cuatro detectores el Dice queda a 0,003 o menos del de diez **con la regla (b)** en las tres bases. Con la regla (a) la brecha máxima
es 0,005 (TOMPEI), de modo que esa frase vale solo para (b). Un solo detector queda unos 0,015 por debajo de cuatro en CBIS y TOMPEI. No se evaluó
despliegue (tiempo de cómputo, memoria, uso clínico): es solo cuántos miembros hacen falta para el Dice de validación.

### 3.4 Segmentador: pseudo-máscaras de SAM, con la varianza entre semillas

**Tabla 4. Efectos de entrenamiento del segmentador** (diferencia de Dice con la misma receta sin el elemento; cajas de E_V10; semillas por
brazo entre paréntesis). IC 95 % ‡ que **incluye la varianza entre semillas**; en cascada es la detección de mayor puntuación. Los IC solo por
paciente, más estrechos, están en RT §4.

| Contraste | TOMPEI, cascada | TOMPEI, caja anotada | CBIS, cascada | CDD-CESM, cascada (42 masas) |
|---|---|---|---|---|
| **A16** pseudo-máscaras de SAM 2.1 (`sam` − `ev4`, 6) | +0,013 [+0,004; +0,021] | +0,024 [+0,008; +0,040] | −0,003 [−0,008; +0,003] | +0,001 [−0,016; +0,019] |
| A16 con SAM ViT-L (`saml` − `ev4`, 6) | +0,009 [−0,001; +0,019] | +0,018 [+0,002; +0,034] | +0,001 [−0,004; +0,006] | −0,011 [−0,031; +0,009] |
| A16 con SAM ViT-L frente a SAM 2.1 (`saml` − `sam`, 6) | −0,004 [−0,012; +0,005] | −0,006 [−0,016; +0,005] | +0,004 [−0,001; +0,008] | −0,012 [−0,024; −0,001] |
| (A16 con SAM ViT-L, primera estimación con 4 semillas) | +0,011 [−0,001; +0,022] | +0,020 [−0,007; +0,046] | −0,001 [−0,006; +0,005] | −0,007 [−0,026; +0,012] |
| A16 con MedSAM (`medsam` − `ev4`, 4) | −0,012 [−0,037; +0,013] | +0,005 [−0,023; +0,033] | +0,001 [−0,004; +0,006] | −0,019 [−0,049; +0,010] |
| Control: elipse inscrita como máscara (`elipse` − `ev4`, 4) | **−0,034 [−0,049; −0,019]** | −0,043 [−0,070; −0,015] | −0,002 [−0,007; +0,003] | +0,039 [+0,011; +0,067] |
| `sam` − `elipse` (4) | **+0,045 [+0,031; +0,060]** | +0,065 [+0,044; +0,086] | −0,001 [−0,005; +0,004] | −0,035 [−0,066; −0,004] |
| Dosis: 1/8 de las cajas (4) | +0,007 [−0,006; +0,021] | +0,024 [−0,002; +0,051] | −0,001 [−0,007; +0,005] | +0,009 [−0,018; +0,036] |
| 1/4 de las cajas (4) | +0,008 [−0,005; +0,021] | +0,027 [+0,001; +0,053] | −0,003 [−0,009; +0,003] | −0,010 [−0,046; +0,025] |
| 1/2 de las cajas (4) | +0,016 [+0,005; +0,027] | +0,029 [+0,003; +0,056] | −0,003 [−0,009; +0,004] | +0,014 [−0,007; +0,035] |
| 1/2, otra mitad (4) | +0,006 [−0,006; +0,018] | +0,014 [−0,012; +0,041] | −0,006 [−0,013; +0,001] | +0,007 [−0,015; +0,030] |
| **A13** codificador del detector congelado (`ev4` − `in`, 4) | +0,013 [+0,000; +0,027] | +0,008 [−0,018; +0,033] | +0,007 [−0,003; +0,017] | −0,008 [−0,034; +0,017] |
| A13 + A16 (`sam`, 6, − `in`, 2) | +0,022 [+0,013; +0,031] | +0,026 [+0,014; +0,038] | +0,001 [−0,012; +0,013] | −0,004 [−0,029; +0,022] |

Origen: `exp054_pseudo_sam/{eval2_ev10,eval5_ev10,eval6b_ev10,eval7_ev10,eval8_ev10}` y `exp050_codificador/eval4_ev10`; `incertidumbre_*.json` [RT §4; MT §11]. La columna de CDD-CESM (intervalo analítico, cascada de mayor puntuación) sale de `exp054_pseudo_sam/eval2_ev10/incertidumbre_sam_ev4.json` (`sam − ev4`) y de `eval8_incertidumbre.txt` / `eval8_ev10/incertidumbre_saml_{ev4,sam}.json` (`saml − ev4`, `saml − sam`); con caja anotada, `saml − ev4` da −0,016 [−0,051; +0,019] y `sam − ev4` −0,003 [−0,035; +0,028]. Las demás celdas de CDD-CESM (cascada de mayor puntuación, intervalo analítico) se calcularon el 20/11 sin GPU con `scripts/incertidumbre_cesm_20_11.py` (bootstrap jerárquico pacientes × semillas, 5.000 réplicas, semilla 0, mismos brazos y semillas que la columna de TOMPEI, cuyas 13 celdas reproduce con ±0,001) sobre los `dice_por_masa_cesm_val_ext.npz` de las mismas carpetas `eval*_ev10` y `exp050_codificador/eval4_ev10`; origen: `exp054_pseudo_sam/incertidumbre_cesm_20_11.json`. Las tres celdas ya existentes (`sam − ev4`, `saml − ev4`, `saml − sam`) se reproducen exactamente. **Con 42 masas y 22 pacientes con masa los IC de CDD-CESM son anchos; el signo de `saml − ev4` (−0,011) es el contrario que en TOMPEI (+0,009) y no se distingue de cero en ninguna de las dos bases.**

Qué sostiene la tabla y qué no:

- **A16 con SAM 2.1 se sostiene, como efecto pequeño; con SAM ViT-L, el maestro citable, no se demuestra en cascada.** Con SAM 2.1 y 6 semillas, +0,013 [+0,004; +0,021] en la cascada de TOMPEI; el extremo inferior roza el ruido.
  Con SAM ViT-L, el maestro del candidato oficial, y 6 semillas (se completaron `saml_s5` y `saml_s6` el 16/11 con la receta de las cuatro primeras; la
  primera estimación con 4 semillas era +0,011 [−0,001; +0,022]) el efecto es +0,009 [−0,001; +0,019] en cascada y +0,018 [+0,002; +0,034] con caja
  anotada [`exp054_pseudo_sam/eval8_incertidumbre.txt`, intervalo analítico]: del mismo tamaño que con SAM 2.1, pero en cascada **no distinguible de cero** cuando se cuenta la variación entre semillas. Entre
  los dos maestros no hay diferencia en TOMPEI ni en CBIS (`saml` − `sam`, cascada, −0,004 [−0,012; +0,005] y +0,004 [−0,001; +0,008]); en CDD-CESM
  (42 masas) SAM 2.1 queda algo por encima (−0,012 [−0,024; −0,001], sin corregir por comparaciones múltiples). **En CDD-CESM el efecto de las pseudo-máscaras frente a no usarlas no es positivo:** `saml − ev4` −0,011 [−0,031; +0,009] en cascada y −0,016 [−0,051; +0,019] con caja anotada, `sam − ev4` +0,001 [−0,016; +0,019]; signo contrario al de TOMPEI y sin distinguirse de cero (42 masas). El candidato congelado conserva sus 4 semillas.
- **Una máscara mala daña; no se puede atribuir la ganancia al contorno del maestro.** La elipse inscrita como máscara (mismo número de parches digitales, sin información de
  contorno) *empeora* −0,034. Con SAM ViT-L el efecto respecto a no usar pseudo-máscaras es +0,009 [−0,001; +0,019] en cascada y +0,018 [+0,002; +0,034] con caja anotada. Con este
  diseño no se puede atribuir la ganancia al contorno del maestro: el contraste con la elipse (SAM supera a la elipse en +0,045) infla el aporte.
- **Depende del maestro.** Con MedSAM no se observa ganancia. No se afirma una relación suave "mejor maestro → mejor alumno": hay cuatro
  puntos [MT §10, §11].
- **Dosis.** En cascada en TOMPEI, **tres de los cuatro brazos de dosis tienen un IC que incluye 0** (1/8: +0,007 [−0,006; +0,021]; 1/4: +0,008 [−0,005; +0,021]; 1/2, otra mitad: +0,006 [−0,006; +0,018]); solo 1/2 se distingue de cero (+0,016 [+0,005; +0,027]).
  Los puntos son positivos (+0,006 a +0,016) y ningún brazo se distingue de otro: no hay curva de dosis medible, y **«ganancia con unos cientos de cajas» no se sostiene en cascada**; con caja anotada, 1/4 y 1/2 sí excluyen 0 (+0,027 [+0,001; +0,053]; +0,029 [+0,003; +0,056]) y 1/8 y la otra mitad no. En CBIS los puntos de los brazos de dosis son
  ligeramente negativos (−0,001 a −0,006), pero **los IC de los cinco brazos incluyen 0** (también `sam − ev4`, −0,003 [−0,008; +0,003], y `saml − ev4`, +0,001): no hay respaldo para decir que el coste en película sea no nulo, y tampoco para decir que sea nulo.
- **Alcance de la receta.** Con la receta del campeón (ConvNeXt-T, 768 px) las pseudo-máscaras dan +0,017 con caja anotada, nada en cascada
  y −0,015 en CBIS [MT §9]; A16 se midió solo con el U-Net EfficientNet-B5 de alta resolución con fluctuación de escala (y en cascada solo con SAM 2.1 se distingue de cero), no como propiedad
  general. A13 sola queda en el límite; la receta completa (A13 + A16) frente a ImageNet da +0,022 [+0,013; +0,031] en cascada en TOMPEI, pero **con reservas**: el brazo `in` tiene solo 2 semillas, por debajo de las 4 que fija el capítulo («con menos de 4 semillas no se afirma nada», sección 4), así que es una estimación y no una afirmación sostenida; en CBIS es +0,001 [−0,012; +0,013] y en CDD-CESM −0,004 [−0,029; +0,022].
- **Otro punto de vista.** Con unas 256 máscaras digitales reales de TOMPEI (validación cruzada dentro de `val_ext`, solo diagnóstico, A15) el
  Dice con caja anotada sube de 0,779 a 0,820 (+0,041 [+0,033; +0,049]) [MT §8]: la brecha del segmentador es cambio de dominio y se
  cierra con supervisión digital. Esa cifra usa máscaras de `val_ext` y no es un método.

### 3.5 Por tamaño de masa

Terciles del lado de la caja anotada (raíz del área, en píxeles originales), calculados en cada base: no son los mismos cortes absolutos
(CBIS 248 y 342 px; TOMPEI 219 y 321 px). Dice de cascada, mayor puntuación, regla (b). Análisis hecho **después** de ver los resultados
globales: es exploratorio.

**Tabla 5. Dice de cascada por tercil y descomposición detector / segmentador** (IC 95 % † por paciente; mismas 5.000 réplicas en todas las columnas).

| Base | Tercil (lado, px; masas) | Campeón | `c_saml` | (i) detector | (ii) segmentador |
|---|---|---|---|---|---|
| CBIS val | pequeñas (81-247; 67) | 0,717 [0,658; 0,769] | 0,712 [0,642; 0,770] | −0,004 [−0,043; +0,034] | −0,001 [−0,012; +0,013] |
| CBIS val | medianas (248-341; 67) | 0,693 [0,618; 0,765] | 0,698 [0,623; 0,767] | −0,006 [−0,045; +0,027] | +0,011 [+0,002; +0,021] |
| CBIS val | grandes (342-1044; 68) | 0,662 [0,570; 0,742] | 0,656 [0,565; 0,735] | −0,004 [−0,017; +0,009] | −0,001 [−0,012; +0,010] |
| TOMPEI val_ext | pequeñas (35-218; 107) | 0,628 [0,559; 0,698] | 0,708 [0,641; 0,777] | +0,043 [+0,012; +0,081] | +0,037 [+0,025; +0,051] |
| TOMPEI val_ext | medianas (219-321; 106) | 0,631 [0,576; 0,684] | 0,740 [0,697; 0,781] | +0,087 [+0,041; +0,135] | +0,022 [+0,008; +0,036] |
| TOMPEI val_ext | grandes (321-1118; 107) | 0,519 [0,461; 0,576] | 0,690 [0,639; 0,739] | **+0,142 [+0,098; +0,189]** | +0,029 [+0,016; +0,043] |

Origen: `exp055_prueba_unica/val/{campeon,ev10}_propio/dice_por_masa_<base>.npz` y `exp055_prueba_unica_saml/val/ev10_propio/...` [RT §6, §6b]. El
guion comprueba en cada ejecución que las masas y los pacientes coinciden posición a posición; el lado calculado tiene correlación 0,907 con
el área anotada del índice de TOMPEI.

- **En CBIS no hay diferencia en ningún tercil** (la única con IC que no cruza 0, (ii) en medianas, +0,011, es una entre seis y no se lee
  como efecto).
- **En TOMPEI la ganancia total crece con el tamaño** (+0,080, +0,109, +0,170; todos los IC sin cruzar 0) y **la mayor parte del
  crecimiento es del detector** (+0,043, +0,087, +0,142); el segmentador aporta entre +0,022 y +0,037 en todos los terciles. El campeón falla
  sobre todo en masas grandes de digital: en ese tercil halla 87 de 107 (0,813) frente a 99 de 107 de E_V10 (0,925), y el Dice de las
  halladas con el mismo segmentador del campeón sube de 0,639 a 0,714 solo por las cajas de E_V10; con `c_saml` llega a 0,745. Son
  subconjuntos de halladas distintos (87 frente a 99 masas), así que esa subida mezcla detección y dificultad de las masas añadidas.
- **Densidad, malignidad y margen en TOMPEI `val_ext` (R1; descriptivo, exploratorio; no selecciona nada).** `exp056_descripcion_tompei/tabla_tompei.csv`, filtrada a `val_ext`, trae `densidad_mama`, malignidad y margen para **295 de las 320 masas** (unión 1:1 por imagen y paciente; solo mamas con exactamente una masa y forma anotada).
  Las **25 masas sin atributos** son de 9 pacientes: 24 están en 8 imágenes con 2 a 5 masas (el vínculo máscara-atributo es ambiguo y `exp056` las excluyó) y 1 en una imagen sin forma válida. Diferencia = candidato − campeón en Dice de mayor puntuación (masa no hallada = 0), pareada por masa, IC 95 % por bootstrap de pacientes (5.000 réplicas);
  estratos con menos de 15 masas, sin IC [`docs/r1_equipo_densidad.md` B].

**Tabla 5b. TOMPEI `val_ext` por estrato (regla (b)).**

| Estrato | Masas | Pacientes | Sens. campeón / candidato | Dice campeón | Dice candidato | Diferencia [IC 95 %] |
|---|---|---|---|---|---|---|
| Densidad: fatty | 10 | 9 | 0,900 / 1,000 | 0,681 | 0,763 | +0,083 (sin IC) |
| Densidad: scattered | 63 | 63 | 0,952 / 0,984 | 0,695 [0,639; 0,744] | 0,775 [0,725; 0,818] | +0,080 [+0,047; +0,116] |
| Densidad: heterogeneous dense | 191 | 189 | 0,822 / 0,921 | 0,593 [0,547; 0,636] | 0,730 [0,689; 0,766] | +0,137 [+0,101; +0,174] |
| Densidad: extremely dense | 31 | 31 | 0,677 / 0,774 | 0,496 [0,368; 0,624] | 0,631 [0,496; 0,753] | +0,135 [+0,047; +0,228] |
| Benigna | 35 | 35 | 0,829 / 0,943 | 0,612 [0,502; 0,712] | 0,808 [0,721; 0,876] | +0,196 [+0,113; +0,287] |
| Maligna | 260 | 258 | 0,838 / 0,919 | 0,607 [0,569; 0,643] | 0,720 [0,686; 0,750] | +0,113 [+0,085; +0,142] |
| Margen: circumscribed | 31 | 31 | 0,935 / 1,000 | 0,744 [0,654; 0,819] | 0,876 [0,826; 0,914] | +0,132 [+0,072; +0,207] |
| Margen: indistinct | 121 | 121 | 0,744 / 0,851 | 0,513 [0,453; 0,570] | 0,633 [0,574; 0,688] | +0,120 [+0,071; +0,168] |
| Margen: microlobulated | 57 | 57 | 0,912 / 0,982 | 0,682 [0,615; 0,743] | 0,796 [0,745; 0,840] | +0,114 [+0,067; +0,167] |
| Margen: spiculated | 53 | 52 | 1,000 / 1,000 | 0,703 [0,661; 0,742] | 0,788 [0,756; 0,817] | +0,086 [+0,054; +0,121] |
| Margen: fuera de vocabulario | 33 | 33 | 0,697 / 0,879 | 0,543 [0,411; 0,675] | 0,743 [0,627; 0,843] | +0,200 [+0,101; +0,311] |
| Con atributos (295) | 295 | 292 | 0,837 / 0,922 | 0,607 [0,572; 0,641] | 0,730 [0,699; 0,760] | +0,123 [+0,096; +0,151] |
| Sin fila en la tabla (25) | 25 | 9 | 0,640 / 0,720 | 0,418 [0,285; 0,574] | 0,505 [0,384; 0,654] | +0,087 [+0,009; +0,198] |
| Todas (320) | 320 | 300 | 0,822 / 0,906 | 0,593 [0,558; 0,628] | 0,713 [0,679; 0,744] | +0,120 [+0,094; +0,147] |

(La sensibilidad usa el umbral (b) de cada sistema: no es comparable entre sistemas como contraste. "Fuera de vocabulario" = margen crudo no incluido en las cuatro clases.) Con la densidad y la clasificación del índice (320 masas, que son de la mama) el resultado es parecido: scattered +0,067 [+0,036; +0,102] (73 masas),
heterogeneous +0,138 [+0,104; +0,175] (206), extremely dense +0,135 [+0,047; +0,228] (31), benigna +0,170 [+0,104; +0,255] (43), maligna +0,112 [+0,085; +0,140] (277). Contrastes entre estratos (diferencia de diferencias, exploratorios, sin corrección por comparaciones múltiples):
denso (heterogénea + extrema, 222) − no denso (grasa + dispersa, 73) +0,056 [+0,009; +0,104] (con el índice, 237 frente a 83: +0,069 [+0,023; +0,114]); benigna (35) − maligna (260) +0,083 [−0,007; +0,178], que incluye 0.

Lectura: la ventaja del candidato es positiva, con IC por encima de 0, en todos los estratos con al menos 15 masas, así que no la produce un solo estrato; es mayor en mama densa que en dispersa y no se distingue entre benigna y maligna. Ambos sistemas puntúan peor en densidad extrema
(campeón 0,496, candidato 0,631, frente a 0,695 y 0,775 en dispersa). El espectro está sesgado: el 75 % de las masas es de mama heterogénea o extrema y el 88 % es maligno; los estratos de grasa (10), extrema (31) y benigna (35) son pequeños y las 25 masas sin atributos (9 pacientes) solo informan.
Es robustez descriptiva, no una prueba de generalización a cribado.

**Composición de las bases y falsas alarmas por tipo de imagen (R1; `docs/r1_contrastes.md` §3).** "Con masa" y "sin masa" se refieren a pacientes (y a las imágenes de ese paciente: las contralaterales de un paciente con masa cuentan como "con masa", porque el archivo de Dice no guarda la imagen de cada masa).

| Base | Imágenes | Pacientes | Pacientes con masa | Pacientes sin masa | Masas |
|---|---|---|---|---|---|
| CBIS val | 188 | 104 | 104 | 0 | 202 |
| TOMPEI val_ext | 614 | 409 | 300 | 109 | 320 |
| CDD-CESM val_ext | 121 | 59 | 22 | 37 | 42 |

| Base | Regla | Sistema | FP/img total | FP/img con masa [IC 95 %] | FP/img sin masa [IC 95 %] | % imág. sin masa con ≥ 1 FP | Sens. (centro) |
|---|---|---|---|---|---|---|---|
| CBIS val | (a) = (b) | candidato | 1,01 | 1,01 [0,82; 1,20] | — | — | 0,871 |
| CBIS val | (a) = (b) | campeón | 1,01 | 1,01 [0,83; 1,19] | — | — | 0,871 |
| TOMPEI val_ext | (b) | candidato | 1,00 | 0,84 [0,74; 0,93] | 1,47 [1,26; 1,68] | 75 % | 0,906 |
| TOMPEI val_ext | (b) | campeón | 1,00 | 0,89 [0,80; 0,99] | 1,31 [1,12; 1,52] | 73 % | 0,822 |
| TOMPEI val_ext | (a) | candidato | 1,85 | 1,56 [1,42; 1,70] | 2,69 [2,43; 2,94] | 95 % | 0,956 |
| TOMPEI val_ext | (a) | campeón | 1,38 | 1,21 [1,10; 1,33] | 1,86 [1,64; 2,09] | 85 % | 0,875 |
| CDD-CESM val_ext | (b) | candidato | 1,01 | 0,71 [0,40; 1,13] | 1,23 [0,85; 1,66] | 61 % | 0,952 |
| CDD-CESM val_ext | (b) | campeón | 1,01 | 0,79 [0,54; 1,12] | 1,17 [0,83; 1,54] | 61 % | 0,929 |
| CDD-CESM val_ext | (a) | candidato | 0,93 | 0,65 [0,35; 1,04] | 1,13 [0,77; 1,53] | 58 % | 0,952 |
| CDD-CESM val_ext | (a) | campeón | 0,79 | 0,62 [0,43; 0,88] | 0,91 [0,61; 1,25] | 49 % | 0,929 |

Nota: en CDD-CESM la columna «Sens. (centro)» es la FROC del detector a 1 FP/img (0,929 y 0,952) y no la sensibilidad de la cascada al umbral de la regla (b), que es 0,881 en ambos sistemas (Tabla 1c); en CBIS y TOMPEI (regla (b)) coinciden.

Ambos sistemas dan más falsas alarmas por imagen en pacientes sin masa que en pacientes con masa (el candidato algo más que el campeón en las primeras), y la comparación de Dice solo cubre las masas. Con la regla (a) las falsas alarmas en TOMPEI son 1,85 (candidato) y 1,38 (campeón) por imagen, no 1.
Estabilidad del umbral (b) por mitades de pacientes (50 particiones; umbral fijado en una mitad y medido en la otra): FP/img del candidato 0,99 (CBIS; p2,5–p97,5 0,68–1,42), 1,01 (TOMPEI; 0,85–1,21) y 1,08 (CDD-CESM; 0,64–1,75), con sensibilidad 0,866, 0,907 y 0,942 frente a 0,871, 0,906 y 0,952 con la base completa:
sin sesgo aparente, pero el umbral de 1 FP/img de una base con 22 pacientes con masa es impreciso (`docs/r1_contrastes.md` §4).

El análisis por tamaño es posterior a los resultados y con cortes distintos por base.

### 3.6 Qué queda por recuperar

Dice de cascada ≈ tasa de hallazgo × Dice de halladas. En TOMPEI el Dice de las halladas (0,81 con `c_saml`) es igual al de la caja anotada
(0,81) y cercano al obtenido con 256 máscaras digitales reales con caja anotada (0,82; A15). La mayor parte de lo que falta en cascada son masas no halladas, pero el segmentador no está
demostrado en su límite (A15 sube +0,041 con caja anotada y no se midió la variabilidad entre lectores): en torno al
9 % de masas no halladas a 1 FP/img (≈ 0,075 de Dice) y unos 0,025 por elegir la detección de mayor puntuación en lugar de la mejor
[MT §9, calculado con `c_sam`; coincide en orden de magnitud con la cota de 3.1]. Los intentos de recuperar esas masas sin entrenar
(umbral por imagen, segmentador como detector, reordenar por tamaño) fueron negativos (sección 4).

### 3.7 Réplica en una tercera base digital: INbreast `val_ext` [INbreast: permiso en trámite]

INbreast se usa solo como réplica: su `val_ext` son **32 masas de 15 pacientes con masa (122 imágenes)**, sin datos de INbreast en el entrenamiento ni en la elección del candidato;
su parte de prueba sigue bloqueada. Con tan pocos pacientes los IC son anchos y **no hay prueba de nada con esta base**; las cifras no se mezclan con las de las otras tres [RT §7;
`exp059_inbreast/val/tabla.json`, donde la clave `cesm_val_ext` es INbreast `val_ext`]. Regla (b), IC 95 % por paciente; los IC no incluyen la varianza entre semillas. [INbreast: permiso en trámite]

**Tabla 7. INbreast `val_ext`: Dice de cascada (mayor puntuación, regla (b))** [INbreast: permiso en trámite]

| Sistema | Dice de cascada | Dice de halladas | Sens. al umbral | IoU de halladas [IC 95 %] | HD95 de halladas, px [IC 95 %] |
|---|---|---|---|---|---|
| Campeón | 0,805 | 0,840 | 0,969 | 0,723 [0,660; 0,773] | 43,8 [34,3; 55,9] |
| E_V10 + segmentador del campeón | 0,819 | 0,849 | 0,969 | 0,744 [0,674; 0,795] | 35,0 [29,1; 41,7] |
| `c_saml` | 0,840 | 0,876 | 0,969 | 0,775 [0,714; 0,822] | 31,9 [27,1; 37,1] |

Contrastes pareados (Dice de cascada): `c_saml` − campeón +0,035 [+0,009; +0,070]; (i) detector +0,015 [−0,006; +0,038]; (ii) segmentador +0,021 [+0,001; +0,042] [RT §7].
Semillas sueltas de `saml` (E_V10, regla (b)): media 0,837, de 0,831 a 0,844. En detección (IoU ≥ 0,1), TPR a 0,75 FP/img: campeón 0,969 [0,895; 1,000], candidato 0,969 [0,909; 1,000];
AUC de la FROC en [0, 1]: 0,905 [0,819; 0,993] frente a 0,957 [0,887; 1,000]; con IoU ≥ 0,5 a 1 FP/img: 0,969 [0,909; 1,000] frente a 0,906 [0,762; 1,000] [RT §7]. [INbreast: permiso en trámite]

Lectura, con cautela: el sentido de la descomposición es el mismo que en TOMPEI (el candidato queda por encima del campeón y la mayor parte de la diferencia es del segmentador), pero
con 15 pacientes el efecto del detector no se distingue de 0 (IC [−0,006; +0,038]) y la sensibilidad solo puede cambiar en pasos de una masa (1 de 32 = 0,031). Como además todas las cifras
de Dice son más altas que en las otras bases y el campeón ya alcanza 0,969 de sensibilidad, la base discrimina poco. Qué es comparable y qué no con MassSeg (Dice 0,721 en su propio INbreast),
Garrucho (TPR 1,000) y Yan está en CL y en la sección 5. INbreast comparte fabricante con la mayoría de VinDr (MammoNovation Siemens según su artículo, frente a 75 % Siemens Mammomat Inspiration en VinDr; `docs/r1_equipo_densidad.md` A.2 y C): una ganancia aquí sería, como mucho, "mismo fabricante, otro centro", no "otro fabricante". [INbreast: permiso en trámite] Procedencia de la copia: sección 6, amenaza 4. Partición por paciente 30/70 con semilla `20261116`; 410 imágenes, 107 con masa (115 masas), 122 en `val_ext` (`docs/datasets.md`).

---

## 4. Resultados negativos

Se reportan con el mismo rigor que los positivos. La tabla resume los 21 experimentos de RT §5; cada cifra se comprobó contra su archivo al
generar RT (7 filas, T1, A1, H-3 y X1-X4, se releyeron el 16/11 y tres cifras de documentos anteriores se corrigieron: T1, H-3 y X1). Salvo
que se indique, la cifra es la diferencia de Dice de cascada con la detección de mayor puntuación en validación, IC 95 % por paciente. La
columna "lectura" es interpretación, no prueba, salvo donde cita una cifra.

**Tabla 6. Lo que se probó y no funcionó.**

| ID | Idea | Resultado | Lectura |
|---|---|---|---|
| T1 | Motor evolutivo de la cascada, sin entrenar | CBIS val frente al campeón: −0,006 [−0,021; +0,009] (exp026), −0,011 [−0,036; +0,013] (exp025) | La cascada no mejora con esta búsqueda; la reserva son masas no halladas, no parámetros. (El +0,003 que se le atribuyó es del barrido de segmentación de exp027.) |
| H1 | Fluctuación de escala al entrenar el segmentador (2 semillas) | CBIS +0,003 [−0,002; +0,007]; TOMPEI +0,007 [+0,002; +0,012] | Más robusto a la ventana, no mejora la ventana operativa. Con 2 semillas no se afirma: "pequeña e incierta". |
| H2 | Cajas de VinDr como supervisión de proyección o como máscara | TOMPEI: proyección − control −0,009 [−0,014; −0,003]; máscara − campeón −0,011 [−0,019; −0,003] | Una caja no enseña el contorno: el segmentador aprende el rectángulo. |
| H3 | Atenuar el contraste de la masa (4 semillas) | TOMPEI − campeón −0,002 [−0,006; +0,002]; CBIS − control −0,005 [−0,008; −0,003] | Con 2 semillas parecía +0,009; con 4 desaparece y cuesta en película. |
| A1 | Estilo de anotación: dilatar o erosionar la máscara | TOMPEI, caja anotada 0,780 → 0,783 (+0,003 [+0,001; +0,005]); oráculo por masa 0,807 | La brecha no es de convención de contorno: está en masas de bajo contraste (Dice por cuartil 0,715 → 0,830). |
| A5 | AdaBN, sin entrenar (sens. a 1 FP/img, TOMPEI) | Solo película +0,088 [+0,049; +0,130]; con VinDr +0,006 [−0,024; +0,029] | Parte de la brecha son estadísticas de activación; las cajas digitales ya la absorben. |
| A6 | Curva tonal o gamma, sin entrenar (sens. a 1 FP/img, TOMPEI) | Solo película +0,053 [+0,015; +0,093]; con VinDr −0,025 [−0,048; +0,006]; igualar histograma −0,056 [−0,096; −0,022] | Idem: explica parte de la brecha del detector de película y no añade a uno con cajas digitales. |
| A7 | FDA (intercambio de amplitud de baja frecuencia; sens. a 1 FP/img, TOMPEI) | Con VinDr: β = 0,005 −0,103 [−0,148; −0,064]; β = 0,02 −0,259 [−0,311; −0,208] | Cambia la anatomía visible además del estilo; solo empeora (mecanismo no medido). |
| A8 | Umbral por imagen, sin entrenar | TOMPEI +0,007 [−0,002; +0,016]; CBIS +0,012 [−0,003; +0,030] | Aceptar más o menos candidatos por imagen no recupera masas no halladas. |
| A9 | Segmentador como detector de masas no halladas | Sens. a 1 FP/img del segmentador solo: CBIS 0,104, TOMPEI 0,156; re-puntuar: −0,031 [−0,053; −0,003] | Responde en 55 de las 57 masas perdidas, pero también en casi cualquier tejido denso: no discrimina. |
| A10a | Trasplante de masas de película a tejido digital (4 semillas) | Aditivo +0,002 [−0,004; +0,007]; pegado ingenuo −0,026 [−0,031; −0,021] | La costura del pegado ingenuo la aprende el segmentador; el armonizado no aporta. |
| A10b | Negativos digitales de VinDr con objetivo vacío | TOMPEI −0,500 [−0,531; −0,469]; con trasplante −0,017 [−0,031; −0,004] | Atajo "digital = sin masa": el segmentador separa los dominios sin esfuerzo y cualquier señal ligada al dominio se vuelve atajo. |
| A11 | Recortar la máscara a la caja detectada | CBIS +0,002 [0,000; +0,003]; TOMPEI −0,000 [−0,007; +0,006]; CDD-CESM +0,004 [0,000; +0,008] (con caja **anotada**, cota: +0,026 / +0,031 / +0,029) | La extensión exacta de la masa vale ~0,03 de Dice, pero solo con la caja exacta; la del detector no lo es. |
| H-3 | Ventana de segmentación (2,2-3,3× la caja), sin entrenar | TOMPEI, la mejor (2,75×) +0,002 [−0,001; +0,005]; CBIS gana 3× (la actual) | El segmentador nuevo es más robusto a la ventana; no hay ventana que explotar. |
| H-8 | Reordenar candidatos por tamaño de caja, sobre E_V10 (sens. a 1 FP/img) | CBIS 0,000 [−0,010; +0,015]; TOMPEI −0,006 [−0,020; +0,009]; CDD-CESM 0,000 | El +0,032 que daba al campeón era síntoma de la calibración en digital del detector de película. |
| H14 | Conjunto heterogéneo E_V10 + 4 Ultralytics con VinDr | CBIS −0,009 [−0,021; −0,000]; TOMPEI +0,088, sin superar a E_V10 (+0,091) | Los Ultralytics son más débiles en película y no suman a diez Faster R-CNN. |
| A16-M | MedSAM como maestro de las pseudo-máscaras | TOMPEI −0,012 [−0,021; −0,004] solo pacientes; [−0,037; +0,013] con semillas | Sin ganancia observable; no se afirma una ley de calidad del maestro. |
| X1 | Normalizar la intensidad en inferencia (caja anotada, no cascada) | Igualar histograma a CBIS: −0,015 [−0,026; −0,006] en CBIS y −0,023 [−0,029; −0,016] en TOMPEI; gamma 1,5 y desenfoque ≈ 0 | Ninguna normalización tiene el IC por encima de 0: la brecha no es de intensidad global. |
| X2 | Re-ventaneo con la máscara (mejor detección) | Campeón CBIS −0,006 [−0,009; −0,004], TOMPEI −0,005 [−0,007; −0,003]; 4 iteraciones: −0,023 / −0,020 | Cambiar la ventana tras una primera máscara no ayuda. |
| X3 | Promedio de 5 segmentadores (mejor detección) | CBIS +0,003 [+0,000; +0,006]; TOMPEI +0,002 [−0,001; +0,005] | El error no es de varianza entre modelos: promediar 5 segmentadores no mejora. |
| X4 | Fusión de máscaras duplicadas | CBIS +0,000 [−0,002; +0,003]; TOMPEI +0,002 [−0,004; +0,008] | Los duplicados cuestan 0,046 entre "mejor detección" y "mayor puntuación", y fusionarlos no lo recupera. |

Origen de cada fila (archivo y celda): RT §5. Otros dos resultados negativos no están en esa tabla; sus cifras se copian del mapa y del informe
semanal sin releer el archivo `[sin releer]`: **A14**, SAM ViT-L, SAM 2.1-L y MedSAM como segmentador con la caja detectada de E_V10, pierden
0,04-0,07 de Dice de cascada en CBIS val y no ganan de forma fiable en digital (TOMPEI +0,007 [−0,003; +0,017]) [MT §7, `exp051`]; y **T4**,
predicción conforme: con 104 pacientes, garantizar 95 % de sensibilidad cuesta 10-44 FP/img (un límite, no un método) [informe semanal
10-15/11, §2].

**Qué enseñan en conjunto.** (1) Casi todo lo que se probó sobre el segmentador mueve la cascada menos de 0,01 con estas cajas; con máscaras digitales reales (A15) la caja anotada sube +0,041,
así que no es un techo. (2) La brecha película → digital se explica por estadísticas y curva tonal del detector y por cambio de
dominio del segmentador, no por estilo de anotación ni por intensidad global (A1, X1). (3) Las señales ligadas al dominio son atajos
peligrosos (A10b). (4) Al menos tres veces en dos días (14-15/11) una conclusión con 2 semillas no aguantó con 4 (H3; MedSAM, que pasó de "nulo" a
"empeora" y luego, con las semillas, a "sin ganancia"; y la lectura de dosis "satura entre 240 y 480", retirada): con menos de 4 semillas no
se afirma nada.

---

## 5. Comparación con la literatura

**Principio.** No se escribe "mejor que el estado del arte". Casi ningún trabajo comparable evalúa lo mismo en las mismas bases, y las cifras
propias son de validación. La tabla completa, con DOI verificados en Crossref el 16/11 y la columna "nuestra prueba" vacía hasta P5, está en CL;
aquí va lo que es comparable y lo que no. De Yan 2021 y YOLO-LOGO 2022 solo se leyó el resumen (sin copia legal accesible el 18/11); Nguyen 2026 se leyó completo el 18/11.

- **MassSeg-Framework** (Zambrano et al., *Life* 2026, 10.3390/life16040653). Dice medio 0,700 en CBIS y 0,721 en INbreast. Es una cascada
  automática (YOLOv11-nano + Chan-Vese) con partición propia 70/30 por imagen, no publicada, de una copia de Kaggle, entrenada y evaluada en
  la misma base. **No define** cómo cuentan las masas no halladas en el Dice. Nuestras cifras en CBIS val con la misma etiqueta de "Dice" son tres:
  0,688 (cascada, no halladas = 0), 0,805 (solo halladas) y 0,821 (caja anotada). Ninguna se puede poner sola al lado de 0,700. Hay que pedir al
  tutor o a los autores el protocolo exacto antes de la tabla final (entre sus autores figuran Pérez-Pérez y Baldeon-Calisto [NV]).
- **Garrucho et al. 2022** (10.1016/j.artmed.2022.102386). Solo detección, 8 detectores entrenados en OPTIMAM Hologic (acceso restringido) y
  evaluados sin datos del destino en OPTIMAM de otros fabricantes, INbreast y BCDR. Acierto IoU > 0,1, TPR a 0,75 FP/img, AUC de la FROC en
  [0, 1] (la Tabla 2 usa la misma, con IoU ≥ 0,1 en lugar de > 0,1). Su mejor modelo sin ajuste: INbreast 1,000 (saturada) y BCDR 0,765 [0,704; 0,825]. **Se
  comparan en la métrica, no en la base.** Nuestro caso añade película al entrenamiento.
- **Ribli et al. 2018** (*Sci. Rep.*, 10.1038/s41598-018-22437-z). Detección sin segmentación, DDSM (película) **más** un conjunto digital propio
  no público (Semmelweis, 847 imágenes Hologic), evaluado sin ajuste en INbreast (solo malignas): sensibilidad 0,9 a 0,3 FP/img con el criterio
  de centro. Es el **antecedente directo** de "película (más algo digital) → digital sin datos del destino", y no hay ablación "solo película"
  frente a "película + digital" en su artículo. Lo más cercano nuestro es el criterio de centro a 0,25 FP/img (E_V10: CBIS 0,748; TOMPEI
  0,762; CDD-CESM 0,905, Tabla 2): orden de magnitud, no comparación, porque la base es distinta.
- **Yan et al. 2021** (10.1016/j.bbe.2021.03.005). Cascada con Dice 80,44 % en INbreast, **con INbreast en el entrenamiento**: no es generalización
  a base externa. Resto de campos "no leído" hasta tener el PDF del editor.
- **YOLO-LOGO** (Su et al. 2022, 10.1016/j.cmpb.2022.106903). TPR 95,7 %, mAP 65,0 %, F1 74,5 % e IoU 64,0 % en CBIS; solo resumen: no se sabe
  la partición ni qué cuenta como acierto. No se compara hasta leer el texto completo.
- **Manolakis et al. 2025** (10.1007/s10278-025-01471-0). Dice 89,4 % en CBIS y 87,0 % en INbreast, pero el segmentador se entrena y evalúa con
  recortes de la caja anotada (128 × 128) y el artículo no describe una evaluación de extremo a extremo. Es comparable, como mucho, con nuestro
  Dice con caja anotada (0,821), no con el de cascada.
- **Nguyen et al. 2026** (*IEEE Access* 14:121182-121194, 10.1109/access.2026.3718017; texto completo leído el 18/11 [CL, sección "Nguyen 2026 y H4"]). Es el **antecedente más cercano por el par de bases y la modalidad** (CBIS-DDSM película y VinDr-Mammo digital, detección de masas), pero **no es antecedente directo de H4**: en ningún entrenamiento mezcla película con cajas digitales. Con un detector ligero (EfficientDet-D0) y **adaptación no supervisada** (ve imágenes del destino, sin etiquetas ni cajas), alcanza AP50 0,439 en VinDr-Mammo entrenando con CBIS-DDSM (línea base sin adaptación 0,353; entrenado con etiquetas de VinDr, 0,605) y 0,403 en el sentido contrario. IoU > 0,5, un modelo por celda, sin IC ni FP/imagen; no evalúa segmentación. Nuestra H4 plantea otra pregunta: si añadir solo las cajas de una base digital (VinDr-Mammo) al entrenamiento de un detector de película mejora el Dice de la cascada en bases digitales terceras (TOMPEI-CMMD y CDD-CESM) que no participan en el entrenamiento. No medimos AP50 en VinDr (reservado), así que sus cifras no se ponen junto a nuestro Dice. Nuestra línea base de adaptación sin etiquetas es AdaBN (A5).
- **Otros antecedentes de H4.** Kallenberg y Karssemeijer 2008 (10.1088/0031-9155/53/23/015, CAD clásico de película usado en digital con conversión
  tonal; [fuente no admitida de inicio: por presentar a Noel]); Agarwal et al. 2019 (10.1117/1.JMI.6.3.031409, CBIS → INbreast con ajuste fino;
  [fuente no admitida de inicio: por presentar a Noel]) y 2020 (10.1016/j.compbiomed.2020.103774, Faster R-CNN OPTIMAM → GE e INbreast con ajuste
  fino); Hwang et al. 2023 (10.3389/fradi.2023.1181190, en clasificación añadir película **daña** en digital; [fuente no admitida de inicio: por
  presentar a Noel]), resultado en sentido contrario al nuestro, aunque para otra tarea.

**Cómo se acota la afirmación respecto de Ribli** (frase de NV, sección D3, que se adopta tal cual): *"Entrenar con mamografía digitalizada de
película un detector que se usa en mamografía digital sin datos del destino no es nuevo (Ribli et al. 2018 lo hicieron con DDSM más un conjunto
digital propio, evaluando en INbreast). Nuestra aportación es medir, con una ablación controlada, cuánto mejora la cascada de segmentación de
masas al añadir solo las cajas de una base digital (VinDr-Mammo) a un detector entrenado en película, evaluada sin ajuste fino en bases digitales
externas que no participan en el entrenamiento."*
La «ablación controlada» de esa frase es la comparación pareada con y sin VinDr de la sección 3.3 (60 Faster R-CNN, R1.4, N7); el contraste oficial candidato − campeón no lo es (amenaza 17).

**Falta para una comparación defendible:** INbreast en la prueba (permiso en trámite; la validación `val_ext` ya está en 3.7 [INbreast: permiso en trámite]); texto completo de Yan y YOLO-LOGO (Nguyen ya se leyó); el protocolo de MassSeg; y la columna de prueba:
`[PENDIENTE P5: resultados de la prueba única]`.

---

## 6. Amenazas a la validez

1. **Comparaciones múltiples en TOMPEI `val_ext`.** Las mismas 320 masas, y las 42 de CDD-CESM, sirvieron en muchas comparaciones de diseño. El inventario N3 (`docs/n3_inventario_comparaciones.md`; solo validación) cuenta 235 en la familia principal desde el 12/11 hasta el 18/11: 168 en TOMPEI, 63 en CDD-CESM y 4 en INbreast. De ellas, 190 sirvieron para adoptar o descartar un diseño. Es un límite inferior; la cifra «más de 30» de planes anteriores era un recuento por defecto. **Holm sobre 9 contrastes (sección 3.1) es la familia registrada; N3 es la familia completa de diseño.** Con Holm sobre las 235 sobreviven 66 comparaciones (59 en TOMPEI, 7 en CDD-CESM, 0 en INbreast; 70 con Holm por base) y, con Benjamini-Hochberg al 5 %, 105 (104 por base). Sobreviven el efecto del detector (+0,091 en TOMPEI, Holm 0,0002; +0,035 en CDD-CESM, 0,015) y la mejora total del candidato en TOMPEI (+0,120). En CDD-CESM la mejora total pasa Holm por base (0,024) y BH, pero no Holm global (0,071); en INbreast no pasa Holm. La ganancia de las pseudo-máscaras de SAM (A16, +0,013) pasa BH pero no Holm (0,60), y la del codificador del detector (A13) no sobrevive: esas y el resto de ablaciones y barridos se leen como exploratorias. Los p de las filas con modelos fijos no incluyen la variación de entrenamiento y son optimistas, y las comparaciones comparten masas y pacientes. La estimación de +0,120 sale de la base donde se hicieron 168 decisiones. El efecto del detector lo aguanta mejor: se replicó con detectores nuevos, con otras dos familias y en otra base. El de A16 es el que más puede encogerse en la prueba, y la predicción registrada dice que puede cruzar 0.
2. **CDD-CESM es pequeña y peculiar.** 42 masas (22 pacientes con masa [informe semanal]), mamografía espectral con contraste. Su Dice premia
   contornos redondeados: con la caja anotada, la elipse inscrita da 0,818 en CDD-CESM frente a 0,737 del segmentador del campeón. Sirve para el detector, **no** para comparar contornos (PP §7, enmienda 4).
   **Procedencia de las máscaras (Tabla 8, al final de esta sección; `docs/r2_procedencia.md` §3).** La verdad terreno viene de fuentes de calidad desigual: en CBIS-DDSM la máscara la generó un algoritmo inicializado con el contorno original de DDSM (contra contornos a mano en 118 imágenes, Dice 0,792 ± 0,108); en TOMPEI-CMMD la dibujaron cinco tecnólogos radiológicos con una radióloga o radiólogo que conocía el resultado patológico; en CDD-CESM, un solo lector, y 29 de las 58 regiones de `val_ext` (50 %) son elipses o círculos; en INbreast, un especialista con validación de un segundo.
   Dice con la caja anotada (`exp051_sam_control/sam_control.json`), elipse inscrita (sin mirar la imagen) frente al segmentador del campeón: **CDD-CESM 0,818 frente a 0,737; TOMPEI-CMMD 0,775 frente a 0,780; CBIS 0,857 frente a 0,841**. Por tanto, la elipse supera al segmentador en CDD-CESM (coherente con las elipses y círculos dibujados, sin que se probara la causa) y en CBIS, y en TOMPEI **no** lo supera (queda a 0,005): para TOMPEI "anotaciones groseras" se sostiene solo de forma débil (contornos simples en polígono, de técnicos y con conocimiento del diagnóstico).
   **Límite:** no se midió la variabilidad entre lectores en ninguna base; en CBIS un Dice mayor de 0,79 frente a la máscara mide acuerdo con el algoritmo, no con un contorno humano; y con contornos tan holgados el Dice premia la forma redondeada.
3. **Selección de masas "inequívocas".** En CDD-CESM solo se usan imágenes con hallazgo inequívoco de masa (129 de 310 imágenes con masa)
   [MT §1c]: selección documentada pero discutible, y no existe una cifra con la base completa. Además, 69 de las 121 imágenes de `val_ext` son de pacientes sin masa
   (las 121 son de baja energía; son todas las imágenes "Normal" de baja energía, con criterio determinista, y 44 de las 69 son de 23 pacientes con otra lesión excluida, así que "sin masa" no es "sana": sección 2.1, `docs/r2_procedencia.md` §1; composición y FP/img por tipo de imagen en la sección 3.5: con la regla (b) el candidato da 1,23 FP/img [0,85; 1,66] en pacientes sin masa frente a 0,71 [0,40; 1,13] en pacientes con masa, y el campeón 1,17 [0,83; 1,54] frente a 0,79 [0,54; 1,12]).
4. **Procedencia de las descargas.** CDD-CESM se descargó por Aspera con una clave tomada de un gist comunitario (datos públicos de TCIA); la
   aceptación de esa vía por Pablo y Noel estaba pendiente (informe semanal, decisión 7). Si no se acepta, se rehace por navegador. Las demás,
   según `docs/datasets.md`: CBIS-DDSM, subconjunto de masas por la API pública de NBIA de TCIA, completo desde el 11/10/2026; VinDr-Mammo,
   por AWS S3 desde PhysioNet (11/10/2026); la de TOMPEI-CMMD `[NO ENCONTRADA]`. La copia de Kaggle de
   INbreast no se pudo descargar (404, sin credenciales) en la primera tentativa. La copia usada después para `val_ext` es la de Kaggle `ramanathansp20/inbreast-dataset` (la que cita MassSeg), descargada el 16/11/2026 (fecha inferida de las marcas de archivo, hacia las 17:26-17:27), 8,4 GB en disco, 1.621 archivos (410 DICOM, 343 XML); no traía sumas y se generó un listado `sha256` (`SHA256SUMS.txt`, cuyo propio `sha256` es `9b4cce0aef8ccc7e6d2c67cb9e0d35a3f5b505d176e7d11223f79351eee124e7`). **La versión de Kaggle no consta** (no se conservó el ZIP) y no se comprobó que la copia coincida byte a byte con la de INESC Porto [`docs/datasets.md`, sección INbreast; `docs/r2_procedencia.md` §4]. [INbreast: permiso en trámite]
5. **Tres de los 10 detectores midieron CBIS test antes del bloqueo; el campeón entero también.** `exp017_g2_05`, `exp022_top3_s2` y `exp022_top3_s3`
   tienen métrica de CBIS test en disco, medida en octubre (los dos `exp022` con `skip_test: false`; `exp017_g2_05` por la evaluación de los ganadores de exp017 del 23/10),
   antes del bloqueo; los otros 7 miembros no (auditoría de P8, diario 16/11 y `docs/auditoria_prueba_exp022.md`; el hallazgo inicial hablaba de 2: era 3). El criterio de elección documentado fue de
   **validación** (los miembros de E_V son los cuatro EfficientNet-B5 Mammo-CLIP con VinDr por regla de diseño, no por rendimiento; las búsquedas de conjunto leen solo
   validación) y no hay rastro de que una cifra de prueba se usara para elegirlos; la ausencia de rastro no es prueba. Aun así, la prueba de CBIS ya no es "no vista" para 3 de los
   10 miembros, y el contraste candidato − campeón en CBIS prueba tampoco es ciego por el lado del campeón, que ya tenía su prueba reportada el 26/10. **Control en validación**:
   E_V8 (sin los dos `exp022`) y E_V7 (sin los tres) mueven el Dice de cascada de `c_saml` como mucho 0,003 y 0,006, con IC que incluyen 0 salvo CBIS val en E_V8 (−0,003, IC que roza 0
   por abajo): TOMPEI −0,001 [−0,009; +0,008] (E_V8) y −0,001 [−0,010; +0,008] (E_V7); CDD-CESM −0,000 [−0,009; +0,011] y +0,006 [−0,004; +0,019]; CBIS −0,003 [−0,005; −0,000] y +0,001 [−0,003; +0,007]
   [`exp058_auditoria_exp022/val/auditoria.json` y `auditoria_ev7.json`]. Es una dependencia de ≤ 0,01 de Dice, frente a +0,09 del efecto del detector. Pendiente de Pablo: anotarlo en el protocolo y
   reportar en la prueba E_V8 o E_V7 junto a E_V10 como control exploratorio. Reproducir el campeón entero exige además leer CBIS test; `docs/historico/reproducir_noviembre.md` propone verificarlo por `sha256`.
6. **INbreast, solo validación y muy pequeña.** Es la base que comparten Garrucho, Ribli, Yan, MassSeg y Manolakis. Solo se evaluó su `val_ext` (32 masas, 15 pacientes con masa;
   sección 3.7), con IC anchos y la prueba aún bloqueada. [INbreast: permiso en trámite]. Las cifras de INbreast no se mezclan con las de las otras bases.
7. **Una sola fuente de cajas digitales y una sola base digital grande.** VinDr es la única base con cajas digitales de entrenamiento: todo el
   beneficio en digital depende de ella. TOMPEI solo tiene vista MLO y sus cajas de detector son más pequeñas (cociente de áreas 0,68) [MT §5]. Del equipo de las bases externas, los archivos no traen fabricante; según los artículos y solo a nivel de base, CDD-CESM usó GE Senographe DS y Hologic Selenia Dimensions (otro fabricante que VinDr, que es 75 % Siemens), mientras que CMMD, y por tanto TOMPEI-CMMD, usó GE Senographe DS y Siemens Mammomat Inspiration, sin asignar equipo por imagen: TOMPEI-CMMD es "otra base digital, con otro procesado y profundidad de bits", no "otro fabricante". INbreast comparte fabricante (Siemens) con el 75 % de VinDr. No se estratificó por fabricante (sección 2.1).
8. **Información del destino en el umbral.** La regla (b) fija el umbral con cajas de la validación de la base de destino; la (a) no. Se
   reportan las dos; la ventaja de E_V10 se mantiene con ambas (+0,120 [+0,096; +0,144] con la (a) para `c_sam`).
9. **Los IC no son todos del mismo tipo.** Por paciente con modelos fijos † (Tablas 1, 1c, 2, 5), con semillas ‡ (Tabla 4) o por detector ‖ (Tabla 3, primer
   bloque); el tipo del IC de la fila "Otra familia" de la Tabla 3 no se verificó. Ninguno contempla la variación de volver a elegir los 10 detectores. Con 2 semillas hubo al menos tres conclusiones que no aguantaron con 4 (sección 4).
10. **No se demuestra "sin coste en película".** El sistema completo queda −0,002 [−0,020; +0,016] (el detector solo, −0,005 [−0,023; +0,012]) con 202 masas: no se distingue una pérdida menor de
    0,02; los puntos de los brazos de A16 son ligeramente negativos en CBIS (−0,001 a −0,006), pero sus cinco IC incluyen 0 (Tabla 4), de modo que tampoco hay una pérdida demostrada; el F1 de borde en película es peor (`c_saml` 0,173 y `c_sam` 0,158, frente a 0,193 del campeón).
11. **La pérdida del segmentador nuevo con caja exacta en CBIS depende de la ventana.** Con la caja anotada (ayuda geométrica, no cascada) y la ventana estándar de 3,0 veces el lado `c_saml` da 0,821 frente a 0,841 del segmentador del campeón en CBIS val,
    −0,021 [−0,033; −0,009] sobre las mismas 202 masas, mientras que en TOMPEI gana (0,811 frente a 0,780); con 2,5 y 3,6 veces el signo en CBIS se invierte (+0,021 y +0,033; Tabla 1d). La ventaja del campeón es propia de su ventana, no una superioridad general en película. En cascada CBIS la pérdida no es demostrable; el candidato se eligió por lo que gana en digital.
12. **Dos métricas de cascada.** "Mejor detección" mira la anotación; la principal es "mayor puntuación". Las cifras de "mejor detección" solo se
    usan como cota. Además "centro dentro de la caja" es un criterio laxo: con IoU ≥ 0,5 las sensibilidades bajan mucho (Tabla 2).
13. **A15 usa máscaras de `val_ext`** (validación cruzada, solo diagnóstico, ningún modelo entra al sistema). Se rotula así.
14. **Validación reutilizada.** Muchas decisiones sobre las mismas imágenes; la validación cruzada anidada cubre Platt y umbral, no la
    selección de miembros [MT §5]. Para la regla (b), una validación cruzada anidada del umbral (5 pliegues por paciente × 20 repeticiones, solo validación) dio un optimismo del Dice de 0,002 como máximo y no cambió el signo de ninguna diferencia pareada (candidato − campeón, (b)−(b), umbral fuera de pliegue: +0,121 en TOMPEI, +0,058 en CDD-CESM, +0,035 en INbreast), aunque los FP/img del pliegue reservado variaron entre 0,15 y 2,36 (`docs/n5_cv_regla_b.md`; Métodos 7.1).
15. **El análisis por tamaño es posterior** a los resultados globales y no se corrige por comparaciones múltiples; la densidad, la malignidad y el margen se analizaron solo de forma descriptiva y exploratoria (sección 3.5), sin corrección por comparaciones múltiples.
16. **El candidato oficial cambió de maestro tras ver validación de ambos** (`c_sam` → `c_saml`); la diferencia es ≤ 0,010 en las tres bases.
17. **La comparación campeón/candidato no es "solo película frente a película + VinDr".** Dos de los 12 miembros del campeón (`exp017_g2_05` y `exp022_top3_s2`, ambos con `vindr` = 1 y razón 1,0) ya se entrenaron con cajas de VinDr; el campeón es una mezcla (10 miembros solo con CBIS, 2 con VinDr) y no una línea base limpia sin VinDr. Por tanto "candidato − campeón" mide a la vez más cajas de VinDr (10 de 10 frente a 2 de 12), otra composición (10 Faster R-CNN homogéneos frente a 8 Faster R-CNN y 4 Ultralytics) y otro segmentador, y no atribuye nada a VinDr por sí solo; el +0,091 es el efecto del detector, no el de VinDr. El control a igual método de fusión es N7 (E_V10 − 30 conjuntos de 10 Faster R-CNN sin VinDr: TOMPEI +0,148, CDD-CESM +0,047, CBIS +0,006; sección 3.3) y el campeón queda 0,058 por encima de esos conjuntos en TOMPEI, así que (i) y el efecto de VinDr no coinciden. H4 no se apoya en esa comparación sino en la comparación pareada de `exp041` (60 Faster R-CNN con y sin VinDr, sección 3.3), que no cambia [`outputs/conjunto_heterogeneo/summary.json`, clave `members`; `exp041_factores_digital/tabla.csv`, columnas `vindr` y `vindr_ratio`; YAML y `search.py:38, 56, 90-92`].
18. **El codificador no es libre de mamografía previa.** Los detectores se ajustaron solo con película (CBIS-DDSM; más VinDr en el candidato y en 2 miembros del campeón), pero el codificador EfficientNet-B5 de los Faster R-CNN viene de Mammo-CLIP, preentrenado con mamografías e informes de UPMC (base interna; modalidad no indicada). Según el repositorio oficial el punto de control usado (B5, época 7) no incluyó CBIS-DDSM, VinDr ni ninguna base de evaluación nombrada; es una inferencia, no una cita del artículo (`docs/mammoclip_preentreno.md`). Lo comparten el campeón y E_V10, así que no explica la diferencia entre ellos, pero impide decir que el efecto de VinDr parte de "cero mamografía digital" en el codificador.
19. **El Dice de cascada se mide en un cuadro recortado.** El Dice oficial se calcula en el cuadro de 512 px (2 veces el lado de la caja detectada) con la máscara anotada recortada a ese cuadro; si la caja es menor que la masa, el recorte favorece el Dice. N6 (solo validación; `docs/n6_recorte_gt.md`, `exp069_n6_recorte_gt/n6.json`) lo mide con la máscara completa de la masa, sin recortar: CBIS casi no cambia (+0,002 el campeón y el candidato); TOMPEI −0,023 [−0,032; −0,013] el campeón y −0,007 el candidato (20 % y 9 % de las masas halladas con más del 5 % de su máscara fuera del cuadro); CDD-CESM −0,090 el campeón y −0,076 el candidato (alrededor de un tercio de las halladas); INbreast −0,000 y +0,001 [INbreast: permiso en trámite]. Candidato − campeón, con la regla registrada de cada sistema ((b)−(a); el campeón de TOMPEI es el de la regla (a)), oficial → sin recortar: CBIS −0,002 → −0,003; TOMPEI +0,089 [+0,065; +0,113] → +0,105 [+0,079; +0,130]; CDD-CESM +0,059 → +0,073; INbreast +0,035 → +0,037. Con igual regla, (b)−(b), TOMPEI pasa de +0,120 a +0,133 (Tabla 1e). El recorte no infla la mejora del candidato (la reduce), pero sí infla el nivel absoluto del Dice en las bases digitales, mucho en CDD-CESM. Las cifras de las tablas siguen siendo las recortadas; compararlas con trabajos que midan en la imagen entera exige este ajuste (`docs/comparacion_literatura.md`). Límites: pegado en resolución original con ruido de ±0,002 por masa, solo la detección de mayor puntuación de masas halladas y 42 masas en CDD-CESM.
20. **Las falsas alarmas no bajan el Dice de cascada.** El Dice principal no incluye las máscaras de las falsas alarmas (sección 4.2 de métodos). N8 (solo validación; `docs/n8_dice_imagen.md`, `exp071_n8_dice_imagen/n8.json`) calcula un Dice por imagen con la unión de todas las detecciones que pasan el umbral frente a la unión anotada, y 0 si no hay detección: a 1 FP/img baja el nivel absoluto en CBIS (candidato 0,688 → 0,546; campeón 0,690 → 0,520), TOMPEI e INbreast y no en CDD-CESM, y entre el 50 % y el 83 % de las imágenes sin masa llevan alguna detección. Candidato − campeón se mantiene; con la regla registrada de cada sistema ((b)−(a)) y el Dice por imagen con todas las detecciones: CBIS +0,026 [+0,000; +0,051], TOMPEI +0,076 [+0,051; +0,100], CDD-CESM +0,087 [+0,047; +0,132], INbreast +0,081 [+0,043; +0,124] [INbreast: permiso en trámite]; con igual regla, (b)−(b): CBIS +0,026, TOMPEI +0,094 [+0,067; +0,123], CDD-CESM +0,066 [+0,023; +0,113], INbreast +0,106 [+0,058; +0,157], con lo que cambia el orden entre bases (Tabla 1e). La excepción es intermedio − campeón en INbreast: −0,035 [−0,060; −0,009] con todas las detecciones frente a +0,015 oficial (32 imágenes con masa). Es una métrica secundaria sin registrar, a decidir por Pablo (métodos 4.2); no cambia las cifras de las tablas.

**Tabla 8. Procedencia de las máscaras de evaluación** [`docs/r2_procedencia.md` §3]. Todas se rasterizan en nuestro código a la resolución original y se reducen a 1.536 px de lado largo (interpolación de área, umbral 0,5). Ningún Dice por lector: no se midió el acuerdo entre lectores en ninguna base.

| Base | Quién anotó | Tipo de anotación | Límites conocidos |
|---|---|---|---|
| CBIS-DDSM (Lee et al., 10.1038/sdata.2017.177) | Contornos originales de DDSM como inicialización; máscara final **generada por un algoritmo** (level set); una mamógrafa entrenada revisó los casos dudosos y se quitaron 339 imágenes de masa no visible | Máscara binaria algorítmica por masa | **No es dibujada a mano.** Frente a contornos a mano de un radiólogo experimentado en 118 imágenes: Dice 0,792 ± 0,108 (contornos originales de DDSM: 0,398 ± 0,195). Un Dice nuestro > 0,79 mide acuerdo con el algoritmo |
| TOMPEI-CMMD (Kashiwada et al., TCIA, 10.7937/WEZW-BH22) | Una radióloga o radiólogo con 20 años de experiencia dirigió; dibujaron cinco tecnólogos radiológicos; lectura con conocimiento del resultado patológico | Polígonos por hallazgo; solo vista MLO | Sin acuerdo entre lectores medido. Elipse inscrita 0,775 frente a 0,780 del segmentador del campeón (`val_ext`). 88 % de las masas con atributos son malignas |
| CDD-CESM (Khaled et al., 10.1038/s41597-022-01238-0) | Una radióloga o radiólogo del equipo dibujó a mano las segmentaciones | Regiones de la herramienta VIA (polígono, elipse, círculo), sin tipo de hallazgo | Un solo lector. En las 129 imágenes de masa usadas, 99 de 258 regiones (38 %) son elipses o círculos; en `val_ext`, 29 de 58 (50 %). Elipse inscrita 0,818 frente a 0,737 del campeón; no se probó la causa. JPG de 8 bits, ~30 % recortadas a mano (artículo) |
| INbreast (Moreira et al., 10.1016/j.acra.2011.09.014) [INbreast: permiso en trámite] | Un especialista anotó y un segundo especialista validó (2010); desacuerdos discutidos hasta el consenso | Contornos detallados en OsiriX; la elipse de espículas no entra en la máscara | El artículo cuenta 116 masas en 107 imágenes; nuestra caché, 115 masas tras la unión de componentes. 108 identificadores de paciente en los nombres de archivo frente a 115 casos del artículo (no resuelto) |
| VinDr-Mammo (Nguyen et al., 10.1038/s41597-023-02100-7) | Tres radiólogos con más de diez años de experiencia; dos por examen y un tercero para los desacuerdos | **Solo cajas** | No hay máscara de verdad terreno; las pseudo-máscaras de SAM se usan solo para entrenar, no para evaluar |

---

## 7. Qué no se afirma

- **No se afirma que sea un método nuevo.** El conjunto CNN + transformer con WBF ya existía (Betancourt Tarifa et al. 2023,
  10.1007/s12652-023-04517-9). Entrenar en película y usar en digital tiene antecedentes de al menos 18 años (Kallenberg 2008; Ribli 2018;
  Agarwal 2019, 2020; Garrucho 2022). Nguyen 2026 estudia el mismo par de bases con adaptación no supervisada, no con cajas digitales. Las pseudo-máscaras de SAM a partir de cajas son una técnica conocida (Zhao et al., ISBI 2024,
  10.1109/isbi56570.2024.10635682; Gaillochet et al., IEEE Trans. Biomed. Eng. 2026, 10.1109/tbme.2025.3582749). Lo que aporta esta tesis es
  **evidencia**: réplicas, controles de estilo y de contorno y negativos reportados, de qué se gana en la cascada al
  añadir cajas de una base digital. La ablación controlada es la comparación pareada de detectores con y sin VinDr (sección 3.3: 60 Faster R-CNN, R1.4 y N7); la comparación oficial candidato − campeón no lo es (amenaza 17). No se usa la palabra "novedoso" ni "inédito" (REGLAS.md, regla 12; la búsqueda documentada está en NV y no
  es una revisión sistemática: una ausencia en ella no prueba ausencia en la literatura).
- **No se afirma "mejor que el estado del arte"** ni que las cifras propias superen a MassSeg, Manolakis o Yan (sección 5).
- **No se afirma ningún resultado de prueba** hasta P5, ni "aporte verificado". Las cifras de INbreast `val_ext` son de validación y de 32 masas.
- **No se afirma que el efecto del detector sea propiedad general**: se midió con VinDr como única fuente digital, en MLO para TOMPEI, en tres
  familias de detectores y con una cascada concreta.
- **No se afirma que A16 sea propiedad general ni que mejore en película**: solo con el U-Net EfficientNet-B5 de alta resolución, con un
  maestro bueno, con efecto pequeño que con SAM ViT-L (el maestro citable) y 6 semillas no se distingue de 0 en cascada (+0,009 [−0,001; +0,019]).
- **No se afirma que el segmentador nuevo sea mejor en película, ni peor.** Con caja anotada solo es peor en CBIS con la ventana estándar de 3,0 veces (−0,021 [−0,033; −0,009]); con 2,5 y 3,6 veces es mejor (Tabla 1d); su F1 de borde en película es menor; en cascada CBIS solo se
  afirma que no se demuestra pérdida.
- **No se afirma una relación entre la calidad del maestro y la del alumno**, ni que el mecanismo (estadísticas de activación, curva tonal,
  contorno) esté probado: es lectura apoyada en controles.
- **No se afirma ausencia de pérdida en película**, solo que no se demuestra una pérdida mayor de ~0,02.
- **No se afirma que la prueba de CBIS sea "ciega" para todos los miembros**: tres de los 10 detectores de E_V10 y el campeón entero tenían métrica de CBIS test antes del bloqueo (sección 6, amenaza 5).
- **No se hace afirmación clínica**, ni sobre descripción o clasificación de masas (fuera de alcance; REGLAS.md).

---

## 8. Resultados de la prueba única

`[PENDIENTE P5: resultados de la prueba única]`

Esta sección se llenará, sin tocar el sistema, tras la ejecución única de `scripts/prueba_unica.sh test` (la crea Pablo con
`estado/PRUEBA_DESBLOQUEADA`). Para cada cifra de las Tablas 1, 2 y 5 habrá una columna de prueba con la misma definición, más el contraste de
descomposición (i) y (ii). Predicciones registradas **antes** de abrir (PP §4 y §8; formuladas para `c_sam`). Procedencia en git, para que se pueda comprobar qué se escribió y cuándo (no hay sello externo más allá de las fechas
de commit): predicciones de la sección 4 del protocolo, `9e12bbf` (14/11 15:52, borrador) y `66da801` (14/11 17:02, candidato `c_sam`); enmienda 3, con (i) y (ii) en 7.3, `fc1923a` (15/11 06:19);
sección 8, con la tabla de la enmienda 2, `08c4cc6` (15/11 08:33); reescritura con `c_saml`, `fdd23a3` (16/11 08:34), **con la validación a la vista**, y `90ed1fb` (16/11 09:50, referencias).
Hay dos intervalos para (i) en el protocolo: +0,03 a +0,08 (7.3, `fc1923a`) y +0,05 a +0,10 (sección 8, `08c4cc6`, y este capítulo); queda por unificar en el protocolo (`docs/sesion_apertura_prueba.md` §5, puntos 1-2), y este capítulo usa el segundo.

- CBIS prueba: candidato − campeón entre −0,02 y +0,01; se confirma si el IC incluye 0 o es positivo.
- TOMPEI `test_ext`: candidato − campeón (regla (b)) entre +0,07 y +0,13, IC por encima de 0; (i) detector entre +0,05 y +0,10, IC por encima
  de 0; (ii) segmentador entre 0 y +0,035, **puede cruzar 0**.
- CDD-CESM `test_ext`: candidato − campeón entre +0,02 y +0,09, IC por encima de 0.
- Refutación: IC que cruza 0 en TOMPEI `test_ext`, o pérdida en CBIS prueba con IC por debajo de −0,02. Se reporta igual.

Las predicciones de la sección 4 del protocolo se reescribieron para `c_saml`, el candidato oficial, el 16/11 (`fdd23a3`); los intervalos de predicción no cambian respecto a los del 14/11
y las cifras de `c_saml` caen dentro de ellos. Las de las enmiendas 2 y 3 (secciones 7 y 8 del protocolo) siguen con cifras de `c_sam`: `[PENDIENTE: decidir con Pablo si cuentan como registradas y marcarlas; `docs/sesion_apertura_prueba.md` §4.2]`.

---

## Cifras marcadas y pendientes de este borrador

1. (Resuelto en R1) Diferencia `c_saml` − campeón con IC en la regla (a) en TOMPEI y CDD-CESM: sección 3.1, `docs/r1_contrastes.md`.
2. (Resuelto con N3) Recuento de las comparaciones hechas en `val_ext`: 235 en la familia principal (168 TOMPEI, 63 CDD-CESM, 4 INbreast), límite inferior; amenaza 1 y sección 3.1.
3. Procedencia de TOMPEI-CMMD (sitio, versión, fecha de descarga) para la amenaza 4; las de CBIS-DDSM y VinDr están en `docs/datasets.md`.
4. Recongelado con `c_saml` (D1) confirmado (ver 2.6); decisión de Pablo sobre las predicciones de las enmiendas 2 y 3.
5. (Resuelto en R1, descriptivo) Densidad mamaria, malignidad y margen: sección 3.5; las 25 masas sin atributos están documentadas.
6. Cifras de A14 y T4 copiadas sin releer su archivo.
9. Texto completo de Yan 2021 y YOLO-LOGO 2022 (Nguyen 2026 ya leído el 18/11); protocolo de MassSeg; INbreast en la prueba (la procedencia de su copia ya consta en la amenaza 4).
11. Marcadores abiertos tras la pasada R2 (18/11): ya no queda ningún marcador de la serie R1. Siguen abiertos solo (a) los `[PENDIENTE P5: resultados de la prueba única]` (cabecera, sección 5 y sección 8); (b) el de la sección 8 sobre las enmiendas 2 y 3 del protocolo (decisión de Pablo); y (c) `[DECISIÓN DE PABLO: aceptar como excepción declarada a la regla 2, rehacer exp056 con val_ext o excluirlo]` (sección 2.6).
    Cerrados con cifras o con fuente en R1, R2 y N3: contraste en regla (a), permutación y Holm, recuento de comparaciones en `val_ext` (N3), composición y FP/img por tipo de imagen, fabricante (corrección verificada del 18/11), línea base sin VinDr, densidad, malignidad y margen; Dice de cascada con acierto por IoU (Tabla 1c), IC en todas las celdas de la Tabla 2 y símbolos del tipo de IC (sección 2.5), selección de las imágenes sin masa de CDD-CESM, procedencia de las máscaras (Tabla 8) y procedencia de la copia de INbreast.
    Sin resolver aunque no llevan marcador: versión de Kaggle de la copia de INbreast; procedencia de TOMPEI-CMMD (punto 3); tipo del IC de la fila "Otra familia" de la Tabla 3; código de `exp056` fuera de git.
10. Resultados de la prueba única (P5).

---

## Correcciones aplicadas (revisión crítica, `docs/revision_capitulo.md`, 17/11/2026)

S4-n = frase n de la sección 4 de la revisión; M-n = objeción menor n de su sección 3. Ninguna cifra nueva de prueba; las cifras añadidas ya estaban en `docs/resultados_tesis.md`, en la revisión o en el protocolo.

| Nº | Sección | Antes → después |
|---|---|---|
| 1 (S4-1) | 1, afirmación (1) | "en mamografía digital externa, sin ajuste fino: solo por cambiar el detector" → "en dos bases digitales externas de validación (TOMPEI-CMMD, MLO; CDD-CESM, baja energía), con umbral por base de su validación (regla (b)), cambiando solo el detector; se confirmará o no en la prueba" |
| 2 (S4-2) | 1, precisiones | "replicado con modelos nuevos, otras dos familias y una segunda base" → "sobre las mismas 320 masas de validación (replica el entrenamiento, no la muestra); en CDD-CESM con efecto menor" |
| 3 (S4-3) | 2.1 | "Ninguna base externa interviene en el entrenamiento. Particiones por paciente, sin fugas" → "Ninguna imagen de las bases de evaluación interviene; VinDr aporta cajas; no se comprobó solapamiento entre bases" |
| 4 (S4-4) | 2.3 | "Dice de cascada con la detección de mayor puntuación (la que entregaría un sistema desplegado)" → "…entre las que aciertan por centro (condiciona al acierto; no es Dice por imagen ni incluye máscaras de falsas alarmas)" |
| 5 (S4-5) | 3.3, lectura 3 | "Lo que protege es el aspecto digital de las cajas, no tener más lesiones" → "algo más de un tercio de +0,191; compatible con que parte dependa de la apariencia digital, sin descartar la cantidad de datos; IC ajustado [0,000; +0,121]" |
| 6 (S4-6) | 3.3, P4 | "responde a «¿es desplegable?»… sino de que hayan visto cajas digitales" → "No se evaluó despliegue; solo cuántos miembros hacen falta para el Dice de validación" |
| 7 (S4-7) | 3.4 | "Lo que enseña es el contorno… es el contorno que dibuja el maestro" → "Una máscara mala daña; con SAM ViT-L +0,009 [−0,001; +0,019] en cascada; no se puede atribuir la ganancia al contorno; el contraste con la elipse infla el aporte" |
| 8 (S4-8) | 3.1, lecturas | "Con el maestro citable el aporte no cambia" → "Con SAM ViT-L las diferencias frente a SAM 2.1 son ≤ 0,003 en las dos bases grandes y −0,010 en CDD-CESM, dentro del ruido" |
| 9 (S4-9) | 4, "Qué enseñan" | "el segmentador ya estaba cerca de su techo" → "casi todo lo que se probó mueve la cascada menos de 0,01; con A15 la caja anotada sube +0,041, no es un techo" |
| 10 (S4-10) | 3.6 | "cercano al techo con máscaras digitales reales… lo que falta está sobre todo en el detector" → "cercano al obtenido con 256 máscaras digitales reales con caja anotada (0,82); lo que falta en cascada son sobre todo masas no halladas, segmentador no demostrado en su límite" |
| 11 (S4-11) | 3.2 | hipótesis de cajas que ajustan mejor → se mantiene como hipótesis y se añade que en CDD-CESM el Dice premia contornos redondos (parte puede ser geometría de caja) |
| 12 (S4-12) | 1, pregunta | "otros centros sin reentrenarla" → se añade umbral de validación del destino (b) o trasladado de CBIS (a), y "otros centros" = dos centros (uno por base) con VinDr como fuente |
| 13 (M-1) | 2.1 | "320 masas, 300 pacientes, 614 imágenes" / "42 masas, 121 imágenes" → pacientes con masa y con imagen (300 / 409, 109 sin masa; 22 / 59, 37 sin masa) |
| 14 (M-5) | 2.3, 3.1 | Dice de cascada sin definición exacta → párrafo: por masa, ventana de 3 veces la caja, sin penalizar falsas alarmas, centro laxo (0,906 → 0,756 con IoU ≥ 0,5 a 1 FP/img); el marcador de Dice con IoU ≥ 0,1 / 0,5 se cierra (R2, 18/11) con la definición (misma detección, castigo si IoU < *t*, regla (b), IC por paciente) y la Tabla 1c (p. ej. TOMPEI con IoU ≥ 0,5: campeón 0,423 [0,377; 0,469], candidato 0,587 [0,541; 0,632], diferencia +0,164 [+0,124; +0,204]); INbreast con IoU ≥ 0,5 no concluyente [INbreast: permiso en trámite] |
| 15 (M-7) | 8 | "predicciones registradas" sin origen → hashes `9e12bbf`, `66da801`, `fc1923a`, `08c4cc6`, `fdd23a3`, `90ed1fb`; aviso de dos intervalos para (i) (+0,03 a +0,08 y +0,05 a +0,10); el marcador de registrar `c_saml` se sustituye por lo hecho el 16/11 |
| 16 (M-8) | 2.2 | la elección de `c_saml` solo aparecía en la amenaza 11 → viñeta "Decisión de diseño de `c_saml`" (−0,021 en película, +0,030 en digital con caja exacta) |
| 17 (M-9) | 3.6, Tabla 6 (T1, X3) | "techo" → "no mejora con esta búsqueda" / "promediar 5 segmentadores no mejora" |
| 18 (M-2) | 2.1, amenaza 3 | sin explicación de 69 de 121 imágenes sin masa → selección determinista (todas las imágenes "Normal" de baja energía; semilla 20261113 solo reparte pacientes); 44 de las 69 son de 23 pacientes con otra lesión excluida: "sin masa" no es "sana" (R2, `docs/r2_procedencia.md` §1) |
| 19 (M-3) | 2.6 | sin mención de `exp056` y `test_ext` → hechos de `docs/r2_procedencia.md` §2 (imágenes, máscaras y atributos de `test_ext` para entrenar cabezas lineales; ningún detector, segmentador ni métrica sobre `test_ext`) y `[DECISIÓN DE PABLO: aceptar como excepción declarada a la regla 2, rehacer exp056 con val_ext o excluirlo]` |
| 20 (M-4) | 6, amenaza 2, Tabla 8 | sin nota sobre la verdad terreno → tabla de procedencia de las máscaras y nota de límite; **corrección de un error**: el 0,818 de la elipse inscrita es de CDD-CESM (0,818 frente a 0,737 del campeón), no de TOMPEI-CMMD (0,775 frente a 0,780: no supera al segmentador); CBIS 0,857 frente a 0,841 (R2, `exp051_sam_control/sam_control.json`) |
| 21 (M-6) | 2.5, 3.2, Tabla 3 | Tabla 2 sin IC en todas las celdas y tres tipos de IC sin rotular → Tabla 2 con IC † por paciente en las 8 columnas (mAP50-95 sin IC: no se calculó); rotulado †, ‡, § (y ‖ para el bootstrap sobre detectores) en 2.5 y nota de tipos en el título de la Tabla 3; el tipo del IC de la fila "Otra familia" no se verificó (R2) |
| 22 (M-10) | 3.5 | "Densidad mamaria: no analizada" → se indica que los datos existen (295 de 320) y queda marcada la tabla descriptiva (cerrada en la fila 29) |
| 23 | 2.1, 3.7, 5, 6, 7 | "INbreast no se evalúa / ninguna cifra entra" → subsección 3.7 con la réplica en `val_ext` (32 masas, 15 pacientes con masa, IC anchos) [INbreast: permiso en trámite]; textos vecinos actualizados |
| 24 (R1) | 3.1 | `[NO ENCONTRADA]` y marcador de la diferencia `c_saml` − campeón con la regla (a) → +0,117 [+0,093; +0,141] en TOMPEI y +0,059 [+0,029; +0,095] en CDD-CESM (`docs/r1_contrastes.md`) |
| 25 (R1) | 3.1 | nuevo bullet con permutación por paciente y Holm; dato incómodo en CBIS: el campeón gana en 56 pacientes y el candidato en 44 (4 empates), media por paciente −0,008 [−0,031; +0,011] |
| 26 (R1) | 2.1, 3.5, 6 (amenaza 3) | marcador de selección/baja energía de CDD-CESM → las 121 imágenes son de baja energía; composición por tipo de imagen y FP/img (1,23 frente a 0,71 en CDD-CESM, candidato, regla (b)); la selección de imágenes de pacientes sin masa se cierra en R2 (fila 18) |
| 27 (R1, R2) | 2.1, 3.7, 6 (amenaza 7) | fabricante: TOMPEI-CMMD y CDD-CESM = "otra base digital, con otro procesado y profundidad de bits" (no "otro fabricante"); INbreast comparte fabricante (Siemens) con el 75 % de VinDr; sin estratificación por fabricante. Corrección del 18/11 con fuentes publicadas: CDD-CESM, GE Senographe DS y Hologic Selenia Dimensions (Khaled 2022); CMMD y TOMPEI-CMMD, GE Senographe DS y Siemens Mammomat Inspiration (Cui 2023; TCIA dice solo GE); ninguno por imagen; "otro fabricante que VinDr" vale solo para CDD-CESM y a nivel de base |
| 28 (R1) | 3.3 | nueva lectura 6: línea base pareada sin VinDr (30 conjuntos de 13 detectores) a nivel de detección, con sus limitaciones (sin Dice de cascada; 13 detectores compartidos; receta distinta; CPU fp32) |
| 29 (R1) | 3.5, 6 (amenaza 15), pendientes 1, 5, 11 | "Densidad mamaria: no analizada" → tabla descriptiva por densidad, malignidad y margen (295 de 320 masas; 25 sin atributos documentadas; exploratorio) |
| 30 (R2) | 3.1 (viñeta de la elipse) | elipse inscrita en CBIS 0,858 → 0,857, según `exp051_sam_control/sam_control.json` (`oraculo`, `elipse.dice` = 0,8575); se añade que en TOMPEI no supera al segmentador del campeón (0,775 frente a 0,780) |
| 31 (R2) | 3.7, 6 (amenaza 4) | marcador de procedencia de la copia de INbreast → Kaggle `ramanathansp20/inbreast-dataset`, descargada el 16/11/2026, 8,4 GB, `SHA256SUMS.txt`; la versión de Kaggle no consta [INbreast: permiso en trámite] |
| 32 (R2) | 5, 7, pendiente 9 | Nguyen 2026 pasa de "solo resumen" a texto completo: antecedente más cercano por el par de bases, **no** antecedente directo de H4 (adaptación no supervisada, sin mezcla de película con cajas digitales); Yan 2021 y YOLO-LOGO siguen en solo resumen |
| 33 (R2) | 2.6 | marcador D1 → `congelado.json` ya lista los cuatro `c_saml/saml_s*` (comprobado por lectura; no se recalcularon las huellas) |
