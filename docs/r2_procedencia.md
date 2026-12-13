# R2b: procedencia de datos (cuatro marcadores `[PENDIENTE R1]` del capítulo de resultados)

Fecha: 18/11/2026. Solo documentación: no se calculó ninguna métrica y no se abrió ninguna imagen de `test`, `test_ext` ni VinDr `test`. Los recuentos
salen de los índices y manifiestos en `/home/pdjarrin/Datasets/derived/` y de las hojas de anotación, filtrados a `val_ext` salvo cuando se dice que son
de toda la base (recuentos de selección, no resultados). No se editó `docs/capitulo_resultados.md` ni ningún archivo de `estado/congelado.json`.

Convención de fuentes: `archivo:línea` es del repositorio (`TESIS/AUTONOMO/repo`) salvo que lleve ruta absoluta; DOI de revista verificado en Crossref el
18/11/2026 (`https://api.crossref.org/works/<DOI>`: título, revista, volumen y año coinciden); DOI de conjuntos de TCIA verificados en DataCite
(`https://api.datacite.org/dois/<DOI>`), porque Crossref no los registra.

---

## 1. Cómo se escogieron las imágenes de pacientes sin masa de CDD-CESM

**Conclusión.** No hay muestreo: son **todas** las imágenes de baja energía con seguimiento "Normal", sin región dibujada y fuera de las hojas de otros
hallazgos. No hay criterio aleatorio ni semilla en la selección de imágenes; la única semilla (`20261113`) reparte pacientes entre `val_ext` y `test_ext`.

**Regla exacta** (`src/massfeat/autonomo/externas/cdd_cesm.py`):
- Solo imágenes de tipo `DM` (baja energía) de la hoja `all` de `Radiology-manual-annotations.xlsx` (`cdd_cesm.py:100-110`; 1.003 de las 2.006 imágenes, la otra mitad
  es CESM sustraída). Fuente de la hoja: `/home/pdjarrin/Datasets/CDD-CESM/Radiology-manual-annotations.xlsx`; artículo: 1.003 de baja energía y 1.003 sustraídas (Khaled et al.,
  *Sci. Data* 9:122, 2022, DOI 10.1038/s41597-022-01238-0, verificado en Crossref; texto en nature.com/articles/s41597-022-01238-0, sección *Data*).
- **normal**: `Pathology Classification/ Follow up == "Normal"`, no figura en las hojas `distortion`, `postoperative`, `postneoajuvant chemotherapy`, `asymmetry`, `calcifications`
  y no tiene regiones en el CSV de segmentaciones (`cdd_cesm.py:81-97`, listas en `:42`).
- **masa**: figura en `mass_description`, en ninguna otra hoja, con un solo hallazgo (sin `$`), no es ganglio intramamario (IMLN) y todas sus regiones son
  polígono, elipse o círculo (`cdd_cesm.py:81-97`).
- Todo lo demás se excluye y se cuenta (`excl_*`). Las particiones se calculan sobre **todos** los pacientes, también los de imágenes excluidas (`cdd_cesm.py:160-162`);
  por eso la selección de imágenes no altera quién cae en `val_ext`.
- La partición 30/70 por paciente la hace `tompei_cmmd.particionar` (`tompei_cmmd.py:282-306`): estratificada por "paciente con alguna imagen `masa`", permutación con
  `np.random.default_rng(20261113)`, hasta llegar al 30 % de pacientes de cada estrato en `val_ext`.

**Cifras de toda la base** (`/home/pdjarrin/Datasets/derived/cdd_cesm_1536/preparar.json` y `manifiesto.csv`; 1.003 imágenes, 326 pacientes):
`normal` 323, `masa` 129, `excl_otros` 370, `excl_masa_con_otros_hallazgos` 153, `excl_ganglio_intramamario` 22, `excl_masa_varios_hallazgos` 5, `excl_forma_no_admitida` 1.
La hoja trae 341 imágenes DM con la etiqueta "Normal": 323 se usan y **18** se excluyen por figurar también en otra hoja de hallazgos (6 de ellas en `val_ext`).

**Cifras de `val_ext`** (98 pacientes; 288 imágenes DM; 121 usadas de 59 pacientes):

| Tipo de imagen usada | Imágenes | Pacientes | Notas |
|---|---|---|---|
| `masa` | 35 (18 CC, 17 MLO) | 22 | 42 masas tras separar componentes conexas |
| `normal`, de pacientes con alguna imagen `masa` | 17 | los mismos 22 | mama contralateral u otra vista sin hallazgo |
| `normal`, de pacientes sin imagen `masa` | **69** | **37** | de ellos, **23 pacientes (44 de las 69 imágenes) tienen otra imagen excluida** (calcificaciones, distorsión, masa con otros hallazgos, etc.); 14 pacientes (25 imágenes) solo tienen imágenes normales |
| Total usadas | 121 | 59 | 117 de máquina 1 y 4 de máquina 2 (columna `Machine` de la hoja) |
| Excluidas | 167 | | `excl_otros` 101, `excl_masa_con_otros_hallazgos` 52, `excl_ganglio_intramamario` 12, `excl_masa_varios_hallazgos` 2; 39 pacientes de `val_ext` no aportan ninguna imagen |

**Límite que conviene decir.** "Paciente sin masa" significa "sin imagen de masa inequívoca", no "paciente sano": 23 de los 37 tienen una lesión en otra imagen que
se excluyó. Las 69 imágenes son mamas o vistas sin hallazgo anotado, y así son los "negativos" de FP/img. Tampoco hay lectura independiente de esas mamas: "Normal" es la
etiqueta de la hoja (informe + seguimiento, según el artículo).

**Frase propuesta (líneas ~57 y ~586).** "Las imágenes sin masa de CDD-CESM no son una muestra: son todas las imágenes de baja energía con seguimiento 'Normal', sin región dibujada y fuera
de las hojas de otros hallazgos (323 en la base, 86 en `val_ext`); 69 de ellas (37 pacientes) pertenecen a pacientes sin ninguna masa inequívoca, y 44 de esas 69 son de 23 pacientes que
tienen otra lesión (calcificación, distorsión o masa excluida) en otra imagen. El criterio es determinista; la única semilla (20261113) reparte pacientes entre validación y prueba
[`cdd_cesm.py`]."

---

## 2. `exp056` y `test_ext`

**Qué hizo `exp056`** (carpeta `/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments/exp056_descripcion_tompei/`, `ESTADO` = `TERMINADO_OK 2026-11-15T19:41:34`;
código en `/home/pdjarrin/ProyectoIntegrador/TESIS/DESCRIPCION_TOMPEI/desc_tompei.py` y `lanzar.sh`, **fuera de cualquier repositorio git**: no hay `git log` posible; marcas de archivo
15/11 19:28-19:30).
- Objetivo (cabecera de `desc_tompei.py:1-17`): repetir el experimento de descripción de CBIS (exp019) con las etiquetas de TOMPEI: DINOv2 ViT-B/14 **congelado**, promedio de tokens
  dentro de la máscara anotada, una cabeza lineal por atributo (forma, margen, malignidad). Pregunta de Pablo del 15/11. "Decisión de Pablo; no es parte del sistema candidato" (cabecera, líneas 12-13).
- Partición propia (`desc_tompei.py:tabla_tompei`, líneas 48-86): **prueba de descripción = `val_ext`** (295 filas, 292 pacientes); **entrenamiento y validación de las cabezas = `test_ext`**, 80/20 por grupo
  de paciente con semilla `20261115`: 541 filas (537 pacientes) y 134 filas (134 pacientes). Total 675 filas de `test_ext` (recuento propio sobre `tabla_tompei.csv`: solo conteo de filas y pacientes por `role` y `parte`,
  sin leer atributos). Solo entran mamas con exactamente una masa y forma anotada.

**Qué datos de `test_ext` tocó:**
- **Sí**: imagen DICOM (ventana de 3 veces la caja anotada, `preparar`, `desc_tompei.py:122-139`), máscara anotada, caja anotada, y atributos clínicos de la hoja (forma, margen, malignidad, densidad de masa y de mama) para
  calcular embeddings de DINOv2 y **entrenar y elegir época/temperatura de cabezas lineales** (`entrenar`, `cabezas`).
- **No**: ningún detector ni segmentador se ejecutó sobre `test_ext`. El paso `cascada` (`desc_tompei.py:171`) llama a `E.cargar_filas()`, que solo devuelve `val_ext` y falla con `ErrorPruebaExterna` si hay otro rol
  (`externas/evaluar_campeon.py:60-88`); el umbral a 1 FP/img lo fija en `val_ext`. `cascada.log` muestra denominadores de 320 masas (= `val_ext`).
- **Métricas**: ninguna métrica de detección ni de segmentación sobre `test_ext` se calculó ni se vio. Todas las cifras de `resumen.json` y `cabezas.log` son de `val_ext` (295 filas, `tompei_prueba_*`), de CBIS `val` o de la cascada en `val_ext`.
  Incidente ya declarado (diario 16/11, líneas 80-81, y `docs/historico/revision_capitulo.md:9`): un subagente imprimió sin querer las primeras filas de `tabla_tompei.csv`, que son de `test_ext`; solo traían
  atributos de descripción, ninguna métrica ni imagen.
- **Pesos**: la carpeta no contiene `.pt` ni `.pth`; solo `emb_*.npz` (embeddings), `tabla_tompei.csv`, `resumen.json`, logs.

**Influencia en el sistema congelado** (`estado/congelado.json`, `fecha` 16/11 08:32, `git_head f59fa75`):
- Ninguna ruta, huella ni configuración de `congelado.json` nombra `exp056` (0 apariciones). Los umbrales congelados (`umbrales`) se fijaron en validación (1 FP/img en `val_ext`); el de `exp056/cascada.log` coincide con el de
  `ev10_propio/tompei` (0,1847), calculado igualmente en `val_ext`.
- Los pesos de `c_saml` (`exp054_pseudo_sam/saml_s1..s4/best.pt`) se escribieron el 14/11 entre 22:57 y 23:23, **antes** de `exp056` (15/11 19:30-19:41); los del campeón y de E_V10 son anteriores todavía. `saml_s5` y `saml_s6`
  (16/11 08:44-08:47) son posteriores pero no están en `congelado.json`.
- Lo único de `exp056` que reutilizó el trabajo posterior es la tabla `tabla_tompei.csv`, y solo sus filas `val_ext` (R1, `archivo/scripts/r1_equipo_densidad.py:216` en la etiqueta `v2.0-final`; `docs/historico/r1_equipo_densidad.md:46`).

**Qué dice `REGLAS.md`** (`TESIS/AUTONOMO/REGLAS.md`, líneas 6-8 y 27-28). La regla 1 prohíbe calcular métricas sobre `role == "test"` de CBIS; la regla 2 declara `test_ext` "bloqueada, misma regla". El alcance dice que la
descripción está fuera de la tesis (confirmado 15/11). `exp056` no calculó métricas sobre `test_ext`, pero **sí leyó imágenes, máscaras y etiquetas de `test_ext` para entrenar**, y la regla 2, leída de forma estricta ("bloqueada"),
no distingue entre calcular métricas y entrenar. El agente autónomo no lo lanzó (pedido de Pablo, fuera de `autonomo`); consta en el diario del 16/11 (líneas 285-289) con la pregunta a Pablo, **sin respuesta registrada**.

**Conclusión en una frase para el capítulo.** "El experimento exploratorio de descripción de masas (`exp056`, fuera del candidato) usó imágenes, máscaras y etiquetas de atributos de las filas `test_ext` de TOMPEI-CMMD para entrenar
cabezas lineales sobre DINOv2 congelado; no se ejecutó ningún detector ni segmentador sobre `test_ext`, no se calculó ninguna métrica sobre ella y no se guardaron pesos, por lo que la prueba externa de detección y segmentación
de TOMPEI sigue sin abrir, pero ninguna cifra de descripción en TOMPEI cuenta como prueba independiente."

**Decide Pablo:**
1. Si da por aceptado el uso (y se declara en el protocolo como excepción a la regla 2) o lo considera una infracción y se **rehace** con particiones de `val_ext` (solo 295 filas: mucho menos entrenamiento) o se excluye `exp056` de la tesis.
2. Si, aceptado, las cabezas de descripción pueden evaluarse alguna vez en `test_ext` (no: serían no independientes; el texto lo dice).
3. Dónde vive el código: `desc_tompei.py` y `lanzar.sh` no están versionados; si `exp056` se cita, conviene copiarlos al repositorio (no lo hice: no toco `TESIS/DETECTOR` ni creo código fuera de mi encargo).

---

## 3. Procedencia de las máscaras (verdad terreno)

Todas las máscaras de evaluación se rasterizan en nuestro código a la resolución original y luego se reducen a 1.536 px de lado largo con interpolación de área y umbral 0,5 (caché `derived/*_1536/masks/*.png`).

| Base | Quién anotó | Tipo de anotación | Conversión a máscara en nuestro código | Límites conocidos |
|---|---|---|---|---|
| **CBIS-DDSM** (Lee et al., *Sci. Data* 4:170177, 2017, DOI 10.1038/sdata.2017.177, Crossref verificado; DDSM: Heath et al. 2001, no verificado aquí) | Contornos originales de DDSM (radiólogos del proyecto DDSM) como inicialización; máscara final **generada por un algoritmo** (level set inicializado con el contorno de DDSM); una mamógrafa entrenada revisó los casos dudosos y se quitaron 339 imágenes de masa no visible | Máscara binaria algorítmica por masa; ROI de DDSM descartado | `detection/cbis_index.py:1-20` elige por contenido el DICOM de mayor superficie como máscara; `detection/patches.py:_build_image` (líneas 93-117) comprueba que sea binaria, la lleva a la forma de la mamografía por vecino más cercano (78 de 1.696 masas, `docs/datasets.md:44-45`) y rechaza vacías | **No es dibujada a mano.** Los autores la compararon con contornos a mano de un radiólogo experimentado en solo 118 imágenes: Dice 0,792 ± 0,108 (los contornos originales de DDSM: 0,398 ± 0,195). Un Dice nuestro > 0,79 frente a estas máscaras mide acuerdo con el algoritmo, no con un contorno humano. Los DICOM no traen `PixelSpacing` |
| **TOMPEI-CMMD** (Kashiwada et al., TCIA, 2025, DOI 10.7937/WEZW-BH22, DataCite verificado; imágenes de CMMD, Cui et al. 2021, DOI 10.7937/tcia.eqde-4b16, DataCite verificado) | Una radióloga/radiólogo con 20 años de experiencia dirigió; las segmentaciones las dibujaron **cinco tecnólogos radiológicos** colaborando con ella/él; la lectura se hizo **conociendo el resultado patológico** (página TCIA) | Polígonos (`cgPoints`) por hallazgo en JSON; etiquetas: masa, calcificación, fibroadenoma, distorsión, asimetría focal, lipoma. Solo vista MLO | `autonomo/externas/tompei_cmmd.py:leer_json` (:85-94) lee puntos; `anadir_cajas` (:247-261) conserva solo los polígonos `mass`; `rasterizar` (:103-111) con `cv2.fillPoly` y unión; `cajas_de_mascara` (:114-124) | Sin acuerdo entre lectores medido; anotación por técnicos con conocimiento del diagnóstico. Elipse inscrita en la caja anotada: Dice 0,775 frente a 0,780 del segmentador del campeón en `val_ext` (`exp051_sam_control/sam_control.json`, `oraculo`): contornos poco detallados, comparable a una elipse. 88 % de las masas con atributos son malignas (`revision_capitulo.md:60`) |
| **CDD-CESM** (Khaled et al., *Sci. Data* 9:122, 2022, DOI 10.1038/s41597-022-01238-0, Crossref verificado; conjunto TCIA, DOI 10.7937/29kw-ae92, DataCite verificado) | Una radióloga/radiólogo del equipo (inicial R.K. en el apartado de contribuciones) escribió los informes y dibujó a mano las segmentaciones de cada hallazgo; el artículo habla de "experienced radiologist" | Regiones de la herramienta VIA en CSV (`Radiology_hand_drawn_segmentations_v2.csv`, 2.971 regiones: 2.028 polígonos, 598 elipses, 331 círculos, 10 polilíneas, 4 puntos), **sin tipo de hallazgo** | `externas/cdd_cesm.py:mascara_regiones` (:61-78): unión de polígonos, elipses (con `theta`) y círculos; polilínea y punto lanzan `ValueError` y la imagen se excluye (`excl_forma_no_admitida`, 1); el tipo se deduce de las hojas (:100-122) | Un solo lector. En las 129 imágenes de masa usadas, **99 de 258 regiones (38 %) son elipses o círculos; en `val_ext`, 29 de 58 (50 %)** (`val_ext`: 27 elipses, 2 círculos, 29 polígonos). Es coherente con que la elipse inscrita (0,818) supere a cualquier segmentador en CDD-CESM (campeón 0,737); no se probó la causa. Imágenes JPG de 8 bits exportadas con RadiAnt, ~30 % recortadas a mano (artículo) |
| **INbreast** (Moreira et al., *Acad. Radiol.* 19(2):236-248, 2012, DOI 10.1016/j.acra.2011.09.014, Crossref verificado) [INbreast: permiso en trámite] | Un especialista anotó y **un segundo especialista validó** (abril-diciembre de 2010); los desacuerdos se discutieron hasta el consenso (PDF p. 6) | Contornos detallados dibujados en OsiriX, guardados como `.xml`/`.roi`; tipos: masa, calcificación, cúmulo, asimetría, distorsión, región espiculada, músculo pectoral. Masa espiculada: contorno de la zona densa **más** una elipse que envuelve las espículas (PDF p. 6-7) | `externas/inbreast.py:leer_xml` (:49-55; `Point_px`), `poligonos_masa` (:58-59: solo ROI `Mass`, 3 o más puntos), `clasificar` (:62-68), `T.rasterizar` (:102); la elipse de espículas (`Spiculated region`) no entra en la máscara | El artículo cuenta 116 masas en 107 imágenes (p. 9); nuestra caché tiene 107 imágenes y 115 masas tras la unión de componentes. 108 identificadores de paciente en los nombres de archivo frente a 115 casos del artículo (no resuelto). 10 imágenes sin masa con otro hallazgo se excluyen |
| **VinDr-Mammo** (Nguyen et al., *Sci. Data* 10:277, 2023, DOI 10.1038/s41597-023-02100-7, Crossref verificado) | Tres radiólogos con más de diez años de experiencia; cada examen leído de forma independiente por dos, con un tercero de mayor experiencia para los desacuerdos (PDF p. 2-3) | **Solo cajas** (rectángulo por hallazgo; BI-RADS > 2) | No hay máscara de verdad terreno. Las 989 cajas de masa del entrenamiento oficial se convierten en pseudo-máscaras con SAM (`autonomo/pseudo_sam.py`; 945 aceptadas con SAM ViT-L, maestro de `c_saml`, y 956 con SAM 2.1, ablación `c_sam`, según la clave `aceptadas` de `exp054_pseudo_sam/saml/pseudo_sam.json` y `exp054_pseudo_sam/pseudo_sam.json`) **solo para entrenar** el segmentador | Las pseudo-máscaras no son verdad terreno y no se usan para evaluar. Los hallazgos BI-RADS 2 no se anotan; la caja de VinDr no distingue masa múltiple |

**Corrección que hay que hacer en el capítulo (línea ~583).** El texto dice que en TOMPEI-CMMD "la elipse inscrita, 0,818, supera a cualquier segmentador". Los números de `exp051_sam_control/sam_control.json`
(`oraculo`, 4.º nivel `elipse.dice`) son: CBIS val 0,857 (campeón 0,841; campeón recortado 0,868), **TOMPEI `val_ext` 0,775** (campeón 0,780; recortado 0,811; SAM-L 0,837) y **CDD-CESM `val_ext` 0,818** (campeón 0,737; recortado 0,766).
El 0,818 es de CDD-CESM (y es lo que dice la línea 198 del propio capítulo). En TOMPEI la elipse **no** supera a los segmentadores (queda a 0,005 del campeón), así que "anotaciones groseras" se sostiene bien para CDD-CESM (por sus
elipses y círculos dibujados) y de forma más débil para TOMPEI (contornos simples en polígono, de técnicos, con elipse comparable al segmentador).

**Frase propuesta (línea ~583).** "La verdad terreno procede de fuentes distintas y de calidad desigual (`docs/r2_procedencia.md`): en CBIS-DDSM las máscaras las generó un algoritmo inicializado con el contorno original de DDSM y se
validaron con contornos a mano en 118 imágenes (Dice 0,79); en TOMPEI-CMMD las dibujaron cinco tecnólogos radiológicos con una radióloga que conocía el diagnóstico; en CDD-CESM las trazó una radióloga o radiólogo, y el 50 % de las regiones de
`val_ext` son elipses o círculos (la elipse inscrita da 0,818 y supera a los segmentadores); en INbreast, un especialista con validación de un segundo; en VinDr-Mammo solo hay cajas. No se midió variabilidad entre lectores en ninguna
base, y las cifras de Dice con contornos tan holgados premian la forma redondeada."

---

## 4. Procedencia de la copia de INbreast [INbreast: permiso en trámite]

**Hechos verificados en disco:**
- Origen declarado: copia de Kaggle `ramanathansp20/inbreast-dataset` (`REGLAS.md` regla 4; `externas/inbreast.py:1`); es la misma que cita MassSeg (Zambrano et al., *Life* 16(4):653, 2026, DOI 10.3390/life16040653) en su
  *Data Availability Statement*: `https://www.kaggle.com/datasets/ramanathansp20/inbreast-dataset`, "accessed on 1 October 2025" (PDF local `NotebookLM_Tesis/4_PAPERS_estado_del_arte/41_Zambrano2026_MassSeg_BreastMass.pdf`).
- Ruta: `/home/pdjarrin/Datasets/INbreast_kaggle/INbreast Release 1.0/` (la carpeta raíz del paquete lleva el nombre "INbreast Release 1.0", el mismo del `README.txt` del grupo de INESC Porto).
- **Fecha de descarga**: 16/11/2026, entre las 17:26 y las 17:27 (hora local, UTC-5). Se infiere de las marcas de archivo: `~/.kaggle/access_token` escrito 17:26:14 y todos los archivos extraídos con marca 17:27:31-17:27:32; coincide
  con el diario (D4 "16/11 tarde, sesión interactiva; Pablo dio el token de Kaggle", `PLAN.md`, tarea D4). La primera tentativa, sin credenciales, devolvió 404 (diario 16/11, líneas 293-295). No hay registro de la orden
  ni se conservó el ZIP.
- **Versión de Kaggle: no registrada** (no queda el ZIP ni el JSON de metadatos). Hay que mirarla en la página del conjunto con la cuenta de Pablo.
- **Contenido**: 1.621 archivos, 8,4 GB en disco (`du -sh`; DICOM 8,1 GB). `AllDICOMs`: 410 `.dcm` (más `inbreastBuilder.m` y `read_mixed_csv.m` en la misma carpeta; 412 archivos), `AllXML`: 343 `.xml`, `AllROI`: 343 `.roi`,
  `MedicalReports`: 117 `.txt`, `PectoralMuscle`: 402 archivos (`.roi` y `.xml`), más `INbreast.csv`, `INbreast.xls`, `inbreast.pdf` y `README.txt`. 410 DICOM con 108 identificadores de paciente distintos en el nombre de archivo.
- **Sumas**: no venían con la copia. Se generó el listado de `sha256` de los 1.621 archivos con `find . -type f -print0 | sort -z | xargs -0 sha256sum` ejecutado dentro de `INbreast Release 1.0`
  y se guardó en `/home/pdjarrin/Datasets/INbreast_kaggle/SHA256SUMS.txt` (fuera de la carpeta del paquete). **Suma del listado: `9b4cce0aef8ccc7e6d2c67cb9e0d35a3f5b505d176e7d11223f79351eee124e7`** (sha256 del propio archivo de sumas).
- Artículo de la base: Moreira et al., *Academic Radiology* 19(2):236-248, 2012 (en línea 2011), DOI 10.1016/j.acra.2011.09.014 (Crossref: título "INbreast", volumen, número, páginas y año coinciden; el título en el PDF es
  "INbreast: Toward a Full-field Digital Mammographic Database"). PDF en la propia copia: `inbreast.pdf` (la copia incluye el artículo, lo que sugiere, sin probarlo, que reproduce el paquete original).

**No verificado:** que la copia de Kaggle sea idéntica byte a byte a la que distribuye INESC Porto (no hay sumas oficiales); quién la subió a Kaggle y con qué licencia. El permiso oficial de INESC Porto sigue en trámite.

**Párrafo propuesto para `docs/datasets.md`** (añadido a ese archivo, sección "INbreast"): ver la sección nueva del documento. Frase para el capítulo (línea ~591): "La copia de INbreast usada en `val_ext` es la de Kaggle
`ramanathansp20/inbreast-dataset` (la que cita MassSeg), descargada el 16/11/2026; contiene el paquete 'INbreast Release 1.0' (410 DICOM, 343 XML, 8,4 GB) y no se pudo comprobar frente a una suma oficial; el permiso de INESC Porto
está en trámite [INbreast: permiso en trámite]."

**Decide Pablo:** apuntar la versión de Kaggle y confirmar el permiso antes de que cualquier cifra de INbreast pase a un documento final; si el permiso se deniega, INbreast sale de la tesis.

---

## Hallazgos laterales (sin acción mía)

1. **Fabricante de CDD-CESM y CMMD sí figura en fuentes publicadas.** Khaled et al. (2022) dicen que se usaron "GE Healthcare Senographe DS and Hologic Selenia Dimensions Mammography Systems", sin decir cuál es cada imagen; la hoja trae
   una columna `Machine` (1: 1.880 imágenes; 2: 126 de 2.006; en `val_ext` usadas, 117 y 4) sin leyenda. La página TCIA de TOMPEI-CMMD dice que CMMD se adquirió con "GE Senographe DS" (copia guardada el 11/11 en `/tmp/tompei-cmmd.html`), **pero el artículo de CMMD (Cui et al., *Sci. Data* 10:123, 2023, 10.1038/s41597-023-02025-1, Methods, "Image collection and interpretation") dice dos equipos y dos hospitales: "GE Senographe DS mammography system and a Siemens Mammomat Inspiration mammography system" (Sun Yat-sen University Cancer Center y Nanhai Affiliated Hospital of Southern Medical University), sin asignar equipo por imagen**. TOMPEI-CMMD deriva de CMMD (DataCite, `IsDerivedFrom`) y hereda esa incertidumbre; su página repite la versión "solo GE" de TCIA. Por tanto "otro fabricante que VinDr (Siemens, 75 %)" vale a nivel de base solo para CDD-CESM (GE y Hologic, Khaled 2022), no para CMMD ni TOMPEI-CMMD (nota «Corrección del 18/11» de `docs/historico/r1_equipo_densidad.md`).
   El commit `6ee0453` quitó esas menciones del código por "no documentadas": lo están en fuente publicada, aunque no en el archivo; `cdd_cesm.py:4` ("fabricante no documentado") y `docs/historico/r1_equipo_densidad.md` deberían decir
   "no figura en el JPG/DICOM; el artículo cita dos equipos". El capítulo (línea ~475) dice "ninguna base tiene fabricante en el DICOM", que sigue siendo cierto.
2. **Error de atribución del 0,818** en la línea ~583 (sección 3).
3. `desc_tompei.py` y `lanzar.sh` (exp056) no están en ningún repositorio.
