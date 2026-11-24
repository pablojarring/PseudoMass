# R1.3 y R1.5: metadatos de equipo y estratificación de TOMPEI `val_ext` por densidad y malignidad

Análisis descriptivo y de robustez para `docs/revision_capitulo.md` (M2, M3, menor 10; §5 puntos 3 y 5). **No elige nada**: no cambia candidato ni protocolo.
Código: `scripts/r1_equipo_densidad.py` (`equipo`, `densidad`, `figura`). Salidas: `outputs/experiments/exp061_r1_equipo_densidad/` (`r1.json`, `equipo.json`, `cabeceras_*.csv`).
Figura: `diario/2026-11-17/r1_dif_por_densidad.png`.

**Roles leídos.** Solo encabezados DICOM (`stop_before_pixels`) de VinDr `train` y `val` (2.149 y 245), CBIS `train` y `val` (1.043 y 188), TOMPEI-CMMD `val_ext` (614), INbreast `val_ext` (122);
CDD-CESM `val_ext` solo por su índice (JPG). Cada lista se filtra por rol (`exigir_roles`) antes de construir ninguna ruta; no se abrió ni se leyó nada de `test`, `test_ext` ni de VinDr `test`.
Sistemas: campeón = `conjunto_heterogeneo_26oct`; candidato = E_V10 + `c_saml`; regla (b) (umbral de 1 FP/img de la validación de cada base).

## A. Metadatos de equipo (R1.3)

### A.1 VinDr-Mammo, entrenamiento del detector (`train` + `val`, 2.394 imágenes; `equipo.json`)

| Fabricante | Modelo | Fotometría | BitsStored | Espaciado (mm) | Imágenes (train / val) | % de train+val |
|---|---|---|---|---|---|---|
| SIEMENS | Mammomat Inspiration | MONOCHROME2 | 12 | 0,085 | 1.795 (1.603 / 192) | 75,0 % |
| Planmed | Planmed Nuance | MONOCHROME1 (LUT `INVERSE`) | 16 | 0,085 | 389 (356 / 33) | 16,2 % |
| IMS s.r.l. / IMS GIOTTO S.p.A. | GIOTTO IMAGE 3DL | MONOCHROME2 | 16 | 0,0814 | 118 (103 / 15) | 4,9 % |
| IMS s.r.l. / IMS GIOTTO S.p.A. | GIOTTO CLASS | MONOCHROME2 | 16 | 0,0828–0,083 | 92 (87 / 5) | 3,8 % |

Masas anotadas por equipo (train+val): Siemens 677, Planmed 143, Giotto 3DL 115, Giotto Class 54. Las cuatro filas suman las 2.394 imágenes; ninguna sin fabricante.
(Los 92 de Giotto Class se reparten en tres combinaciones de espaciado/fabricante de `equipo.json`: 49 + 33 + 10.)

### A.2 Bases externas y CBIS

| Base (partición) | Fabricante / modelo en el DICOM | Fotometría | BitsStored | Espaciado (mm) | Otros campos | Imágenes |
|---|---|---|---|---|---|---|
| TOMPEI-CMMD `val_ext` | **vacío** (`Manufacturer` presente pero sin valor; sin modelo) | MONOCHROME2 | 8 (613) y 16 (1) | 0,09409 (`ImagerPixelSpacing`) | `DetectorType` = SCINTILLATOR; `ImageType` DERIVED/PRIMARY, `FOR PRESENTATION`, `PixelIntensityRelationship` LOG, VOI sigmoide, LUT IDENTITY | 614 |
| CDD-CESM `val_ext` | **no hay DICOM**: JPG de 8 bits (energía baja); solo el código `Machine` de la hoja de anotaciones (1 = 117 imágenes / 38 masas; 2 = 4 imágenes / 4 masas), sin nombre en disco | n/a | n/a | n/a | | 121 |
| INbreast `val_ext` | **ausente** en el DICOM (copia convertida: `SecondaryCaptureDeviceManufacturer` = MathWorks/MATLAB). El artículo (`inbreast.pdf`, en disco) dice: MammoNovation **Siemens** FFDM, selenio amorfo, 70 µm, 14 bits | MONOCHROME2 | 16 | sin campo | | 122 |
| CBIS train+val | **ausente** (película digitalizada; el DICOM es una captura secundaria de MATLAB; no consta el digitalizador) | MONOCHROME2 | 16 | sin campo | | 1.231 |

El resumen NBIA de CMMD (`The-Chinese-Mammography-Database-nbia-digest.xlsx`, 1.775 series) trae las columnas `Manufacturer` y `Manufacturer Model Name` **vacías en todas las series**; tampoco ayuda a identificar el equipo.
La afirmación "GE Senographe DS" (TOMPEI-CMMD) y "GE Senographe DS y Hologic Selenia" (CDD-CESM) que aparece en los docstrings de `externas/*.py` **no tiene fuente comprobable en disco**.

*(Superado por la Corrección del 18/11, ver abajo: las dos citas sí tienen fuente en la literatura, no en los archivos de imagen; para CMMD y TOMPEI-CMMD el artículo de Cui et al. 2023 incluye además un Siemens Mammomat Inspiration. Se conserva el texto del 17/11 como histórico.)*

### A.3 Estratificación por fabricante

No procede en ninguna base de `val_ext`: TOMPEI-CMMD tiene una única configuración observable (0,09409 mm, 8 bits, sin fabricante: no hay variable por la que estratificar); INbreast es de un solo equipo según su artículo;
CDD-CESM tiene dos códigos de máquina, pero la máquina 2 aporta **4 masas (1 paciente)**, por debajo del mínimo de 15 masas fijado. No se calculó ningún Dice por fabricante.

## B. TOMPEI `val_ext` por densidad, malignidad y margen (R1.5)

**Clave de unión.** (1) Orden de masas: las filas `role == "val_ext"` de `tompei_cmmd_1536/index.csv` (614 imágenes, 320 masas) en su orden, con las cajas de `masses` en su orden, reproducen el orden de `dice_por_masa_tompei_val_ext.npz`
(`cargar_tompei`); se verifica porque `grupos_cascada` coincide masa a masa con el `study_id` del índice, y porque las medias reproducen `exp057_prueba_unica_saml/val/tabla.json` (campeón 0,5926, candidato 0,7125, sensibilidades 0,8219 y 0,9063; exactas a 1e-9).
(2) `tabla_tompei.csv` se filtra primero a `role == "val_ext"` (295 filas) y se une por `image_id` a la imagen de la masa; la tabla solo contiene mamas con **exactamente una masa** y forma anotada. La unión es 1:1: las 295 filas casan con 295 masas distintas, sin duplicados, con el mismo paciente y
`densidad_mama` idéntica a la `breast_density` del índice (100 %).
**Las 25 masas sin atributos:** 24 pertenecen a 8 imágenes con 2–5 masas (el vínculo máscara-atributo es ambiguo y `exp056` las excluyó) y 1 a una imagen de una sola masa sin forma válida; son de 9 pacientes (15 de densidad heterogénea y 10 dispersa; 17 malignas y 8 benignas según el índice).
Como la densidad y la clasificación son **de la mama**, el índice las trae para las 320 masas; se añaden como comprobación ("índice, 320").

Diferencia = candidato − campeón en Dice de mayor puntuación (masa no hallada = 0), pareada por masa; IC 95 % percentil por **bootstrap de pacientes** (5.000 réplicas, semilla 20261117). La sensibilidad es "hallada" con el umbral (b) de cada sistema
(umbrales distintos, no comparable entre sistemas como contraste). Estratos con < 15 masas: solo descriptivo, sin IC.

**Densidad (ACR, tabla de 295)**

| Estrato | Masas | Pacientes | Sens. campeón | Sens. candidato | Dice campeón [IC] | Dice candidato [IC] | Dif. candidato − campeón [IC] |
|---|---|---|---|---|---|---|---|
| fatty | 10 | 9 | 0,900 | 1,000 | 0,681 | 0,763 | +0,083 (sin IC) |
| scattered | 63 | 63 | 0,952 | 0,984 | 0,695 [0,639; 0,744] | 0,775 [0,725; 0,818] | +0,080 [+0,047; +0,116] |
| heterogeneous dense | 191 | 189 | 0,822 | 0,921 | 0,593 [0,547; 0,636] | 0,730 [0,689; 0,766] | +0,137 [+0,101; +0,174] |
| extremely dense | 31 | 31 | 0,677 | 0,774 | 0,496 [0,368; 0,624] | 0,631 [0,496; 0,753] | +0,135 [+0,047; +0,228] |

**Malignidad (tabla de 295)**

| Estrato | Masas | Pacientes | Sens. campeón | Sens. candidato | Dice campeón [IC] | Dice candidato [IC] | Dif. candidato − campeón [IC] |
|---|---|---|---|---|---|---|---|
| benign | 35 | 35 | 0,829 | 0,943 | 0,612 [0,502; 0,712] | 0,808 [0,721; 0,876] | +0,196 [+0,113; +0,287] |
| malignant | 260 | 258 | 0,838 | 0,919 | 0,607 [0,569; 0,643] | 0,720 [0,686; 0,750] | +0,113 [+0,085; +0,142] |

**Margen (tabla de 295; "fuera de vocabulario" = margen crudo no incluido en las cuatro clases)**

| Estrato | Masas | Pacientes | Sens. campeón | Sens. candidato | Dice campeón [IC] | Dice candidato [IC] | Dif. candidato − campeón [IC] |
|---|---|---|---|---|---|---|---|
| circumscribed | 31 | 31 | 0,935 | 1,000 | 0,744 [0,654; 0,819] | 0,876 [0,826; 0,914] | +0,132 [+0,072; +0,207] |
| indistinct | 121 | 121 | 0,744 | 0,851 | 0,513 [0,453; 0,570] | 0,633 [0,574; 0,688] | +0,120 [+0,071; +0,168] |
| microlobulated | 57 | 57 | 0,912 | 0,982 | 0,682 [0,615; 0,743] | 0,796 [0,745; 0,840] | +0,114 [+0,067; +0,167] |
| spiculated | 53 | 52 | 1,000 | 1,000 | 0,703 [0,661; 0,742] | 0,788 [0,756; 0,817] | +0,086 [+0,054; +0,121] |
| fuera de vocabulario | 33 | 33 | 0,697 | 0,879 | 0,543 [0,411; 0,675] | 0,743 [0,627; 0,843] | +0,200 [+0,101; +0,311] |

**Comprobaciones: las 25 sin atributos, el global y la versión con el índice (320 masas)**

| Estrato | Masas | Pacientes | Sens. campeón | Sens. candidato | Dice campeón [IC] | Dice candidato [IC] | Dif. candidato − campeón [IC] |
|---|---|---|---|---|---|---|---|
| sin fila en la tabla | 25 | 9 | 0,640 | 0,720 | 0,418 [0,285; 0,574] | 0,505 [0,384; 0,654] | +0,087 [+0,009; +0,198] |
| todas | 320 | 300 | 0,822 | 0,906 | 0,593 [0,558; 0,628] | 0,713 [0,679; 0,744] | +0,120 [+0,094; +0,147] |
| con atributos | 295 | 292 | 0,837 | 0,922 | 0,607 [0,572; 0,641] | 0,730 [0,699; 0,760] | +0,123 [+0,096; +0,151] |

Densidad con la `breast_density` del índice (320 masas):

| Estrato | Masas | Pacientes | Sens. campeón | Sens. candidato | Dice campeón [IC] | Dice candidato [IC] | Dif. candidato − campeón [IC] |
|---|---|---|---|---|---|---|---|
| fatty | 10 | 9 | 0,900 | 1,000 | 0,681 | 0,763 | +0,083 (sin IC) |
| scattered | 73 | 66 | 0,932 | 0,959 | 0,674 [0,618; 0,730] | 0,741 [0,682; 0,801] | +0,067 [+0,036; +0,102] |
| heterogeneous dense | 206 | 194 | 0,801 | 0,903 | 0,574 [0,528; 0,619] | 0,712 [0,670; 0,752] | +0,138 [+0,104; +0,175] |
| extremely dense | 31 | 31 | 0,677 | 0,774 | 0,496 [0,368; 0,624] | 0,631 [0,496; 0,753] | +0,135 [+0,047; +0,228] |

Malignidad con la `classification` del índice (320 masas):

| Estrato | Masas | Pacientes | Sens. campeón | Sens. candidato | Dice campeón [IC] | Dice candidato [IC] | Dif. candidato − campeón [IC] |
|---|---|---|---|---|---|---|---|
| benign | 43 | 36 | 0,791 | 0,884 | 0,572 [0,455; 0,694] | 0,742 [0,624; 0,851] | +0,170 [+0,104; +0,255] |
| malignant | 277 | 265 | 0,827 | 0,910 | 0,596 [0,558; 0,632] | 0,708 [0,675; 0,740] | +0,112 [+0,085; +0,140] |

**Contrastes entre estratos** (diferencia de diferencias, mismo bootstrap de pacientes; exploratorios, sin corrección por comparaciones múltiples):
denso (heterogénea + extrema, 222) − no denso (grasa + dispersa, 73), tabla: +0,056 [+0,009; +0,104] (con el índice, 237 frente a 83: +0,069 [+0,023; +0,114]);
benigna (35) − maligna (260): +0,083 [−0,007; +0,178].

![Diferencia por estrato](../../diario/2026-11-17/r1_dif_por_densidad.png)

## C. Lectura honesta (5 líneas)

*(Los puntos 1 y 2 de esta lectura, escritos el 17/11, quedan superados por la Corrección del 18/11, ver abajo: no puede afirmarse "otro fabricante" ni para CMMD/TOMPEI-CMMD, cuyo artículo incluye un Siemens Mammomat Inspiration, ni, por imagen, para CDD-CESM; sí es defendible, a nivel de base y según Khaled et al. 2022, para CDD-CESM. Los puntos 3 a 5 no cambian. Se conserva el texto como histórico.)*

1. **Equipo:** VinDr es multiequipo (75 % Siemens Mammomat Inspiration de 12 bits, 16 % Planmed, 9 % IMS Giotto). TOMPEI-CMMD no trae fabricante ni modelo (ni en el DICOM ni en el resumen NBIA): lo único medible es que es un archivo de presentación de 8 bits, 0,094 mm, detector de centelleador, distinto del de VinDr en bits, espaciado y procesado.
2. **"Digital" frente a fabricante** *(superado por la Corrección del 18/11, ver abajo)*: con lo que hay en disco no puede afirmarse que TOMPEI-CMMD o CDD-CESM sean "otro fabricante" que VinDr (las dos citas de GE/Hologic no tienen fuente en disco); sí puede decirse "otro procesado y otra resolución de bits". INbreast, por su artículo, es Siemens, **el fabricante dominante de VinDr**: una ganancia en INbreast sería, como mucho, "mismo fabricante, otro centro", no "otro fabricante".
3. **No se puede estratificar por fabricante** en ninguna base de `val_ext` (TOMPEI sin variable, INbreast un equipo, CDD-CESM máquina 2 con 4 masas); la tesis debe escribir "fabricante de las bases externas `[no consta en los metadatos]`" y mantener la amenaza 7 de M2.
4. **Densidad y malignidad:** la ventaja de `c_saml` sobre el campeón es positiva con IC > 0 en todos los estratos con n ≥ 15 (densidad +0,080 a +0,137; benigna +0,196, maligna +0,113); no la produce un solo estrato. Es mayor en mama densa (+0,137 y +0,135) que dispersa (+0,080; contraste +0,056 [+0,009; +0,104], exploratorio) y no distinguible entre benigna y maligna (el IC del contraste incluye 0).
5. **Espectro:** el 75 % de las masas es de mama heterogénea o extrema y el 88 % maligno; ambos sistemas puntúan peor en densidad extrema (campeón 0,496, candidato 0,631, frente a 0,695 y 0,775 en dispersa) y la ventaja se mantiene. Los estratos de grasa (10), extrema (31) y benignas (35) son pequeños; con 9 pacientes las 25 masas sin atributos solo informan. Es robustez descriptiva, no una prueba de generalización a cribado.

## Corrección del 18/11 (fabricante de CMMD / TOMPEI-CMMD y CDD-CESM)

El 17/11 se escribió que las citas "GE Senographe DS" (TOMPEI-CMMD) y "GE Senographe DS y Hologic Selenia" (CDD-CESM) "no tienen fuente comprobable en disco" y que no podía afirmarse "otro fabricante". Hoy se han leído las fuentes publicadas (descargadas el 18/11/2026): sí tienen fuente, pero solo **en el texto de los artículos y de TCIA, no en los archivos de imagen**, y la de CMMD es contradictoria entre TCIA y el artículo.

- **CDD-CESM, confirmado.** Khaled et al., *Sci. Data* 9:122 (2022), doi:10.1038/s41597-022-01238-0, https://www.nature.com/articles/s41597-022-01238-0, PDF p. 2, Methods, "Description of dataset": "Two different machines were used for image acquisition; GE Healthcare Senographe DS and Hologic Selenia Dimensions Mammography Systems. The two machines provide similar quality, and all other steps in the data acquisition and post-processing phases were kept the same." Se declara para el conjunto entero (326 pacientes, 2.006 imágenes), sin decir qué imágenes son de cada máquina. No aparece Siemens.
- **CMMD, parcial.** La página TCIA (https://www.cancerimagingarchive.net/collection/cmmd/, doi:10.7937/tcia.eqde-4b16) dice: "Image data were acquired on a GE Senographe DS mammography system." Pero el artículo revisado por pares de CMMD, Cui et al., *Sci. Data* 10:123 (2023), doi:10.1038/s41597-023-02025-1 (DOI comprobado en Crossref; CC BY 4.0), https://www.nature.com/articles/s41597-023-02025-1, PDF p. 2, Methods, "Image collection and interpretation", dice: "Image data were acquired on a GE Senographe DS mammography system and a Siemens Mammomat Inspiration mammography system in the SunYat-sen University Cancer Center in Guangzhou, and the Nanhai Affiliated Hospital of Southern Medical University in Fushan, China." Es decir, **dos equipos y dos hospitales para toda la base** (1.775 pacientes, jul 2012 a ene 2016), sin asignar equipo por imagen. Siemens Mammomat Inspiration es además el equipo dominante de VinDr (75 %).
- **TOMPEI-CMMD ⊂ CMMD.** DataCite registra doi:10.7937/wezw-bh22 con la relación `IsDerivedFrom` doi:10.7937/tcia.eqde-4b16, y su página (https://www.cancerimagingarchive.net/analysis-result/tompei-cmmd/) dice: "The source CMMD collection consisted of 3,728 breast images ... Images were captured using a GE Senographe DS mammography system ... The dataset exclusively used MLO views from the original CMMD dataset". Hereda la procedencia de CMMD y su incertidumbre de equipo; la página de TOMPEI repite la versión "solo GE" de TCIA, no la del artículo.

Consecuencias para el texto: (i) DICOM/JPG y resumen NBIA siguen sin fabricante: debe decirse "según el artículo; no consta por imagen en los archivos"; (ii) para CDD-CESM, "otro fabricante respecto a VinDr (Siemens)" es defendible a nivel de base según Khaled (GE y Hologic, sin Siemens), no por imagen; (iii) para CMMD y TOMPEI-CMMD **no** es defendible "otro fabricante": el artículo incluye un Siemens Mammomat Inspiration, el equipo dominante de VinDr, sin poder separar qué imágenes; (iv) sigue sin poder estratificarse por fabricante (A.3 y C.3 sin cambios en lo medido). La frase de A.2 "no tiene fuente comprobable en disco" debe leerse así: no la tiene en disco, pero sí en la literatura (con la salvedad de CMMD).
