# Bases de datos

La tesis usa CBIS-DDSM, VinDr-Mammo, TOMPEI-CMMD (máscaras sobre las imágenes de CMMD), CDD-CESM e INbreast. DMID, BCDR y SIME se
evaluaron al principio del proyecto y no se usan. Cómo descargar cada una: [`reproducir.md`](reproducir.md), sección 2.

Los tres requisitos que impone el objetivo del proyecto son **forma y margen
BI-RADS por masa**, **contorno de la lesión** en lugar de caja envolvente, e
**identificador de paciente** para que las particiones no tengan fuga.

| Base | Imágenes / estudios | Forma y margen | Delimitación | ID paciente | Informe |
|---|---|---|---|---|---|
| **CBIS-DDSM** | 10.480 / 2.620 | **Sí, ambos** | Contorno | Sí | No |
| DMID | 510 / — | Solo margen, proxy de 3 valores | Contorno (269 de 310) | **No** | Texto libre |
| VinDr-Mammo | 20.000 / 5.000 | No | Caja envolvente | Sí | No |
| INbreast | 410 / 115 | No | Contorno | Sí | No |
| BCDR | 544 / 263 | No | Contorno | Sí | No |

Las filas de INbreast, CBIS-DDSM y VinDr-Mammo proceden de la tabla comparativa
del propio artículo de VinDr-Mammo. Las de BCDR y DMID se contaron sobre sus
ficheros de anotación.

## CBIS-DDSM — conjunto principal

Lee et al., *Scientific Data* 4:170177, 2017. doi:10.1038/sdata.2017.177

Es el único candidato público que etiqueta forma y margen de cada masa, que es
exactamente el vocabulario que el informe tiene que contener.

- **1.696 anotaciones de masa sobre 892 pacientes**
- Forma: irregular 464, oval 412, lobulated 384, round 164
- Margen: circumscribed 392, ill-defined 370, spiculated 363, obscured 247, microlobulated 129
- Además: BI-RADS assessment, densidad, patología verificada y máscara ROI

**Cómo conseguirlo.** `pseudomass download cbis_ddsm` baja de TCIA solo el
subconjunto de masas por la API pública de NBIA, sin cuenta: 3.391 series,
77 GB en disco, unos 20 minutos en el servidor. La colección completa son
163,51 GB y no hace falta. Descargado y completo desde el 11/10/2026.

**Detalles prácticos, comprobados sobre la descarga:**

- Las 1.696 masas tienen mamografía y máscara; ninguna quedó sin resolver.
- La partición oficial es 1.318 masas de 691 pacientes para entrenamiento y 378
  de 201 para prueba, **sin pacientes compartidos**.
- Los nombres de fichero de los CSV no coinciden con los que entrega TCIA, y en
  las series de dos imágenes el orden entre máscara y recorte no es fiable.
  `pseudomass.datos.cbis_index` decide por contenido.
- En 78 de las 1.696 masas la máscara no mide lo mismo que la mamografía; se
  reescala por vecino más cercano.
- **Los DICOM no traen `PixelSpacing` ni `ImagerPixelSpacing`.** Las medidas en
  milímetros hay que derivarlas de la resolución del escáner de cada caso, que
  está en la documentación de DDSM, no en la cabecera.
- Son de 16 bits, `MONOCHROME2`. La mamografía típica mide unos 5.500 × 3.000
  píxeles y la masa ocupa de media el 0,5 % de la imagen.

**Limitación.** Digitaliza mamografía de película, así que la adquisición es
anterior a la de los equipos digitales actuales.

## DMID — conjunto de desarrollo e integración

Oza et al., *Biomedical Engineering Letters* 14(2):317-330, 2024.
doi:10.1007/s13534-023-00339-y · Datos: doi:10.6084/m9.figshare.24522883.v2, CC BY 4.0

Se usa porque es el único candidato que empareja cada mamografía con un informe
de radiólogo en texto libre, lo que permite ejercitar el flujo completo. **No se
usa para las mediciones finales**, por lo que sigue.

- 510 mamografías, 647 anotaciones, 269 máscaras, 510 informes
- 349 anotaciones de masa, de las cuales 321 con máscara
- BI-RADS y densidad ACR están en los informes, no en la tabla de metadatos

**Limitaciones, comprobadas sobre los ficheros:**

- **No publica identificador de paciente.** Las cuatro vistas forman estudios
  completos en solo 59 de los 127 bloques consecutivos de cuatro. `pseudomass`
  se niega a particionar sin autorización explícita.
- **8 bits en los dos formatos.** Los 510 DICOM declaran `BitsAllocated 8` y
  `Modality OT` en lugar de `MG`, y **ninguno trae `PixelSpacing`**. No son
  DICOM de adquisición. No se puede medir en milímetros ni recuperar el rango
  dinámico original.
- **No trae descriptor de forma**, solo un proxy de margen de tres valores
  heredado del esquema de MIAS.
- La distribución trae 511 TIFF para 510 imágenes; el sobrante es un duplicado.
- El campo de anomalía usa veinte grafías para catorce categorías reales.

## VinDr-Mammo — detección y prueba de transferencia

Nguyen et al., *Scientific Data* 10:277, 2023. doi:10.1038/s41597-023-02100-7

Mamografía digital directa de dos hospitales de Hanói: 5.000 estudios de cuatro
vistas, 20.000 imágenes, 337,8 GiB. Descarga por AWS S3 desde PhysioNet; el
procedimiento está en la bitácora del proyecto, entrada del 11/10/2026.

- **1.226 cajas de masa sobre 1.113 imágenes de 584 estudios**, 989 en
  entrenamiento y 237 en prueba según la partición oficial.
- BI-RADS del hallazgo: 568 en categoría 3, 496 en 4 y 162 en 5.
- `ImagerPixelSpacing` de 0,085 mm en el equipo mayoritario.
- 3.796 imágenes son `MONOCHROME1` (equipo Planmed Nuance) y hay que
  invertirlas; el resto son `MONOCHROME2`.

**Para qué sirve y para qué no.** No trae máscara ni forma ni margen, así que no
puede entrenar un segmentador supervisado ni medir descriptores. Sirve para
entrenar el detector y, sobre todo, para comprobar si lo aprendido en
CBIS-DDSM, que es película digitalizada, se sostiene en mamografía digital, que
es lo que entregará SIME.

**Cómo se usa en el detector (exp003).** La prueba oficial se evalúa entera, con
sus 4.000 imágenes y 237 masas, porque los falsos positivos por imagen solo
significan algo sobre la población real, que es casi toda negativa. El
entrenamiento del diseño de exp003 toma las 894 imágenes con masa del
entrenamiento oficial más `train_negatives: 1500` imágenes sin masa elegidas al
azar entre las del mismo entrenamiento (semilla 20260922); esas 2.394 se parten
después por estudio, y las 1.500 negativas quedan 1.340 en `train` y 160 en `val`
(no es que en `train` "solo haya" 1.340 sin masa: son las que cayeron ahí al
partir). El índice `derived/vindr_detection_1280/index.csv` tiene así 2.149
imágenes de `train` (809 con masa, 1.340 sin masa, 895 cajas) y 245 de `val`
(85 con masa, 160 sin masa, 94 cajas),
agrupadas por **estudio** (1.514 y 169 estudios, sin ninguno en común); juntas
son 2.394 imágenes, 894 con masa y las 989 cajas del entrenamiento oficial. Los
detectores de E_V10 (exp042) leen `train` y `val` (2.394). El resto
del índice (6.394 filas en total, 4.000 de `test`; de las 6.394, 2.394 se usan y 4.000 quedan reservadas) es la prueba reservada y no se usa.
VinDr no publica identificador de paciente, así que una paciente con dos estudios podría caer a ambos lados: limitación de la base, no del código.
Las imágenes se reducen a 1.280 px de lado mayor y se guardan en
`derived/vindr_detection_1280/` (16 GB, se regenera con `pseudomass det-prepare`).

## INbreast — validación y prueba externas (copia de Kaggle)

Moreira et al., *Academic Radiology* 19(2):236-248, 2012. doi:10.1016/j.acra.2011.09.014

Mamografía digital directa de un solo equipo (MammoNovation Siemens, selenio
amorfo, píxel de 70 µm, 14 bits; p. 6 del artículo). Contornos dibujados en
OsiriX por un especialista y validados por un segundo.

**Procedencia de la copia usada.** Copia de Kaggle
`ramanathansp20/inbreast-dataset`, la misma que cita MassSeg (Zambrano et al.,
*Life* 16(4):653, 2026, doi:10.3390/life16040653) en su declaración de
disponibilidad de datos. Descargada el 16/11/2026 hacia las 17:26-17:27 (hora
local, UTC-5; fecha inferida de las marcas de archivo, sin registro de la orden)
con el token de Kaggle de Pablo, tras un primer intento sin credenciales que
devolvió 404. Está en `/home/pdjarrin/Datasets/INbreast_kaggle/INbreast Release 1.0/`
(8,4 GB, 1.621 archivos: 410 DICOM con 108 identificadores de paciente, 343 XML y
343 ROI de OsiriX, 117 informes, 402 archivos de músculo pectoral, `INbreast.csv`,
`INbreast.xls`, `inbreast.pdf` y `README.txt` del grupo de INESC Porto). Versión
de Kaggle: no registrada, no se conservó el ZIP. Sumas `sha256` de los 1.621
archivos (generadas aquí; no venían con la copia):
`/home/pdjarrin/Datasets/INbreast_kaggle/SHA256SUMS.txt`, cuyo propio `sha256` es
`9b4cce0aef8ccc7e6d2c67cb9e0d35a3f5b505d176e7d11223f79351eee124e7`. No se ha
comprobado que la copia coincida byte a byte con la que distribuye INESC Porto.
La base se usa en la tesis como investigación académica; para publicar un artículo
habrá que tramitar el permiso con INESC Porto.

**Uso.** Solo validación externa: partición por paciente 30/70 con semilla
`20261116`; 410 imágenes, 107 con masa (115 masas), 122 imágenes en `val_ext`
(`pseudomass.datos.externas.inbreast`). Máscara = unión de los ROI `Mass`; la
elipse de espículas y los demás tipos no entran.

## BCDR

Ramos-Pollán et al., *Journal of Medical Systems* 36(4):2259-2269, 2012.
doi:10.1007/s10916-011-9693-2

Primera base portuguesa anotada a gran escala, del Centro Hospitalar de São João.
1.734 casos con mamografía y ultrasonido, historia clínica, segmentación de
lesión y descriptores de imagen precalculados.

**Dos obstáculos.** El portal público no responde (`bcdr.eu` devuelve error de
servidor). Y las anotaciones que circulan públicamente traen tipo de lesión
(nódulo, calcificación, distorsión), edad, densidad y benigno/maligno, pero **no
forma ni margen**.

Queda pendiente confirmar si existe una copia institucional con descriptores
morfológicos. Si la hubiera, BCDR vuelve a ser candidata fuerte.

## SIME

Convenio con el centro médico. Mamografías anonimizadas con informes
radiológicos en español. Acceso pendiente de confirmar. Sería el activo
diferenciador del proyecto, porque no existe ningún conjunto público que
empareje imagen e informe en español.
