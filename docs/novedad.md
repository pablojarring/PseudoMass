# Búsqueda bibliográfica documentada: antecedentes por tema

Fecha de la búsqueda: 2026-11-11.

Propósito: documentar, para cuatro temas de la tesis (cascada detector -> segmentador de masas en mamografía, entrenada en CBIS-DDSM), qué existe en la literatura revisada por pares y qué no se encontró en la búsqueda. Este documento NO afirma que nada de la tesis sea nuevo; solo registra "no se encontró X en la búsqueda (consultas usadas, fecha)". Una ausencia en esta búsqueda no prueba ausencia en la literatura.

## Método y reglas aplicadas

- Bases/servicios consultados (todos por API o buscador web, 2026-11-11): API de Crossref (`query.bibliographic` y `works/<DOI>`), OpenAlex, Semantic Scholar (API de grafo), PubMed (E-utilities) y un buscador web genérico (modo estándar y extendido). Google Scholar NO se consultó directamente (no es accesible de forma automatizada); la cobertura equivalente se intentó con los servicios anteriores.
- Solo se tabulan fuentes revisadas por pares (Elsevier, IEEE, Springer, Nature, ACM, AAAI, CVPR/ICCV/MICCAI-workshops, NeurIPS, MDPI, PLOS, SPIE, SCITEPRESS). Los preprints (arXiv/medRxiv) no se usan como fuente; si el trabajo solo está en arXiv se indica "solo preprint, no citable".
- Verificación Crossref: para cada DOI de las tablas se consultó `https://api.crossref.org/works/<DOI>` y se comprobaron título, autores y año. Columna "Crossref" = "sí" cuando coinciden. Los trabajos de actas oficiales sin DOI (ICLR, PMLR/COPA) se marcan "sin DOI" y se verificaron en la página oficial de actas.
- Cifras: solo las que figuran en el resumen leído (resumen de Crossref, OpenAlex, Semantic Scholar, PubMed o página del editor/actas, según se indica). Cuando no se pudo leer el resumen, la fila no lleva cifras y se lista aparte.
- Términos de dataset: CBIS-DDSM = película digitalizada; INbreast, VinDr-Mammo, CMMD/TOMPEI-CMMD y CDD-CESM = mamografía digital (CDD-CESM es mamografía espectral con contraste, low-energy + sustraída).

### Referencias de los conjuntos de datos (verificadas en Crossref)

| Referencia | DOI | Revista/año | Qué es | Crossref |
|---|---|---|---|---|
| Lee et al. (CBIS-DDSM) | 10.1038/sdata.2017.177 | Scientific Data, 2017 | Versión curada y estandarizada de DDSM, con segmentaciones de masas actualizadas | sí |
| Nguyen et al. (VinDr-Mammo) | 10.1038/s41597-023-02100-7 | Scientific Data, 2023 | Conjunto vietnamita de mamografía digital con anotaciones a nivel de mama y de lesión | sí |
| Khaled et al. (CDD-CESM) | 10.1038/s41597-022-01238-0 | Scientific Data, 2022 | Base de mamografía espectral con contraste; el resumen cita 2006 imágenes y 310 imágenes con masa; incluye anotación de segmentación | sí |
| Moreira et al. (INbreast) | 10.1016/j.acra.2011.09.014 | Academic Radiology, 2012 (19(2):236-248; versión en línea 2011) | Base portuguesa de mamografía digital (115 casos, 410 imágenes) con contornos de especialistas; equipo único: MammoNovation Siemens FFDM, detector de selenio amorfo, píxel de 70 µm, 14 bits (p. 6: «the acquisition equipment was the MammoNovation Siemens FFDM, with a solid-state detector of amorphous selenium, pixel size of 70 mm (microns), and 14-bit contrast resolution»; el «mm» es la extracción de «µm» del PDF). Título completo del PDF: «INbreast: Toward a Full-field Digital Mammographic Database»; en Crossref figura solo como «INbreast». PDF leído en `/home/pdjarrin/Datasets/INbreast_kaggle/INbreast Release 1.0/inbreast.pdf` | sí (título abreviado) |
| CMMD / TOMPEI-CMMD | sin DOI de revista encontrado | colecciones TCIA | Mamografía china; Vicentini et al. 2026 (tabla del tema a) la usa con máscaras de radiólogos | no verificado (no es artículo) |

---

## Tema (a): cascada detección + segmentación de masas, entrenada en película (CBIS-DDSM), evaluada con Dice en varias bases digitales externas

Consultas usadas (2026-11-11):
- Crossref: "YOLO-LOGO transformer-based YOLO segmentation breast mass detection segmentation digital mammograms"; "mass detection segmentation mammogram cascade detector segmenter CBIS-DDSM"; "cross-dataset evaluation mammogram mass segmentation CBIS-DDSM INbreast generalization"; "external validation breast mass segmentation mammography deep learning multiple public datasets Dice"; "domain generalization mammography segmentation unseen vendor"; "VinDr-Mammo CMMD external test mass detection deep learning"; "CBIS-DDSM trained model tested CMMD VinDr-Mammo generalization"; "CMMD mammography mass segmentation deep learning".
- Buscador web (extendido): "mammography mass segmentation trained on CBIS-DDSM evaluated on external datasets INbreast VinDr-Mammo CMMD generalization Dice journal"; "mammogram mass detection segmentation two-stage detector then segmentation cross-dataset external validation digital mammography domain shift film".
- PubMed (por DOI) para recuperar resúmenes.

| Referencia corta | DOI | Revista/año | Qué hace | Cifra clave (del resumen) | Crossref |
|---|---|---|---|---|---|
| Betancourt Tarifa et al. | 10.1007/s12652-023-04517-9 | J. Ambient Intell. Humaniz. Comput. 14(3), 2023 | Detección de masas con Swin Transformer; conjunto de detectores transformer + convolucionales fusionado con Weighted Boxes Fusion (WBF). Solo detección (sin segmentación); OMI-DB, mamografía digital (resumen leído en la página del editor) | Mejor transformer: TPR 75.7 % a 0.1 FP/imagen; con WBF: 78.1 % | sí |
| Su et al. (YOLO-LOGO) | 10.1016/j.cmpb.2022.106903 | Comput. Methods Programs Biomed. 221, 2022 | Cascada de dos pasos: YOLOv5L6 detecta y recorta; rama global/local de transformadores segmenta. Probado en dos bases independientes (CBIS-DDSM e INbreast) | CBIS-DDSM: TPR 95.7 %, mAP 65.0 % (detección); F1 74.5 %, IoU 64.0 % (segmentación) | sí |
| Al-antari et al. | 10.1016/j.ijmedinf.2018.06.003 | Int. J. Med. Inform. 117, 2018 | Sistema integrado YOLO (detección) + FrCN (segmentación) + CNN (clasificación); solo INbreast con validación cruzada de 4 particiones | Dice 92.69 % en INbreast | sí |
| Yan et al. | 10.1016/j.bbe.2021.03.005 | Biocybern. Biomed. Eng. 41, 2021 | Cascada detector multiescala + codificador-decodificador anidado sobre mamografía completa, sin intervención del usuario; entrenado con INbreast y CBIS-DDSM | Dice 80.44 % en test de INbreast | sí |
| Manolakis et al. | 10.1007/s10278-025-01471-0 | J. Imaging Inform. Med. 38, 2025 | Cascada YOLOv5 nano + SegNet ligera (20 k parámetros); resultados por base | CBIS-DDSM: Dice 89.4 %, mAP@50 50.3 %; INbreast: Dice 87.0 %, mAP@50 68.2 % | sí |
| Zambrano et al. (MassSeg) | 10.3390/life16040653 | Life 16, 2026 (MDPI) | Cascada YOLOv11 + refinamiento Chan-Vese; entrenada y evaluada en dos bases públicas con el mismo protocolo | Dice 0.721 (dINbreast) y 0.700 (dCBIS) | sí |
| Abudukelimu et al. (DVF-YOLO-Seg) | 10.1177/20552076251374192 | Digital Health 11, 2025 | Detector YOLOv10 mejorado cuyas cajas son prompts de VRP-SAM; evaluado en el subconjunto curado de DDSM | Dice 80.2 %, precisión 79.7 %, recall 81.5 % | sí |
| El-Banby et al. | 10.1007/s40747-024-01532-x | Complex Intell. Syst. 10, 2024 | U-Net con preprocesado; probado en INbreast y en CBIS-DDSM (el resumen no indica entrenamiento en una base y prueba en otra) | Dice 85.61 % (INbreast) y 87.98 % (CBIS-DDSM) | sí |
| Garrucho et al. | 10.1016/j.artmed.2022.102386 | Artif. Intell. Med. 132, 2022 | Estudio de generalización de dominio en detección de masas (8 detectores, incluidos transformers) entrenados en un dominio y probados en cinco dominios no vistos, mamografía digital; propone un flujo de entrenamiento de una sola fuente | El resumen no da cifras; reporta mejor generalización que transfer learning en 4 de 5 dominios | sí |
| Ferreira et al. | 10.1109/access.2026.3693553 | IEEE Access 14, 2026 | Efecto del preprocesado y del fabricante del equipo en clasificación con CBIS-DDSM (película digitalizada) y VinDr-Mammo (digital) | ROC máx. entre 0.91 (IMS Giotto, ResNet18) y 0.62 (Siemens, EfficientNet-B3) según fabricante | sí |
| Zepeda-Reyes et al. (Mass-Bench) | 10.3390/math14122080 | Mathematics 14, 2026 (MDPI) | Banco multi-base armonizado (CBIS-DDSM, INbreast, VinDr-Mammo, DMID); detección de masas estratificada por densidad | AUC hasta 0.943 en detección con YOLO; el rendimiento baja al aumentar la densidad | sí |
| Shen et al. | 10.1038/s41598-019-48995-4 | Sci. Rep. 9, 2019 | Clasificación de mamografías de imagen completa; entrenada en CBIS-DDSM y transferida a INbreast con ajuste fino parcial (clasificación, no segmentación) | AUC por imagen 0.88 (modelo único) / 0.91 (4 modelos) en CBIS-DDSM; 0.95 / 0.98 en INbreast | sí |
| Baccouche et al. (Connected-UNets) | 10.1038/s41523-021-00358-x | npj Breast Cancer 7, 2021 | Segmentación de masas con dos U-Net conectadas; evaluada por separado en CBIS-DDSM, INbreast y una base privada | Dice 89.52 % (CBIS-DDSM), 95.28 % (INbreast), 95.88 % (privada) | sí |
| Oza et al. | 10.1016/j.procs.2024.04.236 | Procedia Comput. Sci. 235, 2024 | Compara normalizaciones para segmentación de masas; entrena Attention U-Net con INbreast y CSAW-S y hace análisis entre bases | El resumen no da cifras de Dice; concluye que el método de normalización afecta al rendimiento y a la generalización | sí |
| Vicentini et al. | 10.3390/diagnostics16203289 | Diagnostics 16, 2026 (MDPI) | Mask R-CNN para segmentación de masas con CSAW-CC y TOMPEI-CMMD; comparado con métodos clásicos y MedSAM (sin reentrenar) | Dice medio 0.87, IoU 0.77, BBox AP 0.80, Segm AP 0.58 | sí |

Detectado pero no tabulado por no poder leer el resumen: Kalpana y Thilagamani, "TOMPEI-CMMD: An adaptive radiological feature analysis using unitary U-net for high-precision mammography segmentation", Neurocomputing 662, 2026, DOI 10.1016/j.neucom.2025.131982 (Crossref: sí coincide título/autores/año; el editor bloqueó la lectura del resumen, no se citan cifras). Xiong et al., "Mammo-SAM", LNCS 2023, DOI 10.1007/978-3-031-45673-2_18 (Crossref: sí; resumen no accesible, no se citan cifras).

Solo preprint, no citable (hallados y descartados como fuente): estudio de segmentación ligera con caída de Dice entre bases (arXiv 2604.23899); VersaMammo, modelo fundacional con Dice en CBIS-DDSM e INbreast (arXiv 2509.20271). La versión arXiv 2201.11620 de Garrucho et al. corresponde al artículo de revista tabulado.

**Qué queda abierto.** En esta búsqueda: (1) hay cascadas detector -> segmentador de masas (Su 2022, Al-antari 2018, Yan 2021, Manolakis 2025, Zambrano 2026, Abudukelimu 2025), pero las que reportan Dice lo hacen sobre CBIS-DDSM e INbreast evaluadas dentro de cada base (o entrenadas con ambas), y el resumen no declara entrenar solo en CBIS-DDSM y evaluar Dice en otras bases. (2) Los estudios explícitos de generalización entre dominios en mamografía son de detección (Garrucho 2022, con bases digitales) o de clasificación (Shen 2019, CBIS-DDSM a INbreast con ajuste fino; Ferreira 2026, CBIS-DDSM frente a VinDr-Mammo). (3) No se encontró un trabajo que evalúe una cascada entrenada en película (CBIS-DDSM) con Dice en varias bases digitales externas, en concreto VinDr-Mammo, CMMD/TOMPEI-CMMD y CDD-CESM, con una sola configuración sin ajuste fino. Vicentini 2026 usa TOMPEI-CMMD pero sin entrenar en película. El conjunto de detectores CNN + transformer con WBF ya existe para detección (Betancourt Tarifa 2023, sobre OMI-DB) y no incluye segmentación. Cobertura: la búsqueda fue por API y buscador, con un número limitado de consultas; no es una revisión sistemática.

---

### Nota del 13/11/2026 (resultado propio que cae en el tema (a); no cambia el estado de la búsqueda)
exp041 mide el caso de este tema: detector de película + cajas de VinDr, Dice de cascada en TOMPEI val_ext 0,741 frente a 0,670 del campeón
(`docs/diseno_detector_digital.md`). El antecedente directo es Garrucho et al. (fila de la tabla de arriba): generalización de dominio en
**detección**, sin Dice de cascada ni segmentación. Antes de llamar aporte al resultado hay que repetir la búsqueda con estas consultas, que
aún no se han hecho: "film digital mammography joint training mass detection external validation", "VinDr-Mammo CBIS-DDSM combined training
detection generalization", "screen-film to full-field digital domain shift mass segmentation cascade".

### Búsqueda del 13/11/2026, ronda de las 20:00: entrenamiento conjunto película + digital para detección (H4)
Consultas (Crossref `query.bibliographic`, más una búsqueda web estándar): "film digital mammography joint training mass detection external
validation"; "VinDr-Mammo CBIS-DDSM combined training detection generalization"; "screen-film to full-field digital domain shift mass detection
deep learning"; "multi-dataset training mammography lesion detection cross-vendor generalization"; "digitized screen-film mammograms transfer
full-field digital mammography deep learning detection"; "mass detection mammography domain generalization multi-source training unseen digital
dataset Faster R-CNN"; "combining screen-film and digital mammograms training deep learning performance". Resúmenes leídos en PubMed o Crossref.

| Referencia corta | DOI | Revista/año | Qué hace | Cifra o conclusión (del resumen) | Crossref |
|---|---|---|---|---|---|
| Kallenberg y Karssemeijer | 10.1088/0031-9155/53/23/015 | Phys. Med. Biol. 53, 2008 (IOP) | CAD clásico de masas: convierte la imagen digital a un aspecto de película (relación exposición-densidad óptica) y entrena con película para usarlo en digital | Con la base de película completa (348 casos anormales, 810 normales), entrenar con película supera a entrenar con las pocas digitales; "un CAD de película puede usarse en digital sin reentrenar" | sí |
| Agarwal et al. | 10.1117/1.JMI.6.3.031409 | J. Med. Imaging 6, 2019 (SPIE) | CNN por parches: entrena en CBIS-DDSM y transfiere (ajuste fino, CV de 5 partes) a INbreast | TPR 0,98 ± 0,02 a 1,67 FP/img en INbreast frente a 0,91 ± 0,07 a 2,1 FP/img desde ImageNet | sí |
| Agarwal et al. | 10.1016/j.compbiomed.2020.103774 | Comput. Biol. Med. 121, 2020 (Elsevier) | Faster R-CNN entrenado en OMI-DB (digital, Hologic) y transferido con ajuste fino a GE e INbreast | TPR 0,93 a 0,78 FP/img (Hologic); 0,91 ± 0,06 a 1,69 FP/img (GE) | sí |
| Hwang et al. | 10.3389/fradi.2023.1181190 | Front. Radiol. 3, 2023 (Frontiers; **fuera de la lista de editoriales aceptadas**, se anota como evidencia en contra) | Clasificación de anormalidad: EMBED (digital) solo frente a EMBED + CBIS-DDSM + DDSM (película), prueba en EMBED | Añadir película **degrada** de forma significativa el clasificador en digital | sí |

Ya tabulados arriba y pertinentes: Garrucho et al. 2022 (10.1016/j.artmed.2022.102386, generalización de dominio en detección de masas con
bases digitales) y Ferreira et al. 2026 (10.1109/access.2026.3693553, CBIS-DDSM frente a VinDr-Mammo, clasificación; sin resumen en Crossref).
Solo preprint, no citable: arXiv 2503.19945 (película y digital entrenados por separado) y arXiv 2508.15452 (BatchNorm y cambio de dominio en
mamografía, relacionado con A5). IOP y SPIE no están en la lista de editoriales de la regla 11: confirmar con Pablo si se aceptan.

**Lectura crítica.** (1) La pregunta "¿sirve la película para entrenar un detector que se usa en digital?" tiene al menos 18 años (Kallenberg 2008,
con conversión de curva tonal, antecedente directo también de A6). (2) Los trabajos con redes profundas resuelven película → digital con **ajuste
fino en la base digital de destino** y validación cruzada dentro de ella (Agarwal 2019, 2020): la base de destino aporta etiquetas. (3) Mezclar
película y digital en el entrenamiento se estudió en clasificación con resultado **contrario** al nuestro (Hwang 2023: la película daña en digital);
aquí la dirección es la inversa (lo digital ayuda a un modelo de película medido en digital **ajeno**, y no daña en película).
**Qué queda abierto en esta búsqueda** (no es una revisión sistemática; no se afirma novedad): no se encontró un trabajo que (a) entrene un detector
de masas con película (máscaras y cajas) más **solo cajas** de una base digital, (b) lo evalúe **sin ajuste fino** en bases digitales de otros
equipos y países que no aportan ninguna etiqueta (TOMPEI-CMMD, CDD-CESM), y (c) mida el efecto en el **Dice de la cascada** detector → segmentador.
Redacción prudente para la tesis: "supervisión mixta (máscaras de película, cajas digitales) para una cascada evaluada en digital externo";
citar Kallenberg 2008, Agarwal 2019/2020, Garrucho 2022 y, si el tutor acepta la editorial, Hwang 2023 como resultado opuesto en clasificación.

### Búsqueda del 15/11/2026 (planificador semanal): adaptación película → digital sin etiquetas, y fuentes de los modelos usados

Consultas (Crossref `query.bibliographic`, artículos de revista, desde 2021-2024 según la consulta): "film digital mammography domain adaptation mass
segmentation"; "unsupervised domain adaptation breast mass segmentation mammograms cross-domain"; "cross-dataset generalization mammography mass
segmentation CBIS-DDSM VinDr-Mammo"; "Segment Anything pseudo-labels mammography mass segmentation weakly supervised bounding box"; "box-supervised
breast mass segmentation mammograms Segment Anything pseudo masks"; "VinDr-Mammo bounding boxes pseudo masks segmentation foundation model";
"mammography lesion segmentation box annotations foundation model distillation student"; "MedSAM mammography mass segmentation box prompt evaluation";
"TOMPEI-CMMD mass segmentation". Resúmenes leídos en OpenAlex o Crossref.

| Referencia corta | DOI | Revista/año | Qué hace | Cifra o conclusión (del resumen) | Crossref |
|---|---|---|---|---|---|
| Nguyen et al. | 10.1109/access.2026.3718017 | IEEE Access 14, 2026 | Adaptación de dominio **no supervisada** para **detección de masas** entre película digitalizada (CBIS-DDSM) y digital (VinDr-Mammo), con EfficientDet-D0: aumento DehazeBlend + discriminadores de dominio a nivel de imagen y de instancia | AP50 0,439 en CBIS-DDSM → VinDr y 0,403 en VinDr → CBIS-DDSM. **Texto completo leído el 18/11/2026** (sección "P6: textos completos"); aquí solo el resumen | sí (título, 6 autores, año; resumen en OpenAlex; recomprobado el 18/11) |
| Bi y Wang | 10.3233/jifs-202630 | J. Intell. Fuzzy Syst. 42, 2022 (IOS Press/SAGE; **fuera de la lista de editoriales**) | Adaptación de dominio no supervisada para **segmentación de masas** entre CBIS-DDSM e INbreast con red convolucional de grafos hiperbólica | "Exactitud de segmentación" 89,1 % y 80,7 % con CBIS-DDSM e INbreast como origen (el resumen no dice Dice ni si parte de región anotada) | sí |
| Ali et al. | 10.3389/fdgth.2026.1715858 | Front. Digit. Health 8, 2026 (Frontiers; **fuera de la lista**) | Clasificación benigno/maligno, aprendizaje federado frente a centralizado entre CBIS-DDSM (película) y VinDr-Mammo (digital) | Con heterogeneidad película-digital el federado se mantiene en digital (AUC ≈ 0,91-0,95) y cae en película (AUC ≈ 0,53-0,62) | sí |

**Qué cambia en la lectura de los temas (a) y (b).** (1) El par exacto de H4 (CBIS-DDSM película + VinDr digital, detección de masas) **ya está
publicado** en 2026 con adaptación no supervisada (Nguyen et al.): no usa etiquetas digitales y se evalúa en el propio VinDr. Debe citarse como el
antecedente más cercano del detector (**precisión del 18/11, tras leer el texto completo: no entrena con película y cajas digitales a la vez; ver "P6: textos completos"**) y la tesis tiene que decir en qué difiere: H4 usa las **cajas** de VinDr (supervisión débil respecto de la
cascada, no adaptación sin etiquetas), se evalúa en bases digitales **terceras** (TOMPEI-CMMD, CDD-CESM) que no aportan nada al entrenamiento, y mide
el efecto en el **Dice de la cascada**. La comparación sin etiquetas que ya tenemos es A5 (AdaBN, exp043: +0,088 de sensibilidad en detectores de
solo película, sin alcanzar a los entrenados con cajas); conviene presentarla como "línea base de adaptación sin etiquetas" junto a esta cita.
(2) La adaptación película → digital para **segmentación** de masas también existe (Bi y Wang 2022, CBIS-DDSM ↔ INbreast, sin etiquetas de destino);
la frase del tema (a) "no se encontró ... entrenar en CBIS-DDSM y evaluar en otras bases" debe leerse acotada: no se encontró con **cascada completa**
(detector + segmentador), **varias** bases digitales externas y sin ajuste en destino. (3) Sigue sin encontrarse: pseudo-máscaras de un modelo
fundacional a partir de cajas en mamografía para adaptar película → digital (A16). No se afirma novedad; la redacción del 14/11 se mantiene.

**Fuentes de los modelos y técnicas usados en A5, A7, A13, A14 y A16 (regla 11; verificadas hoy en Crossref: título, autores, año).**

| Qué | Referencia | DOI | Crossref |
|---|---|---|---|
| SAM ViT-L (maestro `saml`, A14) | Kirillov et al., "Segment Anything", ICCV 2023 (IEEE) | 10.1109/ICCV51070.2023.00371 | sí |
| MedSAM (maestro `medsam`, A14) | Ma et al., "Segment anything in medical images", Nat. Commun. 2024 | 10.1038/s41467-024-44824-z | sí |
| Mammo-CLIP (codificador de los detectores) | Ghosh et al., MICCAI 2024, LNCS (Springer) | 10.1007/978-3-031-72390-2_59 | sí |
| AdaBN (A5) | Li et al., Pattern Recognition 2018 (Elsevier) | 10.1016/j.patcog.2018.03.005 | sí |
| FDA (A7) | Yang y Soatto, CVPR 2020 (IEEE) | 10.1109/CVPR42600.2020.00414 | sí |
| **SAM 2 / SAM 2.1 (maestro del candidato, A16)** | Ravi et al., "SAM 2: Segment Anything in Images and Videos" | **sin DOI de editorial**: Crossref no devuelve el artículo y OpenAlex solo registra el preprint (arXiv 2408.00714) | **no** |

**Aviso (regla 11).** El maestro del segmentador candidato (SAM 2.1-L) no tiene hoy una fuente que cumpla la regla: solo consta como preprint en los
índices consultados; si figura en actas de ICLR 2025 habría que verificarlo en la página oficial de actas (como se hizo con Conformal Risk Control) y
Pablo/Noel tendrían que aceptar esa sede, que no está en la lista. Alternativa con fuente citable: SAM ViT-L (ICCV 2023), cuyo brazo `saml` (4 semillas)
está entrenado y evaluado (`exp054_pseudo_sam/eval6b.log`, 15/11): rinde como SAM 2.1 en TOMPEI val_ext (+0,011 frente a +0,011 sobre `ev4`). De paso: MassSeg (10.3390/life16040653), la referencia de
Dice en CBIS, tiene entre sus autores a Pérez-Pérez y Baldeon-Calisto (verificado en Crossref): si es el grupo del tutor, es la comparación que el
tribunal conocerá mejor y conviene pedirle a Noel el protocolo exacto (partición, región anotada o cascada) antes de la tabla final.

## Tema (b): segmentación de masas supervisada solo con cajas (box-supervised / pseudo-máscaras maestro-alumno)

Consultas usadas (2026-11-11):
- Crossref: "BoxInst high-performance instance segmentation with box annotations"; "weakly supervised instance segmentation bounding box tightness prior"; "box-supervised medical image segmentation bounding box annotations only"; "weakly supervised breast mass segmentation mammography bounding box"; "weakly supervised mammography lesion segmentation image-level labels class activation"; "Constrained-CNN losses for weakly supervised segmentation"; "box supervised segmentation teacher student pseudo masks medical"; "projection loss bounding box weak supervision segmentation lung nodule tumor"; "Semi- and weakly-supervised learning for mammogram mass segmentation with limited annotations"; "BoxTeacher ..."; "Box2Mask ..."; "BoxLevelSet weakly supervised instance segmentation"; "bounding box supervised tumor segmentation medical images tightness pairwise loss"; "box-supervised lesion segmentation MedSAM pseudo-labels mammography OR breast"; "semi-supervised lesion segmentation using bounding box annotations mammography".
- Buscador web (extendido): "weakly supervised mass segmentation mammograms using only bounding box annotations deep learning"; "breast lesion mammography segmentation Segment Anything box prompt pseudo-labels weakly supervised CBIS-DDSM INbreast"; "Segment Anything mammography breast mass segmentation box prompt fine-tuning MedSAM ...".

| Referencia corta | DOI | Revista/año | Qué hace | Cifra clave (del resumen) | Crossref |
|---|---|---|---|---|---|
| Tian et al. (BoxInst) | 10.1109/cvpr46437.2021.00540 | CVPR 2021 | Segmentación de instancias solo con cajas: término sustituto que compara proyecciones de la caja y de la máscara predicha + pérdida de pares por color | 33.2 % mask AP en COCO test-dev sin máscaras (39.1 % con supervisión completa) | sí |
| Cheng et al. (BoxTeacher) | 10.1109/cvpr52729.2023.00307 | CVPR 2023 | Maestro genera pseudo-máscaras con puntaje de calidad; alumno con pérdidas robustas al ruido | 35.0 y 36.5 mask AP (ResNet-50/101) en COCO | sí |
| Li et al. (Box2Mask) | 10.1109/tpami.2024.3363054 | IEEE TPAMI 46, 2024 | Evolución de conjuntos de nivel (level set) integrada en la red con supervisión solo de cajas; incluye imágenes médicas entre cinco bancos | 42.4 % mask AP en COCO (Swin-L) | sí |
| Mahani et al. | 10.1109/isbi52829.2022.9761558 | IEEE ISBI 2022 | Segmentación médica con solo cajas; pérdida guiada por incertidumbre + restricción CRF; lesiones de piel (dermoscopia) | Supera a DeepCut y GrabCut en Dice (el resumen no da cifra) | sí |
| Wang y Xia | 10.1016/j.compbiomed.2023.107913 | Comput. Biol. Med. 169, 2024 | Segmentación con cajas ajustadas o laxas mediante MIL con transformación polar; dos bases públicas (resumen leído en PubMed) | Resumen sin cifra explícita; evalúa con Dice a distintos niveles de precisión de la caja | sí |
| Xiong et al. | 10.1109/isbi56570.2024.10635566 | IEEE ISBI 2024 | Segmentación de masas en mamografía con pocas muestras fuertemente etiquetadas y muchas débilmente etiquetadas; CBIS-DDSM e INbreast. El resumen no especifica el tipo de etiqueta débil | Sin cifras en el resumen | sí |
| Sun y Ji (AAWS-Net) | 10.1371/journal.pone.0256830 | PLOS ONE 16, 2021 | Maestro-alumno con anotaciones débiles para segmentación de masas; CBIS-DDSM | Sin cifras en el resumen (menciona exactitud e IoU) | sí |
| Bakalo et al. | 10.1016/j.neucom.2020.09.037 | Neurocomputing 421, 2021 | Detección débil y semi-supervisada en mamografía a resolución completa, con red de doble rama; uso opcional de anotaciones locales (detección/clasificación, no segmentación) | Base multicéntrica de unas 3000 mamografías | sí |
| Abudukelimu et al. (DVF-YOLO-Seg) | 10.1177/20552076251374192 | Digital Health 11, 2025 | Cajas del detector como prompts de un segmentador SAM (no entrena el segmentador solo con cajas) | Dice 80.2 % en el subconjunto curado de DDSM | sí |
| Kervadec et al. | 10.1016/j.media.2019.02.009 | Med. Image Anal. 54, 2019 | Penalizaciones diferenciables de restricciones (tamaño de región, etiquetas de imagen) para supervisión débil en segmentación médica (contexto general; no usa cajas) | Sin cifra comparable | sí |

Detectado pero no tabulado por no poder leer el resumen: Zhong et al., "Bounding boxes for weakly-supervised breast cancer segmentation in DCE-MRI", Biomed. Signal Process. Control 105, 2025, DOI 10.1016/j.bspc.2025.107656 (Crossref sí; título indica supervisión por cajas en resonancia; resumen no accesible); Long et al., W-PolypBox, Biomed. Signal Process. Control 103, 2025, DOI 10.1016/j.bspc.2024.107418 (Crossref sí; resumen no accesible).

Sin DOI verificable: Hsu et al., "Weakly supervised instance segmentation using the bounding box tightness prior" (NeurIPS 2019) y BoxLevelSet (ECCV 2022) no aparecieron en Crossref; Kervadec et al., "Bounding boxes for weakly supervised segmentation: global constraints get close to full supervision" (MIDL 2020) se halló en arXiv/PMLR y no se verificó con DOI. No se tabulan.

Solo preprint, no citable: variantes con SAM y pseudo-etiquetas en ultrasonido e histopatología (arXiv 2311.11176, 2410.13621, 2510.15666).

**Qué queda abierto.** En esta búsqueda: los métodos con pérdida de proyección de caja y pseudo-máscaras maestro-alumno están establecidos en imágenes naturales (BoxInst, BoxTeacher, Box2Mask) y hay variantes con solo cajas en imagen médica (dermoscopia, pólipos, resonancia de mama). En mamografía se encontraron esquemas con supervisión débil o semi-supervisada (Xiong 2024, Sun y Ji 2021, Bakalo 2021) y detectores cuyas cajas sirven de prompt a SAM (Abudukelimu 2025), pero no se encontró en la búsqueda un trabajo que entrene un segmentador de masas de mamografía exclusivamente con cajas mediante pérdida de proyección de caja o pseudo-máscaras maestro-alumno y lo evalúe con Dice frente a máscaras de referencia en bases externas. Tampoco se encontró la comparación entre esa supervisión por cajas y la supervisión completa en CBIS-DDSM con transferencia a bases digitales.

### Búsqueda del 14/11/2026, ronda de las 14:00: pseudo-máscaras de un modelo fundacional (SAM) a partir de cajas anotadas, para adaptar el segmentador a digital (A16)

Consultas: buscador web (estándar): "Segment Anything box prompt pseudo-labels weakly supervised mass segmentation mammography bounding box annotations journal"; "SAM generated pseudo masks from bounding boxes train segmentation network medical image domain adaptation box-supervised Segment Anything breast lesion". Crossref (`query.bibliographic`): "Prompt learning with bounding box constraints for medical image segmentation Gaillochet"; "SAM-Driven Weakly Supervised Nodule Segmentation with Uncertainty-Aware Cross Teaching"; "Segment anything model pseudo labels bounding box weakly supervised medical image segmentation"; "Segment Anything pseudo-labels box prompt mammography mass segmentation"; "weakly supervised breast lesion segmentation Segment Anything bounding box pseudo masks ultrasound"; "foundation model pseudo-labels cross-domain mammography mass segmentation digital screen-film".

| Referencia corta | DOI | Revista/año | Qué hace | Crossref |
|---|---|---|---|---|
| Zhao et al. | 10.1109/isbi56570.2024.10635682 | IEEE ISBI 2024 | SAM como generador de pseudo-etiquetas para segmentar nódulos en ecografía: tres tipos de caja como indicación derivados de anotaciones de proporción, selección adaptativa de la pseudo-etiqueta y enseñanza cruzada con incertidumbre (resumen leído en Semantic Scholar) | sí (título, 6 autores, año) |
| Gaillochet et al. | 10.1109/tbme.2025.3582749 | IEEE Trans. Biomed. Eng. 73:359-368, 2026 | Aprendizaje de indicaciones para modelos fundacionales usando solo cajas anotadas, con restricciones derivadas de la caja y pseudo-etiquetas; varias modalidades médicas (resumen leído en Semantic Scholar) | sí (título, 5 autores, volumen, páginas) |

Solo preprint (no citables): BoxCell (SAM con supervisión de cajas en histopatología), arXiv 2603.06167 (ecografía de mama: cajas → SAM → pseudo-máscaras), arXiv 2505.08527 (adaptación sin fuente con MedSAM y cajas automáticas en órganos abdominales), arXiv 2409.20253.

**Qué queda abierto.** Usar SAM con cajas para fabricar pseudo-máscaras y entrenar con ellas un segmentador **es una técnica establecida** (Zhao 2024 en ecografía; Gaillochet 2026; varios preprints). A16 no es, por tanto, un método nuevo en sí. En esta búsqueda no se encontró su uso en mamografía para llevar un segmentador de masas de película a digital con las cajas de radiólogo de una base digital sin máscaras (VinDr) y evaluación en bases digitales externas. Si A16 resulta positiva, la redacción correcta es "aplicación de una técnica conocida a un hueco documentado", citando a Zhao 2024 y Gaillochet 2026, y el aporte sería la evidencia (control con elipse, comparación con H2 y con A15 como techo), no la técnica.

---

## Tema (c): predicción conforme / control de riesgo conforme para garantizar sensibilidad (recall) en detección de lesiones

Consultas usadas (2026-11-11):
- Crossref: "Conformal risk control Angelopoulos"; "Conformal risk control ICLR 2024"; "Distribution-free, risk-controlling prediction sets"; "Learn then Test: calibrating predictive algorithms to achieve risk control"; "conformal prediction mammography"; "conformal prediction medical image detection lesion false negative rate guarantee"; "conformal risk control object detection"; "conformal prediction object detection probabilistic guarantees"; "Confident object detection via conformal prediction and conformal risk control"; "conformal prediction breast cancer screening deep learning"; "risk-controlling prediction sets medical imaging polyp OR lesion"; "conformal semantic image segmentation post-hoc quantification of predictive uncertainty"; "uncertainty quantification conformal prediction mammography lesion".
- PubMed: `conformal prediction[tiab] AND mammograph*[tiab]` (0 resultados); `conformal[tiab] AND (mammogram*[tiab] OR mammography[tiab]) AND (detection[tiab] OR segmentation[tiab])` (3 resultados, ninguno sobre conformal prediction: eran de radioterapia conformada); `conformal risk control[tiab] AND (imaging[tiab] OR radiolog*[tiab])` (0 resultados).
- Buscador web (extendido y estándar): "conformal risk control medical image segmentation false negative rate guarantee polyp lesion journal"; "conformal prediction object detection bounding boxes recall guarantee medical imaging lesion detection distribution-free"; "conformal prediction breast cancer mammography lesion detection sensitivity guarantee risk control"; "conformal prediction mammograms deep learning uncertainty coverage guarantee breast density OR cancer detection".

| Referencia corta | DOI | Revista/año | Qué hace | Cifra clave (del resumen) | Crossref |
|---|---|---|---|---|---|
| Angelopoulos et al. (Conformal Risk Control) | sin DOI (actas ICLR 2024: https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html) | ICLR 2024 | Extiende la predicción conforme para controlar el valor esperado de cualquier pérdida monótona; ejemplos en visión que acotan la tasa de falsos negativos | Sin cifras; ajuste "tight up to an O(1/n)" según el resumen | sin DOI; verificada en actas oficiales |
| Bates et al. (RCPS) | 10.1145/3478535 | J. ACM 68, 2021 | Conjuntos de predicción con control de riesgo distribution-free: calibra con un conjunto de reserva para garantías de muestra finita; incluye segmentación de imágenes (conjunto de píxeles que contiene el objeto) | Sin cifras | sí |
| Angelopoulos et al. (Learn then Test) | 10.1214/24-aoas1998 | Ann. Appl. Stat. 19, 2025 | Reformula el control de riesgo como prueba de hipótesis múltiples; ejemplos: control de FDR en multietiqueta, control de IoU en segmentación de instancias, calibración de detectron2 y datos médicos tabulares | Sin cifras | sí |
| Angelopoulos y Bates (Gentle Introduction) | 10.1561/2200000101 | Found. Trends Mach. Learn. 16, 2023 | Introducción práctica a la predicción conforme y extensiones (salidas estructuradas, cambio de distribución, abstención) | Sin cifras | sí |
| Hulsman et al. | sin DOI (https://proceedings.mlr.press/v266/hulsman25a.html) | COPA 2025, PMLR 266:445-463 | Control de riesgo conforme aplicado a detección de nódulos pulmonares en cribado (LIDC-IDRI): permite cambiar falsos positivos por validez; la sensibilidad es comparable a la de radiólogos individuales con nódulos anotados por al menos tres | Resumen sin cifras (lectura del resumen en la página de actas) | sin DOI; verificada en actas oficiales |
| Yeh et al. (Conformal Risk Training) | 10.52202/085713-2355 | NeurIPS 2025 (vol. 38) | Control de riesgos tipo OCE (incluye CVaR) y ajuste de extremo a extremo; incluye control de la tasa de falsos negativos de clasificadores | Sin cifras en el resumen | sí |
| Andéol et al. | 10.1007/s43681-023-00400-7 | AI and Ethics 4, 2024 | Predicción conforme en detección de señales ferroviarias: corrige alto y ancho de las cajas para cumplir una probabilidad predefinida (no es medicina) | Sin cifras | sí |
| Mossina et al. | 10.1109/cvprw63382.2024.00361 | CVPR Workshops 2024 | Predicción conforme en segmentación semántica: conjuntos que incluyen la máscara real a un nivel de confianza dado | Sin cifras | sí |
| Fröhlich et al. (PersonalizedUS) | 10.1609/aaai.v39i27.35017 | AAAI 2025 (39) | Predicción conforme con cobertura local para riesgo de malignidad en ecografía de mama (clasificación, no mamografía ni detección) | Sensibilidad, especificidad y valores predictivos > 0.9; hasta 65 % menos biopsias en BI-RADS 4a/4b | sí |
| Dai et al. | 10.1109/cipae66821.2025.00090 | IEEE CIPAE 2025 | Control de calidad conforme para segmentación de instancias médica con umbral dependiente de un nivel de riesgo (conferencia de menor tamaño; conviene contrastar antes de citar) | Acota FDR marginalmente en test (el resumen no da valores) | sí |

Solo preprint, no citable: "Conformal Risk Control for Pulmonary Nodule Detection" existe también en arXiv 2412.20167, pero se cita la versión de actas COPA 2025 de la tabla; "Conformal Lesion Segmentation for 3D Medical Images" (arXiv 2510.17897; no se halló sede revisada); "Three Applications of Conformal Prediction for Rating Breast Density in Mammography" (arXiv 2206.12008, densidad de mama, no detección); "Conformal Risk Control" también circula en arXiv 2208.02814 (se cita ICLR 2024).

**Fundamento para la tarea T4 (umbral con control de riesgo conforme para sensibilidad >= 95 %).** Referencias verificadas que sirven de base: Angelopoulos et al., Conformal Risk Control (ICLR 2024, actas oficiales, sin DOI; control del valor esperado de una pérdida monótona; su resumen cita la cota de la tasa de falsos negativos), Bates et al., J. ACM 2021 (DOI 10.1145/3478535; control de riesgo con garantía de alta probabilidad calibrada en un conjunto de reserva) y Angelopoulos et al., Ann. Appl. Stat. 2025 (DOI 10.1214/24-aoas1998; calibración por hipótesis múltiples, con ejemplos en detección). Como antecedente de aplicación a detección de lesiones en imagen médica sirve Hulsman et al. (COPA 2025, PMLR 266, sin DOI). Nota de diseño (inferencia propia, no extraída de los resúmenes): para T4 conviene definir la pérdida como la fracción de masas de referencia sin ninguna caja predicha por encima del umbral (tasa de falsos negativos por lesión), de modo que "sensibilidad >= 95 %" equivale a riesgo <= 0.05; el control conforme estándar es marginal (promedio sobre el conjunto de calibración) y la variante de alta probabilidad de RCPS/Learn then Test acota además la variabilidad de la calibración. Las garantías requieren intercambiabilidad entre calibración y prueba, de modo que al pasar de película digitalizada a mamografía digital habría que calibrar el umbral en cada dominio o declarar que la garantía no se transfiere.

**Qué queda abierto.** En esta búsqueda: el control de riesgo conforme tiene fundamento teórico revisado por pares (Bates 2021, Angelopoulos 2024/2025) y aplicaciones a detección (ferrocarril, Andéol 2024), a nódulos pulmonares en CT (Hulsman 2025) y a clasificación mamaria en ecografía (Fröhlich 2025). No se encontró, en PubMed ni en Crossref ni en el buscador (consultas arriba), una publicación revisada por pares que aplique conformal risk control a la detección de masas en mamografía con una garantía de sensibilidad; lo más cercano en mamografía es un preprint sobre densidad mamaria. Tampoco se encontró una evaluación de cómo se degrada la garantía al calibrar en película digitalizada y probar en mamografía digital.

---

## Tema (d): búsqueda evolutiva / algoritmos genéticos / NAS sobre la tubería completa (conjunto de detectores, fusión, posprocesado, segmentador) en imagen médica

Consultas usadas (2026-11-11):
- Crossref: "Regularized evolution for image classifier architecture search Real"; "nnU-Net self-configuring method for deep learning-based biomedical image segmentation"; "C2FNAS coarse-to-fine neural architecture search 3D medical image segmentation"; "evolutionary neural architecture search medical image segmentation"; "genetic algorithm neural architecture search mammography"; "genetic algorithm ensemble selection deep learning medical image classification"; "evolutionary algorithm optimization weighted boxes fusion ensemble object detection"; "neural architecture search breast cancer mammogram classification"; "differential evolution ensemble weights medical image segmentation"; "evolutionary optimization of post-processing thresholds object detection pipeline"; "automated machine learning pipeline medical image segmentation evolutionary search hyperparameters"; "DEO-Fusion differential evolution ..."; "genetic algorithm hyperparameter optimization YOLO breast lesion detection mammography"; "evolutionary algorithm automated design full segmentation pipeline medical imaging AutoML"; "multi-objective evolutionary optimization detection ensemble sensitivity false positives per image medical".
- Buscador web (extendido): "genetic algorithm OR evolutionary search jointly optimizes detector ensemble, box fusion and post-processing parameters medical image lesion detection pipeline".

| Referencia corta | DOI | Revista/año | Qué hace | Cifra clave (del resumen) | Crossref |
|---|---|---|---|---|---|
| Real et al. (evolución regularizada) | 10.1609/aaai.v33i01.33014780 | Proc. AAAI Conf. Artif. Intell. 33(1), 2019, pp. 4780-4789 | Evolución regularizada (selección por torneo con propiedad de edad) para NAS en clasificación; produce AmoebaNet-A. Datos verificados en Crossref: autores Real, Aggarwal, Huang, Le; publicado 2019-07-17; título "Regularized Evolution for Image Classifier Architecture Search" | 83.9 % top-1 / 96.6 % top-5 en ImageNet (AmoebaNet-A escalado) | sí |
| Isensee et al. (nnU-Net) | 10.1038/s41592-020-01008-z | Nature Methods 18, 2021 | Configuración automática (preprocesado, arquitectura, entrenamiento y posprocesado) basada en reglas, no evolutiva | Supera a la mayoría de enfoques en 23 bases públicas de competiciones | sí |
| Yu et al. (C2FNAS) | 10.1109/cvpr42600.2020.00418 | CVPR 2020 | NAS de grueso a fino para segmentación médica 3D | Evalúa en 10 bases de Medical Segmentation Decathlon; sin cifra en el resumen | sí |
| Yang et al. (T-AutoML) | 10.1109/iccv48922.2021.00393 | ICCV 2021 | Búsqueda automática conjunta de arquitectura, hiperparámetros y aumentos de datos para segmentación de lesiones 3D | Sin cifras en el resumen | sí |
| Baldeon-Calisto y Lai-Yuen (EMONAS-Net) | 10.1016/j.artmed.2021.102154 | Artif. Intell. Med. 119, 2021 | NAS multiobjetivo con algoritmo evolutivo asistido por sustituto, para segmentación médica 3D (exactitud y tamaño) | Resumen leído en PubMed; sin cifra en el fragmento leído | sí |
| Wei et al. (EZUAS) | 10.1145/3638529.3654041 | GECCO 2024 | NAS evolutivo zero-shot con algoritmo genético para U-Net de segmentación médica | Búsqueda en unos 0.04 días de GPU | sí |
| Zhang et al. (EM-NAS) | 10.1145/3712255.3726641 | GECCO Companion 2025 | NAS evolutivo basado en celdas con algoritmo genético para segmentación médica | Sin cifras en el resumen | sí |
| Pascual-González et al. | 10.1016/j.compbiomed.2025.110697 | Comput. Biol. Med. 196, 2025 | Optimización evolutiva (CMA-ES) y bayesiana de hiperparámetros de detectores YOLO para lesiones en angiografía coronaria | F1 0.355 +/- 0.079 con CMA-ES (YOLOv8l) | sí |
| Wessels y van der Haar | 10.5220/0011648500003411 | ICPRAM 2023 (SCITEPRESS) | Algoritmo genético para ajustar pesos de CNN en clasificación de anormalidades en mamografía | AUC base de Xception: 72 % | sí |
| Mattikalli et al. | 10.1117/12.2612660 | SPIE Medical Imaging 2022 | Conjunto de detectores con fusión de cajas para detección universal de lesiones en CT (la fusión no se optimiza evolutivamente) | Precisión 65.17 % y sensibilidad 91.67 % a 4 FP/imagen | sí |
| Solovyev et al. (WBF) | 10.1016/j.imavis.2021.104117 | Image Vis. Comput. 107, 2021 | Método de fusión de cajas (Weighted Boxes Fusion) usado por Betancourt Tarifa 2023; el resumen del editor no fue accesible, la descripción procede de la sección de métodos de Betancourt Tarifa et al. | Sin cifras | sí |

Detectado pero no tabulado por no poder leer el resumen: Asif, "DEO-Fusion" (Biomed. Signal Process. Control 107, 2025, DOI 10.1016/j.bspc.2025.107853) y Bilal et al. (Applied Soft Computing 167, 2024, DOI 10.1016/j.asoc.2024.112366), ambos sobre pesos de conjunto por evolución diferencial en clasificación médica; Dar y Ganivada (Image Vis. Comput. 146, 2024, DOI 10.1016/j.imavis.2024.105018), conjunto con algoritmo genético en ecografía de mama. Los tres coinciden en Crossref (título/autores/año) pero sus resúmenes no se pudieron leer, por lo que no se citan cifras.

**Qué queda abierto.** En esta búsqueda: la evolución regularizada está confirmada (Real 2019, AAAI, con DOI) y existen NAS evolutivos para segmentación médica (EMONAS-Net, EZUAS, EM-NAS), AutoML conjunto de arquitectura/hiperparámetros/aumentos (T-AutoML), configuración automática de la tubería por reglas (nnU-Net), optimización evolutiva de hiperparámetros de un detector (Pascual-González 2025) y algoritmos genéticos para pesos o ajuste en mamografía y clasificación (Wessels 2023). No se encontró en la búsqueda (consultas arriba) un trabajo que aplique búsqueda evolutiva o genética de forma conjunta a toda la tubería de detección mamográfica (selección de detectores del conjunto, parámetros de fusión tipo WBF, umbrales de posprocesado y segmentador) y la evalúe en bases externas; los trabajos hallados optimizan una sola etapa (arquitectura, hiperparámetros o pesos de clasificación). El conjunto con WBF en mamografía existe pero con pesos elegidos por búsqueda en rejilla (Betancourt Tarifa 2023, según su sección de métodos).

---

## Antecedente que debe citarse en la tesis (conjunto CNN + transformer con WBF)

Betancourt Tarifa, Marrocco, Molinara, Tortorella y Bria, "Transformer-based mass detection in digital mammograms", J. Ambient Intell. Humaniz. Comput. 14(3):2723-2737, 2023, DOI 10.1007/s12652-023-04517-9. Crossref: título, cinco autores, volumen, número, páginas y año coinciden. Leído: resumen y sección de métodos en la página del editor (datos de OMI-DB, subconjunto Hologic, división por paciente 70-10-20; pesos de WBF por búsqueda en rejilla de 0.1 a 2 con paso 0.3; fusión de ocho detectores). Cifras del resumen: TPR 75.7 % a 0.1 FP/imagen para el mejor transformer, 78.1 % con WBF.

## Referencias descartadas o no verificadas

- Preprints (no citables): arXiv 2604.23899, 2509.20271, 2206.12008, 2510.17897, 2311.11176, 2410.13621, 2510.15666, 2208.02814, 2412.20167 (versión de actas COPA tabulada), 1910.13302 (WBF, versión de revista tabulada).
- Sin DOI verificable en Crossref: Hsu et al. (NeurIPS 2019), BoxLevelSet (ECCV 2022), Kervadec et al. (MIDL 2020), CRC (ICLR 2024, verificada en actas), Hulsman et al. (COPA 2025, verificada en actas).
- Resumen no accesible (verificadas en Crossref, sin cifras): 10.1016/j.neucom.2025.131982, 10.1007/978-3-031-45673-2_18, 10.1016/j.bspc.2025.107656, 10.1016/j.bspc.2024.107418, 10.1016/j.bspc.2025.107853, 10.1016/j.asoc.2024.112366, 10.1016/j.imavis.2024.105018, 10.1016/j.bspc.2024.106743 (Almaslukh 2024, diagnóstico de cáncer de mama con predicción conforme; resumen no leído).
- Fuera de alcance de las reglas: cualquier resumen leído solo en agregadores o en la versión arXiv de un trabajo que además existe en revista; en esos casos se usó el resumen de la versión de revista cuando fue accesible (WBF no lo fue; ver su fila).

---

## Fuentes por presentar a Noel (regla 11, desde el 15/11/2026)
Editoriales fuera de la lista inicial. Se pueden citar, siempre con la marca "[fuente no admitida de inicio: por presentar a Noel]".

| Referencia | DOI | Editorial | Para qué se usa |
|---|---|---|---|
| Kallenberg y Karssemeijer 2008 | ver sección del 13/11 | IOP | Antecedente histórico película → digital |
| Agarwal et al. 2019 | 10.1117/1.JMI.6.3.031409 | SPIE | CBIS-DDSM → INbreast con ajuste fino |
| Cha et al. 2020 | ver tema de inserción de lesiones | SPIE | Inserción de lesiones (A10) |
| Hwang et al. 2023 | ver sección del 13/11 | Frontiers | Resultado opuesto en clasificación |
| Abudukelimu et al. 2025 | 10.1177/20552076251374192 | SAGE | Cascada detector + SAM en DDSM |
| Bi y Wang 2022 | ver nota del 15/11 | fuera de lista | Adaptación película → digital en segmentación |
| Piaggio et al. 2012 (JAMA 308(24):2594-2604) | 10.1001/jama.2012.87802 | JAMA (AMA) | Guía de reporte de no inferioridad (usada en `docs/n1_potencia_ni.md`); verificada en Crossref el 19/11; resumen leído en PubMed (PMID 23268518); texto completo no leído |
| Tan y Le 2019, EfficientNet (ICML, PMLR 97:6105-6114) | sin DOI; https://proceedings.mlr.press/v97/tan19a.html | PMLR | Verificada el 19/11/2026 (registro y resumen leídos en PMLR). Codificador EfficientNet-B5 de los Faster R-CNN y de los U-Net `saml` (`docs/capitulo_metodos.md`, ref. [19]) |
| Platt 2000, Probabilities for SV Machines (*Advances in Large-Margin Classifiers*, pp. 61-74) | 10.7551/mitpress/1113.003.0008 | MIT Press | Verificada en Crossref el 19/11/2026. Calibración de Platt por miembro del conjunto (ref. [22]) |
| Niculescu-Mizil y Caruana 2005 (ICML, pp. 625-632) | 10.1145/1102351.1102430 | ACM | Verificada en Crossref el 19/11/2026 (resumen vía OpenAlex). Compara Platt con la isotónica; respaldo secundario de la calibración (ref. [23]) |
| Efron 1979, Bootstrap Methods: Another Look at the Jackknife (*Ann. Stat.* 7(1):1-26) | 10.1214/aos/1176344552 | Institute of Mathematical Statistics | Verificada en Crossref el 19/11/2026 (con resumen). Intervalos por bootstrap de pacientes (ref. [26]) |
| Holm 1979, A Simple Sequentially Rejective Multiple Test Procedure (*Scand. J. Stat.* 6(2):65-70) | sin DOI; JSTOR 4615733, https://www.jstor.org/stable/4615733 | Scandinavian Journal of Statistics (JSTOR) | Registro confirmado el 19/11/2026 solo en fuentes secundarias (la página de JSTOR no cargó; `10.2307/4615733` da 404). Corrección de Holm en los 9 contrastes de R1 (ref. [27]) |
| Chakraborty y Winter 1990, Free-response methodology (*Radiology* 174(3):873-881) | 10.1148/radiology.174.3.2305073 | RSNA | Verificada en Crossref y PubMed (2305073) el 19/11/2026, resumen leído. Fuente clásica de FROC/AFROC, secundaria a Chakraborty 2006 (Elsevier, admitida) (ref. [29]) |
| Bunch et al. 1977 (Proc. SPIE 127, pp. 124-135) | 10.1117/12.955926 | SPIE | Verificada en Crossref el 19/11/2026 (resumen vía OpenAlex). Origen histórico del enfoque de respuesta libre (ref. [30]). Discrepancia de fecha: Crossref 27/12/1977, la cita habitual 1978; sin resolver |
| Oquab et al. 2024, DINOv2 (TMLR) | sin DOI; OpenReview https://openreview.net/forum?id=a68SUt6zFt (no confirmado) | TMLR | Consultada el 19/11/2026: versión revisada por pares corroborada solo por registros secundarios; resumen leído en iclr.cc (póster ICLR 2025). Solo `exp056` (ref. [31]) |
| Field y Welsh 2007, Bootstrapping Clustered Data (*J. R. Stat. Soc. B* 69(3):369-390) | 10.1111/j.1467-9868.2007.00593.x | Oxford University Press | Verificada en Crossref el 20/11/2026 (resumen leído en Crossref y OpenAlex). Respalda el bootstrap por conglomerados (pacientes) de la sección 6.1 (ref. [33]); su teoría es de varianzas en matrices de una vía |
| Smith y Topin 2019, Super-convergence (*Proc. SPIE*) | 10.1117/12.2520589 | SPIE | Verificada en Crossref el 20/11/2026 (resumen leído en OpenAlex). Respalda la política OneCycle de los segmentadores (ref. [37]) |
| Heath et al. 2001, The Digital Database for Screening Mammography (IWDM 2000, pp. 212-218) | sin DOI ni ISBN | Medical Physics Publishing (no comprobado) | **No citada**: sin verificar en fuente primaria (consta en la lista de referencias de Lee et al. 2017). Para DDSM se cita Lee et al. 2017 |

## Lecturas de texto completo del 15/11/2026 (tarde)
- **Garrucho et al. 2022** (10.1016/j.artmed.2022.102386), leído el PDF: 8 detectores entrenados en OPTIMAM Hologic y probados en OPTIMAM
  Siemens, GE, Philips, INbreast y BCDR. Métrica: TPR a 0,75 FP/img, IC 95 %, AUC de la FROC con FP/img ∈ [0, 1]; acierto si IoU > 10 %.
  Mejor modelo sin datos del destino (tabla 5): INbreast 1,000 / AUC 0,98-0,99; BCDR 0,765 [0,704; 0,825] / AUC 0,68. Con ajuste fino en
  BCDR (tabla 8): 0,873 [0,821; 0,925]. No usa película, CBIS-DDSM, VinDr-Mammo ni CMMD.
- **MassSeg** (10.3390/life16040653), leído el PDF local: imágenes a 640 × 640; partición 90/10 (INbreast) y 70/30 (CBIS) propia, sin lista
  publicada; validación cruzada estratificada de 10 partes; confianza 0,4; IoU 0,5; Chan-Vese con radio 40 y 436 iteraciones. Datos: copias
  de Kaggle (`cheddad/miniddsm2`, `ramanathansp20/inbreast-dataset`). Sin enlace a código. No indica cómo cuentan en el Dice las masas no halladas.

---

## D3: Ribli 2018 y Yan 2021 a texto completo (16/11/2026)

**Verificación en Crossref (16/11, `works/<DOI>`; ambos son artículos de revista, no preprints).**
- Ribli, Horváth, Unger, Pollner y Csabai, "Detecting and classifying lesions in mammograms with Deep Learning", *Scientific Reports* 8:4165, 15/03/2018 (Nature, acceso abierto CC BY 4.0), DOI 10.1038/s41598-018-22437-z. Crossref: título y año coinciden.
- Yan, Conze, Quellec, Lamard, Cochener y Coatrieux, "Two-stage multi-scale breast mass segmentation for full mammogram analysis without user intervention", *Biocybernetics and Biomedical Engineering* 41(2):746-757, abril 2021 (Elsevier), DOI 10.1016/j.bbe.2021.03.005. Crossref: título, primer autor, volumen, número, páginas y año coinciden. Es el artículo que el plan cita como "Dice 0,804 en INbreast" (el resumen dice 80,44 %).

**Alcance de la lectura.**
- **Ribli: texto completo leído** (PDF de nature.com, 7 páginas). Las ubicaciones son página del PDF y sección.
- **Yan: NO se logró el texto completo.** ScienceDirect devuelve 403 y la copia de HAL (hal-03165824) está tras un reto antirrobot (Anubis); no se eludió. Solo se leyó el resumen (Crossref/OpenAlex). Existe una versión arXiv (2002.12079) con el mismo título: es preprint y no se usa como fuente. Todo lo que sigue de Yan lleva "(solo resumen)"; las celdas "no leído" hay que completarlas con el PDF del editor (Pablo o Noel, con acceso institucional). **Reintento del 18/11:** ver "P6: textos completos"; sigue sin copia legal accesible.

### Tabla

| Campo | Ribli et al. 2018 (texto completo) | Yan et al. 2021 |
|---|---|---|
| Tarea | Detección y clasificación de lesiones (Faster R-CNN, VGG16, Caffe), imagen completa; **sin segmentación** (p. 2-3, Methods) | Cascada de dos etapas: detector multiescala + codificador-decodificador con conexiones anidadas y densas; segmentación de masas en mamografía completa sin intervención (solo resumen) |
| Entrenamiento | DDSM (**película digitalizada**, 2620 exámenes, anotación a nivel de píxel; solo para entrenar) **más** un conjunto digital propio de Semmelweis (847 imágenes FFDM, 214 exámenes, 174 pacientes, Hologic LORAD Selenia, anotado a píxel por los autores, **no público**) (p. 2, Data). Preproceso de DDSM a densidad óptica con las curvas de calibración (p. 2) | INbreast **y** DDSM-CBIS (solo resumen). Cómo se reparte cada base: no leído |
| Evaluación | INbreast (digital, FFDM): 115 casos, se excluyen 8 (otros hallazgos, artefactos, cirugías previas o patología ambigua); solo lesiones **malignas** (se ignoran las benignas), convertidas a cajas (p. 2, Data). Además, AUC 0,85 en el DREAM Challenge (p. 1 y 5), sin anotación de lesión | INbreast (imágenes de prueba) (solo resumen). Si también se evalúa en CBIS: no leído |
| ¿Datos del destino en el entrenamiento? | **No**: INbreast solo se usa para prueba; sin ajuste fino ni validación cruzada en INbreast (p. 2, Data: "tested it on the public INbreast"). Matiz: el conjunto de Semmelweis es **digital**, de otro centro | **Sí**: INbreast está en el entrenamiento (solo resumen: "Trained on INbreast and DDSM-CBIS"); la prueba es una parte separada de INbreast. Partición (por paciente o no): no leída |
| Resolución de entrada | Lado largo < 2100 px y corto < 1700 px (reducción isotrópica); con 1400 × 1700 el AUC del reto fue 0,08 menor (p. 3, Methods) | No leída (el resumen dice "alta resolución, mamografías completas") |
| Definición de acierto de detección | Centro de la caja propuesta dentro de la caja anotada; no se usa IoU (p. 4, FROC analysis). IoU 0,1 solo en la supresión de no máximos y 0,5 en la RPN (p. 3) | No leída |
| FP/imagen y sensibilidad | Sensibilidad 0,9 con 0,3 FP/imagen (p. 5, Discussion: "90% ... 0.3 false positive marks per image"; p. 4: "10% ... were missed at this detection threshold"); con 3 FP/imagen se detectan todas las lesiones (p. 4, Fig. 3). El texto de la p. 4 escribe ".09 and .03" (errata evidente de 0,9 y 0,3); la cifra se apoya en la p. 5. Curva FROC por lesión, banda de 10 000 remuestreos (Fig. 3) | No leído |
| Cifra principal | AUC 0,95 por mama en INbreast, IC percentil 0,91-0,98 con 10 000 remuestreos (p. 3, Cancer classification, Fig. 2). Modelo único. Resultado del reto: AUC 0,85 (p. 1; el texto de la p. 5 escribe ".085") | **Dice medio 80,44 %** en las imágenes de prueba de INbreast (solo resumen) |
| Dice: ¿región anotada o cascada completa? ¿masas no halladas? | No aplica (no hay Dice) | Cascada completa desde la mamografía nativa (solo resumen: "handles mass segmentation from native full mammograms without any user intervention"). **Cómo se cuentan las masas no halladas en el 80,44 %: no leído** |
| Partición (por paciente) | No aplica a INbreast (conjunto de prueba entero, disjunto del entrenamiento); remuestreo por imágenes, sin indicar si se agrupa por paciente | No leída |
| Código público | Sí: código, modelo entrenado y plugin de OsiriX en https://github.com/riblidezso/frcnn_cad (p. 1, resumen); DDSM e INbreast públicos o a petición; el conjunto de Semmelweis no es público (p. 2, Data availability) | No leído |
| Editorial / fuente admitida | Nature (admitida) | Elsevier (admitida) |

Detalle útil de Ribli para comparar: INbreast se usa con ventana de contraste propia (recorte de niveles respecto de la moda, p. 2); el umbral de IoU de la RPN baja de 0,7 a 0,5 (p. 3); el entrenamiento dura 40 000 iteraciones (p. 3). Los autores advierten que los resultados sobre bases distintas "no son directamente comparables" con los de los CAD comerciales (p. 4). Limitación declarada: la detección solo se pudo evaluar en INbreast, por su tamaño pequeño (p. 5). No se da el número de lesiones de la prueba en el texto.

### Respuesta a la pregunta clave: ¿es Ribli el antecedente directo de H4?

**Casi, pero con un matiz que hay que decir.** Ribli entrena con DDSM (película) y evalúa en INbreast (digital) **sin ajuste fino ni ninguna imagen de INbreast** en el entrenamiento. Pero no entrena solo en película: añade un conjunto **digital propio** (Semmelweis, 847 imágenes Hologic con anotación a píxel) y, según el texto de la p. 2, el modelo se entrenó con ambos ("trained the model on DDSM and a dataset from Semmelweis"). El texto también dice que ese conjunto se usó para mejorar en la segunda fase del reto, y no aclara si el modelo de INbreast de las Figs. 2-3 lo incluye; la lectura natural es que sí, pero no está dicho. No hay ablación "solo película" frente a "película + digital", así que Ribli no mide el efecto de añadir datos digitales. Tampoco hace segmentación.

Por tanto: Ribli es el antecedente directo de "detector entrenado con película (+ algo de digital) y evaluado en digital sin datos del destino", y la tesis no puede presentar eso como novedad. No es el antecedente de lo que H4 mide: el **efecto causal** de añadir cajas digitales.

### Cómo acotar H4 (qué añadimos respecto de Ribli)

Lo que Ribli no hace y nosotros sí: (1) una **ablación controlada** (misma receta con y sin las cajas digitales de VinDr, con réplicas e intervalos pareados por paciente) que aísla el efecto de lo digital; (2) la supervisión digital es **solo cajas** (sin máscaras ni anotación a píxel); (3) la evaluación es en bases digitales **terceras** (TOMPEI-CMMD, CDD-CESM) que no aportan nada al entrenamiento, no en una sola base pública; (4) la métrica final es el **Dice de la cascada** detector -> segmentador, no solo detección; (5) se replica en varias familias de detectores. Respecto de Yan 2021: usa INbreast en el entrenamiento, así que su cifra no es una generalización a base externa.

Frase propuesta para la tesis: "Entrenar con mamografía digitalizada de película un detector que se usa en mamografía digital sin datos del destino no es nuevo (Ribli et al. 2018 lo hicieron con DDSM más un conjunto digital propio, evaluando en INbreast). Nuestra aportación es medir, con una ablación controlada, cuánto mejora la cascada de segmentación de masas al añadir solo las cajas de una base digital (VinDr-Mammo) a un detector entrenado en película, evaluada sin ajuste fino en bases digitales externas que no participan en el entrenamiento."

Evitar escribir: "primer detector entrenado en película y evaluado en digital sin ajuste" y "el primer trabajo que mezcla película y digital". Seguir citando también Kallenberg 2008, Agarwal 2019/2020, Garrucho 2022 y Nguyen 2026 (secciones del 13/11 y 15/11).

### Para la tabla de P6 (comparación con la literatura en la prueba de CBIS)
No existe todavía tabla de P6 en `docs/protocolo_prueba.md` (la sección 6, punto 4, es solo una instrucción) ni en `docs/resultados_tesis.md` (generado por `scripts/tablas_tesis.py`, no se edita a mano). Filas listas para pegar cuando se arme:

| Trabajo | Base de evaluación | Cifra | ¿Cascada completa o región anotada? | ¿Usa la base de destino en el entrenamiento? | Ubicación |
|---|---|---|---|---|---|
| Yan et al. 2021 (10.1016/j.bbe.2021.03.005) | INbreast (prueba) | Dice 80,44 % | Cascada completa (solo resumen); masas no halladas: no leído | Sí (INbreast + DDSM-CBIS) (solo resumen) | Resumen; texto del editor no accesible |
| Ribli et al. 2018 (10.1038/s41598-018-22437-z) | INbreast | Sensibilidad 0,9 con 0,3 FP/img (centro dentro de la caja); AUC 0,95 por mama. Sin Dice | Solo detección; no comparable con Dice | No (película + digital propio; INbreast solo en prueba) | p. 4-5, p. 3 y Figs. 2-3 |

---

## P6: textos completos de Nguyen 2026, YOLO-LOGO 2022 y Yan 2021 (18/11/2026)

**Verificación en Crossref (18/11, `works/<DOI>`; los tres son artículos de revista).** Título, autores, revista, volumen, páginas y año coinciden:
- Nguyen, Pham, Nguyen, Shih, Le y Wang, "Lightweight Unsupervised Domain Adaptation Framework for Mass Detection in Mammography", *IEEE Access* 14:121182-121194, 2026 (IEEE, acceso abierto, CC BY 4.0), DOI 10.1109/access.2026.3718017. Recibido el 12/07/2026, aceptado el 25/07/2026.
- Su, Liu, Xie y Hu, "YOLO-LOGO: A transformer-based YOLO segmentation model for breast mass detection and segmentation in digital mammograms", *Comput. Methods Programs Biomed.* 221:106903, junio 2022 (Elsevier), DOI 10.1016/j.cmpb.2022.106903.
- Yan, Conze, Quellec, Lamard, Cochener y Coatrieux, "Two-stage multi-scale breast mass segmentation for full mammogram analysis without user intervention", *Biocybern. Biomed. Eng.* 41:746-757, abril 2021 (Elsevier), DOI 10.1016/j.bbe.2021.03.005.
Las tres editoriales son de la lista admitida (IEEE, Elsevier); no se añade nada a "Fuentes por presentar a Noel".

**Alcance de la lectura.**
- **Nguyen: texto completo leído** (PDF de IEEE Xplore, `ielx8/.../11630699.pdf`, 13 páginas; las tablas 1-6 se miraron como imagen). Ubicaciones: página de la revista (121182-121194).
- **YOLO-LOGO: NO se logró el texto completo.** OpenAlex: `oa_status: closed`, sin repositorio; Europe PMC: "Subscription required"; ScienceDirect: 403; la API de Elsevier pide clave. Se mantiene "solo resumen".
- **Yan: NO se logró el texto completo.** La API de Unpaywall rechazó el correo de prueba (HTTP 422, "use your own email"); no se usó otro correo. OpenAlex (que recoge las mismas ubicaciones) lista como versión aceptada la URL `sciencedirect.com/science/article/am/pii/S0208521621000334` (403), la copia de HAL hal-03165824 (versión 1; Anubis, no se eludió; los alias `hal.science` y `hal.archives-ouvertes.fr` devuelven el mismo reto) y la de arXiv 2002.12079 (preprint, descartada). Se mantiene "solo resumen". Pendiente: PDF desde la red de la universidad (Pablo o Noel).

### Tabla

| Campo | Nguyen et al. 2026 (texto completo) | YOLO-LOGO, Su et al. 2022 (solo resumen) | Yan et al. 2021 (solo resumen) |
|---|---|---|---|
| Tarea | Solo detección de masas, EfficientDet-D0 (4,0 M de parámetros) con adaptación no supervisada: DehazeBlend y discriminadores mutuamente excluyentes de fondo e instancia (p. 121184-121186) | Cascada de dos pasos: YOLOv5L6 detecta y recorta; ramas global y local de transformadores segmentan | Cascada: detector multiescala + codificador-decodificador con conexiones anidadas y densas, mamografía completa sin intervención |
| Bases de entrenamiento | Origen con cajas: CBIS-DDSM (970 imágenes) o VinDr-Mammo (922); además, imágenes sin etiquetas del destino (mitad de cada lote). Solo imágenes con masas: 1.521 de CBIS y 1.439 de VinDr (p. 121187-121188) | No leído | INbreast y DDSM-CBIS (resumen); reparto no leído |
| Bases de evaluación | Test del destino: VinDr (297 imágenes) o CBIS (307) | "Dos bases independientes": CBIS-DDSM e INbreast (resumen) | INbreast, imágenes de prueba (resumen) |
| Partición | **Por paciente**, 64/16/20, estratificación iterativa (BI-RADS, densidad, hallazgos) al estilo de VinDr; CBIS se parte de nuevo, sin mención de la oficial; listas no publicadas según el texto (p. 121187) | No leída | No leída |
| Definición de acierto | IoU > 0,5 con la caja anotada (p. 121187) | No leída | No leída |
| FP/imagen | **No se reporta** (ni FROC) | No leído | No leído |
| Métrica y cifra | **AP50 test 0,439** (CBIS → VinDr) y **0,403** (VinDr → CBIS): resumen p. 121182; Tabla 5 y texto p. 121189. Sin adaptación: 0,353 y 0,015 (Tabla 5). Con etiquetas del destino: 0,605 en VinDr y 0,657 en CBIS (Tabla 2, p. 121188). Un modelo por celda; sin IC ni semillas | CBIS-DDSM: TPR 95,7 %, mAP 65,0 % (detección); F1 74,5 %, IoU 64,0 % (segmentación) (solo resumen, sin ubicación). En INbreast "tendencia similar", sin cifras | Dice medio 80,44 % en INbreast, imágenes de prueba (solo resumen, sin ubicación) |
| ¿Dice de cascada completa o región anotada? | No aplica (sin segmentación) | No leído; el resumen da F1 e IoU, no Dice | Cascada completa según el resumen ("without any user intervention"); manejo de las masas no halladas: no leído |
| ¿Datos del destino en el entrenamiento? | Imágenes sin etiquetas, **sí**; etiquetas o cajas, **no** (p. 121187) | No leído | Sí: INbreast en el entrenamiento (resumen) |
| Resolución de entrada | Relleno a 1.600 × 1.600 y entrada de 1.280 × 1.280 (p. 121188); YOLOv5-N de referencia a 544 × 544 (p. 121189) | No leída | No leída |
| Código público | No consta (sin enlace ni declaración de datos en el PDF); implementación adaptada de `rwightman/efficientdet-pytorch` | No leído | No leído |
| Editorial | IEEE (admitida) | Elsevier (admitida) | Elsevier (admitida) |

Otros datos de Nguyen que importan: pérdida de la adaptación frente al supervisado "como mucho 0,218" (p. 121191); falsos positivos típicos del destino (pezón en VinDr, ganglios anotados en CBIS y no en VinDr, p. 121191); limitaciones declaradas: solo dos bases públicas depuradas, sin DBT ni otros fabricantes. Cita de segunda mano (no verificada en el original): Nguyen atribuye a Su et al. mAP 0,650 en CBIS-DDSM y una cifra de mAP en INbreast (p. 121182-121183); solo la de CBIS coincide con el resumen de Su.

### ¿Es Nguyen el "antecedente directo de H4"?

**No en el sentido del plan; sí como antecedente más cercano del problema.** El plan lo describe como "detector entrenado con película + cajas digitales → mejora en digital externa". El texto completo muestra otra cosa: en CBIS → VinDr se entrena con cajas de película y **imágenes sin etiquetas** de VinDr; en VinDr → CBIS, al revés. Las cajas del destino no se usan (p. 121187), no hay mezcla de película y cajas digitales, no hay base tercera, no hay segmentación y es un solo modelo ligero sin réplicas. Se parece en el par de modalidades, las bases públicas, el nivel de paciente y la motivación; aporta, de forma indirecta, la brecha de dominio de la línea base (0,353 frente a 0,605 con etiquetas de VinDr). La frase acotada propuesta está en `docs/comparacion_literatura.md`, sección "Nguyen 2026 y H4". No se afirma novedad de H4.
