# Justificación de los experimentos con el estado del arte

Cada experimento se apoya en qué hace la literatura y en qué hueco deja. Todas
las referencias se verificaron el 21/10/2026, por DOI en Crossref o en las actas
oficiales cuando el congreso no asigna DOI. Ninguna es un preprint de arXiv:
cuando existe versión publicada, se cita esa.

**Regla de uso.** De cada trabajo se afirma solo lo que dice su título, su
resumen o su texto, revisados. **No se comparan cifras con ningún trabajo cuyo
protocolo no se haya verificado** (partición, criterio de acierto, resolución,
tratamiento de las masas no detectadas). La sección 6 explica por qué esto
importa con el trabajo del propio grupo.

---

## 1. Segmentación de la masa (exp002, exp005)

**Qué hace la literatura.** La U-Net [1] es la referencia para segmentar
imagen médica, y la mayoría de los trabajos de masas en mamografía la usan o la
extienden. Los codificadores convolucionales modernos, como EfficientNet [2] y
ConvNeXt [3], se ofrecen como sustitutos del ResNet [4] original. Para lesiones
pequeñas y desbalanceadas se han propuesto pérdidas específicas: focal Tversky
[5] y la pérdida de borde [6].

**Hueco que motiva el experimento.** MassSeg-Framework, del propio grupo [7],
señala que muchos trabajos segmentan sobre recortes ya centrados en la lesión.
exp002 lo cuantificó: con la ventana centrada, un círculo fijo que no mira la
imagen alcanza 0,811 de Dice.

**Qué aporta el laboratorio.**

- Evalúa con la ventana desplazada y con métricas de contorno.
- Prueba las arquitecturas [1-4] y las pérdidas [5, 6] bajo el mismo protocolo,
  con 3 semillas.

Resultado: la arquitectura importa poco, ConvNeXt [3] da el mejor contorno, y
las pérdidas [5, 6] no mejoran nada.

**Por qué el preentrenamiento no cambia el Dice.** Raghu et al. [8] mostraron,
en dos tareas grandes de imagen médica, que la transferencia desde ImageNet
aporta poco rendimiento. En exp002, la U-Net sin preentrenar no fue peor que la
preentrenada, y en exp005 el preentrenamiento Mammo-CLIP no cambió el Dice.
Ambos resultados son coherentes con [8].

## 2. Explicabilidad (exp002, exp005, exp008)

**Qué hace la literatura.** Grad-CAM [9] es el mapa de saliencia más usado en
imagen médica, y Seg-Grad-CAM [10] lo adapta a segmentación.

**El problema conocido.** Adebayo et al. [11] mostraron que inspeccionar los
mapas a simple vista puede engañar: algunos métodos de saliencia son
independientes del modelo y de los datos. Hooker et al. [12] encontraron que
muchos métodos de importancia de rasgos no superan a una asignación aleatoria.
Petsiuk et al. [13] propusieron medir la fidelidad borrando los píxeles que el
mapa marca como importantes y viendo cuánto cae la salida.

**Qué aporta el laboratorio.**

- La fidelidad por borrado [13] se adapta a segmentación.
- La referencia aleatoria es un mapa suavizado, en lugar de borrar píxeles
  sueltos, por el mismo motivo que [12] reentrena tras borrar: que la caída
  venga de la información quitada y no de un artefacto fuera de distribución.

Resultado: Seg-Grad-CAM [10] **no es fiel** en casi ningún modelo, lo que
extiende a segmentación de mamografía las advertencias de [11, 12]. La única
excepción estable son los modelos con preentrenamiento Mammo-CLIP [14].

## 3. El embedding que recibiría el modelo de lenguaje (exp001, exp006-exp008)

**Qué hace la literatura.** DINOv2 [15] aprende de forma autosupervisada rasgos
visuales de propósito general y se evalúa con sondas lineales sobre los rasgos
congelados, que es el mismo protocolo de nuestras sondas. Mammo-CLIP [14] es el
primer modelo fundacional visión-lenguaje entrenado con pares de mamografía e
informe. Sus autores lo presentan como un modelo que mejora la eficiencia de
datos y la robustez en mamografía.

**Hueco.** Ningún trabajo revisado mide cuánta información de **forma y margen
BI-RADS** conserva cada representación de la masa. Esa es la pregunta de la
tesis, porque es lo que el informe tiene que decir.

**Qué aporta.**

- **exp006:** compara las cuatro familias con el mismo protocolo. DINOv2 [15]
  supera a Mammo-CLIP [14] en forma y margen.
- **exp007:** muestra que el agrupamiento no mueve el techo.
- **exp008:** entrena cabezas y las calibra por temperatura, siguiendo a Guo
  et al. [16], que mostraron que las redes modernas están mal calibradas y que
  la temperatura lo corrige. Es imprescindible si el LLM va a recibir
  probabilidades.

## 4. Detección de masas y cascada (exp003, exp009, exp010)

**Qué hace la literatura.**

- **Detectores:** Faster R-CNN [17] con FPN [18] y RetinaNet con pérdida focal
  [19] son las arquitecturas de referencia. Ribli et al. [20] aplicaron Faster
  R-CNN a la detección de lesiones en mamografía.
- **Métrica:** el FROC [21] es la medida estándar de un detector de lesiones.
- **Bases:** VinDr-Mammo [22] y CBIS-DDSM [23] son las bases públicas que
  usamos.
- **Pipelines completos:** Dhungel et al. [24, 25] propusieron cascadas de
  detección, reducción de falsos positivos y segmentación. MassSeg-Framework [7]
  hace detección con YOLOv11 y segmentación con contorno activo sobre la
  mamografía completa.

**Qué aporta.** exp009 mide la cascada contando como Dice 0 las masas no
detectadas, sobre la partición oficial de CBIS-DDSM, y descompone la pérdida:

- 0,05 de Dice por delinear desde una caja predicha;
- 0,17-0,22 por las masas que el detector no encuentra.

Esa descomposición localiza el cuello de botella en la detección y orienta el
bucle 2.

## 5. Bucle 2: cómo mejorar el detector (exp011-exp014)

| Experimento | Fundamento en la literatura |
|---|---|
| **exp011, curvas de aprendizaje** | Sun et al. [26] mostraron que el rendimiento en visión crece con el volumen de datos de entrenamiento. La curva mide si nuestro detector sigue en el tramo en que más datos ayudan |
| **exp013, CBIS + VinDr** | Prueba directa de "más muestras" con una segunda base pública [22, 23], de otro dominio (película digitalizada frente a digital directa) y con mamografías negativas |
| **exp012, backbone Mammo-CLIP** | Mammo-CLIP [14] se presenta como un modelo que mejora la eficiencia de datos en mamografía; en el laboratorio dio los mapas más fieles. Se compara con el mismo EfficientNet [2] preentrenado en ImageNet, para aislar el efecto, a la luz de [8] |
| **exp014, filtro de falsos positivos** | La reducción de falsos positivos en una segunda etapa forma parte de los pipelines de detección de masas de Dhungel et al. [24, 25]. Aquí la segunda etapa usa el mejor embedding de exp006 [15] |
| **Pendiente: contexto bilateral y entre vistas** | Liu et al. [27] razonan la correspondencia entre vistas (CC y MLO) para detectar masas; Wang et al. [28] usan la asimetría bilateral. Ataca justo lo que el detector pierde: masas sutiles |

## 6. Comparación con MassSeg-Framework (el trabajo del grupo)

MassSeg-Framework [7] informa un Dice medio de 0,700 en la prueba de CBIS-DDSM.
Su protocolo difiere del nuestro en puntos que cambian la cifra:

| Aspecto | MassSeg [7] | Esta tesis (exp009) |
|---|---|---|
| Resolución | Mamografía reducida a 640 × 640 | Lado mayor 1.536 px; segmentación a resolución propia de la ventana |
| Partición | 70 % / 30 % propia | Partición oficial de CBIS-DDSM, validación agrupada por paciente |
| Detector | YOLOv11-nano, umbral de confianza 0,4 | Faster R-CNN, umbral fijado en validación a ≤ 1 FP/imagen |
| Masas no detectadas en el Dice | No se ha confirmado cómo se tratan | Cuentan como Dice 0 |

**Por eso no se ponen las dos cifras lado a lado.** Para una comparación justa
habría que reproducir MassSeg con nuestra partición y nuestra regla de conteo,
o al revés. Queda como tarea, y conviene hablarla con Noel, que es coautor de
[7].

---

## 7. Bucle 3: oráculos, armonización de dominio, búsqueda evolutiva, conjunto y techo del embedding (exp015-exp022)

**exp015, oráculos.** Sustituir una etapa por la anotación y medir la ganancia es la
descomposición que ya usó exp009 (caja anotada frente a predicha). Se amplía dentro del
detector para separar *generar* candidatas de *ordenarlas*, la distinción clásica de los
sistemas de ayuda al diagnóstico en dos etapas, detección de candidatas y reducción de
falsos positivos [24, 25]. Resultado: 97 % de las masas tienen candidata; el problema es el
orden.

**exp016, VinDr con aspecto de CBIS.** Garrucho et al. [29] compararon ocho detectores de
masas entrenados en un dominio y probados en cinco; la técnica aislada que más mejoró la
generalización fue la estandarización de la escala de intensidad de Nyúl-Udupa [30] (AUC
media 0,79 → 0,86), y la ecualización de histograma la empeoró. FDA [31] alinea dominios
sin entrenar, cambiando las bajas frecuencias del espectro. La simulación de película es
propia: se ajusta al espectro medido de CBIS. **Hueco**: [29] trabaja solo con mamografía
digital; nadie ha medido si armonizar digital → película digitalizada permite aprovechar
VinDr para CBIS.

**exp017, búsqueda evolutiva.** La evolución con selección por torneo y envejecimiento [32]
es competitiva con métodos más complejos de búsqueda de configuraciones. MassSeg [7] ajustó
YOLO con ASHA (Ray Tune). Genes justificados: preentrenamiento en mamografía [14] y su ajuste
parcial (últimas etapas), como hizo Trujillo [37]; promedio de pesos [33] para estabilizar la
elección de época (las mejores épocas salían a la 5-7 de 24); Cutout como en [29]; más datos [26].

**exp020, conjunto.** Weighted Boxes Fusion [34] funde las cajas de varios modelos en vez de
descartar las solapadas (NMS); se combina con volteo en prueba. Se justifica por el oráculo:
si el problema es ordenar, promediar puntuaciones reduce la varianza de cada modelo.

**exp018, MassSeg bajo nuestro protocolo.** Reproduce [7]: YOLOv11-nano a 640×640 y contorno
activo de Chan-Vese [35] con sus parámetros publicados, sobre nuestra partición por paciente.

**exp019, techo del embedding.** SORD [36] (etiquetas blandas ordinales) es la pérdida que
usó Trujillo [37] para la categoría BI-RADS. El orden de forma y margen se apoya en el valor
predictivo positivo de cada descriptor [38]: espiculado e irregular son los más asociados a
carcinoma. Varias vistas: [27] muestra que razonar entre CC y MLO mejora la detección; aquí se
prueba lo mínimo, promediar las dos vistas.

## 8. Bucle 4: comparación con los casos base, etapa final y generalización sin reentrenar (exp022-exp024)

**exp023, los dos mejores casos base de exp002 bajo el protocolo del laboratorio.** OE2 pide
ajustar el método "tomando como referencia las líneas base de la literatura y del grupo". De
los cuatro casos base de exp002, los dos mejores en prueba fueron U-Net++ [39] con ResNet-34
(0,835) y U-Net [1] con ResNet-34 sin preentrenar (0,832), pero se midieron con ventana
centrada, que regala el 0,811 del círculo, y con una semilla. Se repiten con 3 semillas, Dice
desplazado y F1 de borde, para compararlos con ConvNeXt-T [3] con las mismas reglas, y se
pasan por la cascada con el mismo detector.

**exp022, etapa final.** El ganador de la búsqueda se eligió entre 39 configuraciones con la
misma validación: su ventaja puede ser en parte azar ("maldición del ganador"). Se repiten los
tres mejores con dos semillas más y se miden en prueba; el conjunto final se elige en
validación con selección voraz [34].

**exp024, detectores de CBIS-DDSM sobre VinDr-Mammo sin reentrenar.** Garrucho et al. [29]
mostraron que los detectores de masas pierden rendimiento al cambiar de equipo y de centro. Antes
de llevar el método a SIME (digital, otra población) se mide esa caída en el caso más parecido
disponible: VinDr-Mammo, digital y con mamografías normales [22]. La referencia "reentrenado" es
exp003, el mismo detector entrenado con VinDr.

## 9. TESIS/DETECTOR: conjunto heterogéneo y calibrado (26/10/2026)

**Hueco, corregido.** Se había dicho que un conjunto de detectores de familias distintas no existía en
mamografía. Es falso: Betancourt Tarifa et al. [43] fundieron detectores convolucionales y transformer con
WBF [34] en mamografía digital. Lo que no apareció en la literatura revisada es la combinación de
miembros con preentrenamiento mamográfico [14], calibración por miembro antes de fundir [16] y caja
redibujada desde la máscara del segmentador, medida con mAP50-95 [42] y FROC con partición por paciente.
Las familias: YOLO [40] (la de MassSeg [7]) y RT-DETR [41]. Shen et al. [46] muestran que promediar modelos
mejora la clasificación en CBIS-DDSM y que lo entrenado en CBIS se transfiere a digital con pocas imágenes;
Raghu et al. [8] justifican preferir pesos de dominio. Selección de conjuntos: [44].

**Comparación con lo publicado.** Manolakis et al. [45] usan la misma prueba oficial de 361 imágenes (YOLOv8n a
640: mAP50-95 0,230, mAP50 0,540; su Dice de 0,894 es con recortes de la masa anotada). MANGA-YOLO [47]
(mAP50 0,664) y Abdikenov et al. [48] (YOLOv12-L, mAP50 0,566, partición 80/10/10 por examen) usan otras
particiones: cifras solo indicativas. De MANGA-YOLO solo se leyó el resumen.

| # | Referencia | Verificación |
|---|---|---|
| 40 | Redmon, Divvala, Girshick, Farhadi. You Only Look Once: Unified, Real-Time Object Detection. CVPR 2016 | doi:10.1109/CVPR.2016.91 |
| 41 | Zhao et al. DETRs Beat YOLOs on Real-time Object Detection. CVPR 2024 | doi:10.1109/CVPR52733.2024.01605 |
| 42 | Lin et al. Microsoft COCO: Common Objects in Context. ECCV 2014, LNCS | doi:10.1007/978-3-319-10602-1_48 |
| 43 | Betancourt Tarifa, Marrocco, Molinara, Tortorella, Bria. Transformer-based mass detection in digital mammograms. J. Ambient Intell. Humaniz. Comput. 14, 2023 | doi:10.1007/s12652-023-04517-9; resumen no accesible, contenido por cita secundaria |
| 44 | Caruana, Niculescu-Mizil, Crew, Ksikes. Ensemble selection from libraries of models. ICML 2004 | doi:10.1145/1015330.1015432; resumen leído |
| 45 | Manolakis, Bizopoulos, Lalas, Votis. A Two-Stage Lightweight Deep Learning Framework for Mass Detection and Segmentation in Mammograms Using YOLOv5 and Depthwise SegNet. J. Imaging Inform. Med. 38(6), 2025 | doi:10.1007/s10278-025-01471-0; Tabla 1 leída (PMC12701095) |
| 46 | Shen, Margolies, Rothstein, Fluder, McBride, Sieh. Deep Learning to Improve Breast Cancer Detection on Screening Mammography. Sci. Rep. 9, 2019 | doi:10.1038/s41598-019-48995-4; resumen leído |
| 47 | Trang, Ting, Vuong, Ting. MANGA-YOLO. Comput. Biol. Med. 199, 2025 | doi:10.1016/j.compbiomed.2025.111339; solo resumen |
| 48 | Abdikenov, Rakishev, Orazayev, Zhaksylyk. Enhancing Breast Lesion Detection in Mammograms via Transfer Learning. J. Imaging 11(9), 2025 | doi:10.3390/jimaging11090314; texto en PMC |
| 49 | Su, Liu, Xie, Hu. YOLO-LOGO. Comput. Methods Programs Biomed. 221, 2022 | doi:10.1016/j.cmpb.2022.106903; solo título |

## Referencias verificadas

| # | Referencia | Verificación |
|---|---|---|
| 1 | Ronneberger, Fischer, Brox. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015, LNCS | doi:10.1007/978-3-319-24574-4_28; PDF local |
| 2 | Tan, Le. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML 2019, PMLR 97 | proceedings.mlr.press/v97/tan19a |
| 3 | Liu et al. A ConvNet for the 2020s. CVPR 2022 | doi:10.1109/CVPR52688.2022.01167 |
| 4 | He, Zhang, Ren, Sun. Deep Residual Learning for Image Recognition. CVPR 2016 | doi:10.1109/CVPR.2016.90; PDF local |
| 5 | Abraham, Khan. A Novel Focal Tversky Loss Function with Improved Attention U-Net for Lesion Segmentation. ISBI 2019 | doi:10.1109/ISBI.2019.8759329 |
| 6 | Kervadec et al. Boundary loss for highly unbalanced segmentation. Medical Image Analysis, 2021 | doi:10.1016/j.media.2020.101851 |
| 7 | Zambrano, Pérez-Pérez et al. MassSeg-Framework: A Breast Mass Detection and Segmentation Framework Based on Deep Learning and an Active Contour Model. MDPI, 2026 | PDF local |
| 8 | Raghu, Zhang, Kleinberg, Bengio. Transfusion: Understanding Transfer Learning for Medical Imaging. NeurIPS 2019 | proceedings de NeurIPS 2019 |
| 9 | Selvaraju et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. ICCV 2017 | doi:10.1109/ICCV.2017.74 |
| 10 | Vinogradova, Dibrov, Myers. Towards Interpretable Semantic Segmentation via Gradient-Weighted Class Activation Mapping. AAAI 2020 | doi:10.1609/aaai.v34i10.7244 |
| 11 | Adebayo et al. Sanity Checks for Saliency Maps. NeurIPS 2018 | papers.nips.cc, NeurIPS 2018 |
| 12 | Hooker, Erhan, Kindermans, Kim. A Benchmark for Interpretability Methods in Deep Neural Networks. NeurIPS 2019 | proceedings.neurips.cc, NeurIPS 2019 |
| 13 | Petsiuk, Das, Saenko. RISE: Randomized Input Sampling for Explanation of Black-box Models. BMVC 2018 | actas BMVC 2018 (bmvc2018.org) |
| 14 | Ghosh et al. Mammo-CLIP: A Vision Language Foundation Model to Enhance Data Efficiency and Robustness in Mammography. MICCAI 2024, LNCS | doi:10.1007/978-3-031-72390-2_59 |
| 15 | Oquab et al. DINOv2: Learning Robust Visual Features without Supervision. TMLR 2024 | registro HAL hal-04376640 (TMLR 2024) |
| 16 | Guo, Pleiss, Sun, Weinberger. On Calibration of Modern Neural Networks. ICML 2017, PMLR 70 | proceedings.mlr.press/v70/guo17a |
| 17 | Ren, He, Girshick, Sun. Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. IEEE TPAMI 2017 | doi:10.1109/TPAMI.2016.2577031; PDF local |
| 18 | Lin et al. Feature Pyramid Networks for Object Detection. CVPR 2017 | doi:10.1109/CVPR.2017.106 |
| 19 | Lin, Goyal, Girshick, He, Dollár. Focal Loss for Dense Object Detection. ICCV 2017 | doi:10.1109/ICCV.2017.324; PDF local |
| 20 | Ribli et al. Detecting and classifying lesions in mammograms with Deep Learning. Scientific Reports, 2018 | doi:10.1038/s41598-018-22437-z; PDF local |
| 21 | Chakraborty. Maximum likelihood analysis of free-response receiver operating characteristic (FROC) data. Medical Physics, 1989 | doi:10.1118/1.596358 |
| 22 | Nguyen et al. VinDr-Mammo. Scientific Data 10:277, 2023 | doi:10.1038/s41597-023-02100-7; PDF local |
| 23 | Lee et al. A curated mammography data set for use in computer-aided detection and diagnosis research. Scientific Data, 2017 | doi:10.1038/sdata.2017.177 |
| 24 | Dhungel, Carneiro, Bradley. A deep learning approach for the analysis of masses in mammograms with minimal user intervention. Medical Image Analysis, 2017 | doi:10.1016/j.media.2017.01.009 |
| 25 | Dhungel, Carneiro, Bradley. Automated Mass Detection in Mammograms Using Cascaded Deep Learning and Random Forests. DICTA 2015 | doi:10.1109/DICTA.2015.7371234 |
| 26 | Sun, Shrivastava, Singh, Gupta. Revisiting Unreasonable Effectiveness of Data in Deep Learning Era. ICCV 2017 | doi:10.1109/ICCV.2017.97 |
| 27 | Liu et al. Act Like a Radiologist: Towards Reliable Multi-View Correspondence Reasoning for Mammogram Mass Detection. IEEE TPAMI, 2022 | doi:10.1109/TPAMI.2021.3085783 |
| 28 | Wang et al. Bilateral Asymmetry Guided Counterfactual Generating Network for Mammogram Classification. IEEE TIP, 2021 | doi:10.1109/TIP.2021.3112053 |

**Pendientes de lectura completa antes de citarlas en el documento final:**
[24, 25, 27, 28] solo se verificaron por título y DOI. Lo que se dice de ellas
aquí no va más allá de lo que expresan sus títulos. De [8, 11, 12] se leyó el
resumen en las páginas oficiales.
| 29 | Garrucho, Kushibar, Jouide, Diaz, Igual, Lekadir. Domain generalization in deep learning based mass detection in mammography: A large-scale multi-center study. Artificial Intelligence in Medicine 132, 2022 | doi:10.1016/j.artmed.2022.102386; resumen en OpenAlex, texto leído |
| 30 | Nyúl, Udupa, Zhang. New variants of a method of MRI scale standardization. IEEE TMI 19(2), 2000 (y Nyúl, Udupa, MRM 42, 1999) | doi:10.1109/42.836373; doi:10.1002/(SICI)1522-2594(199912)42:6<1072::AID-MRM11>3.0.CO;2-M |
| 31 | Yang, Soatto. FDA: Fourier Domain Adaptation for Semantic Segmentation. CVPR 2020 | doi:10.1109/CVPR42600.2020.00414 |
| 32 | Real, Aggarwal, Huang, Le. Regularized Evolution for Image Classifier Architecture Search. AAAI 2019 | doi:10.1609/aaai.v33i01.33014780 |
| 33 | Polyak, Juditsky. Acceleration of Stochastic Approximation by Averaging. SIAM J. Control Optim. 30(4), 1992 | doi:10.1137/0330046 |
| 34 | Solovyev, Wang, Gabruseva. Weighted boxes fusion: Ensembling boxes from different object detection models. Image and Vision Computing 107, 2021 | doi:10.1016/j.imavis.2021.104117 |
| 35 | Chan, Vese. Active contours without edges. IEEE TIP 10(2), 2001 | doi:10.1109/83.902291 |
| 36 | Díaz, Marathe. Soft Labels for Ordinal Regression. CVPR 2019 | doi:10.1109/CVPR.2019.00487 |
| 37 | Trujillo Delgado. MammoVLM: Diagnóstico Mamográfico Asistido por IA. Tesis de maestría, USFQ, 2026 | repositorio del autor (MIT), clonado en `TesisTrujillo_referencia/` |
| 38 | Liberman et al. The breast imaging reporting and data system: positive predictive value of mammographic features and final assessment categories. AJR 171(1), 1998 | doi:10.2214/ajr.171.1.9648759; resumen leído |
| 39 | Zhou, Siddiquee, Tajbakhsh, Liang. UNet++: Redesigning Skip Connections to Exploit Multiscale Features in Image Segmentation. IEEE TMI 39(6), 2020 | doi:10.1109/TMI.2019.2959609 |
