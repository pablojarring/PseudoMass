# Catálogo de experimentos

Este catálogo lista cada experimento de la tesis, se haya elegido o no, para mostrar cómo se llegó al sistema final.
Para cada uno indica la pregunta que respondía, dónde está su configuración, dónde está su resultado y qué fila del
documento final usa ese resultado. La Tabla II del documento (sección III-D, *Model selection on validation data*)
resume las decisiones. Todas se tomaron con datos de validación: ningún experimento de esta lista eligió nada mirando
una partición de prueba.

Hay tres tipos de configuración:

1. **YAML en [`configs/experiments/`](../configs/experiments/)**: un archivo por modelo. Se entrena con
   `python -m pseudomass.cli det-train <yaml> --sin-prueba` (detectores) o `lab-run <yaml> --only <corrida>`
   (laboratorio de segmentación).
2. **Variantes definidas en el código**: los detectores de Ultralytics y las U-Net del segmentador. Sus opciones están en
   el módulo que se indica en cada caso y en [`scripts/estudios/ablaciones.sh`](../scripts/estudios/ablaciones.sh).
3. **Estudios sin entrenamiento**: calibración, regla de los cuatro detectores y validación cruzada del umbral. Solo leen
   predicciones de validación que ya existen.

Los resultados que cita el documento están en [`resultados/experiments/`](../resultados/experiments/). El verificador
(`python scripts/documento/verificar_documento.py`) los compara con el texto.

## 1. Detectores

Los 66 Faster R-CNN de esta sección tienen su YAML y una fila en
[`resultados/experiments/exp041_factores_digital/tabla.csv`](../resultados/experiments/exp041_factores_digital/tabla.csv).
Esa tabla da la sensibilidad en la validación de CBIS-DDSM y de TOMPEI-CMMD a 0,25, 0,5, 1 y 2 FP/img, junto con la
receta de cada detector (arquitectura, preentrenamiento, uso de VinDr-Mammo, tasa de aprendizaje, EMA, cutout, jitter,
épocas y semilla). Así quedan comparados todos los detectores, también los que no se usaron.

| Experimento | YAML | Pregunta | Qué se eligió | Dónde lo usa el documento |
|---|---|---|---|---|
| `exp003_detector_vindr` | `exp003_*.yaml` | Primer detector sobre VinDr-Mammo completa (R50-FPN, 1.280 px, solo digital) | Punto de partida (`init_from`) de cuatro detectores de la búsqueda exp017 | No directamente (sin fila en la tabla de exp041) |
| `exp009_cascada_cbis`, `exp021_base_s3` | `exp009_*.yaml`, `exp021_*.yaml` | Primer detector de la cascada (Faster R-CNN R50-FPN, 1.536 px, solo película) y una tercera semilla | Punto de partida; no queda en el sistema | Grupo "Film boxes only" de la Tabla II |
| `exp010_d1_fpnv2`, `exp010_d2_jitter` | `exp010_d1_*.yaml`, `exp010_d2_*.yaml` | FPN v2 y jitter de escala sobre exp009 | Ninguna de las cuatro variantes de exp010 mejoró a exp009 (`src/pseudomass/deteccion/search.py`) | Grupo "Film boxes only" |
| `exp010_d3_2048`, `exp010_d4_v2_jitter_2048` | `exp010_d3_*.yaml`, `exp010_d4_*.yaml` | Imagen de 2.048 px (sola y con FPN v2 y jitter) | Descartado: no mejoró a exp009; el sistema usa 1.536 px | No (exploración de octubre; sin fila en la tabla de exp041) |
| `exp011_curva_det_*` (7) | `exp011_*.yaml` | Curva de aprendizaje: 25, 50, 75 y 100 % de las pacientes de entrenamiento | La sensibilidad sigue subiendo con más datos de CBIS-DDSM | Grupo "Film boxes only" |
| `exp012_det_effb5_mammoclip`, `exp012_det_effb5_imagenet` | `exp012_*.yaml` | Codificador EfficientNet-B5 con pesos de Mammo-CLIP o de ImageNet | **Mammo-CLIP** | Fila "Backbone weights" de la Tabla II |
| `exp013_det_cbis_vindr`, `_s2` | `exp013_*.yaml` | Entrenar con CBIS-DDSM más VinDr-Mammo tal cual | Primera mezcla con cajas digitales; VinDr-Mammo tal cual casi no ayudó en película | Grupo "film and digital boxes" |
| `exp017_pre_vindr_film` | `exp017_pre_vindr_film.yaml` | Preentrenar en VinDr-Mammo con una simulación de película | Punto de partida de `exp017_g2_01`, que después se ajustó solo con CBIS-DDSM | No directamente (sin fila en la tabla de exp041) |
| `exp017_g*_*` (39: 15 + 8 + 8 + 8) | [`exp017_busqueda/`](../configs/experiments/exp017_busqueda/) | Búsqueda evolutiva de la receta del detector (4 generaciones; aptitud: sensibilidad media en la validación de CBIS-DDSM). Ver `src/pseudomass/deteccion/search.py` | Las mejores recetas pasan a exp022 | Grupos de la fila "Detector training data" según usen o no VinDr-Mammo |
| `exp022_top{1,2,3}_s{2,3}` (6) | [`exp022_final/`](../configs/experiments/exp022_final/) | Las tres mejores recetas de la búsqueda, con dos semillas nuevas | `top3` (la única con VinDr-Mammo) pasa a la versión de diez detectores | Grupos de "Detector training data"; cinco de ellos están en la cascada de referencia |
| `exp042_vd_cut_s{11,12,13}`, `exp042_vd_top3_s{4,5,6}` (6) | [`exp042_det_digital/`](../configs/experiments/exp042_det_digital/) | Receta final con cajas de película y digitales, seis semillas | **Los cuatro de E_4** (`cut_s11`, `cut_s13`, `cut_s12`, `top3_s4`) salen de aquí por la regla de la sección 4 | Filas "Detector family" y "Which detectors" |

Grupos que usa la fila "Detector training data" de la Tabla II (columna `vindr` y `vindr_transf` de la tabla de exp041;
los seis de exp042 se entrenaron después y no entran en esta comparación):

- **Solo cajas de película**: los 42 detectores con `vindr = 0`.
- **Cajas de película y digitales**: los 15 con `vindr = 1` y `vindr_transf` distinto de `film`.
- **Cajas digitales con aspecto de película**: los 3 con `vindr_transf = film`.

Conjuntos de detectores que aparecen en el documento (lista exacta en [`scripts/entorno.sh`](../scripts/entorno.sh) y
[`scripts/linea_base/entrenar.sh`](../scripts/linea_base/entrenar.sh)):

- **E_4, sistema final**: `exp042_vd_cut_s11`, `exp042_vd_cut_s13`, `exp042_vd_cut_s12`, `exp042_vd_top3_s4`.
- **E_V10, versión de diez detectores** (fila "Ensemble size"): E_4 más `exp042_vd_top3_s5`, `exp042_vd_top3_s6`,
  `exp017_g2_05_5a29ab1d`, `exp017_g3_07_db1f1c00`, `exp022_top3_s2` y `exp022_top3_s3`.
- **Cascada de referencia (línea base)**: ocho Faster R-CNN (`exp017_g2_05`, `exp017_g2_07`, `exp017_g3_03`,
  `exp022_top1_s2`, `exp022_top1_s3`, `exp022_top2_s2`, `exp022_top2_s3`, `exp022_top3_s2`) y cuatro de Ultralytics
  entrenados solo con película.

### Detectores de Ultralytics (sin YAML)

Ocho detectores: YOLOv11-L (semillas 0 y 1), YOLOv11-X y RT-DETR-X, cada uno entrenado solo con película y con
película más cajas digitales. Las cuatro versiones de solo película son las de la cascada de referencia. Sus opciones
están en [`src/pseudomass/deteccion/ultra_entrenar.py`](../src/pseudomass/deteccion/ultra_entrenar.py) y
[`src/pseudomass/estudios/ultra_digital.py`](../src/pseudomass/estudios/ultra_digital.py). Se lanzan con
`scripts/estudios/ablaciones.sh ultralytics`.

- Resultado: [`exp048_ultra_digital/tabla_ultra.json`](../resultados/experiments/exp048_ultra_digital/tabla_ultra.json).
- Decisión: **no se usan**. Fila "Detector family" de la Tabla II y, al añadirlos a los diez Faster R-CNN, fila
  "Ensemble size" (`conjuntos.json`).

## 2. Segmentadores

| Experimento | Configuración | Pregunta | Qué se eligió | Dónde lo usa el documento |
|---|---|---|---|---|
| `exp002_segmentacion_roi_cbis` | `exp002_*.yaml` | Primera línea base de segmentación con la caja anotada (U-Net, UNet++, SegFormer) | Punto de partida; define la partición de pacientes que usan los demás | No (exploración) |
| `exp004_transferencia_vindr` | `exp004_*.yaml` | Segmentadores de película aplicados sin reentrenar a VinDr-Mammo | Pierden en digital: motivó la supervisión digital | No (exploración) |
| `exp005_lab_segmentacion` (41 corridas) | [`exp005_lab_segmentacion.yaml`](../configs/experiments/exp005_lab_segmentacion.yaml) | Laboratorio: pérdida, aumento de datos, multitarea, codificador (ResNet-34, EfficientNet-B2/B4/B5, ConvNeXt-T/S), preentrenamiento, TTA y fracción de datos | `r1_enc_convnext_t` es el **segmentador de la cascada de referencia** y el que reajusta las cajas en los dos sistemas | Fila "Segmenter architecture" (U-Net ConvNeXt-T frente a UNet++ ResNet-34, tres semillas cada uno); `summary.csv` resume 35 corridas (rondas 1 a 3 y curva de aprendizaje); las de UNet++ (`b4_*`) tienen su `summary.json` |
| U-Net EfficientNet-B5, codificador del detector o de ImageNet | `scripts/estudios/ablaciones.sh codificador` (`ev4` frente a `in`, cuatro semillas) | ¿Conviene empezar del codificador del detector? | **Codificador del detector** | Fila "Encoder initialisation"; `exp050_codificador/` |
| Maestros de las pseudo-máscaras: ninguno, elipse, SAM ViT-L, SAM 2.1, MedSAM | `scripts/estudios/ablaciones.sh pseudomascaras` (`ev4`, `elipse`, `saml`, `sam`, `medsam`; cuatro semillas cada uno). Ver `src/pseudomass/segmentacion/pseudo_sam.py` | ¿Quién dibuja las máscaras de las cajas digitales? | **SAM ViT-L** | Fila "Digital supervision"; `exp054_pseudo_sam/eval6b_ev10/`, `eval7_ev10/` |
| SAM, SAM 2.1 y MedSAM como segmentadores directos | `scripts/estudios/ablaciones.sh sam` | ¿Basta con usar SAM sin entrenar nada? | No: con la caja exacta delinea bien, pero con las cajas del detector pierde Dice en película; se usa como maestro | Texto de III-D; `exp051_sam_control/` |
| Tamaño de la ventana | `scripts/estudios/ablaciones.sh ventana` (contexto 2,2; 2,5; 2,75 y 3,3 veces la caja, es decir 1,5; 1,7; 1,8 y 2,2 veces lo que ve la U-Net) | ¿Cuánto contexto necesita la U-Net? | **2 veces la caja** | Fila "Window size"; `exp054_pseudo_sam/eval4_ev10/` |
| Techo con contornos digitales reales | `scripts/estudios/ablaciones.sh techo` | ¿Cuánto se ganaría con contornos digitales dibujados a mano? | Diagnóstico, no método | Texto del documento; `exp052_techo_digital/` |

## 3. Adaptación al dominio y calibración (sin entrenar)

| Estudio | Cómo se lanza | Opciones | Qué se eligió | Resultado y fila |
|---|---|---|---|---|
| Adaptar la imagen o las BatchNorm | `ablaciones.sh dominio` (`src/pseudomass/estudios/apuestas_dominio.py`) | Igualar histogramas, adaptación de Fourier (FDA), AdaBN | **Ninguna** | `exp043_apuestas_dominio/tabla.json`; fila "Input adaptation" |
| Calibración antes de fundir | `ablaciones.sh calibracion` ([`scripts/estudios/calibracion.py`](../scripts/estudios/calibracion.py)) | Sin calibrar, escalado por temperatura, Platt, regresión isotónica | **Platt** | `exp072_calibracion/calibracion.json`; fila "Score calibration" y Tabla III |
| Cuántos detectores | `ablaciones.sh tamano` (`src/pseudomass/estudios/cuantos_detectores.py`) | Subconjuntos de 1, 2, 4, 6 y 10 | **Cuatro** | `exp048_ultra_digital/p4_subconjuntos.json`; fila "Ensemble size" |
| Validación cruzada del umbral | `ablaciones.sh umbral` | Regla del umbral con y sin validación cruzada | Se mantiene la regla | `exp068_n5_cv_regla_b/n5.json`; texto del documento |
| Conjunto sin cajas de VinDr | `ablaciones.sh sin_vindr` | Mismo sistema sin detectores que vieron VinDr-Mammo | Control; el documento final no cita su cifra | `exp070_n7_sin_vindr_cascada/n7.json` |

## 4. Regla de los cuatro detectores

[`scripts/sistema/e4_regla.py`](../scripts/sistema/e4_regla.py) elige los cuatro detectores de E_4 a partir de la tabla de
exp041. Los candidatos son los 21 Faster R-CNN con `vindr = 1` que nunca se evaluaron en la prueba de CBIS-DDSM (se
excluyen `exp017_g2_05`, `exp022_top3_s2` y `exp022_top3_s3`). Ordena por la media de la sensibilidad en la validación de
CBIS-DDSM a 0,25, 0,5, 1 y 2 FP/img y toma los cuatro primeros. El guion sale con código 1 si la lista no coincide con la
que usan los guiones del sistema. El verificador repite esa comprobación (fila "Which detectors").

## 5. Fuera del alcance final

La tesis empezó con un tercer objetivo: describir la masa con un modelo de lenguaje a partir de un embedding. El 15/11/2026
el alcance quedó en detección y segmentación, y estos experimentos no aparecen en el documento final. Se dejan sus YAML
como registro:

| Experimento | Pregunta |
|---|---|
| `exp001_familias_sobre_mascara_anotada` | Qué familia de descriptores conserva más información de la masa |
| `exp006_embeddings` | Qué embedding debería recibir el modelo de lenguaje |
| `exp007_embedding_dinov2_pooling` | Cómo agrupar el embedding de DINOv2 |
| `exp008_atributos_dinov2` | Ajustar DINOv2 para que conserve forma y margen |

exp001, exp006 y exp007 se ejecutan con `pseudomass families-run <yaml>` (`src/pseudomass/evaluacion/families.py` y
`src/pseudomass/caracteristicas/`). El ajuste de DINOv2 (exp008) y el análisis de su techo (exp019) están en
[`src/pseudomass/descartados/caracteristicas/`](../src/pseudomass/descartados/caracteristicas/).

## 6. Métodos que se probaron y no se adoptaron

Además de las variantes de las secciones anteriores, durante la tesis se probaron métodos completos que no entraron en el
sistema. Algunos ejemplos: un filtro de falsos positivos, la reproducción de MassSeg-Framework con nuestra partición,
oráculos de la cascada, el reordenamiento por dos vistas, la búsqueda evolutiva del conjunto, un umbral con garantía
conforme, la fusión de máscaras duplicadas y el segmentador usado como detector. Su código está en
[`src/pseudomass/descartados/`](../src/pseudomass/descartados/). Su
[`README.md`](../src/pseudomass/descartados/README.md) dice qué probaba cada uno, qué pasó y con qué datos se midió.
