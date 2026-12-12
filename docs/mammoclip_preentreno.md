# Datos de preentrenamiento de Mammo-CLIP (objeción M5 de `docs/revision_metodos.md`)

Fecha de la comprobación: 19/11/2026. Sin GPU. Solo lectura de código y de fuentes.

## Resumen

- **(a)** El checkpoint que usa el proyecto (B5, época 7) se preentrenó **solo con UPMC**: pares mamografía-informe de un hospital de EE. UU., base interna, no pública. **Esto es una inferencia desde el repositorio oficial; ningún texto lo dice con esas palabras.** La modalidad de UPMC (digital o película) **no consta** en ninguna fuente leída.
- **(b)** VinDr-Mammo **no** entró en ese checkpoint. Sí entró en otra variante (B5 con VinDr) que **no está publicada** como pesos. Si hubiera entrado, habría usado el `training` de VinDr para entrenar y el `test` como validación (selección de época).
- **(c)** Ninguna fuente nombra CBIS-DDSM, CMMD/TOMPEI-CMMD, CDD-CESM ni INbreast en el preentrenamiento. Solo se nombra RSNA y VinDr, y RSNA solo como evaluación posterior.
- **Fuente publicada (Springer): no se pudo leer.** Springer devuelve una página de verificación a clientes automáticos y no hay manuscrito en PMC ni en Europe PMC (comprobado). Todo lo que sigue sale del repositorio oficial y del preprint (arXiv). El preprint **no se puede citar**.

## Fuentes y su tipo

| Id | Fuente | Tipo | ¿Citable? |
|---|---|---|---|
| F1 | Ghosh, Poynton, Visweswaran, Batmanghelich. Mammo-CLIP. MICCAI 2024, LNCS, DOI 10.1007/978-3-031-72390-2_59 | Publicada (Springer) | Sí, pero **no leída** (bloqueo) |
| F2 | https://github.com/batmanlab/Mammo-CLIP (README, `src/codebase/configs/*.yaml`, `breastclip/data/datamodule.py`, `data_csv/clip_vindr_final.csv`); clon del 19/11/2026, commit `0d68563` (15/04/2026) | Repositorio oficial de código | Sí, como código/datos del autor; no sustituye al artículo |
| F3 | https://huggingface.co/shawn24/Mammo-CLIP (README y pesos); copia local en `/home/pdjarrin/Datasets/weights/mammo_clip/` | Repositorio oficial de pesos | Sí, como fuente del peso; el README remite al artículo y no describe datos |
| F4 | arXiv:2405.12255v2 (22/05/2024), https://arxiv.org/abs/2405.12255 | **Preprint** | **No** |

El texto de F4 (HTML de arXiv) coincide con el título, los autores y los experimentos de F1. No se pudo comprobar que la versión publicada no lo cambie.

## (a) Bases usadas para preentrenar y su tipo

**Cita literal F2 (README, sección "Data preparation for pretraining"):**
"Our image-text dataset is an in-house dataset."
"We use VinDr dataset as image-label dataset though it can be expanded to any such datasets."

**Cita literal F4 (preprint, sección 3.2):**
"We develop 2 variant of Mammo-CLIP models: one pre-trained with the UPMC dataset only and the other using both the UPMC and VinDr datasets."

**Cita literal F4 (sección 3.1):**
"The UPMC dataset includes 13,829 patient-report pairs, resulting in 25,355 screening mammograms (BI-RADS 0-2) with patients having at least one CC or MLO view. We use 0.8/0.2 for the train/val split."
"This dataset is collected by the University of Pittsburgh Medical Center (UPMC)." (introducción)

**Qué checkpoint es cuál (inferencia, con la evidencia):**
- F2 lista dos pesos preentrenados: `b5-model-best-epoch-7.tar` ("Best performance") y `b2-model-best-epoch-10.tar` ("Lightweight"). No dice con qué datos se entrenó cada uno.
- Los comandos de F2 para tareas posteriores usan la ruta `.../outputs/img_text_clip/b5_detector_period_n/checkpoints/fold_0/b5-model-best-epoch-7.tar`.
- La configuración `pre_train_b5_clip.yaml` (solo imagen-texto, datos `img_text_wo_period`) escribe en `hydra.run.dir = .../outputs/img_text_clip/b5_detector_period_${base.period}`, con `period: "n"`. **Coincide exactamente.**
- La configuración con VinDr, `pre_train_b5_w_vindr_clip.yaml`, escribe en `.../outputs/img_text_vindr_clip/b5_detector_prompts_all_period_n`. **No coincide.**
- Conclusión: el B5 época 7 viene de la corrida **solo UPMC**. Si el autor hubiera publicado el B5 con VinDr, la ruta sería otra. Falta la confirmación explícita del autor (pregunta posible por correo o por `issue` en GitHub).
- El fichero `.tar` (ZIP de torch, 3.178 entradas) guarda solo los pesos (`model`, `logit_scale`); no lleva configuración ni lista de datos. Se miró el índice del pickle sin ejecutarlo.

**Tipo de las imágenes de UPMC: no consta.**
- Ninguna fuente leída dice digital o película. F4 dice "screening mammograms" y "BI-RADS 0-2"; los datos están en DICOM (`img_text/DICOM/images_png_CC_MLO` en el YAML de F2).
- Lo razonable es que sea mamografía digital de un hospital de EE. UU. (años recientes). **Es una suposición, no un dato.** No se debe escribir como hecho.
- El comentario de `src/massfeat/autonomo/entrenar_seg.py:232` ("preentrenado con mamografia digital") afirma más de lo que consta. Corregir cuando se pueda editar el código.

**Resolución y normalización** (F2, YAML): imágenes de 1520 x 912, media 0,3089279, desviación 0,25053555. El proyecto usa esas dos cifras (`src/massfeat/features/deep.py:159`).

## (b) VinDr-Mammo: ¿qué partición?

**Para el B5 época 7 (el que usa el proyecto): ninguna.** Ver (a). La variante con VinDr es otra corrida.

**Para la variante con VinDr (no usada aquí).** Código de F2, `breastclip/data/datamodule.py`:
```
if data_config[dataset]["name"].lower() == "vindr":
    train_df = df[df['split'] == "training"]
    valid_df = df[df['split'] == "test"]
```
- El CSV de preentrenamiento `clip_vindr_final.csv` trae 9.999 filas (por paciente y lateralidad): 7.999 `training` y 2.000 `test`. Son las particiones oficiales de VinDr (en `vindr_detection_v1_folds.csv`, 16.391 filas `training` y 4.095 `test`, por imagen).
- Es decir, esa variante **entrena** con el `training` de VinDr y usa el `test` **solo como validación** (selección de la mejor época). Los gradientes no tocan el `test`; la elección de época sí lo ve.
- Para las tareas posteriores F4 dice: "We use the train-test split in [15]" (VinDr) y "localize mass and calcification in the VinDr dataset on a held-out test set". El `test` de VinDr es su base de prueba, no de preentrenamiento.

## (c) CBIS-DDSM, CMMD/TOMPEI-CMMD, CDD-CESM, INbreast

- Ninguna de las fuentes F2, F3 ni F4 nombra estas cuatro bases. En F2 y F4 las únicas bases citadas son UPMC, VinDr-Mammo y RSNA (RSNA solo en evaluación: clasificación de cáncer).
- Para el B5 época 7 (solo UPMC) eso es coherente: UPMC es un hospital propio; no hay mezcla con bases públicas.
- Límite: "no se nombran" no prueba "no se usaron" si el texto publicado F1 dice más. Pero F2 enumera los CSV de preentrenamiento (`clip_pretrain_100.csv` y `clip_vindr_final.csv`) y no hay otros.
- Además, CBIS-DDSM, CMMD, CDD-CESM e INbreast no tienen informes de radiología del tipo texto libre que exige el preentrenamiento imagen-texto. Argumento indirecto, sin cita.

## Checkpoint exacto del proyecto

- Peso: `b5-model-best-epoch-7.tar`, de Hugging Face `shawn24/Mammo-CLIP`, carpeta `Pre-trained-checkpoints/` (CC BY-NC-SA 4.0). Descarga y extracción del codificador: `docs/historico/reproducir_noviembre.md:128-155`.
- Archivo en disco: `/home/pdjarrin/Datasets/weights/mammo_clip/b5-model-best-epoch-7_image_encoder.pt` (variable `MAMMO_CLIP_DIR`).
- Código: `src/massfeat/features/deep.py:162-176` (`mammo_clip_state_dict`; su docstring ya dice "preentrenado solo con UPMC, ni CBIS-DDSM ni VinDr"). Lo usan el detector (`src/massfeat/detection/detector.py:282-287`) y el segmentador (`src/massfeat/detection/seg_lab.py:149-157`).
- YAML: `weights: mammo_clip_b5` en `configs/experiments/exp012_det_effb5_mammoclip.yaml:19`, `exp017_busqueda/*` (p. ej. `exp017_g0_06_da8da5a6.yaml:10`), `exp022_final/*` (p. ej. `exp022_top1_s2.yaml:10`) y `exp042_det_digital/*` (p. ej. `exp042_vd_top3_s4.yaml:35`).
- Solo se usa el codificador de imagen; el de texto (BioClinicalBERT) no entra.
- También existe el B2 (`b2-model-best-epoch-10.tar`) en sondas y en exp005; mismo origen, misma incertidumbre.

## Consecuencias para la tesis

- **Reserva de VinDr `test`: no se rompe por Mammo-CLIP.** Con el B5 época 7, ningún `test` de VinDr entró al preentrenamiento (inferencia de F2; confirmar con el autor). Declarar la hipótesis y su evidencia. Si el revisor la rechaza, hay un control parcial: `exp041_factores_digital/tabla.csv` tiene 6 EfficientNet-B5 con ImageNet (`effb5_in`; 4 sin VinDr y 2 con VinDr), que no pasan por Mammo-CLIP. Son pocos para un conjunto de 10; no es el pareado completo.
- **"Detector solo película" debe cambiar.** Decir: "detectores **ajustados** solo con película (etiquetas y cajas de CBIS-DDSM), con codificador EfficientNet-B5 preentrenado por Ghosh et al. con pares mamografía-informe de UPMC (hospital de EE. UU.; modalidad no indicada en la fuente)". No afirmar "digital" ni "película" para UPMC. Aplica a capítulo de métodos L96, L187 y a S7 de `docs/revision_metodos.md`; y a `docs/historico/reproducir_noviembre.md:8`.
- **"Ninguna imagen de evaluación vista" (L25) se sostiene con matiz.** El preentrenamiento no usó CBIS val/prueba, TOMPEI, CDD-CESM ni INbreast (no se nombran). Añadir: "salvo lo que contenga la base interna UPMC, que no es pública y no se puede comprobar". Es el límite honesto.
- **Amenaza para la sección 6 de resultados.** La historia "película → digital" no es limpia: el codificador pudo ver mamografía de UPMC, un hospital de EE. UU. Los 12 del campeón y los 10 de E_V10 lo comparten, y por eso **no explica** la diferencia entre ellos. Sí limita decir que el efecto de VinDr parte de "cero digital". Los 13 detectores `effb5_mc` sin VinDr de `docs/r1_sin_vindr.md` comparten el mismo codificador, así que ese control aísla VinDr pero no el efecto de Mammo-CLIP.
- **Pendientes.** (1) Leer F1 en Springer a mano y confirmar que dice lo mismo que F4 (modalidad de UPMC, qué variante son los pesos). (2) Confirmar con el autor (shawn24@bu.edu o `issue`) que el B5 época 7 es solo UPMC. (3) Si las dos confirmaciones salen, citar F1 + el repositorio (F2/F3) y no F4. Si (1) no se puede, citar F2/F3 solo para lo que muestran (configuración y ruta) y marcar el resto como "no verificado en la fuente publicada".
