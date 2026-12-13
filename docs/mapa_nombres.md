# Mapa de nombres: de MammographyVLM (v1.0-tesis) a PseudoMass

El documento final de la tesis (Entregable 3, versión 3) cita rutas y módulos con los nombres anteriores a la limpieza del 23-24/11/2026. Esta tabla da la ruta nueva de cada archivo. La versión con los nombres originales, tal como se entregó, es la etiqueta `v1.0-tesis` de git (`git checkout v1.0-tesis`).

## Paquetes

| Antes | Ahora |
|---|---|
| `massfeat` (repositorio BreastMassFeatureExtraction, rama `autonomo`) | `pseudomass` |
| `detmax` (carpeta `TESIS/DETECTOR`) | `pseudomass.deteccion` (`wbf`, `reajuste`, `datos_yolo`) y `pseudomass.evaluacion.metricas` |
| `massfeat.autonomo.*` | repartido por fase: `pseudomass.datos`, `deteccion`, `segmentacion`, `evaluacion` |
| `massfeat.detection.*` | `pseudomass.deteccion`, `segmentacion`, `evaluacion` o `datos`, según lo que hace |
| `massfeat.data.*` | `pseudomass.datos.*` |
| `massfeat.features.*` | `pseudomass.caracteristicas.*` |
| `massfeat.evaluation.*` | `pseudomass.evaluacion.*` |
| Rutas fijas `/home/pdjarrin/...` | `pseudomass.rutas` (lee `configs/paths.yaml`) y `scripts/entorno.sh` |
| `entregables/entregable3/scripts/e3_*.py`, `e4_saml_val.sh`, `apertura_prueba.sh` (copias idénticas) | `scripts/documento/` y `scripts/sistema/` (se dejó una sola copia) |
| Estructura del proyecto VLM anterior (`interface/`, `baselines/`, `comparison/`, `shared/`, `proposed_method/language`, `proposed_method/end_to_end`) | no está: eran carpetas sin código. Se ven en la etiqueta `v1.0-tesis` |

## Código del sistema final (55)

| Antes | Ahora |
|---|---|
| `src/detmax/data.py` | `src/pseudomass/deteccion/datos_yolo.py` |
| `src/detmax/fuse.py` | `src/pseudomass/deteccion/wbf.py` |
| `src/detmax/metrics.py` | `src/pseudomass/evaluacion/metricas.py` |
| `src/detmax/refine.py` | `src/pseudomass/deteccion/reajuste.py` |
| `src/massfeat/__init__.py` | `src/pseudomass/__init__.py` |
| `src/massfeat/autonomo/auditoria.py` | `src/pseudomass/evaluacion/auditoria.py` |
| `src/massfeat/autonomo/cascada_val.py` | `src/pseudomass/evaluacion/cascada_val.py` |
| `src/massfeat/autonomo/diagnostico_digital.py` | `src/pseudomass/deteccion/diagnostico_digital.py` |
| `src/massfeat/autonomo/entrenar_caja.py` | `src/pseudomass/segmentacion/entrenar_caja.py` |
| `src/massfeat/autonomo/entrenar_seg.py` | `src/pseudomass/segmentacion/entrenar_seg.py` |
| `src/massfeat/autonomo/evaluar_seg.py` | `src/pseudomass/evaluacion/evaluar_seg.py` |
| `src/massfeat/autonomo/externas/__init__.py` | `src/pseudomass/datos/externas/__init__.py` |
| `src/massfeat/autonomo/externas/cdd_cesm.py` | `src/pseudomass/datos/externas/cdd_cesm.py` |
| `src/massfeat/autonomo/externas/evaluar_campeon.py` | `src/pseudomass/evaluacion/campeon.py` |
| `src/massfeat/autonomo/externas/inbreast.py` | `src/pseudomass/datos/externas/inbreast.py` |
| `src/massfeat/autonomo/externas/tompei_cmmd.py` | `src/pseudomass/datos/externas/tompei_cmmd.py` |
| `src/massfeat/autonomo/factores_digital.py` | `src/pseudomass/deteccion/factores_digital.py` |
| `src/massfeat/autonomo/incertidumbre_semillas.py` | `src/pseudomass/evaluacion/incertidumbre_semillas.py` |
| `src/massfeat/autonomo/pool.py` | `src/pseudomass/evaluacion/pool.py` |
| `src/massfeat/autonomo/prueba_unica.py` | `src/pseudomass/evaluacion/prueba_unica.py` |
| `src/massfeat/autonomo/pseudo_sam.py` | `src/pseudomass/segmentacion/pseudo_sam.py` |
| `src/massfeat/autonomo/recorte_caja.py` | `src/pseudomass/segmentacion/recorte_caja.py` |
| `src/massfeat/autonomo/roles.py` | `src/pseudomass/evaluacion/roles.py` |
| `src/massfeat/autonomo/sam_control.py` | `src/pseudomass/segmentacion/sam_control.py` |
| `src/massfeat/autonomo/trasplante.py` | `src/pseudomass/segmentacion/trasplante.py` |
| `src/massfeat/autonomo/verificador.py` | `src/pseudomass/evaluacion/verificador.py` |
| `src/massfeat/cli.py` | `src/pseudomass/cli.py` |
| `src/massfeat/config.py` | `src/pseudomass/config.py` |
| `src/massfeat/data/__init__.py` | `src/pseudomass/datos/__init__.py` |
| `src/massfeat/data/curation/__init__.py` | `src/pseudomass/datos/curation/__init__.py` |
| `src/massfeat/data/curation/base.py` | `src/pseudomass/datos/curation/base.py` |
| `src/massfeat/data/curation/cbis_ddsm.py` | `src/pseudomass/datos/curation/cbis_ddsm.py` |
| `src/massfeat/data/curation/dmid.py` | `src/pseudomass/datos/curation/dmid.py` |
| `src/massfeat/data/download.py` | `src/pseudomass/datos/download.py` |
| `src/massfeat/data/splits.py` | `src/pseudomass/datos/splits.py` |
| `src/massfeat/detection/analysis.py` | `src/pseudomass/evaluacion/analysis.py` |
| `src/massfeat/detection/cbis_cascade.py` | `src/pseudomass/deteccion/cbis_cascade.py` |
| `src/massfeat/detection/cbis_index.py` | `src/pseudomass/datos/cbis_index.py` |
| `src/massfeat/detection/detector.py` | `src/pseudomass/deteccion/detector.py` |
| `src/massfeat/detection/domain.py` | `src/pseudomass/deteccion/domain.py` |
| `src/massfeat/detection/ensemble.py` | `src/pseudomass/deteccion/ensemble.py` |
| `src/massfeat/detection/explain.py` | `src/pseudomass/evaluacion/explain.py` |
| `src/massfeat/detection/patches.py` | `src/pseudomass/datos/patches.py` |
| `src/massfeat/detection/search.py` | `src/pseudomass/deteccion/search.py` |
| `src/massfeat/detection/seg_lab.py` | `src/pseudomass/segmentacion/seg_lab.py` |
| `src/massfeat/detection/segmentation.py` | `src/pseudomass/segmentacion/segmentation.py` |
| `src/massfeat/evaluation/families.py` | `src/pseudomass/evaluacion/families.py` |
| `src/massfeat/evaluation/statistics.py` | `src/pseudomass/evaluacion/statistics.py` |
| `src/massfeat/features/__init__.py` | `src/pseudomass/caracteristicas/__init__.py` |
| `src/massfeat/features/base.py` | `src/pseudomass/caracteristicas/base.py` |
| `src/massfeat/features/deep.py` | `src/pseudomass/caracteristicas/deep.py` |
| `src/massfeat/features/shape_texture.py` | `src/pseudomass/caracteristicas/shape_texture.py` |
| `src/massfeat/schema.py` | `src/pseudomass/schema.py` |
| `src/massfeat/utils/__init__.py` | `src/pseudomass/utils/__init__.py` |
| `src/massfeat/utils/gpu.py` | `src/pseudomass/utils/gpu.py` |

## Guiones del sistema y del documento (15)

| Antes | Ahora |
|---|---|
| `scripts/apertura_prueba.sh` | `scripts/sistema/apertura_prueba.sh` |
| `scripts/e3_auditoria_duplicados_test.py` | `scripts/documento/e3_auditoria_duplicados_test.py` |
| `scripts/e3_auditoria_fuga.py` | `scripts/documento/e3_auditoria_fuga.py` |
| `scripts/e3_dice_condicionado.py` | `scripts/documento/e3_dice_condicionado.py` |
| `scripts/e3_figura_resumen.py` | `scripts/documento/e3_figura_resumen.py` |
| `scripts/e3_figuras.py` | `scripts/documento/e3_figuras.py` |
| `scripts/e3_figuras2.py` | `scripts/documento/e3_figuras2.py` |
| `scripts/e3_figuras_test.py` | `scripts/documento/e3_figuras_test.py` |
| `scripts/e3_huella.py` | `scripts/documento/e3_huella.py` |
| `scripts/e4_regla.py` | `scripts/sistema/e4_regla.py` |
| `scripts/e4_saml_val.sh` | `scripts/sistema/e4_saml_val.sh` |
| `scripts/inbreast_evaluar_seg.py` | `scripts/sistema/inbreast_evaluar_seg.py` |
| `scripts/inbreast_val.sh` | `scripts/sistema/inbreast_val.sh` |
| `scripts/prueba_unica.sh` | `scripts/sistema/prueba_unica.sh` |
| `scripts/tablas_tesis.py` | `scripts/documento/tablas_tesis.py` |

## Estudios que sostienen el diseño (20)

Estaban en `archivo/` desde la limpieza de noviembre; el 12/12/2026 pasaron al código actual porque el documento cita sus resultados.

| Antes | Ahora |
|---|---|
| `scripts/n3_inventario_comparaciones.py` | `scripts/estudios/n3_inventario_comparaciones.py` |
| `scripts/n5_cv_regla_b.py` | `scripts/estudios/n5_cv_regla_b.py` |
| `scripts/n7_sin_vindr_cascada.py` | `scripts/estudios/n7_sin_vindr_cascada.py` |
| `scripts/p9_figuras.py` | `scripts/documento/p9_figuras.py` |
| `scripts/r1_sin_vindr.py` | `scripts/estudios/r1_sin_vindr.py` |
| `src/detmax/predict_ultra.py` | `src/pseudomass/deteccion/ultra_predecir.py` |
| `src/detmax/train_ultra.py` | `src/pseudomass/deteccion/ultra_entrenar.py` |
| `src/massfeat/autonomo/apuestas_dominio.py` | `src/pseudomass/estudios/apuestas_dominio.py` |
| `src/massfeat/autonomo/cuantos_detectores.py` | `src/pseudomass/estudios/cuantos_detectores.py` |
| `src/massfeat/autonomo/techo_digital.py` | `src/pseudomass/estudios/techo_digital.py` |
| `src/massfeat/autonomo/ultra_digital.py` | `src/pseudomass/estudios/ultra_digital.py` |
| `tests/test_autonomo_apuestas_dominio.py` | `tests/test_apuestas_dominio.py` |
| `tests/test_autonomo_cuantos_detectores.py` | `tests/test_cuantos_detectores.py` |
| `tests/test_autonomo_p9_figuras.py` | `tests/test_p9_figuras.py` |
| `tests/test_autonomo_techo_digital.py` | `tests/test_techo_digital.py` |
| `tests/test_autonomo_ultra_digital.py` | `tests/test_ultra_digital.py` |
| `tests/test_n3_inventario.py` | `tests/test_n3_inventario.py` |
| `tests/test_n5_cv_regla_b.py` | `tests/test_n5_cv_regla_b.py` |
| `tests/test_n7_sin_vindr_cascada.py` | `tests/test_n7_sin_vindr_cascada.py` |
| `tests/test_r1_sin_vindr.py` | `tests/test_r1_sin_vindr.py` |
| `scripts/a16_elipse_semillas.sh`, `scripts/p4_cuantos_detectores.sh` y los `lanzar*.sh` / `evaluar*.sh` de las carpetas de experimentos | `scripts/estudios/ablaciones.sh` (un estudio por palabra) |
| `TESIS/DETECTOR/scripts/lanzar_miembros.sh` | `scripts/linea_base/entrenar.sh ultralytics` |

Los YAML de `configs/experiments/` no cambiaron de sitio.

## Documentación (26)

| Antes | Ahora |
|---|---|
| `docs/auditoria.md` | `docs/historico/auditoria.md` |
| `docs/auditoria_prueba_exp022.md` | `docs/historico/auditoria_prueba_exp022.md` |
| `docs/diseno_caja_digital.md` | `docs/historico/diseno_caja_digital.md` |
| `docs/diseno_detector_digital.md` | `docs/historico/diseno_detector_digital.md` |
| `docs/embedding_vlm.md` | `docs/historico/embedding_vlm.md` |
| `docs/ensayo_prueba_val.md` | `docs/historico/ensayo_prueba_val.md` |
| `docs/ensayo_prueba_val_c_sam_ablacion.md` | `docs/historico/ensayo_prueba_val_c_sam_ablacion.md` |
| `docs/hallazgos_bucle1.md` | `docs/historico/hallazgos_bucle1.md` |
| `docs/n1_potencia_ni.md` | `docs/historico/n1_potencia_ni.md` |
| `docs/n2_calculos_menores.md` | `docs/historico/n2_calculos_menores.md` |
| `docs/n3_comparaciones_val_ext.csv` | `docs/historico/n3_comparaciones_val_ext.csv` |
| `docs/n3_inventario_comparaciones.md` | `docs/historico/n3_inventario_comparaciones.md` |
| `docs/n4_huella_ev10.md` | `docs/historico/n4_huella_ev10.md` |
| `docs/n5_cv_regla_b.md` | `docs/historico/n5_cv_regla_b.md` |
| `docs/n6_recorte_gt.md` | `docs/historico/n6_recorte_gt.md` |
| `docs/n7_sin_vindr_cascada.md` | `docs/historico/n7_sin_vindr_cascada.md` |
| `docs/n8_dice_imagen.md` | `docs/historico/n8_dice_imagen.md` |
| `docs/objetivos.md` | `docs/historico/objetivos.md` |
| `docs/r1_contrastes.md` | `docs/historico/r1_contrastes.md` |
| `docs/r1_equipo_densidad.md` | `docs/historico/r1_equipo_densidad.md` |
| `docs/r1_sin_vindr.json` | `docs/historico/r1_sin_vindr.json` |
| `docs/r1_sin_vindr.md` | `docs/historico/r1_sin_vindr.md` |
| `docs/r2_dice_iou_tabla2.md` | `docs/historico/r2_dice_iou_tabla2.md` |
| `docs/revision_capitulo.md` | `docs/historico/revision_capitulo.md` |
| `docs/revision_metodos.md` | `docs/historico/revision_metodos.md` |
| `docs/revision_resultados.md` | `docs/historico/revision_resultados.md` |

## Movido al archivo (76)

El 13/12/2026 la carpeta `archivo/` salió de `main`, porque nada del documento final depende de ella. Sigue en la
etiqueta `v2.0-final` (`git show v2.0-final:archivo/README.md`), y cada archivo está en su sitio original en `v1.0-tesis`.
Sus módulos de `src/` (los de `massfeat/autonomo`, `massfeat/detection`, `massfeat/features` y `detmax` de esta tabla) y sus
pruebas volvieron a `main` el mismo día, con los imports del paquete actual: están en `src/pseudomass/descartados/`
(`autonomo/`, `deteccion/` y `caracteristicas/`) y en `tests/descartados/`.

| Antes | Ahora |
|---|---|
| `.gitignore` | `archivo/gitignore_massfeat` |
| `README.md` | `archivo/README_vision_entregable3.md` |
| `README_massfeat.md` | `archivo/README_massfeat.md` |
| `notebooks/demo_cascada.ipynb` | `archivo/notebooks/demo_cascada.ipynb` |
| `scripts/a16_elipse_semillas.sh` | `archivo/scripts/a16_elipse_semillas.sh` |
| `scripts/auditoria_exp022.sh` | `archivo/scripts/auditoria_exp022.sh` |
| `scripts/auditoria_exp022_ev7.sh` | `archivo/scripts/auditoria_exp022_ev7.sh` |
| `scripts/bucle2_detectores.sh` | `archivo/scripts/bucle2_detectores.sh` |
| `scripts/detmax/cifras.py` | `archivo/scripts/detmax/cifras.py` |
| `scripts/detmax/compilar_latex_docker.sh` | `archivo/scripts/detmax/compilar_latex_docker.sh` |
| `scripts/detmax/lanzar_miembros.sh` | `archivo/scripts/detmax/lanzar_miembros.sh` |
| `scripts/detmax/make_figuras.py` | `archivo/scripts/detmax/make_figuras.py` |
| `scripts/exp_queue.sh` | `archivo/scripts/exp_queue.sh` |
| `scripts/figura_dosis_a16.py` | `archivo/scripts/figura_dosis_a16.py` |
| `scripts/figuras_20_11.py` | `archivo/scripts/figuras_20_11.py` |
| `scripts/figuras_t1_etapa2.py` | `archivo/scripts/figuras_t1_etapa2.py` |
| `scripts/incertidumbre_cesm_20_11.py` | `archivo/scripts/incertidumbre_cesm_20_11.py` |
| `scripts/make_demo_cascada.py` | `archivo/scripts/make_demo_cascada.py` |
| `scripts/make_informe.py` | `archivo/scripts/make_informe.py` |
| `scripts/n1_potencia_ni.py` | `archivo/scripts/n1_potencia_ni.py` |
| `scripts/n2_calculos_menores.py` | `archivo/scripts/n2_calculos_menores.py` |
| `scripts/n4_huella_ev10.py` | `archivo/scripts/n4_huella_ev10.py` |
| `scripts/n6_recorte_gt.py` | `archivo/scripts/n6_recorte_gt.py` |
| `scripts/n8_dice_imagen.py` | `archivo/scripts/n8_dice_imagen.py` |
| `scripts/p4_cuantos_detectores.sh` | `archivo/scripts/p4_cuantos_detectores.sh` |
| `scripts/r1_contrastes.py` | `archivo/scripts/r1_contrastes.py` |
| `scripts/r1_equipo_densidad.py` | `archivo/scripts/r1_equipo_densidad.py` |
| `scripts/r2_dice_iou.sh` | `archivo/scripts/r2_dice_iou.sh` |
| `scripts/r2_documento.py` | `archivo/scripts/r2_documento.py` |
| `scripts/r2_tabla2.py` | `archivo/scripts/r2_tabla2.py` |
| `scripts/saml56.sh` | `archivo/scripts/saml56.sh` |
| `src/detmax/README.md` | `archivo/src/detmax/README.md` |
| `src/detmax/__init__.py` | `archivo/src/detmax/__init__.py` |
| `src/detmax/benchmark.py` | `archivo/src/detmax/benchmark.py` |
| `src/detmax/cascade.py` | `archivo/src/detmax/cascade.py` |
| `src/detmax/dosvistas.py` | `archivo/src/detmax/dosvistas.py` |
| `src/detmax/variants.py` | `archivo/src/detmax/variants.py` |
| `src/massfeat/autonomo/__init__.py` | `archivo/src/massfeat/autonomo/__init__.py` |
| `src/massfeat/autonomo/auditoria_exp022.py` | `archivo/src/massfeat/autonomo/auditoria_exp022.py` |
| `src/massfeat/autonomo/barrido_seg.py` | `archivo/src/massfeat/autonomo/barrido_seg.py` |
| `src/massfeat/autonomo/conforme.py` | `archivo/src/massfeat/autonomo/conforme.py` |
| `src/massfeat/autonomo/dice_reservado.py` | `archivo/src/massfeat/autonomo/dice_reservado.py` |
| `src/massfeat/autonomo/estilo_anotacion.py` | `archivo/src/massfeat/autonomo/estilo_anotacion.py` |
| `src/massfeat/autonomo/fusion.py` | `archivo/src/massfeat/autonomo/fusion.py` |
| `src/massfeat/autonomo/fusion_mascaras.py` | `archivo/src/massfeat/autonomo/fusion_mascaras.py` |
| `src/massfeat/autonomo/genome.py` | `archivo/src/massfeat/autonomo/genome.py` |
| `src/massfeat/autonomo/motor.py` | `archivo/src/massfeat/autonomo/motor.py` |
| `src/massfeat/autonomo/r2_dice_iou.py` | `archivo/src/massfeat/autonomo/r2_dice_iou.py` |
| `src/massfeat/autonomo/reventana.py` | `archivo/src/massfeat/autonomo/reventana.py` |
| `src/massfeat/autonomo/seg_detector.py` | `archivo/src/massfeat/autonomo/seg_detector.py` |
| `src/massfeat/autonomo/umbral_imagen.py` | `archivo/src/massfeat/autonomo/umbral_imagen.py` |
| `src/massfeat/detection/__init__.py` | `archivo/src/massfeat/detection/__init__.py` |
| `src/massfeat/detection/baseline_cascade.py` | `archivo/src/massfeat/detection/baseline_cascade.py` |
| `src/massfeat/detection/final_stage.py` | `archivo/src/massfeat/detection/final_stage.py` |
| `src/massfeat/detection/fp_reducer.py` | `archivo/src/massfeat/detection/fp_reducer.py` |
| `src/massfeat/detection/massseg_repro.py` | `archivo/src/massfeat/detection/massseg_repro.py` |
| `src/massfeat/detection/oracle.py` | `archivo/src/massfeat/detection/oracle.py` |
| `src/massfeat/detection/transfer.py` | `archivo/src/massfeat/detection/transfer.py` |
| `src/massfeat/detection/zero_shot_vindr.py` | `archivo/src/massfeat/detection/zero_shot_vindr.py` |
| `src/massfeat/evaluation/__init__.py` | `archivo/src/massfeat/evaluation/__init__.py` |
| `src/massfeat/features/attribute_finetune.py` | `archivo/src/massfeat/features/attribute_finetune.py` |
| `src/massfeat/features/embedding_ceiling.py` | `archivo/src/massfeat/features/embedding_ceiling.py` |
| `tests/test_autonomo_barrido_seg.py` | `archivo/tests/test_autonomo_barrido_seg.py` |
| `tests/test_autonomo_conforme.py` | `archivo/tests/test_autonomo_conforme.py` |
| `tests/test_autonomo_dice_reservado.py` | `archivo/tests/test_autonomo_dice_reservado.py` |
| `tests/test_autonomo_estilo_anotacion.py` | `archivo/tests/test_autonomo_estilo_anotacion.py` |
| `tests/test_autonomo_fusion_mascaras.py` | `archivo/tests/test_autonomo_fusion_mascaras.py` |
| `tests/test_autonomo_incertidumbre_cesm.py` | `archivo/tests/test_autonomo_incertidumbre_cesm.py` |
| `tests/test_autonomo_motor.py` | `archivo/tests/test_autonomo_motor.py` |
| `tests/test_autonomo_seg_detector.py` | `archivo/tests/test_autonomo_seg_detector.py` |
| `tests/test_autonomo_umbral_imagen.py` | `archivo/tests/test_autonomo_umbral_imagen.py` |
| `tests/test_n1_potencia_ni.py` | `archivo/tests/test_n1_potencia_ni.py` |
| `tests/test_n6_recorte_gt.py` | `archivo/tests/test_n6_recorte_gt.py` |
| `tests/test_n8_dice_imagen.py` | `archivo/tests/test_n8_dice_imagen.py` |
| `tests/test_r1_contrastes.py` | `archivo/tests/test_r1_contrastes.py` |
| `tests/test_r2_dice_iou.py` | `archivo/tests/test_r2_dice_iou.py` |
