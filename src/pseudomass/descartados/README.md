# Métodos descartados

Esta carpeta guarda los métodos que se probaron durante la tesis y no forman parte del sistema propuesto. Están para
mostrar qué se intentó y por qué no se adoptó. El documento final no depende de ninguno: el verificador
(`scripts/documento/verificar_documento.py`) no importa nada de aquí.

Los módulos se pasaron del paquete antiguo (`massfeat`, `detmax`) al actual (`pseudomass`). Solo cambiaron los nombres de
los módulos que importan y las rutas, que ahora salen de `pseudomass.rutas`. Todos importan sin error, y sus pruebas
están en `tests/descartados/`. Para correrlos de nuevo hacen falta las salidas de los experimentos de los que parten
(predicciones, pesos), que no están en el repositorio.

La columna **Datos** dice qué particiones usó cada uno. Los experimentos de octubre (bucles 2 a 4) se midieron también en
la prueba de CBIS-DDSM, antes de fijar el protocolo de prueba única. Por eso el documento dice que esa prueba no es ciega
para la línea base. Los de noviembre (`autonomo/`) usaron solo validación.

## Detección y cascada (`deteccion/`)

| Módulo | Qué probaba | Qué pasó | Datos |
|---|---|---|---|
| `fp_reducer.py` (exp014) | Un segundo modelo que reordena las candidatas del detector con rasgos DINOv2, geometría y puntuación | Solo, empeoraba la FROC; combinado con la puntuación del detector, la mejora quedó dentro del ruido | Validación y prueba de CBIS-DDSM |
| `oracle.py` (exp015) | Oráculos: cuánto ganaría la cascada si una etapa fuera perfecta | El detector propone casi todas las masas; el problema es ordenarlas | Validación de CBIS-DDSM |
| `massseg_repro.py` (exp018) | MassSeg-Framework (YOLOv11-nano + Chan-Vese) con la partición por paciente de esta tesis | Menor Dice que nuestra cascada, tanto en las masas halladas como contando las perdidas; no se adoptó | Validación y prueba de CBIS-DDSM |
| `final_stage.py` (exp022) | Cierre del bucle 3: semillas de los ganadores de la búsqueda, conjunto final elegido en validación y comparación con MassSeg | De aquí salen los detectores `exp022_*` (ver `docs/experimentos.md`) | Validación y prueba de CBIS-DDSM |
| `baseline_cascade.py` (exp023) | Los mejores segmentadores base de exp002 dentro de la cascada | UNet++ empató con la U-Net ConvNeXt-T; la ganancia de la cascada venía del conjunto de detectores | Validación y prueba de CBIS-DDSM |
| `zero_shot_vindr.py` (exp024) | Detectores entrenados solo con película aplicados sin reentrenar a mamografía digital | Perdían sensibilidad frente al mismo detector entrenado con VinDr-Mammo. Motivó adaptar el detector a mamografía digital | Prueba oficial de VinDr-Mammo (no se usó para entrenar ni elegir nada del sistema final) |
| `transfer.py` (exp004) | Segmentadores de película aplicados sin reentrenar a VinDr-Mammo | Perdían Dice en digital. Motivó la supervisión digital de la Fase 2 | Masas de VinDr-Mammo con la caja anotada |
| `cascade.py`, `variants.py`, `benchmark.py` | Dice de la cascada con las cajas del conjunto, variantes compactas del conjunto y su coste | Medidas de la cascada de referencia; el sistema final usa su propia huella (`scripts/documento/e3_huella*.py`) | Validación y prueba de CBIS-DDSM |
| `dosvistas.py` | Reordenar cada caja con la evidencia de la otra proyección (CC y MLO) de la misma mama | Negativo: la validación eligió no usar la otra vista en casi todos los pliegues; CBIS-DDSM no trae mamas normales y la otra vista casi siempre tiene masa | Validación de CBIS-DDSM |

## Trabajo autónomo de noviembre (`autonomo/`)

| Módulo | Qué probaba | Qué pasó |
|---|---|---|
| `motor.py`, `genome.py`, `fusion.py` | Búsqueda evolutiva del conjunto de detección (miembros y pesos, IoU de WBF, calibración, espejo, agregación) | Sin mejora fuera de muestra: con validación cruzada anidada por paciente quedó al nivel de la cascada de referencia |
| `dice_reservado.py` | Dice de la cascada en el pliegue reservado de esa validación cruzada | Confirmó que la búsqueda no mejoraba el Dice |
| `barrido_seg.py` (exp027) | Barrido de la ventana, el umbral, el TTA y el segmentador de la Fase 2 (800 configuraciones) | Diferencia no significativa con validación cruzada anidada |
| `conforme.py` (exp029) | Umbral del detector con garantía estadística de sensibilidad (control de riesgo conforme) | Garantizar el 95 % con 104 pacientes de validación exigía demasiadas falsas alarmas por imagen; quedó como resultado de límite |
| `estilo_anotacion.py` | Cuánto de la pérdida en digital se debe al estilo del contorno anotado (dilatar o erosionar la máscara) | Casi nada: la pérdida está en masas de bajo contraste |
| `reventana.py` | Segmentar, recortar de nuevo con la caja de la máscara y volver a segmentar | Ganancia despreciable |
| `fusion_mascaras.py` | Fundir las máscaras de detecciones duplicadas de una misma masa | Ganancia despreciable |
| `umbral_imagen.py` | Reglas de aceptación por imagen en lugar de un umbral global | Nula |
| `seg_detector.py` | Usar el segmentador como detector con ventanas deslizantes | Negativa |
| `auditoria_exp022.py` | Diez detectores frente a ocho, sin los dos que habían visto la prueba de CBIS-DDSM | Auditoría de exposición a la prueba; el sistema final excluye esos detectores por regla (`scripts/sistema/e4_regla.py`) |
| `r2_dice_iou.py` | Dice de la cascada exigiendo IoU ≥ 0,1 o ≥ 0,5 entre cajas | Análisis descriptivo para el capítulo de resultados |

## Embeddings para un modelo de lenguaje (`caracteristicas/`)

Fuera del alcance final: el 15/11/2026 la tesis quedó en detección y segmentación. Sus configuraciones son
`configs/experiments/exp006` a `exp008`.

| Módulo | Qué probaba |
|---|---|
| `attribute_finetune.py` (exp008) | DINOv2 ajustado para conservar forma, margen y malignidad de la masa |
| `embedding_ceiling.py` (exp019) | Qué limita ese embedding: cantidad de datos, acuerdo entre vistas de las etiquetas y uso de las dos vistas |

## Lo que no está aquí

Los guiones de análisis intermedios (`n1`, `n2`, `n6`, `n8`, `r1`, `r2`, auditorías de exp022, figuras e informes de
noviembre) y el cuaderno de demostración del 10/11 siguen en la etiqueta `v2.0-final`, carpeta `archivo/`:

```bash
git show v2.0-final:archivo/README.md
```
