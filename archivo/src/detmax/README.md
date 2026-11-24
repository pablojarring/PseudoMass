# DETECTOR: conjunto heterogéneo y calibrado con cajas reajustadas por máscara

Versión del proyecto centrada solo en **maximizar la detección de masas** en CBIS-DDSM
frente al estado del arte, medida con **mAP50-95** (COCO), mAP50 y FROC. Creada el 26/10/2026.
Reutiliza el paquete `massfeat` del repositorio `BreastMassFeatureExtraction` (caché a 1.536 px,
partición por paciente de exp002, Faster R-CNN ya entrenados y segmentador ConvNeXt-T de exp005).

## Resultado (prueba oficial: 361 mamografías, 378 masas)

| Detector | mAP50-95 | mAP50 | mAP75 | Sens. a 1 FP/img |
|---|---|---|---|---|
| Mejor Faster R-CNN solo | 0,247 | 0,619 | 0,121 | 0,836 |
| Conjunto anterior (exp020, 3 Faster R-CNN) | 0,288 | 0,659 | 0,189 | 0,844 |
| **Propuesto** (12 miembros + reajuste) | **0,308** [0,279-0,338] | **0,677** [0,636-0,728] | **0,193** | 0,857 |
| Variante compacta (2 Faster R-CNN + 1 YOLOv11-L) | 0,296 | 0,665 | – | 0,839 |
| Mejor publicado en la misma prueba (Manolakis 2025, YOLOv8n) | 0,230 | 0,540 | – | – |

- Mejora sobre exp020: +0,020 de mAP50-95 (IC95 pareado 0,008-0,031); +0,017 de mAP50 (IC cruza 0).
- Cascada con el segmentador, umbral a 1 FP/img: Dice 0,809 en las halladas, 0,693 en todas (0 a las perdidas); oráculo 0,838.
- Costo: 0,47 s por mamografía en una H200; 36 s en una CPU de 8 hilos (compacto: 8,5 s).

## Método (Fig. 1 de `latex/main.pdf`)

1. Entrada a 1.536 px.
2. 1) 12 miembros: 8 Faster R-CNN EfficientNet-B5 con pesos Mammo-CLIP, 2 YOLOv11-L, 1 YOLOv11-X y 1 RT-DETR-X (COCO).
   2) Volteo en prueba. 3) Calibración de Platt por miembro (validación). 4) WBF ponderado (IoU 0,55; peso 1 R-CNN, 0,5 familias nuevas).
   5) Reajuste: caja = 0,5·caja de la máscara del U-Net ConvNeXt-T + 0,5·caja fundida; puntuación × confianza media de la máscara.
3. Salida: cajas con puntuación calibrada.

Todo se elige en validación (188 imágenes, agrupada por paciente). La selección voraz miembro a miembro se
descartó: con 188 imágenes de validación se quedaba con un solo detector (ablación en `outputs/ablacion_seleccion_voraz`).

## Estructura

| Ruta | Qué es |
|---|---|
| `src/detmax/metrics.py` | mAP estilo COCO (101 puntos), bootstrap, Dice de caja |
| `src/detmax/data.py` | exporta la caché a PNG + etiquetas YOLO sin cambiar el tamaño (`/home/pdjarrin/Datasets/derived/cbis_yolo_1536`) |
| `src/detmax/train_ultra.py` | entrena YOLOv11 y RT-DETR (transferencia desde COCO) |
| `src/detmax/predict_ultra.py` | predicciones de validación y prueba con volteo |
| `src/detmax/fuse.py` | calibración, WBF ponderado, selección por familias, reajuste, resumen |
| `src/detmax/refine.py` | reajuste de cajas con la máscara del segmentador |
| `src/detmax/cascade.py` | Dice de la cascada con las cajas finales (reutiliza exp009) |
| `src/detmax/variants.py` | variantes compactas para equipos de hospital |
| `src/detmax/benchmark.py` | parámetros, latencia GPU/CPU y memoria |
| `scripts/lanzar_miembros.sh` | lanza los entrenamientos en la sesión tmux `detector` |
| `scripts/cifras.py` → `latex/cifras.json` | cada cifra del documento con su origen |
| `scripts/make_figuras.py` | figuras del documento |
| `scripts/compilar_latex_docker.sh` | compila `latex/main.tex` en Docker (`texlive-ieee:local`) |
| `outputs/` | miembros entrenados, predicciones, resúmenes y logs |

## Reproducir

Desde `BreastMassFeatureExtraction` (entornos `.venv` y `.venv-yolo`), con `PYTHONPATH=../TESIS/DETECTOR/src`:

```sh
.venv-yolo/bin/python -m detmax.data /home/pdjarrin/Datasets/derived/cbis_yolo_1536
sh ../TESIS/DETECTOR/scripts/lanzar_miembros.sh            # tmux `detector`, ~1-2 h
.venv-yolo/bin/python -m detmax.predict_ultra yolo11l_s0 --device 0   # y los demás miembros
.venv/bin/python -c "from detmax import fuse; fuse.run('conjunto_heterogeneo')"
.venv/bin/python -m detmax.cascade conjunto_heterogeneo
.venv/bin/python -m detmax.variants
.venv-yolo/bin/python -m detmax.benchmark --device cuda:0 --members frcnn:exp022_top2_s3 ultra:yolo11l_s0 ultra:yolo11x_s0 ultra:rtdetr_x_s0 seg
.venv/bin/python ../TESIS/DETECTOR/scripts/cifras.py
.venv/bin/python ../TESIS/DETECTOR/scripts/make_figuras.py
sh ../TESIS/DETECTOR/scripts/compilar_latex_docker.sh
```

## Límites

- CBIS-DDSM no trae mamografías normales: FP/imagen solo sobre imágenes con masa.
- Los contornos de CBIS-DDSM son gruesos: incluso la caja de la máscara tiene IoU mediano 0,73 con la anotada,
  así que el mAP50-95 tiene techo bajo para cualquier método.
- Los tiempos de CPU se midieron en el servidor limitado a 8 hilos, no en una estación real.
- Mammo-CLIP tiene licencia CC BY-NC-SA 4.0 (no comercial): sirve para investigación, no para uso clínico sin acuerdo.
- Sin reentrenar, los detectores pierden 6-12 puntos en mamografía digital (exp024).
