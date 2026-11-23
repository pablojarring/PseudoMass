# Extracción de características visuales de lesiones tipo masa en mamografía

Repositorio del proyecto integrador de **Pablo Jarrín**, Ingeniería en Ciencias
de la Computación, Universidad San Francisco de Quito.

**Tutor:** Noel Pérez Pérez · **Profesor del curso:** Ricardo Flores Moyano

---

## Qué resuelve

La categoría BI-RADS de una mamografía no se deriva de que haya una lesión, sino
de cómo es: su forma, su margen y su textura. Cuando esa información se entrega a
un modelo de lenguaje para que redacte el informe, llega a través de un vector y
una capa de proyección, de modo que **lo que la representación no conserve es
irrecuperable**, por fluido que sea el texto producido.

Este trabajo desarrolla el método de extracción de esas características y
compara, bajo un protocolo experimental común y sobre las mismas masas
segmentadas, distintas familias de extracción, midiendo cuánta información
diagnóstica preserva cada una y a qué coste.

El mapa entre los objetivos del documento de planificación y el código está en
**[docs/objetivos.md](docs/objetivos.md)**. Es el mejor punto de partida para
revisar el avance.

## Empezar

```bash
python -m pip install -e ".[dev]"
cp configs/paths.example.yaml configs/paths.yaml   # ajusta las rutas
massfeat info
```

```bash
massfeat datasets           # qué ofrece cada base frente a los requisitos
massfeat extractors         # extractores registrados y su estado
massfeat curate dmid        # normaliza una base y escribe registros e informe
massfeat split cbis_ddsm    # particiona agrupando por paciente
pytest                      # 66 pruebas
```

Segmentación, en el servidor con GPU:

```bash
massfeat download cbis_ddsm      # subconjunto de masas desde TCIA, 77 GB
massfeat seg-prepare             # índice por contenido y parches
massfeat seg-train configs/experiments/exp002_segmentacion_roi_cbis.yaml
massfeat seg-analyze configs/experiments/exp002_segmentacion_roi_cbis.yaml unet_resnet34
```

Laboratorio de segmentación (cada modelo sale con Dice centrado y desplazado,
contorno, explicabilidad con fidelidad por borrado y sonda del embedding), y
cascada detector → segmentador:

```bash
massfeat lab-queue configs/experiments/exp005_lab_segmentacion.yaml   # reparte corridas entre GPU libres
massfeat lab-collect configs/experiments/exp005_lab_segmentacion.yaml # tabla comparativa
massfeat cascade-prepare configs/experiments/exp009_cascada_cbis.yaml
massfeat det-train configs/experiments/exp009_cascada_cbis.yaml
massfeat cascade-eval configs/experiments/exp009_cascada_cbis.yaml --run r1_enc_convnext_t --tta
```

Demostración de la cascada ganadora, etapa por etapa y con una figura por celda, sobre
mamografías de la prueba (solo carga pesos ya entrenados):
`notebooks/demo_cascada.ipynb`, regenerable con `python scripts/make_demo_cascada.py`.

Detector, transferencia a VinDr-Mammo y familias de extracción (exp003, exp004,
exp001). Las tres cosas juntas, esperando GPU libre y con estado en
`outputs/experiments/_queue/status.json`:

```bash
massfeat det-prepare configs/experiments/exp003_detector_vindr.yaml   # CPU, ~3 min
bash scripts/exp_queue.sh                                             # tmux: exp-queue
```

Cada comando de GPU acepta `--smoke` (lote mínimo, valida el flujo) y
`--wait-gpu MIB` (espera memoria libre en un servidor compartido).

## Cómo está organizado

```
src/massfeat/
├── schema.py          Registro canónico de lesión y vocabulario BI-RADS cerrado
├── config.py          Rutas y configuración de experimentos
├── cli.py             Línea de comandos
├── data/              OE1 · curación por base de datos y particiones
│   ├── curation/        cbis_ddsm.py, dmid.py
│   ├── splits.py        agrupadas por paciente, con manifiesto
│   └── download.py      subconjunto de masas de CBIS-DDSM desde TCIA
├── detection/         OE2 · segmentación a nivel de ROI y detector
│   ├── detector.py      Faster R-CNN sobre mamografía completa de VinDr, FROC
│   ├── transfer.py      segmentadores de CBIS-DDSM aplicados a VinDr
│   ├── seg_lab.py       laboratorio: ablaciones, contorno, explicabilidad, sonda
│   └── cbis_cascade.py  cascada detector -> segmentador sobre CBIS completa
│   ├── cbis_index.py    qué fichero es la mamografía y cuál la máscara
│   ├── patches.py       ventana alrededor de cada masa
│   ├── segmentation.py  entrenamiento y medición
│   ├── explain.py       Seg-Grad-CAM y oclusión
│   └── analysis.py      desglose, sonda lineal, transferencia y control
├── features/          OE3 · familias de extracción tras una interfaz común
│   ├── base.py          FeatureExtractor, registro, medición de coste
│   ├── shape_texture.py forma, margen y textura explícitos
│   ├── deep.py          ResNet-50, DINOv2 y Mammo-CLIP (agrupamiento en mascara, banda, sectores)
│   └── attribute_finetune.py  cabezas BI-RADS calibradas sobre DINOv2 (exp008)
└── evaluation/        OE3 y OE4 · comparación estadística
    └── families.py      sonda lineal por familia, validación cruzada agrupada

configs/               Todo lo que cambia un resultado entra por aquí
docs/                  objetivos.md · datasets.md · entorno.md
tests/
```

## Tres decisiones que conviene conocer antes de tocar nada

**Los datos nunca viven en el repositorio.** Las rutas se declaran en
`configs/paths.yaml`, que está en `.gitignore` porque no son portables. Lo que
se versiona son los configs que producen un resultado, no el resultado.

**El vocabulario BI-RADS es cerrado y la normalización falla en voz alta.** Si
una base trae un valor que no está mapeado, la carga se detiene en lugar de
devolver `None` en silencio. Un descriptor mal mapeado es indistinguible de un
modelo que se equivoca, y este trabajo mide justamente descriptores.

**Las particiones se niegan a agrupar mal.** Sin identificador de paciente no se
puede garantizar que dos vistas de la misma mujer caigan del mismo lado, así que
`make_split` lanza `LeakageRisk` salvo que se autorice de forma explícita. La
autorización queda escrita en el manifiesto, de modo que cualquier resultado
producido sobre esa partición arrastra la advertencia hasta el documento final.

## Estado

| Objetivo | Estado |
|---|---|
| OE1 · Base de datos | Curadores de CBIS-DDSM y DMID, particiones con manifiesto. CBIS-DDSM (masas) y VinDr-Mammo descargados y verificados en el servidor |
| OE2 · Detección y segmentación | Segmentación cerca de su techo: U-Net/ConvNeXt-T (exp005) y UNet++, el mejor caso base, empatan (exp023; Dice 0,838 con la caja anotada). Detección: conjunto de 3 detectores elegido en validación (exp022), 84,4 % de masas a 1 FP/img frente a 78,8 % de uno solo; Dice de cascada 0,645 → 0,686; supera a MassSeg con el mismo protocolo (exp018). Sin reentrenar en VinDr-Mammo: 69 % (exp024). Ver `docs/estado_del_arte_experimentos.md` §7-8 |
| OE3 · Familias de características | Las cuatro familias implementadas (incluidos DINOv2 y Mammo-CLIP). Mejor embedding: DINOv2 con promedio en máscara (exp006); agrupar por contorno no ayuda (exp007); cabezas calibradas sobre DINOv2 congelado suben +0,03 (exp008). Ver `docs/embedding_vlm.md` |
| OE4 · Evaluación con modelo de lenguaje | No empezado. Falta fijar el protocolo |

Las bases de datos, con lo que ofrece y lo que le falta a cada una, están en
[docs/datasets.md](docs/datasets.md). El entorno, incluidas las dos
incompatibilidades conocidas, en [docs/entorno.md](docs/entorno.md).

## Alcance

Este repositorio contiene **exclusivamente el alcance individual de la tesis**,
el que describe el documento de planificación firmado: preparación de los datos,
detección y segmentación de lesiones tipo masa, extracción de sus características
visuales y evaluación de las representaciones obtenidas.

La generación del informe radiológico con un modelo de lenguaje queda fuera del
alcance y se emplea únicamente como componente de evaluación.
