# De los objetivos al código

Este documento es el mapa entre el documento de planificación firmado el 4 de
septiembre de 2026 y el código de este repositorio. Sirve para dos cosas: que
cualquiera pueda comprobar qué parte del plan está implementada, y que al añadir
código quede claro a qué objetivo responde.

## Objetivo general

> Desarrollar un método de extracción de características visuales de lesiones
> tipo masas basado en técnicas de visión artificial y aprendizaje profundo
> sobre imágenes de mamografías para escribir reportes radiológicos usando LLMs.

De ahí salen tres requisitos que condicionan todo lo demás, y que el código hace
cumplir en lugar de confiar en que se recuerden:

| Requisito | Por qué | Dónde se hace cumplir |
|---|---|---|
| Forma y margen BI-RADS por masa | Son los atributos que la representación debe conservar, y los únicos contra los que se la puede interrogar | [`schema.py`](../src/massfeat/schema.py), vocabulario cerrado |
| Contorno de la lesión, no caja | Las características se calculan sobre la masa segmentada | `LesionRecord.is_delineated` |
| Identificador de paciente | Sin él una partición puede separar vistas de la misma mujer e inflar los resultados | [`splits.py`](../src/massfeat/data/splits.py), lanza `LeakageRisk` |

## Objetivos específicos

### OE1 — Construir y curar la base de datos

**Código:** [`src/massfeat/data/`](../src/massfeat/data/)

Cada base se normaliza a `LesionRecord` antes de que ninguna otra parte del
código la toque. El curador declara en `capabilities` qué ofrece frente a los
tres requisitos, y devuelve un `CurationReport` con las incidencias encontradas,
que acaban citadas en el documento en lugar de descubrirse en la defensa.

```bash
massfeat datasets          # qué ofrece cada base
massfeat curate cbis_ddsm  # normaliza y escribe registros e informe
massfeat split cbis_ddsm   # particiona agrupando por paciente
```

| Estado | Qué |
|---|---|
| Hecho | Curador de CBIS-DDSM y de DMID, particiones agrupadas con manifiesto |
| Hecho | Subconjunto de masas de CBIS-DDSM descargado de TCIA (11/10/2026): 1.696 masas, todas con máscara |
| Hecho | VinDr-Mammo descargado y verificado contra `SHA256SUMS.txt` (11/10/2026) |
| Pendiente | SIME, cuando se confirme el acceso |

### OE2 — Detección y segmentación de lesiones tipo masa

**Código:** [`src/massfeat/detection/`](../src/massfeat/detection/)

| Estado | Qué |
|---|---|
| Hecho | Segmentación a nivel de ROI sobre CBIS-DDSM, cuatro arquitecturas (exp002) |
| Hecho | Explicabilidad: Seg-Grad-CAM y oclusión, repartidas por zonas |
| Hecho (20/10) | Detector de masas sobre VinDr-Mammo completa, exp003: sensibilidad 0,755 (centro) y 0,688 (IoU ≥ 0,5) desde 1 FP/imagen, techo de ~75 % |
| Hecho (20/10) | Transferencia de los cuatro segmentadores a VinDr-Mammo, exp004: caída de IoU de cajas de 0,006 a 0,023 |
| Hecho (21/10) | Laboratorio de segmentación exp005 (3 rondas, 29 modelos, 3 semillas en los candidatos, explicabilidad en todos): ganador U-Net/ConvNeXt-T, Dice desplazado 0,841 (val.) y F1 de borde 0,290 |
| Hecho (21/10) | Cascada detector → segmentador en CBIS-DDSM completa (exp009): Dice realista 0,640 (≤1 FP/img) frente a 0,838 con la caja anotada; 0,702 a 4 FP/img |
| Hecho (21/10) | Ablaciones del detector (exp010): ninguna supera a la base; el límite parece ser la cantidad de datos |
| Pendiente | Detector entrenado con VinDr-Mammo + CBIS-DDSM |
| Pendiente | Líneas base publicadas: MassSeg-Framework y detección deformable |

#### exp002 — primera línea base (11/10/2026)

Config: [`exp002_segmentacion_roi_cbis.yaml`](../configs/experiments/exp002_segmentacion_roi_cbis.yaml).
Partición oficial de CBIS-DDSM: 1.116 masas de entrenamiento, 202 de validación
(agrupadas por paciente) y 378 de prueba. Una sola semilla, así que las
diferencias entre modelos de menos de un punto no son distinguibles.

| Modelo | Dice medio (prueba) | Mediana | IoU medio |
|---|---|---|---|
| U-Net++ / ResNet-34 | 0,835 | 0,866 | 0,732 |
| U-Net / ResNet-34, sin preentrenar | 0,832 | 0,872 | 0,729 |
| U-Net / ResNet-34, ImageNet | 0,826 | 0,864 | 0,721 |
| SegFormer / MiT-B2 | 0,826 | 0,861 | 0,723 |
| *Círculo centrado, sin mirar la imagen* | *0,811* | *0,828* | — |

**Lo que hay que saber antes de citar estos números:**

- **El Dice a nivel de ROI está dominado por la localización que se le regala al
  modelo.** La ventana se construye desde la caja anotada, así que un círculo
  centrado que no mira la imagen ya obtiene 0,811. Los cuatro modelos lo superan
  por entre 1,5 y 2,4 puntos. Al desplazar la ventana al azar el círculo cae a
  0,477 y los modelos se mantienen entre 0,822 y 0,834: sí localizan la masa,
  pero el margen sobre lo trivial en la evaluación habitual es pequeño.
- **La arquitectura no cambia el resultado**, ni el preentrenamiento en ImageNet.
- El Dice baja con la sutileza (0,67 en las más sutiles frente a 0,86 en las
  obvias) y con la densidad mamaria (0,87 en densidad 1 frente a 0,76 en 4).
- Sobre las 1.226 masas de VinDr-Mammo, que es mamografía digital, el modelo no
  deja ninguna sin predicción y la caja de su máscara coincide con la anotada
  casi como en CBIS-DDSM (IoU de cajas mediano 0,746 frente a 0,769). Es una
  comprobación débil: VinDr no trae máscaras y la ventana también sale de la
  caja.
- Explicabilidad: Seg-Grad-CAM concentra el mapa en el interior de la masa; la
  oclusión, que mide el efecto real sobre la salida, lo reparte por igual entre
  el interior y la banda del contorno. No coinciden, y eso ya es un resultado:
  un mapa de Grad-CAM no basta como explicación.

Mientras no exista el detector, los experimentos de OE3 trabajan sobre las
máscaras anotadas de la base. Es deliberado: aísla la pregunta de la tesis, que
es cuánta información conserva cada representación, del error que introduciría
un detector todavía sin ajustar.

#### exp003 y exp004 — lanzados el 19/10/2026

Configs: [`exp003_detector_vindr.yaml`](../configs/experiments/exp003_detector_vindr.yaml)
y [`exp004_transferencia_vindr.yaml`](../configs/experiments/exp004_transferencia_vindr.yaml).

- **exp003** es el primer detector: Faster R-CNN con ResNet-50 FPN, preentrenado
  en COCO, sobre la mamografía completa reducida a 1.280 px. Se mide con FROC en
  la prueba oficial de VinDr-Mammo entera (4.000 imágenes, 237 masas), con dos
  criterios de acierto que se publican los dos: centro dentro de la caja anotada
  e IoU ≥ 0,5. Es el escenario realista que exp002 evitó a propósito.
- **exp004** repite con los cuatro segmentadores de exp002 la prueba de
  transferencia a VinDr que exp002 solo hizo con `unet_resnet34`. El resultado de
  ese modelo debe reproducir el de exp002 (control).

Resultados evaluados el 20/10/2026 (bitácora). Una semilla; la selección de época del detector usó una métrica con un error ya corregido (se verificó con el último modelo). Informe completo: `informe-experimentos-19-10.html`.

### OE3 — Extraer y comparar familias de características

**Código:** [`src/massfeat/features/`](../src/massfeat/features/) y
[`src/massfeat/evaluation/`](../src/massfeat/evaluation/)

Es el núcleo del trabajo. Todas las familias entran y salen por la misma puerta,
definida en `FeatureExtractor`: misma masa de entrada, mismo tipo de vector de
salida, mismo coste medido igual.

| Familia | Extractor | Estado |
|---|---|---|
| `handcrafted` | `shape_texture` | Implementado y con pruebas |
| `cnn` | `cnn_resnet50` | Implementado |
| `transformer` | `dinov2` | Implementado (ViT-B/14, timm; promedio en máscara por defecto) |
| `mammo_pretrained` | `mammo_clip` | Implementado (B5/B2 de Hugging Face; CC BY-NC-SA 4.0, por confirmar con Noel) |

**Primera sonda lineal, dentro de exp002.** Clasificador lineal entrenado sobre
cada vector para predecir los descriptores, medido en la prueba oficial con
exactitud balanceada (intervalo de confianza del 95 % por bootstrap):

| Representación | Forma (azar 0,25) | Margen (azar 0,20) | Malignidad (azar 0,50) |
|---|---|---|---|
| `shape_texture`, máscara anotada | 0,31 [0,26–0,37] | 0,33 [0,28–0,39] | 0,60 [0,55–0,65] |
| `shape_texture`, máscara predicha | 0,29 [0,24–0,33] | 0,29 [0,24–0,35] | 0,61 [0,56–0,66] |
| Embedding del segmentador, máscara anotada | 0,39 [0,34–0,45] | 0,37 [0,32–0,42] | 0,69 [0,64–0,74] |
| Embedding del segmentador, máscara predicha | 0,42 [0,37–0,47] | 0,42 [0,36–0,47] | 0,69 [0,65–0,74] |
| Embedding del segmentador, ventana entera | 0,36 [0,31–0,41] | 0,42 [0,37–0,48] | 0,71 [0,66–0,75] |

Ninguna representación de partida deja leer bien forma ni margen. El embedding
de una red que solo aprendió a segmentar supera a los descriptores explícitos, y
usar la máscara predicha en lugar de la anotada no empeora el embedding. El
cuello de botella no es la calidad de la segmentación sino la representación.
Estas cifras son el suelo contra el que se mide cualquier método propio.

**exp001 (19/10/2026, evaluado el 20/10).** Resultado: forma 0,32-0,33 (azar 0,25), margen 0,32-0,33 (azar 0,20), malignidad 0,63; las dos familias no se distinguen (intervalos de la diferencia incluyen el cero). Compara `shape_texture` y `cnn_resnet50` con
la misma sonda lineal sobre todas las masas de CBIS-DDSM, en validación cruzada
5×5 agrupada por paciente (25 pares de pliegues) y con la máscara anotada. Se
cambió el borrador original (partición 70/10/20, cinco pliegues) porque
Wilcoxon sobre cinco pares no puede dar p < 0,05; el motivo está en el YAML.
Los pliegues repetidos comparten datos: el p-valor es orientativo y la lectura
principal es la diferencia de medias con su intervalo. `dinov2` y `mammo_clip`
siguen pendientes, así que de las cuatro familias solo se comparan dos.

Los pendientes lanzan `NotImplementedError` diciendo qué falta. No devuelven
vectores vacíos ni aleatorios: un extractor que finge funcionar contamina la
comparación entera.

La comparación se cierra con [`statistics.py`](../src/massfeat/evaluation/statistics.py),
que usa Wilcoxon de rangos con signo sobre los mismos pliegues y corrige por
comparaciones múltiples con Holm. Con cuatro familias hay seis comparaciones por
pares, y a ese ritmo un p-valor por debajo de 0,05 aparece por azar con
facilidad.

### OE4 — Evaluar la utilidad de las representaciones con un modelo de lenguaje

**Código:** todavía no existe.

El modelo de lenguaje entra como **componente de evaluación**, no como
contribución: el documento de planificación deja su desarrollo fuera del
alcance. Queda pendiente decidir y dejar escrito el protocolo antes de
implementar nada.

## Qué no está en este repositorio

La generación del informe radiológico con LLM es el módulo de un compañero
dentro de un proyecto mayor, y vive en otro repositorio. Este contiene
exclusivamente el alcance individual de la tesis, que es el que describe el
documento de planificación firmado.
