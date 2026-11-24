"""Genera notebooks/demo_cascada.ipynb: la cascada ganadora paso a paso, con una figura por celda.

    python scripts/make_demo_cascada.py
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=massfeat \
        --ExecutePreprocessor.timeout=1800 notebooks/demo_cascada.ipynb

No entrena nada: carga los pesos ya entrenados de exp022/exp020 (detectores), exp005
(segmentador) y exp008 (cabezas BI-RADS) y los aplica a unas pocas mamografias de la
prueba oficial de CBIS-DDSM.
"""

from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "demo_cascada.ipynb"
cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


md(r"""
# Demo de la cascada ganadora: de la mamografía a los hallazgos BI-RADS

## Qué problema resuelve

Cuando un radiólogo informa una mamografía con una masa, hace tres cosas, en este orden:

1. **Encuentra** la masa en la imagen completa.
2. **Delimita** su contorno, para saber qué es masa y qué es tejido de alrededor.
3. **Describe** la masa con el vocabulario BI-RADS: su forma, su margen y si parece benigna o maligna.

La tesis busca automatizar esas tres tareas para que un modelo de lenguaje (LLM) redacte después el
informe. El método que lo hace se llama **cascada** porque son tres modelos en fila: la salida de uno
es la entrada del siguiente, igual que los pasos del radiólogo. Las cascadas de detección, reducción de
falsos positivos y segmentación de masas ya existen en la literatura (Dhungel et al. [24, 25]), y
MassSeg-Framework, del propio grupo de investigación [7], también detecta y luego segmenta sobre la
mamografía completa. Esta cascada añade una tercera etapa que describe la masa.

## Las tres etapas de un vistazo

| Etapa | Qué hace, en palabras simples | Modelo usado | De qué experimento sale | Resultado en toda la prueba |
|---|---|---|---|---|
| 1. Detección | Busca en la mamografía completa y dibuja una caja alrededor de cada posible masa | 3 detectores Faster R-CNN [17] que votan juntos | exp022 (`exp020_conjunto_final`) | Encuentra el 84,4 % de las masas, con 1 falsa alarma por imagen |
| 2. Segmentación | Dentro de cada caja, pinta píxel a píxel qué es masa | U-Net [1] con codificador ConvNeXt-T [3] | exp005 (`r1_enc_convnext_t`) | Coincidencia con el radiólogo (Dice) de 0,816 en las masas encontradas |
| 3. Caracterización | Mira la masa pintada y estima su forma, su margen y su malignidad | DINOv2 [15] + una cabeza calibrada por atributo [16] | exp008 (`a1_cabezas_congelado`) | Exactitud balanceada: forma 0,465, margen 0,506, malignidad 0,769 |

## Cómo leer este cuaderno

- **Nada se entrena aquí.** Cada celda carga modelos que ya se entrenaron en experimentos anteriores
  y los aplica a 4 mamografías de ejemplo. Por eso todo tarda unos 30 segundos.
- Cada etapa tiene una celda de texto con cuatro partes: **qué es**, **pasos**, **en qué se basa**
  (las fuentes del estado del arte) y **qué mirar en la figura**.
- Los números entre corchetes, como [17], son las referencias de la lista del final. Siguen la misma
  numeración que `docs/estado_del_arte_experimentos.md`, donde está anotado cómo se verificó cada una
  (por DOI en Crossref o en las actas oficiales; ningún preprint).

**Lectura honesta, antes de empezar.** La etapa que más mejoró los resultados es la detección con
varios detectores. El segmentador ConvNeXt-T empata con UNet++ [39], que es uno de los casos base
(exp023), así que la segmentación no es lo que marca la diferencia. Y la etapa que hoy limita el
sistema es la tercera: con la cascada completa, forma **y** margen salen bien a la vez solo en
~23 % de las masas (exp019).
""")

md(r"""
## Glosario: los conceptos que aparecen en el cuaderno

Conviene leerlo una vez; cada celda vuelve a explicar lo que usa.

### Los datos

- **Mamografía**: radiografía de la mama. Cada mama se fotografía en dos **vistas**: **CC**
  (craneocaudal, de arriba abajo) y **MLO** (mediolateral oblicua, de lado y en diagonal).
- **Masa**: lesión que ocupa espacio y se ve en las dos vistas. Es el único tipo de lesión que estudia
  esta tesis (no calcificaciones ni distorsiones).
- **BI-RADS**: el vocabulario estándar del Colegio Americano de Radiología para describir lesiones.
  Para una masa importan dos descriptores:
  - **Forma**: oval, redonda, lobulada o irregular.
  - **Margen** (cómo es el borde): circunscrito (nítido), oscurecido (tapado por tejido),
    microlobulado (con ondulaciones pequeñas), indistinto (borroso) o espiculado (con rayos).
  - Los descriptores no pesan igual: el margen espiculado y la forma irregular son los más asociados
    a cáncer (Liberman et al. [38]). Por eso equivocarse entre "circunscrito" y "espiculado" es grave.
- **CBIS-DDSM** [23]: base pública de mamografías en película digitalizada. Es la única pública que
  trae para cada masa su contorno dibujado, su forma, su margen y si fue benigna o maligna por biopsia.
  Por eso es el conjunto principal de la tesis.
- **Entrenamiento, validación y prueba**: las mamografías se reparten en tres grupos, **por paciente**
  (las dos vistas de una mujer caen siempre en el mismo grupo). Con *entrenamiento* aprende el modelo;
  con *validación* se toman las decisiones (qué época guardar, qué umbral usar, qué modelos combinar);
  la *prueba* solo se mira al final. Si se decidiera mirando la prueba, el resultado saldría inflado.
  Este cuaderno usa la prueba oficial de CBIS-DDSM: 361 imágenes y 378 masas.

### Detección (etapa 1)

- **Detector**: red que recibe la imagen completa y devuelve **cajas** (rectángulos) donde cree que hay
  una masa, cada una con una **puntuación** entre 0 y 1 que indica su confianza.
- **Faster R-CNN** [17]: el detector usado. Trabaja en dos pasos: primero propone muchas regiones
  candidatas y después decide cuáles son masa y ajusta su caja. Ribli et al. [20] ya lo aplicaron a
  lesiones en mamografía.
- **FPN** (*Feature Pyramid Network*) [18]: pieza del detector que mira la imagen a varias escalas a
  la vez, para encontrar masas grandes y pequeñas.
- **Codificador o *backbone***: la parte de la red que convierte la imagen en rasgos numéricos. Aquí
  se usan ResNet-50 [4] y EfficientNet-B5 [2].
- **Preentrenamiento**: empezar con una red que ya aprendió en otra tarea, en lugar de empezar de cero.
  **Mammo-CLIP** [14] es un modelo preentrenado con pares de mamografía e informe; dos de los tres
  detectores parten de su codificador.
- **Acierto**: una caja acierta una masa si **el centro de la caja cae dentro de la caja anotada** por
  el radiólogo.
- **Falso positivo (FP)**: caja que no acierta ninguna masa; una falsa alarma.
- **Sensibilidad**: qué porcentaje de las masas reales se encuentran.
- **Umbral**: puntuación mínima para aceptar una caja. Si se baja, se encuentran más masas pero también
  salen más falsas alarmas. Hay que elegir un punto de equilibrio.
- **FROC** [21]: curva que dibuja la sensibilidad según cuántas falsas alarmas por imagen se aceptan.
  Es la medida estándar para detectores de lesiones. Aquí se trabaja a **1 FP por imagen**.
- **TTA** (*test-time augmentation*): pasar al modelo la imagen y una versión transformada (aquí, en
  espejo) y combinar las dos respuestas. Es como pedir una segunda opinión al mismo modelo.
- **Conjunto (*ensemble*)**: usar varios modelos y combinar sus respuestas.
- **IoU** (intersección sobre unión): cuánto se solapan dos cajas, de 0 (nada) a 1 (iguales).
- **WBF** (*Weighted Boxes Fusion*) [34]: forma de combinar las cajas de varios modelos. Las cajas que
  se solapan mucho se funden en una sola, promediando su posición según su puntuación.

### Segmentación (etapa 2)

- **Segmentar**: decidir, píxel a píxel, cuáles pertenecen a la masa. El resultado es una **máscara**:
  una imagen en blanco y negro con la masa en blanco.
- **U-Net** [1]: la red de referencia para segmentar imagen médica. Primero reduce la imagen para
  entender qué hay (codificador) y luego la vuelve a ampliar para dibujar el contorno (decodificador).
- **ConvNeXt-T** [3]: un codificador convolucional moderno, usado dentro de la U-Net.
- **Dice**: cuánto coincide la máscara predicha con la del radiólogo, de 0 (nada) a 1 (perfecto). Es
  2 × (área común) / (área predicha + área anotada).
- **F1 de borde**: cuánto del contorno predicho cae a 3 píxeles o menos del contorno anotado. Es más
  exigente que el Dice, porque solo mira el borde, que es justo lo que define el margen.

### Caracterización (etapa 3)

- **Embedding**: un vector de números que resume una imagen. Imágenes parecidas dan vectores
  parecidos. Es lo que el LLM recibiría en lugar de la imagen.
- **DINOv2** [15]: un modelo de visión de tipo **ViT** (*Vision Transformer*) que aprendió a describir
  imágenes **sin etiquetas** (autosupervisado). Corta la imagen en cuadraditos de 14 píxeles y produce
  un vector, llamado **token**, por cada cuadradito.
- **Congelado**: el modelo se usa tal cual, sin modificar sus pesos.
- **Promedio dentro de la máscara**: el embedding de la masa es el promedio de los tokens que caen
  dentro de la máscara, de modo que describe la masa y no el tejido de alrededor.
- **Cabeza lineal**: una capa pequeña que, a partir del embedding, da una puntuación por clase (por
  ejemplo, una por cada forma). La función **softmax** convierte esas puntuaciones en probabilidades
  que suman 1.
- **Calibración**: que las probabilidades digan la verdad. Si el modelo dice "70 %" muchas veces, debe
  acertar en ~70 % de esos casos. Las redes modernas suelen estar mal calibradas, normalmente demasiado
  seguras, y se corrige con ***temperature scaling***: dividir las puntuaciones por un número fijo
  (la temperatura) elegido en validación (Guo et al. [16]). El error de calibración se mide con el
  **ECE**.
- **Exactitud balanceada**: el promedio del acierto en cada clase. Se usa porque las clases están
  desbalanceadas: hay muchas masas irregulares y pocas redondas. Con exactitud normal, un modelo que
  dijera siempre "irregular" parecería bueno.
- **Explicabilidad por oclusión**: tapar trozos de la imagen y ver cuánto cambia la respuesta del
  modelo. Si al tapar una zona la probabilidad cae mucho, esa zona era importante para la decisión.
""")

code(r"""
# Configuracion: GPU libre, rutas y piezas de la cascada.
import os
import subprocess

if "CUDA_VISIBLE_DEVICES" not in os.environ:
    free = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True).stdout.split()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(max(range(len(free)), key=lambda i: int(free[i])))

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib.patches import FancyBboxPatch, Rectangle

from massfeat.config import REPO_ROOT, Paths, load_yaml
from massfeat.detection import cbis_cascade, detector, ensemble, seg_lab
from massfeat.detection.analysis import _central_component
from massfeat.detection.segmentation import CROP
from massfeat.features import attribute_finetune as attr

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.titlesize": 9, "font.size": 9})
DEVICE = "cuda"
PATHS = Paths.load()
EXP = PATHS.outputs / "experiments"
CFG = REPO_ROOT / "configs" / "experiments"

CONJUNTO = json.loads((EXP / "exp020_conjunto_final" / "summary.json").read_text())
MIEMBROS = CONJUNTO["members"]
FP_POR_IMAGEN = 1.0
SEGMENTADOR = "r1_enc_convnext_t"
CABEZAS = "a1_cabezas_congelado"
CONTEXTO, VENTANA = 3.0, 768  # igual que en cbis_cascade: ventana x3 de la caja, 768 px, recorte central de CROP

print("GPU:", os.environ["CUDA_VISIBLE_DEVICES"], torch.cuda.get_device_name(0))
print("Detectores del conjunto:", MIEMBROS)

# Esquema de la cascada
fig, ax = plt.subplots(figsize=(12, 2.1))
pasos = [("Mamografía\ncompleta", "#bbb"), ("3 detectores\n+ volteo", "#6a9fd8"), ("WBF + umbral\n1 FP/img", "#6a9fd8"),
         ("Ventana x3\n512 px", "#8fc49b"), ("U-Net ConvNeXt-T\n+ TTA", "#8fc49b"), ("DINOv2 +\npromedio\nen máscara", "#e3a857"),
         ("Cabezas\ncalibradas\nforma · margen\n· malignidad", "#e3a857")]
for i, (t, c) in enumerate(pasos):
    ax.add_patch(FancyBboxPatch((i * 1.5, 0), 1.25, 1, boxstyle="round,pad=0.05", fc=c, ec="k", alpha=0.85))
    ax.text(i * 1.5 + 0.625, 0.5, t, ha="center", va="center", fontsize=8)
    if i:
        ax.annotate("", (i * 1.5 - 0.05, 0.5), (i * 1.5 - 0.2, 0.5), arrowprops=dict(arrowstyle="->"))
ax.set_xlim(-0.1, len(pasos) * 1.5); ax.set_ylim(-0.1, 1.1); ax.axis("off")
ax.set_title("Cascada: detección (azul) → segmentación (verde) → caracterización (naranja)")
plt.show()
""")

md(r"""
## Paso 0. Elegir los casos de ejemplo

**Qué es.** Antes de ejecutar la cascada se eligen 4 mamografías de la prueba que muestren lo que pasa
de verdad, no solo lo que sale bien.

**Pasos.**

1. Se lee la evaluación guardada de la cascada completa sobre toda la prueba
   (`per_lesion_..._conjunto_final_fp1.csv`), que dice para cada masa si se encontró y con qué Dice.
2. Se eligen cuatro casos con una sola masa:
   - **buena**: una masa encontrada y muy bien delineada (Dice en el 10 % superior);
   - **típica**: una masa con Dice cercano a la mediana, lo más habitual;
   - **con FP**: una masa encontrada en una imagen donde además salen falsas alarmas;
   - **perdida**: una masa que el detector no encuentra con el umbral de trabajo.
3. Se dibuja cada mamografía con la caja anotada por el radiólogo.

**En qué se basa.** Mostrar también los fallos sigue la práctica de evaluar la cascada contando las
masas no encontradas como error (Dice 0), en lugar de evaluar solo lo encontrado. Es la diferencia de
protocolo que se discutió con MassSeg-Framework [7] (sección 6 del documento de estado del arte).
Elegir los ejemplos mirando la prueba está bien porque solo sirven para ilustrar; no se decide nada
con ellos.

**Qué mirar en la figura.** La caja verde es la masa anotada. El título dice su categoría BI-RADS, su
forma, su margen y si la biopsia salió benigna o maligna. La masa "típica" es muy pequeña, y la
"perdida" está en una mama densa (mucho tejido blanco), donde las masas se esconden mejor.
""")

code(r"""
index = pd.read_csv(PATHS.datasets["cbis_detection_1536"] / "index.csv", keep_default_na=False)
test_rows = index[index.role == "test"].reset_index(drop=True)
patches = pd.read_csv(PATHS.datasets["cbis_ddsm_patches"] / "index.csv", dtype=str, keep_default_na=False)
etiquetas = seg_lab._labels(patches).set_index("lesion_id")[["shape", "margin", "malignant"]]
por_masa = pd.read_csv(EXP / "exp009_cascada_cbis" / "cascade" / f"per_lesion_{SEGMENTADOR}_conjunto_final_fp1.csv")

una_masa = por_masa.groupby("image_id").lesion_id.transform("size") == 1
hallada = por_masa[una_masa & por_masa.detected]
# Falsos positivos por imagen en la evaluacion guardada, para elegir un caso que los tenga.
umbral_guardado = json.loads((EXP / "exp009_cascada_cbis" / "cascade" / f"summary_{SEGMENTADOR}_conjunto_final_fp1.json")
                             .read_text())["threshold_from_val"]
guardadas = ensemble.load_fused("exp020_conjunto_final")["test"]
n_fp = {}
for k, row in test_rows.iterrows():
    p = guardadas[k]
    keep = p["scores"] >= umbral_guardado
    hits = detector.hit_matrix(p["boxes"][keep], detector.DetectionDataset(
        PATHS.datasets["cbis_detection_1536"], [row.to_dict()], train=False).boxes(0), "center")
    n_fp[row.image_id] = int((~hits.any(axis=1)).sum())
con_fp = hallada[hallada.image_id.map(n_fp) >= 1].sort_values("cascade_dice")
casos = {
    "buena": hallada.sort_values("cascade_dice").iloc[int(0.9 * len(hallada))].image_id,
    "típica": hallada.iloc[(hallada.cascade_dice - hallada.cascade_dice.median()).abs().argsort().iloc[0]].image_id,
    "con FP": con_fp.iloc[len(con_fp) // 2].image_id,
    "perdida": por_masa[una_masa & ~por_masa.detected].sort_values("lesion_id").iloc[0].image_id,
}
pos = {r.image_id: i for i, r in test_rows.iterrows()}
CASOS = [(nombre, pos[img]) for nombre, img in casos.items()]


def imagen(i):
    # Mamografia reducida que ve el detector (lado mayor 1.536 px), en [0, 1].
    return np.load(PATHS.datasets["cbis_detection_1536"] / f"{test_rows.image_id[i]}.npy").astype(np.float32) / 65535.0


def cajas_gt(i):
    return detector.DetectionDataset(PATHS.datasets["cbis_detection_1536"], [test_rows.iloc[i].to_dict()], train=False).boxes(0)


def dibuja_cajas(ax, boxes, color, lw=1.5, ls="-", textos=None):
    for k, b in enumerate(boxes):
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=color, lw=lw, ls=ls))
        if textos is not None:
            ax.text(b[0], b[1] - 8, textos[k], color=color, fontsize=7, weight="bold")


fig, axes = plt.subplots(1, len(CASOS), figsize=(4 * len(CASOS), 5.5))
for ax, (nombre, i) in zip(axes, CASOS):
    row = test_rows.iloc[i]
    ax.imshow(imagen(i), cmap="gray")
    dibuja_cajas(ax, cajas_gt(i), "lime", 2)
    m = json.loads(row.masses)[0]
    e = etiquetas.loc[m["lesion_id"]]
    ax.set_title(f"[{nombre}] {row.image_id}\n{m['birads']} · {e['shape']} / {e['margin']} · {e['malignant']}")
    ax.axis("off")
plt.tight_layout(); plt.show()
""")

md(r"""
## Paso 1a. Elegir el umbral del detector (en validación)

**Qué es.** El conjunto de detectores devuelve cientos de cajas por imagen, la mayoría con puntuación
casi cero. Hay que decidir a partir de qué puntuación una caja se acepta. Ese número es el **umbral**.

**Pasos.**

1. Se cargan las cajas que el conjunto ya predijo, guardadas en exp020, para las imágenes de
   **validación** y de prueba. No hace falta GPU.
2. En validación se ordenan de mayor a menor las puntuaciones de las cajas que son falsas alarmas.
3. Se permite como máximo 1 falsa alarma por imagen: con 188 imágenes de validación (202 masas),
   188 falsas alarmas. El umbral es la puntuación de la falsa alarma número 189. Todo lo que puntúe igual o por
   encima se acepta.
4. Se comprueba que sale el mismo umbral que usó exp022 (0,1768).
5. Se dibuja la curva FROC en validación y en prueba, marcando el punto de trabajo.

**En qué se basa.** El FROC es la medida estándar de un detector de lesiones (Chakraborty [21]): no
basta con decir cuántas masas encuentra, hay que decir con cuántas falsas alarmas. Fijar el punto de
trabajo **en validación** evita usar la prueba para decidir. MassSeg [7], en cambio, usa un umbral de
confianza fijo de 0,4; exp018 mostró que con ese umbral encuentra solo el 40-56 % de las masas en
nuestro protocolo.

**Qué mirar en la figura.** Cada curva sube hacia la derecha: aceptando más falsas alarmas se
encuentran más masas. La línea punteada vertical es el punto de trabajo (1 FP por imagen). En prueba
se encuentra el 84,4 % de las masas; en validación, el 88,1 %. Que la validación salga algo mejor es
lo esperado, porque los modelos se eligieron mirándola.
""")

code(r"""
fundidas = ensemble.load_fused("exp020_conjunto_final")
gts = {r: detector._gts(detector.DetectionDataset(PATHS.datasets["cbis_detection_1536"],
                                                  index[index.role == r].to_dict("records"), train=False))
       for r in ("val", "test")}

_, fp_val = detector.froc_inputs(fundidas["val"], gts["val"], "center")
fps = np.sort(np.concatenate(fp_val))[::-1]
permitidos = int(np.floor(FP_POR_IMAGEN * len(fundidas["val"])))
UMBRAL = float(fps[permitidos]) if permitidos < len(fps) else 0.0
print(f"Umbral a {FP_POR_IMAGEN:g} FP/img en validación: {UMBRAL:.4f} (el guardado en exp022: {umbral_guardado:.4f})")

fig, ax = plt.subplots(figsize=(6, 3.8))
puntos = np.geomspace(0.05, 8, 60)
for rol, color in (("val", "tab:blue"), ("test", "tab:orange")):
    gt_best, fp = detector.froc_inputs(fundidas[rol], gts[rol], "center")
    fp_all = np.concatenate(fp)
    sens = [detector.sensitivity_at(gt_best, fp_all, len(fundidas[rol]), f) for f in puntos]
    ax.plot(puntos, sens, color=color, label=f"{'validación' if rol == 'val' else 'prueba'} ({len(gt_best)} masas)")
    s1 = detector.sensitivity_at(gt_best, fp_all, len(fundidas[rol]), FP_POR_IMAGEN)
    ax.scatter([FP_POR_IMAGEN], [s1], color=color, zorder=3)
    ax.annotate(f"{s1:.1%}", (FP_POR_IMAGEN, s1), textcoords="offset points", xytext=(6, -12 if rol == "test" else 4), color=color)
ax.axvline(FP_POR_IMAGEN, color="gray", ls=":")
ax.set_xscale("log"); ax.set_xlabel("falsos positivos por imagen"); ax.set_ylabel("sensibilidad (centro dentro de la caja)")
ax.set_title("FROC del conjunto de 3 detectores (volteo + WBF)"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
""")

md(r"""
## Paso 1b. Etapa 1: lo que ve cada detector por separado

**Qué es.** El conjunto lo forman tres detectores Faster R-CNN [17] con FPN [18], entrenados con las
mamografías de entrenamiento de CBIS-DDSM, reducidas a 1.536 píxeles de lado mayor:

| Miembro | Codificador | Preentrenamiento | Cómo se obtuvo |
|---|---|---|---|
| `exp022_top1_s3` | EfficientNet-B5 [2] | Mammo-CLIP [14] | Mejor configuración de la búsqueda evolutiva (exp017), repetida con la semilla 3: tasa de aprendizaje 0,01, promedio de pesos (EMA) y Cutout |
| `exp022_top3_s2` | EfficientNet-B5 [2] | Mammo-CLIP [14] | Tercera mejor configuración de la búsqueda, semilla 2: tasa 0,005 y EMA, sin Cutout |
| `exp017_g0_04` | ResNet-50 [4] | Detector entrenado antes con VinDr-Mammo [22] (exp003) | Configuración de la búsqueda que más aportó al conjunto |

**Pasos.**

1. Se cargan los pesos de cada detector.
2. Cada uno recibe la mamografía y su versión en espejo (TTA de volteo). Las cajas de la versión en
   espejo se vuelven a voltear para que coincidan con la imagen original.
3. Se guardan todas las cajas con sus puntuaciones: 3 detectores × 2 vistas = 6 respuestas por imagen.
4. Se dibujan las 5 cajas de mayor puntuación de cada detector.

**En qué se basa.**

- **Faster R-CNN con FPN** [17, 18] es la arquitectura de referencia para detectar objetos, y Ribli et
  al. [20] la aplicaron a la detección de lesiones en mamografía.
- **Preentrenamiento Mammo-CLIP** [14]: sus autores lo presentan como un modelo que mejora la
  eficiencia de datos y la robustez en mamografía. En la búsqueda (exp017), las 4 mejores
  configuraciones usaban este codificador. Se comparó con el mismo EfficientNet preentrenado en
  ImageNet (exp012) para aislar su efecto, porque Raghu et al. [8] mostraron que el preentrenamiento
  genérico aporta poco en imagen médica.
- **Búsqueda evolutiva** (exp017): se generaron configuraciones, se quedaron las mejores en validación y
  se mezclaron y mutaron. Es la evolución regularizada de Real et al. [32].
- **Promedio de pesos (EMA)**: guardar un promedio móvil de los pesos a lo largo del entrenamiento, en
  lugar de los pesos del último paso. Se basa en el promedio de Polyak y Juditsky [33] y estabiliza la
  elección de época.
- **Cutout**: tapar al azar pequeños bloques de píxeles durante el entrenamiento para que el modelo no
  dependa de detalles sueltos. Se usó como en Garrucho et al. [29], que estudiaron qué ayuda a los
  detectores de masas a generalizar entre centros.
- **TTA de volteo**: no hay una referencia verificada en la lista; se justifica con un dato propio. En
  el conjunto anterior de exp020, quitar el volteo bajaba la sensibilidad del 84,9 % al 81,5 %.

**Detalle de reproducibilidad.** torchvision rellena las imágenes de un mismo lote hasta que todas
tienen el mismo tamaño, así que la puntuación de una imagen cambia un poco según con qué otras imágenes
se procese. Para obtener exactamente las predicciones guardadas de exp020, cada caso se procesa en el
mismo lote de 4 imágenes de la prueba que se usó entonces.

**Qué mirar en la figura.** Cada fila es un caso; cada columna, un detector. En rojo, sus 5 mejores
cajas con su puntuación; en verde, la masa anotada. Los tres detectores no coinciden: en "con FP", el
segundo detector no tiene la masa real entre sus 5 mejores cajas y el tercero le da 0,52. En "perdida", todos ven algo en el
sitio correcto, pero con poca confianza (0,06-0,19). Ese desacuerdo es justo lo que el conjunto
aprovecha.
""")

code(r"""
# Lotes de 4 de la prueba que contienen los casos, en el orden de exp020.
inicios = sorted({i - i % 4 for _, i in CASOS})
filas = [j for s in inicios for j in range(s, min(s + 4, len(test_rows)))]
lotes = detector.DetectionDataset(PATHS.datasets["cbis_detection_1536"], [test_rows.iloc[j].to_dict() for j in filas], train=False)


def config_de(nombre):
    return next((CFG).glob(f"**/{nombre}.yaml"))


vistas = {}  # vistas[miembro][caso] = [original, espejo]
for nombre in MIEMBROS:
    cfg = load_yaml(config_de(nombre))
    model = detector.build_detector(cfg["model"], 1536).to(DEVICE)
    model.load_state_dict(torch.load(EXP / nombre / "faster_rcnn_r50_fpn" / "best.pt", map_location=DEVICE))
    todas = ensemble.predict_tta(model, lotes, DEVICE, flip=True)
    vistas[nombre] = [todas[filas.index(i)] for _, i in CASOS]
    print(f"{nombre}: {cfg['model']['arch']} ({cfg['model'].get('weights', 'coco')})")
    del model
    torch.cuda.empty_cache()

fig, axes = plt.subplots(len(CASOS), len(MIEMBROS), figsize=(3.6 * len(MIEMBROS), 4.6 * len(CASOS)))
for r, (caso, i) in enumerate(CASOS):
    for c, nombre in enumerate(MIEMBROS):
        ax = axes[r, c]
        p = vistas[nombre][r][0]
        top = np.argsort(-p["scores"])[:5]
        ax.imshow(imagen(i), cmap="gray")
        dibuja_cajas(ax, cajas_gt(i), "lime", 2)
        dibuja_cajas(ax, p["boxes"][top], "red", 1, textos=[f"{s:.2f}" for s in p["scores"][top]])
        ax.set_title(f"{caso} · {nombre}" if r == 0 else caso)
        ax.axis("off")
plt.tight_layout(); plt.show()
""")

md(r"""
## Paso 1c. Etapa 1: juntar los tres detectores (WBF) y aplicar el umbral

**Qué es.** Las 6 respuestas (3 detectores × 2 vistas) se combinan en una sola lista de cajas.
Después se aplica el umbral del paso 1a.

**Pasos.**

1. Se juntan todas las cajas de las 6 respuestas y se ordenan por puntuación.
2. Se recorren de mayor a menor. Si una caja se solapa mucho (IoU > 0,55) con un grupo ya formado, se
   une a ese grupo; si no, empieza un grupo nuevo.
3. Cada grupo se convierte en una sola caja: su posición es el promedio de las cajas del grupo,
   ponderado por su puntuación.
4. La puntuación del grupo es la media de sus puntuaciones, multiplicada por la fracción de las 6
   respuestas que vieron esa caja. Una caja que solo vio un modelo queda penalizada.
5. Se aceptan las cajas con puntuación igual o mayor que el umbral (0,1768).
6. Cada caja aceptada se marca como acierto (su centro cae en una masa anotada) o como falso positivo.
7. Se comprueba que la fusión calculada aquí coincide con la guardada en exp020.

**En qué se basa.**

- **Weighted Boxes Fusion** (Solovyev et al. [34]): a diferencia del método clásico (NMS), que se queda
  con la caja más puntuada y descarta las demás, WBF usa todas las cajas para calcular la posición
  final.
- **Por qué un conjunto.** El experimento de oráculos (exp015) mostró que el detector propone una caja
  candidata para el 97 % de las masas; el problema es que las ordena mal y quedan detrás de falsas
  alarmas. Promediar varios modelos reduce los errores de cada uno y ordena mejor. Separar *generar
  candidatas* de *ordenarlas* es la división clásica de los sistemas de detección en dos etapas,
  detección y reducción de falsos positivos (Dhungel et al. [24, 25]).
- **Cómo se eligieron los 3 miembros.** De 60 detectores ya entrenados se tomaron los 15 mejores en
  validación, y entre ellos se añadieron uno a uno los que más subían la sensibilidad **en validación**, y se paró cuando ninguno la mejoraba (selección
  voraz hacia delante).

**Qué mirar en la figura.**

- **Gris punteado**: candidatas que no llegan al umbral.
- **Azul**: cajas aceptadas que aciertan una masa.
- **Rojo**: cajas aceptadas que son falsas alarmas. Siguen por la cascada, igual que en uso real,
  donde no habría anotación para descartarlas.
- En "con FP", una de las falsas alarmas cae sobre una calcificación grande y muy blanca: el detector
  la confunde con una masa.
- En "buena" quedan **dos** cajas sobre la misma masa, porque se solapan poco y WBF no las funde. Las
  dos cuentan como acierto y ninguna como falso positivo, igual que en la evaluación de exp022.
- En "perdida" ninguna caja supera el umbral: la cascada termina aquí para esa masa.
""")

code(r"""
fusion = ensemble.fuse([vistas[n] for n in MIEMBROS])
detecciones = []  # una por caja aceptada, con todo lo que se va calculando
for r, (caso, i) in enumerate(CASOS):
    p, g = fusion[r], cajas_gt(i)
    keep = p["scores"] >= UMBRAL
    hits = detector.hit_matrix(p["boxes"][keep], g, "center")
    masas = json.loads(test_rows.masses[i])
    for k, (b, s) in enumerate(zip(p["boxes"][keep], p["scores"][keep])):
        j = int(np.argmax(hits[k])) if hits[k].any() else None
        detecciones.append({"caso": caso, "i": i, "box_cache": b, "score": float(s), "acierta": j is not None,
                            "lesion_id": masas[j]["lesion_id"] if j is not None else None})
    guardada = fundidas["test"][i]
    igual = len(guardada["scores"]) == len(p["scores"]) and np.allclose(np.sort(guardada["scores"]), np.sort(p["scores"]), atol=1e-5)
    print(f"{caso:8s}: {len(p['scores'])} candidatas, {keep.sum()} sobre el umbral "
          f"({int(hits.any(1).sum()) if len(hits) else 0} aciertan) · coincide con exp020: {igual}")

fig, axes = plt.subplots(1, len(CASOS), figsize=(4 * len(CASOS), 5.5))
for ax, (r, (caso, i)) in zip(axes, enumerate(CASOS)):
    p = fusion[r]
    ax.imshow(imagen(i), cmap="gray")
    debajo = np.argsort(-p["scores"])[:15]
    debajo = debajo[p["scores"][debajo] < UMBRAL]
    dibuja_cajas(ax, p["boxes"][debajo], "#999", 0.8, ls=":")
    dibuja_cajas(ax, cajas_gt(i), "lime", 2)
    for d in (d for d in detecciones if d["i"] == i):
        dibuja_cajas(ax, [d["box_cache"]], "deepskyblue" if d["acierta"] else "red", 2, textos=[f"{d['score']:.2f}"])
    ax.set_title(f"[{caso}] fusión WBF, umbral {UMBRAL:.3f}")
    ax.axis("off")
plt.tight_layout(); plt.show()
""")

md(r"""
## Paso 2a. Etapa 2: recortar una ventana alrededor de cada caja

**Qué es.** El segmentador no ve la mamografía entera, sino un recorte alrededor de cada caja aceptada.
Así trabaja a buena resolución y con la masa centrada.

**Pasos.**

1. La caja se pasa de la imagen reducida (1.536 px) a las coordenadas del DICOM original, a resolución
   completa.
2. Se toma un cuadrado centrado en la caja de **3 veces** su lado mayor, para incluir tejido de
   alrededor. El margen y la forma se juzgan en comparación con lo que rodea a la masa.
3. Ese cuadrado se lleva a 768 × 768 píxeles.
4. Se recorta el centro, de 512 × 512 píxeles, que es lo que ve el segmentador.
5. Si la caja acierta una masa, también se recorta la máscara del radiólogo, para poder medir después.

**En qué se basa.** Es la misma ventana que se usó para entrenar el segmentador con las cajas anotadas
(exp002 y exp005), así que el segmentador recibe lo que conoce. La diferencia es que aquí la ventana
sale de una caja **predicha**. exp009 midió cuánto cuesta ese cambio: unos 0,05 puntos de Dice. MassSeg
[7] señala que muchos trabajos segmentan recortes ya centrados en la lesión. exp002 lo cuantificó: con
la ventana perfectamente centrada, un círculo fijo que no mira la imagen alcanza 0,811 de Dice. Por eso
el segmentador se entrenó con ventanas desplazadas al azar.

**Qué mirar en la figura.** Arriba, la mamografía con la caja (azul si acierta, roja si es falsa
alarma) y el recorte que ve el segmentador (amarillo). Abajo, el recorte ampliado con el contorno del
radiólogo en verde, que solo existe cuando la caja acierta.
""")

code(r"""
por_imagen = patches.groupby("image_id")
trabajos = []
for d in detecciones:
    g = por_imagen.get_group(test_rows.image_id[d["i"]])
    d["box"] = tuple((d["box_cache"] / float(test_rows.scale[d["i"]])).tolist())  # a coordenadas del DICOM
    trabajos.append((g.image_path.iloc[0], g.mask_path.tolist(), d["box"], VENTANA, CONTEXTO))
ventanas = [cbis_cascade._cascade_window(t) for t in trabajos]
c0 = (VENTANA - CROP) // 2
for d, (img, tgt) in zip(detecciones, ventanas):
    d["img"] = img[c0 : c0 + CROP, c0 : c0 + CROP]
    d["gt"] = (tgt[c0 : c0 + CROP, c0 : c0 + CROP] > 0) & d["acierta"]

n = len(detecciones)
fig, axes = plt.subplots(2, n, figsize=(3 * n, 6.2), squeeze=False)
for k, d in enumerate(detecciones):
    ax = axes[0, k]
    ax.imshow(imagen(d["i"]), cmap="gray")
    b, lado = d["box_cache"], max(d["box_cache"][2] - d["box_cache"][0], d["box_cache"][3] - d["box_cache"][1]) * CONTEXTO
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    lado_crop = lado * CROP / VENTANA
    ax.add_patch(Rectangle((cx - lado_crop / 2, cy - lado_crop / 2), lado_crop, lado_crop, fill=False, ec="yellow", lw=1.5))
    dibuja_cajas(ax, [b], "deepskyblue" if d["acierta"] else "red", 1.5)
    ax.set_title(f"{d['caso']} · det. {k} ({'acierta' if d['acierta'] else 'FP'})"); ax.axis("off")
    ax = axes[1, k]
    ax.imshow(d["img"], cmap="gray")
    if d["gt"].any():
        ax.contour(d["gt"], [0.5], colors="lime", linewidths=1.2)
    ax.set_title(f"ventana {CROP}×{CROP}"); ax.axis("off")
plt.tight_layout(); plt.show()
""")

md(r"""
## Paso 2b. Etapa 2: segmentar la masa con la U-Net ConvNeXt-T

**Qué es.** El segmentador recibe el recorte de 512 × 512 y devuelve, para cada píxel, la probabilidad
de que sea masa.

**Pasos.**

1. Se cargan los pesos del segmentador `r1_enc_convnext_t`. Se entrenó en exp005 durante 60 épocas con
   las ventanas de entrenamiento desplazadas al azar, girándolas, volteándolas y variando el contraste.
   La época se eligió por el Dice con ventana desplazada en validación.
2. El recorte entra tres veces: tal cual, volteado en horizontal y volteado en vertical. Las tres
   respuestas se devuelven a su orientación y se promedian (TTA).
3. Los píxeles con probabilidad mayor que 0,5 forman la máscara.
4. Si salen varias manchas, se conserva solo la que más ocupa el centro de la ventana, que es donde
   debe estar la masa.
5. Cuando hay máscara del radiólogo, se calculan el Dice y el F1 de borde.

**En qué se basa.**

- **U-Net** (Ronneberger et al. [1]) es la referencia para segmentar imagen médica, y la mayoría de los
  trabajos de masas la usan o la extienden.
- **ConvNeXt** (Liu et al. [3]) es un codificador convolucional moderno que se ofrece como sustituto del
  ResNet [4] original. En el laboratorio (exp005) se probaron varios codificadores y pérdidas bajo el
  mismo protocolo y con 3 semillas: ConvNeXt-T dio el mejor contorno, y las pérdidas especializadas
  (focal Tversky [5], pérdida de borde [6]) no mejoraron nada.
- **Advertencia**: con las mismas reglas, UNet++ [39], uno de los casos base de exp002, empata con
  ConvNeXt-T (exp023: Dice 0,831 frente a 0,832). El segmentador es bueno, pero no es lo que distingue
  a esta cascada.
- **TTA de volteos**: no hay referencia verificada en la lista; es una práctica estándar y se adoptó
  porque mejoraba en validación dentro del laboratorio.

**Qué mirar en la figura.** Fila 1, el recorte. Fila 2, la probabilidad: amarillo es "seguro que es
masa"; el borde morado difuso es donde el modelo duda. Fila 3, contorno predicho en rojo y del
radiólogo en verde. El F1 de borde sale bajo (0,22-0,54) aunque el Dice sea alto (0,66-0,94): el
modelo acierta la mancha pero no el detalle del borde, y el borde es lo que define el margen. En
"buena", la segunda caja (det. 1) está algo desplazada y su máscara sale más grande que la real (Dice
0,662): delinear desde una caja imprecisa cuesta.
""")

code(r"""
seg_cfg = load_yaml(CFG / "exp005_lab_segmentacion.yaml")
spec = next(r for r in seg_cfg["runs"] if r["name"] == SEGMENTADOR)
seg = seg_lab.build(spec | {"weights": None}).to(DEVICE)
seg.load_state_dict(torch.load(EXP / seg_cfg["name"] / SEGMENTADOR / "best.pt", map_location=DEVICE))
probs = seg_lab.predict(seg, np.stack([d["img"] for d in detecciones]), DEVICE, tta=True)
del seg
torch.cuda.empty_cache()

for d, p in zip(detecciones, probs):
    d["prob"] = p
    d["mask"] = _central_component(p > 0.5)
    d["metricas"] = seg_lab.contour_metrics(d["mask"], d["gt"]) if d["acierta"] else None

fig, axes = plt.subplots(3, n, figsize=(3 * n, 9), squeeze=False)
for k, d in enumerate(detecciones):
    axes[0, k].imshow(d["img"], cmap="gray"); axes[0, k].set_title(f"{d['caso']} · det. {k}")
    axes[1, k].imshow(d["prob"], cmap="magma", vmin=0, vmax=1); axes[1, k].set_title("probabilidad (TTA)")
    axes[2, k].imshow(d["img"], cmap="gray")
    axes[2, k].contour(d["mask"], [0.5], colors="red", linewidths=1.2)
    if d["gt"].any():
        axes[2, k].contour(d["gt"], [0.5], colors="lime", linewidths=1.2)
    m = d["metricas"]
    axes[2, k].set_title(f"Dice {m['dice']:.3f} · F1 borde {m['bf1']:.3f}" if m else "FP: sin máscara anotada")
    for ax in axes[:, k]:
        ax.axis("off")
plt.tight_layout(); plt.show()
""")

md(r"""
## Paso 3a. Etapa 3: convertir la masa en un vector con DINOv2

**Qué es.** Para que un modelo pueda describir la masa, primero hay que resumirla en un vector de
números, el **embedding**. Es también lo que recibiría el LLM.

**Pasos.**

1. El recorte de 512 px se amplía a 448 px y se repite en 3 canales, porque DINOv2 espera imágenes en
   color.
2. DINOv2 ViT-B/14, **congelado**, corta la imagen en una rejilla de 32 × 32 cuadraditos de 14 píxeles
   y produce un token de 768 números para cada uno.
3. La máscara predicha en el paso 2b se reduce a esa misma rejilla de 32 × 32. Cada token recibe un
   peso: 1 si cae dentro de la masa, 0 si cae fuera y un valor intermedio en el borde.
4. El embedding de la masa es el **promedio ponderado** de los tokens: 768 números que describen solo
   la masa.

**En qué se basa.**

- **DINOv2** (Oquab et al. [15]) aprende rasgos visuales de propósito general sin etiquetas y se evalúa
  con sondas lineales sobre los rasgos congelados, el mismo protocolo que usa la tesis para comparar
  representaciones.
- **Por qué DINOv2 y no otro** (exp006): se compararon cuatro familias de rasgos con el mismo protocolo
  (rasgos clásicos de forma y textura, ResNet-50, Mammo-CLIP [14] y DINOv2). DINOv2 conservó más
  información de forma y margen, incluso más que Mammo-CLIP, que es específico de mamografía.
- **Por qué promediar dentro de la máscara** (exp019): sin máscara, la exactitud de forma cae de 0,43
  a 0,28. Con máscara da igual que sea la del radiólogo o la predicha (0,43 en los dos casos). exp007
  probó formas más elaboradas de agrupar, por el contorno o por sectores, y no mejoraron.
- **El hueco que llena la tesis**: ningún trabajo revisado mide cuánta información de forma y margen
  BI-RADS conserva cada representación de una masa (sección 3 del documento de estado del arte).

**Qué mirar en la figura.**

- Fila 2, **PCA → RGB**: los 768 números de cada token se resumen en 3 y se pintan como un color. Los
  cuadraditos del mismo color son los que DINOv2 considera parecidos. En la falsa alarma de la
  calcificación (det. 4), la lesión sale como un bloque azul uniforme, bien separada del fondo verde:
  DINOv2 sí la ve como un objeto distinto, aunque no sea una masa.
- Fila 3: el peso que la máscara da a cada token.
- Fila 4: cuánto se parece cada token al embedding final. Lo oscuro coincide con la masa, como debe
  ser.
""")

code(r"""
Modelo = attr._model_class()
cabezas = Modelo(size="base", image_size=448, train_blocks=0).to(DEVICE)
cabezas.load_state_dict(torch.load(EXP / "exp008_atributos_dinov2" / CABEZAS / "best.pt", map_location=DEVICE))
cabezas.eval()
print("Temperaturas de calibración:", {t: round(float(v), 3) for t, v in cabezas.temperature.items()})


def tokens(x):
    # Rejilla de tokens (B, D, 32, 32), como en AttributeModel.embed.
    x = torch.nn.functional.interpolate(x, size=(448, 448), mode="bilinear", align_corners=False)
    x = (x.repeat(1, 3, 1, 1) - cabezas.mean) / cabezas.std
    t = cabezas.backbone.forward_features(x)[:, -cabezas.side ** 2 :]
    return t.transpose(1, 2).reshape(x.shape[0], -1, cabezas.side, cabezas.side)


X = torch.from_numpy(np.stack([d["img"] for d in detecciones]).astype(np.float32) / 65535.0)[:, None].to(DEVICE)
M = torch.from_numpy(np.stack([d["mask"] for d in detecciones]).astype(np.float32))[:, None].to(DEVICE)
with torch.no_grad():
    fmap = tokens(X).float()
    emb = cabezas.embed(X, M).float()
    w = torch.nn.functional.interpolate(M, size=(cabezas.side, cabezas.side), mode="area")
    sim = torch.nn.functional.cosine_similarity(fmap, emb[:, :, None, None], dim=1)
for d, e in zip(detecciones, emb.cpu().numpy()):
    d["embedding"] = e
print("Embedding por detección:", emb.shape)

fig, axes = plt.subplots(4, n, figsize=(3 * n, 12), squeeze=False)
for k, d in enumerate(detecciones):
    f = fmap[k].reshape(fmap.shape[1], -1).T.cpu().numpy()
    f = f - f.mean(0)
    pcs = f @ np.linalg.svd(f, full_matrices=False)[2][:3].T
    pcs = (pcs - pcs.min(0)) / (np.ptp(pcs, 0) + 1e-6)
    axes[0, k].imshow(d["img"], cmap="gray"); axes[0, k].contour(d["mask"], [0.5], colors="red", linewidths=1)
    axes[0, k].set_title(f"{d['caso']} · det. {k}")
    axes[1, k].imshow(pcs.reshape(cabezas.side, cabezas.side, 3)); axes[1, k].set_title("tokens DINOv2 (PCA → RGB)")
    axes[2, k].imshow(w[k, 0].cpu().numpy(), cmap="viridis", vmin=0, vmax=1); axes[2, k].set_title("peso de la máscara por token")
    axes[3, k].imshow(sim[k].cpu().numpy(), cmap="magma"); axes[3, k].set_title("similitud con el embedding")
    for ax in axes[:, k]:
        ax.axis("off")
plt.tight_layout(); plt.show()
""")

md(r"""
## Paso 3b. Etapa 3: estimar forma, margen y malignidad

**Qué es.** Sobre el embedding hay tres **cabezas lineales**, una por atributo. Cada una da una
probabilidad para cada clase: 4 formas, 5 márgenes y benigna o maligna.

**Pasos.**

1. Se cargan las cabezas de `a1_cabezas_congelado` (exp008). Se entrenaron así:
   - con DINOv2 congelado, de modo que solo aprenden las tres capas pequeñas;
   - con las máscaras del radiólogo de las masas de entrenamiento;
   - dando más peso a las clases raras, para que no ignoren las formas redondas ni los márgenes
     microlobulados;
   - eligiendo la época por la media de la exactitud balanceada de forma y margen en validación.
2. Cada cabeza da una puntuación por clase.
3. Cada puntuación se divide por la **temperatura** del atributo, ajustada en validación: 1,063 para
   forma, 0,932 para margen y 1,161 para malignidad.
4. La softmax convierte las puntuaciones en probabilidades.

**En qué se basa.**

- **Calibración por temperatura** (Guo et al. [16]): las redes modernas suelen estar mal calibradas, y
  dividir por una temperatura elegida en validación lo corrige sin cambiar qué clase gana. Es
  imprescindible aquí, porque el LLM recibirá probabilidades: un "90 % espiculada" mal calibrado sería
  una afirmación falsa en el informe. En exp008, la temperatura bajó el ECE de ~0,2 a ~0,05.
- **Por qué cabezas sobre el modelo congelado** (exp008): entrenar las cabezas subió ~+0,03 frente a una
  sonda lineal simple. Ajustar también DINOv2 (4, 8 o los 12 bloques) no añadió nada en prueba, y su
  validación sobrestimaba la prueba en 0,05-0,10: el ajuste sobreaprendía las masas de entrenamiento.
- **Por qué la malignidad también**: entrenar sin la cabeza de malignidad no mejoró de forma clara
  (forma 0,472 frente a 0,465; margen 0,477 frente a 0,506).

**Qué mirar en la figura.** Cada fila es una detección; las columnas son forma, margen y malignidad.
La barra naranja es la clase más probable y la barra con borde verde es lo que dijo el radiólogo. Si
coinciden, el modelo acertó. Fíjate en:

- **Forma**: acierta en las 4 detecciones de masas reales (3 masas; "buena" tiene dos cajas).
- **Margen**: falla en 2 de esas 4. En "con FP" dice "circunscrito" con un 72 % cuando el radiólogo dijo
  "indistinto". Es el cuello de botella de la tesis.
- **Falsas alarmas**: salen como "microlobulada, maligna" con bastante confianza. El modelo no sabe
  decir "esto no es una masa", porque nunca vio ejemplos de falsas alarmas al entrenar.
""")

code(r"""
with torch.no_grad():
    salidas = cabezas(X, M, calibrated=True)
for t, logits in salidas.items():
    p = torch.softmax(logits.float(), 1).cpu().numpy()
    for d, pi in zip(detecciones, p):
        d.setdefault("probs", {})[t] = {c: round(float(v), 3) for c, v in zip(attr.TARGETS[t], pi)}

fig, axes = plt.subplots(n, 3, figsize=(12, 2.4 * n), squeeze=False)
for k, d in enumerate(detecciones):
    verdad = etiquetas.loc[d["lesion_id"]].to_dict() if d["lesion_id"] else {}
    for c, t in enumerate(attr.TARGETS):
        ax = axes[k, c]
        clases, valores = list(d["probs"][t]), list(d["probs"][t].values())
        barras = ax.barh(clases, valores, color=["tab:orange" if v == max(valores) else "#ccc" for v in valores])
        if verdad.get(t) in clases:
            barras[clases.index(verdad[t])].set_edgecolor("green"); barras[clases.index(verdad[t])].set_linewidth(2.5)
        ax.set_xlim(0, 1); ax.invert_yaxis()
        ax.set_title(f"{d['caso']} · det. {k} · {t}" + (f" (radiólogo: {verdad[t]})" if t in verdad else ""))
plt.tight_layout(); plt.show()
""")

md(r"""
## Paso 3c. Explicabilidad: en qué zonas se fijan las cabezas

**Qué es.** Un mapa que muestra de qué zonas del recorte depende la decisión de forma y de margen.
Sirve para comprobar si el modelo mira la masa (bien) o algo irrelevante del fondo (mal).

**Pasos.**

1. Se calcula la probabilidad de la clase elegida con el recorte completo.
2. Se tapa un cuadrado de 64 × 64 píxeles con el gris medio del recorte.
3. Se vuelve a calcular la probabilidad y se anota cuánto bajó.
4. Se mueve el cuadrado 32 píxeles y se repite hasta recorrer todo el recorte: 225 posiciones.
5. Cada píxel recibe la caída media de las posiciones que lo taparon. Se normaliza de 0 a 1.

**En qué se basa.**

- La oclusión aplica la misma idea que la medida de fidelidad de Petsiuk et al. [13]: quitar parte de
  la imagen y medir cuánto cae la salida. Su ventaja es que mide el efecto real sobre el modelo, en
  lugar de inferirlo de los gradientes.
- Se prefiere a los mapas de gradiente como Grad-CAM [9] porque Adebayo et al. [11] y Hooker et al.
  [12] mostraron que muchos mapas de saliencia engañan a simple vista. En el laboratorio, Seg-Grad-CAM
  [10] resultó poco fiel en casi todos los modelos.
- Es el mismo procedimiento que `attribute_finetune.explain_attributes` aplicó a 48 masas de prueba en
  exp008.

**Qué mirar en la figura.** Rojo significa que esa zona importa mucho para la decisión; azul, que no
importa. El contorno blanco es la máscara. Fila 1, forma; fila 2, margen. En general, ambas cabezas
miran la masa. La de margen no se concentra en el borde, como haría un radiólogo, sino que también usa
el interior o zonas cercanas. exp008 llegó a la misma conclusión con 48 masas. Es una pista de por qué
el margen se reconoce peor: el modelo no está mirando donde está la información.
""")

code(r"""
def oclusion(x, m, atributo, lado=64, paso=32):
    with torch.no_grad():
        base = torch.softmax(cabezas(x, m)[atributo].float(), 1)[0]
        clase = int(base.argmax())
        size = x.shape[-1]
        pos = [(r, c) for r in range(0, size - lado + 1, paso) for c in range(0, size - lado + 1, paso)]
        efecto, cuenta = torch.zeros(size, size, device=DEVICE), torch.zeros(size, size, device=DEVICE)
        for s in range(0, len(pos), 64):
            trozo = pos[s : s + 64]
            occl = x.repeat(len(trozo), 1, 1, 1)
            for j, (r, c) in enumerate(trozo):
                occl[j, :, r : r + lado, c : c + lado] = x.mean()
            caida = (base[clase] - torch.softmax(cabezas(occl, m.repeat(len(trozo), 1, 1, 1))[atributo].float(), 1)[:, clase]).clamp(min=0)
            for j, (r, c) in enumerate(trozo):
                efecto[r : r + lado, c : c + lado] += caida[j]
                cuenta[r : r + lado, c : c + lado] += 1
    mapa = (efecto / cuenta.clamp(min=1)).cpu().numpy()
    return mapa / mapa.max() if mapa.max() > 0 else mapa, attr.TARGETS[atributo][clase]


fig, axes = plt.subplots(2, n, figsize=(3 * n, 6.2), squeeze=False)
for k, d in enumerate(detecciones):
    for r, t in enumerate(("shape", "margin")):
        mapa, clase = oclusion(X[k : k + 1], M[k : k + 1], t)
        ax = axes[r, k]
        ax.imshow(d["img"], cmap="gray")
        ax.imshow(mapa, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ax.contour(d["mask"], [0.5], colors="white", linewidths=0.8)
        ax.set_title(f"{d['caso']} · det. {k}\n{t} → {clase}"); ax.axis("off")
plt.tight_layout(); plt.show()
""")

md(r"""
## Paso 4. La salida de la cascada: hallazgos estructurados

**Qué es.** El resultado final de la cascada: una ficha por cada caja aceptada con todo lo que el LLM
necesitaría para escribir el informe.

**Pasos.**

1. Para cada detección se reúne:
   - la imagen y la posición de la caja, en píxeles del DICOM original;
   - la puntuación del detector;
   - el área de la máscara, como fracción de la ventana;
   - para forma, margen y malignidad, la clase más probable y todas las probabilidades calibradas.
2. Se imprime la ficha de la primera detección en JSON, el formato en que se le pasaría al LLM.
3. Se dibuja una tarjeta por detección que la compara con lo que dijo el radiólogo.

**En qué se basa.** Entregar probabilidades calibradas, y no solo la clase ganadora, permite que el
informe exprese duda ("probablemente oval") en lugar de afirmar con falsa seguridad (Guo et al. [16]).
La puntuación del detector viaja con el hallazgo porque las falsas alarmas también llegan hasta aquí, y
es la única pista para desconfiar de ellas.

**Qué mirar en la figura.** Las ✓ y ✗ comparan con el radiólogo; las falsas alarmas no tienen con qué
compararse. Las dos falsas alarmas tienen puntuaciones de detector bajas (0,23 y 0,18) frente a 0,85 de
la mejor masa real. Esa diferencia es la que un informe prudente debería usar.
""")

code(r"""
def hallazgo(d):
    return {"imagen": test_rows.image_id[d["i"]], "caja_px": [round(v) for v in d["box"]],
            "puntuacion_detector": round(d["score"], 3), "area_mascara_frac": round(float(d["mask"].mean()), 3),
            **{t: {"prediccion": max(d["probs"][t], key=d["probs"][t].get), "probabilidades": d["probs"][t]} for t in attr.TARGETS}}


hallazgos = [hallazgo(d) for d in detecciones]
print(json.dumps(hallazgos[0], indent=2, ensure_ascii=False))

fig, axes = plt.subplots(n, 2, figsize=(9, 3.6 * n), squeeze=False, gridspec_kw={"width_ratios": [1, 1.4]})
for k, (d, h) in enumerate(zip(detecciones, hallazgos)):
    ax = axes[k, 0]
    ax.imshow(d["img"], cmap="gray"); ax.contour(d["mask"], [0.5], colors="red", linewidths=1.2)
    if d["gt"].any():
        ax.contour(d["gt"], [0.5], colors="lime", linewidths=1)
    ax.axis("off"); ax.set_title(f"{d['caso']} · det. {k} ({'acierta' if d['acierta'] else 'falso positivo'})")
    verdad = etiquetas.loc[d["lesion_id"]].to_dict() if d["lesion_id"] else None
    lineas = [f"Puntuación del detector: {h['puntuacion_detector']:.2f}",
              f"Área de la máscara: {h['area_mascara_frac']:.0%} de la ventana", ""]
    for t, nombre in (("shape", "Forma"), ("margin", "Margen"), ("malignant", "Malignidad")):
        pred = h[t]["prediccion"]
        lineas.append(f"{nombre}: {pred} ({h[t]['probabilidades'][pred]:.0%})"
                      + (f"   radiólogo: {verdad[t]} {'✓' if verdad[t] == pred else '✗'}" if verdad else ""))
    if d["metricas"]:
        lineas += ["", f"Dice {d['metricas']['dice']:.3f} · F1 de borde {d['metricas']['bf1']:.3f}"]
    axes[k, 1].text(0, 0.95, "\n".join(lineas), va="top", family="monospace", fontsize=9)
    axes[k, 1].axis("off")
plt.tight_layout(); plt.show()
""")

md(r"""
## Paso 5. La misma cascada sobre toda la prueba

**Qué es.** Cuatro ejemplos no demuestran nada. Las cifras válidas son las de toda la prueba oficial
(361 imágenes, 378 masas), ya calculadas en exp022 (`final_stage.py`) y exp008
(`attribute_finetune.py`). Esta celda solo las lee y las dibuja.

**Pasos.**

1. Se leen los resúmenes guardados de exp022, exp020 y exp008.
2. Panel izquierdo: FROC del conjunto frente a un detector solo (la línea base, media de 3 semillas).
3. Panel central: Dice de la cascada contando como 0 las masas perdidas (azul) y solo entre las
   encontradas (naranja), con la línea del Dice que se obtiene con la caja anotada.
4. Panel derecho: exactitud balanceada de cada atributo con DINOv2 y una sonda lineal frente a las
   cabezas calibradas (media de 3 semillas), y el nivel del azar.

**Qué mirar en la figura.**

- **Detección**: a 1 FP por imagen, el conjunto encuentra el 84,4 % de las masas frente al 78,8 % de un
  detector solo. Es la mejora más grande de toda la cascada.
- **Segmentación**: entre las masas encontradas, el Dice (0,816) está cerca del que se obtiene con la
  caja perfecta (0,838). Lo que baja el Dice de todas (0,686) son las masas que no se encuentran, no la
  calidad del contorno. Aceptar más falsas alarmas (2 o 4 por imagen) encuentra más masas y sube el
  Dice de todas.
- **Caracterización**: las cabezas superan al azar y a la sonda lineal, pero forma (0,465) y margen
  (0,506) siguen lejos de lo que haría falta para un informe fiable.
""")

code(r"""
final = json.loads((EXP / "exp022_final" / "summary.json").read_text())
casc = {fp: final["ensemble_cascade"][fp] for fp in ("1.0", "2.0", "4.0")}
base = final["groups"]["baseline"]
semillas = [json.loads((EXP / "exp008_atributos_dinov2" / f"{CABEZAS}{s}" / "summary.json").read_text())["test_predicha"]
            for s in ("", "_s2", "_s3")]
sonda = json.loads((EXP / "exp008_atributos_dinov2" / "a0_congelado_sonda_lineal" / "summary.json").read_text())["linear_baseline"]

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
ax = axes[0]
froc = CONJUNTO["test_froc_center"]
ax.plot([float(k) for k in froc], list(froc.values()), "o-", label="conjunto (3 detectores)")
ax.axhline(base["sens_1fp"][0], color="gray", ls="--", label=f"un detector, línea base ({base['sens_1fp'][0]:.1%} a 1 FP)")
ax.set_xscale("log"); ax.set_xticks([float(k) for k in froc], list(froc)); ax.minorticks_off()
ax.set_ylim(0.5, 1); ax.set_xlabel("FP por imagen"); ax.set_ylabel("sensibilidad")
ax.set_title("Detección (prueba)"); ax.legend(fontsize=7); ax.grid(alpha=0.3)

ax = axes[1]
etq = ["línea base\n1 FP", "conjunto\n1 FP", "conjunto\n2 FP", "conjunto\n4 FP"]
todas = [base["dice_all"][0]] + [casc[f]["dice_cascade_all"] for f in casc]
halladas = [base["dice_detected"][0]] + [casc[f]["dice_cascade_detected"] for f in casc]
xs = np.arange(len(etq))
ax.bar(xs - 0.2, todas, 0.4, label="Dice de todas (0 si no se halla)")
ax.bar(xs + 0.2, halladas, 0.4, label="Dice de las halladas")
ax.axhline(casc["1.0"]["dice_oracle_all"], color="k", ls=":", label=f"con la caja anotada ({casc['1.0']['dice_oracle_all']:.3f})")
ax.set_xticks(xs, etq); ax.set_ylim(0.5, 0.9); ax.set_title("Cascada: Dice (prueba)"); ax.legend(fontsize=7)

ax = axes[2]
atributos = list(attr.TARGETS)
lineal = [next(r["balanced_accuracy"] for r in sonda if r["target"] == t and r["test_mask"] == "predicha") for t in atributos]
media = [np.mean([s[t]["balanced_accuracy"] for s in semillas]) for t in atributos]
desv = [np.std([s[t]["balanced_accuracy"] for s in semillas]) for t in atributos]
azar = [1 / len(attr.TARGETS[t]) for t in atributos]
xs = np.arange(len(atributos))
ax.bar(xs - 0.2, lineal, 0.4, label="DINOv2 + sonda lineal", color="#ccc")
ax.bar(xs + 0.2, media, 0.4, yerr=desv, label="DINOv2 + cabezas calibradas (3 semillas)", color="tab:orange")
ax.scatter(xs, azar, marker="_", s=600, color="k", label="azar", zorder=3)
ax.set_xticks(xs, ["forma", "margen", "malignidad"]); ax.set_ylim(0, 0.9)
ax.set_title("Caracterización: exactitud balanceada (prueba)"); ax.legend(fontsize=7)
plt.tight_layout(); plt.show()

print(pd.DataFrame({"atributo": atributos, "sonda lineal": lineal, "cabezas (media)": np.round(media, 3),
                    "cabezas (desv.)": np.round(desv, 3), "azar": np.round(azar, 3)}).to_string(index=False))
""")

md(r"""
## Resumen: qué deja claro esta demo

1. **La detección mejoró sobre todo gracias al conjunto.** Tres detectores que votan juntos (WBF [34])
   encuentran el 84,4 % de las masas a 1 falsa alarma por imagen, frente al 78,8 % de uno solo. Aun
   así quedan masas que no superan el umbral, como el caso "perdida", en mama densa.
2. **La segmentación no limita.** Cuando la masa se encuentra, el contorno es bueno (Dice 0,816 frente
   a 0,859 con la caja anotada para las mismas masas). El borde fino (F1 de borde) es lo que más le
   cuesta.
3. **La caracterización es el cuello de botella.** Las cabezas calibradas superan al azar y a la sonda
   lineal, pero forma y margen siguen por debajo de 0,52 de exactitud balanceada, y el modelo no sabe
   decir "esto no es una masa".
4. **Para llevarlo a SIME** (mamografía digital) habrá que adaptar el detector y recalibrar el umbral.
   Sin reentrenar, los detectores de CBIS-DDSM caen del 84 % al 69 % en VinDr-Mammo (exp024), como
   anticipaba Garrucho et al. [29] para el cambio de equipo y de centro.

Para regenerar este cuaderno: `python scripts/make_demo_cascada.py` y ejecutarlo con el kernel
`massfeat`.

## Referencias

Numeración de `docs/estado_del_arte_experimentos.md`, donde consta cómo se verificó cada una. Solo se
listan las que usa este cuaderno.

| # | Referencia | Dónde se usa aquí |
|---|---|---|
| 1 | Ronneberger, Fischer, Brox. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015. doi:10.1007/978-3-319-24574-4_28 | Segmentador (paso 2b) |
| 2 | Tan, Le. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML 2019, PMLR 97 | Codificador de dos detectores (1b) |
| 3 | Liu et al. A ConvNet for the 2020s. CVPR 2022. doi:10.1109/CVPR52688.2022.01167 | Codificador ConvNeXt-T (2b) |
| 4 | He, Zhang, Ren, Sun. Deep Residual Learning for Image Recognition. CVPR 2016. doi:10.1109/CVPR.2016.90 | Codificador ResNet-50 (1b) |
| 5 | Abraham, Khan. A Novel Focal Tversky Loss Function with Improved Attention U-Net for Lesion Segmentation. ISBI 2019. doi:10.1109/ISBI.2019.8759329 | Pérdida probada y descartada (2b) |
| 6 | Kervadec et al. Boundary loss for highly unbalanced segmentation. Medical Image Analysis, 2021. doi:10.1016/j.media.2020.101851 | Pérdida probada y descartada (2b) |
| 7 | Zambrano, Pérez-Pérez et al. MassSeg-Framework: A Breast Mass Detection and Segmentation Framework Based on Deep Learning and an Active Contour Model. MDPI, 2026 | Línea base del grupo (intro, 0, 1a, 2a) |
| 8 | Raghu, Zhang, Kleinberg, Bengio. Transfusion: Understanding Transfer Learning for Medical Imaging. NeurIPS 2019 | Efecto del preentrenamiento (1b) |
| 9 | Selvaraju et al. Grad-CAM. ICCV 2017. doi:10.1109/ICCV.2017.74 | Alternativa a la oclusión (3c) |
| 10 | Vinogradova, Dibrov, Myers. Towards Interpretable Semantic Segmentation via Gradient-Weighted Class Activation Mapping. AAAI 2020. doi:10.1609/aaai.v34i10.7244 | Seg-Grad-CAM (3c) |
| 11 | Adebayo et al. Sanity Checks for Saliency Maps. NeurIPS 2018 | Por qué desconfiar de los mapas (3c) |
| 12 | Hooker, Erhan, Kindermans, Kim. A Benchmark for Interpretability Methods in Deep Neural Networks. NeurIPS 2019 | Por qué desconfiar de los mapas (3c) |
| 13 | Petsiuk, Das, Saenko. RISE: Randomized Input Sampling for Explanation of Black-box Models. BMVC 2018 | Idea de tapar y medir (3c) |
| 14 | Ghosh et al. Mammo-CLIP: A Vision Language Foundation Model to Enhance Data Efficiency and Robustness in Mammography. MICCAI 2024. doi:10.1007/978-3-031-72390-2_59 | Preentrenamiento de los detectores (1b); familia comparada (3a) |
| 15 | Oquab et al. DINOv2: Learning Robust Visual Features without Supervision. TMLR 2024 | Embedding (3a) |
| 16 | Guo, Pleiss, Sun, Weinberger. On Calibration of Modern Neural Networks. ICML 2017, PMLR 70 | Calibración por temperatura (3b, 4) |
| 17 | Ren, He, Girshick, Sun. Faster R-CNN. IEEE TPAMI 2017. doi:10.1109/TPAMI.2016.2577031 | Detector (1b) |
| 18 | Lin et al. Feature Pyramid Networks for Object Detection. CVPR 2017. doi:10.1109/CVPR.2017.106 | Detector (1b) |
| 20 | Ribli et al. Detecting and classifying lesions in mammograms with Deep Learning. Scientific Reports, 2018. doi:10.1038/s41598-018-22437-z | Faster R-CNN en mamografía (1b) |
| 21 | Chakraborty. Maximum likelihood analysis of free-response receiver operating characteristic (FROC) data. Medical Physics, 1989. doi:10.1118/1.596358 | FROC y punto de trabajo (1a) |
| 22 | Nguyen et al. VinDr-Mammo. Scientific Data 10:277, 2023. doi:10.1038/s41597-023-02100-7 | Preentrenamiento del tercer detector (1b) |
| 23 | Lee et al. A curated mammography data set for use in computer-aided detection and diagnosis research. Scientific Data, 2017. doi:10.1038/sdata.2017.177 | CBIS-DDSM (glosario) |
| 24 | Dhungel, Carneiro, Bradley. A deep learning approach for the analysis of masses in mammograms with minimal user intervention. Medical Image Analysis, 2017. doi:10.1016/j.media.2017.01.009 | Cascadas en la literatura (intro, 1c) |
| 25 | Dhungel, Carneiro, Bradley. Automated Mass Detection in Mammograms Using Cascaded Deep Learning and Random Forests. DICTA 2015. doi:10.1109/DICTA.2015.7371234 | Cascadas en la literatura (intro, 1c) |
| 29 | Garrucho et al. Domain generalization in deep learning based mass detection in mammography: A large-scale multi-center study. Artificial Intelligence in Medicine 132, 2022. doi:10.1016/j.artmed.2022.102386 | Cutout (1b); caída al cambiar de centro (resumen) |
| 32 | Real, Aggarwal, Huang, Le. Regularized Evolution for Image Classifier Architecture Search. AAAI 2019. doi:10.1609/aaai.v33i01.33014780 | Búsqueda evolutiva (1b) |
| 33 | Polyak, Juditsky. Acceleration of Stochastic Approximation by Averaging. SIAM J. Control Optim., 1992. doi:10.1137/0330046 | Promedio de pesos, EMA (1b) |
| 34 | Solovyev, Wang, Gabruseva. Weighted boxes fusion: Ensembling boxes from different object detection models. Image and Vision Computing 107, 2021. doi:10.1016/j.imavis.2021.104117 | Fusión del conjunto (1c) |
| 38 | Liberman et al. The breast imaging reporting and data system: positive predictive value of mammographic features and final assessment categories. AJR 171(1), 1998. doi:10.2214/ajr.171.1.9648759 | Peso clínico de los descriptores (glosario) |
| 39 | Zhou, Siddiquee, Tajbakhsh, Liang. UNet++. IEEE TMI 39(6), 2020. doi:10.1109/TMI.2019.2959609 | Caso base que empata (intro, 2b) |

**Límites de las fuentes.** De [24, 25] solo se verificaron el título y el DOI, así que aquí no se
afirma de ellas nada que no diga su título. De [8, 11, 12] se leyó el resumen en las páginas oficiales.
El volteo en prueba (TTA), el criterio de acierto por centro y el Dice no tienen una referencia
verificada en la lista: se describen y se justifican con los experimentos propios.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "massfeat", "display_name": "massfeat", "language": "python"},
    "language_info": {"name": "python"}})
OUT.parent.mkdir(exist_ok=True)
nbf.write(nb, OUT)
print(f"escrito {OUT} ({len(cells)} celdas)")
