"""Ejecuta un guion de figuras del repositorio PseudoMass con los textos de matplotlib en espanol.

    python traducir_figuras.py <guion.py> [argumentos del guion]

No modifica los guiones del repositorio: intercepta Text.set_text (titulos, ejes, leyendas, anotaciones y marcas de
los ejes pasan por ahi) y traduce cada texto antes de dibujarlo:
  1. frases en ingles -> espanol (tabla FRASES, de la mas larga a la mas corta);
  2. numeros al uso espanol: sin separador de miles en cifras de cuatro digitos (1,536 -> 1536), coma decimal
     (0.874 -> 0,874), intervalos con punto y coma ([0.1, 0.2] -> [0,1; 0,2]) y signo menos tipografico.
Los numeros de paso del diagrama (1.1, 2.2...) y las versiones (SAM 2.1) se protegen con "§" y no cambian.
Cada texto final se anota en el archivo de $TEXTOS_LOG para revisar que no quede nada en ingles.
"""
import os
import re
import runpy
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib.text import Text  # noqa: E402

FRASES = {
    # ---------------------------------------------------------------- figura de validacion entre bases (crossdataset)
    "Training databases": "Bases de entrenamiento",
    "USA, digitised film\n1,116 masses (train)\nboxes + expert contours":
        "EE. UU., película digitalizada\n1,116 masas (entrenamiento)\ncajas + contornos de expertos",
    "Vietnam, full-field digital\n2,394 images, 989 mass boxes\nboxes only (no contours)":
        "Vietnam, digital de campo completo\n2,394 imágenes, 989 cajas de masa\nsolo cajas (sin contornos)",
    "China, full-field digital\nMLO view, 2 hospitals\n320 val. / 745 test masses":
        "China, digital de campo completo\nvista MLO, 2 hospitales\n320 masas de val. / 745 de prueba",
    "Egypt, low-energy CESM\nGE and Hologic units\n42 val. / 176 test masses":
        "Egipto, CESM de baja energía\nequipos GE y Hologic\n42 masas de val. / 176 de prueba",
    "Portugal, full-field digital\nSiemens unit\n32 val. / 83 test masses":
        "Portugal, digital de campo completo\nequipo Siemens\n32 masas de val. / 83 de prueba",
    "Proposed framework\n(Phase 1 detection +\nPhase 2 segmentation)\n\ntrained once, then frozen":
        "Sistema propuesto\n(Fase 1, detección +\nFase 2, segmentación)\n\nentrenado una vez\ny luego congelado",
    "Cross-dataset validation (never used for training)": "Validación entre bases de datos (nunca usadas para entrenar)",
    "same-domain check:\nCBIS-DDSM validation and test\n(202 / 378 masses, film)":
        "control en el mismo dominio:\nvalidación y prueba de CBIS-DDSM\n(202 / 378 masas, película)",
    "Baseline: reference cascade": "Cascada de referencia",
    "training domain (film)": "dominio de entrenamiento (película)",
    "unseen digital databases": "bases digitales no vistas",
    "End-to-end Dice\n(missed mass = 0)": "Dice de extremo a extremo\n(masa no detectada = 0)",
    # ---------------------------------------------------------------- resumen del metodo (overview)
    "① Input": "① Entrada",
    "② Proposed method": "② Método propuesto",
    "③ Output": "③ Salida",
    "Development (training / validation)": "Desarrollo (entrenamiento / validación)",
    "Cross-dataset validation": "Validación entre bases de datos",
    "Development sets": "Conjuntos de desarrollo",
    "CBIS-DDSM\n(film)\n1,116 train +\n202 val. masses\nboxes + contours":
        "CBIS-DDSM\n(película)\n1,116 masas de entr.\n+ 202 de val.\ncajas + contornos",
    "VinDr-Mammo\n(digital)\n2,394 images\n989 mass boxes\nboxes only":
        "VinDr-Mammo\n(digital)\n2,394 imágenes\n989 cajas de masa\nsolo cajas",
    "2.1. Detection (FROC sensitivity, mAP)": "2§1. Detección (sensibilidad FROC, mAP)",
    "Detector evaluation (CBIS-DDSM validation)": "Evaluación de detectores (validación de CBIS-DDSM)",
    "74 detectors\ntrained": "74 detectores\nentrenados",
    "- Model selection completed before the external evaluation":
        "- Selección de modelos terminada antes de la evaluación externa",
    "2.2. Segmentation (Dice, HD95)": "2§2. Segmentación (Dice, HD95)",
    "Detection-conditioned\nsegmentation": "Segmentación\ncondicionada a la detección",
    "U-Net x 4\n(EfficientNet-B5)": "U-Net x 4\n(EfficientNet-B5)",
    "Detected and segmented masses": "Masas detectadas y segmentadas",
    "CBIS-DDSM val. (left), CDD-CESM (right)\nred: detected box; yellow: predicted mask":
        "CBIS-DDSM val. (izq.), CDD-CESM (der.)\nrojo: caja detectada; amarillo: máscara predicha",
    "Frozen framework": "Sistema congelado",
    "Independent external validation sets\n(never used for training)":
        "Conjuntos externos de validación\n(nunca usados para entrenar)",
    "4 x Faster R-CNN [threshold = 1 FP/image, Platt + WBF]\n+ U-Net (SAM pseudo-masks)":
        "4 x Faster R-CNN [umbral = 1 FP/imagen, Platt + WBF]\n+ U-Net (pseudomáscaras de SAM)",
    "2.1: detected box (1,536 px image)": "2§1: caja detectada (imagen de 1,536 px)",
    "2.2: contour in a window of 2x the box": "2§2: contorno en una ventana de 2x la caja",
    "Segmented masses": "Masas segmentadas",
    "evaluated separately: Phase 1 (FROC),\nPhase 2 (Dice, HD95) and whole system\n(end-to-end Dice, missed mass = 0)":
        "evaluación por separado: Fase 1 (FROC),\nFase 2 (Dice, HD95) y sistema completo\n(Dice de extremo a extremo,\nmasa no detectada = 0)",
    # ---------------------------------------------------------------- estructura interna de las fases (workflow)
    "PHASE 1 - DETECTION": "FASE 1 - DETECCIÓN",
    "metrics: FROC sensitivity at 0.75 and 1 FP/img, FROC area, mAP50, mAP50-95":
        "métricas: sensibilidad FROC a 0.75 y 1 FP/imagen, área FROC, mAP50, mAP50-95",
    "1  Input": "1  Entrada",
    "full mammogram\nlong side 1,536 px\nintensity in [0, 1]": "mamografía completa\nlado mayor de 1,536 px\nintensidad en [0, 1]",
    "1.1  Faster R-CNN detector (one of four)": "1§1  Detector Faster R-CNN (uno de cuatro)",
    "EfficientNet-B5 backbone": "Red troncal EfficientNet-B5",
    "weights: image encoder of Mammo-CLIP\n(pretrained on mammograms + reports)":
        "pesos del codificador de Mammo-CLIP\n(preentrenado con mamografías\ne informes)",
    "multi-scale\nfeature maps": "mapas de rasgos\nmultiescala",
    "RPN\nanchors ->\nproposals": "RPN\nanclas ->\npropuestas",
    "RoI Align\n7x7 -> box head\nmass score +\nbox refinement": "RoI Align\n7x7 -> cabeza\npuntuación de masa\n+ ajuste de caja",
    "x 4 detectors\nseeds, learning rate\nand Cutout differ": "x 4 detectores\ndifieren en semilla,\ntasa de aprendizaje\ny Cutout",
    "trained on\nCBIS-DDSM (film)\n+ VinDr-Mammo\n(digital boxes), 1:1": "entrenados con\nCBIS-DDSM (película)\n+ VinDr-Mammo\n(cajas digitales), 1:1",
    "each detector also sees the horizontally flipped image (test-time augmentation)":
        "cada detector procesa también la imagen volteada en horizontal (aumento en inferencia)",
    "1.2  Calibration and fusion": "1§2  Calibración y fusión",
    # la figura original escribia s en lugar de logit(s); el codigo y el texto usan logit(s)
    "Platt calibration\n$p = \\sigma(a\\,s + b)$ per detector\n(fitted on CBIS-DDSM val.)":
        "Calibración de Platt\n$p = \\sigma(a\\,\\mathrm{logit}(s) + b)$\npor detector\n(ajustada en CBIS-DDSM val.)",
    "Weighted boxes fusion\noverlapping boxes ->\none box at their\nscore-weighted mean":
        "Fusión ponderada de cajas\ncajas superpuestas ->\nuna caja en su media\nponderada por puntuación",
    "1.3  Threshold at 1 FP/image": "1§3  Umbral a 1 FP/imagen",
    "FP / image": "FP / imagen",
    "validation FROC": "FROC de validación",
    "score threshold = value that gives\n1 false positive per image on the\nvalidation set of each database\n(here ":
        "umbral de puntuación = valor que da\n1 falso positivo por imagen en la\nvalidación de cada base\n(aquí ",
    "kept box (red), score ": "caja conservada (rojo),\npuntuación ",
    "\ndiscarded below\nthreshold (grey)": "\ndescartadas bajo\nel umbral (gris)",
    "PHASE 2 - SEGMENTATION": "FASE 2 - SEGMENTACIÓN",
    "metrics: Dice conditioned on detection, HD95   |   whole system: end-to-end Dice (missed mass = 0)":
        "métricas: Dice condicionado a la detección, HD95   |   sistema completo: Dice de extremo a extremo (masa no detectada = 0)",
    "2a  Pseudo-labelling with SAM (training only)": "2a  Pseudoetiquetado con SAM (solo en entrenamiento)",
    "VinDr-Mammo image\nannotated box\n(radiologist)": "imagen de VinDr-Mammo\ncaja anotada\n(radiólogo)",
    "(box = prompt)": "(caja = indicación)",
    "1,024 px crop, 3x box": "recorte de 1,024 px, 3x la caja",
    "pseudo-mask\n945 of 989\nkept": "pseudomáscara\nse conservan\n945 de 989",
    "+ 1,116 expert contours of CBIS-DDSM (film)  ->  training set of the U-Net":
        "+ 1,116 contornos de expertos de CBIS-DDSM (película)  ->  conjunto de entrenamiento de la U-Net",
    "2b  Segmentation of each detected mass": "2b  Segmentación de cada masa detectada",
    "window = 2 x box side of each\nbox kept in Phase 1 (red),\nresized to 512 x 512 px":
        "ventana = 2 x el lado de cada\ncaja conservada en la Fase 1 (rojo),\nredimensionada a 512 x 512 px",
    "encoder: EfficientNet-B5\nweights of one detector,\nstages 1-4 frozen": "codificador: EfficientNet-B5\npesos de un detector,\netapas 1-4 congeladas",
    "decoder with\nskip connections": "decodificador con\nconexiones de salto",
    "U-Net  (x 4 seeds, probabilities averaged, + h and v flips)":
        "U-Net  (x 4 semillas, probabilidades promediadas, + volteos h y v)",
    "3  Output: box,\nscore and contour\n(Dice ": "3  Salida: caja,\npuntuación y contorno\n(Dice ",
    " vs expert,\ngreen dashed)": " frente\nal experto, verde\ndiscontinuo)",
    # ---------------------------------------------------------------- figura del resumen: diagrama pequeno
    "2.1  Detection": "2§1  Detección",
    "2.2  Segmentation": "2§2  Segmentación",
    "full mammogram\nlong side 1,536 px": "mamografía completa\nlado mayor de 1,536 px",
    "Platt + WBF\nthreshold at\n1 FP/image": "Platt + WBF\numbral a\n1 FP/imagen",
    "sensitivity at 0.75 and 1 FP/img, FROC AUC": "sensibilidad a 0.75 y 1 FP/imagen, área FROC",
    "window 2$\\times$box\n512$\\times$512 px": "ventana 2$\\times$caja\n512$\\times$512 px",
    "U-Net\nEfficientNet-B5\n4 seeds, averaged": "U-Net\nEfficientNet-B5\n4 semillas, promediadas",
    "Training data": "Datos de entrenamiento",
    "CBIS-DDSM (film): boxes + expert contours": "CBIS-DDSM (película): cajas + contornos de expertos",
    "VinDr-Mammo (digital): 989 mass boxes only": "VinDr-Mammo (digital): solo 989 cajas de masa",
    "SAM ViT-L\n(box prompt)": "SAM ViT-L\n(caja como indicación)",
    "pseudo-masks\n(945 kept)": "pseudomáscaras\n(945 conservadas)",
    "\nand contour": "\ny contorno",
    "box, score ": "caja, puntuación ",
    # ---------------------------------------------------------------- comparacion con los metodos de referencia
    "(a) CBIS-DDSM validation (film)": "(a) Validación de CBIS-DDSM (película)",
    "(b) TOMPEI-CMMD validation (unseen digital)": "(b) Validación de TOMPEI-CMMD (digital no vista)",
    "Sensitivity at 1 FP/img": "Sensibilidad a 1 FP/imagen",
    "trained on CBIS-DDSM only": "entrenado solo con CBIS-DDSM",
    "trained with VinDr-Mammo": "entrenado con VinDr-Mammo",
    "the four selected detectors": "los cuatro detectores elegidos",
    "(c) Phase 2 alone: Dice conditioned on detection, same Phase-1 boxes":
        "(c) Fase 2 sola: Dice condicionado a la detección, mismas cajas de la Fase 1",
    "(d) Phase 2 alone: Dice with the annotated box": "(d) Fase 2 sola: Dice con la caja anotada",
    "Baseline segmenter (film only)": "Segmentador de referencia (solo película)",
    "Proposed segmenter (+ SAM pseudo-masks)": "Segmentador propuesto (+ pseudomáscaras de SAM)",
    "Faster R-CNN\nEffNet-B5\nImageNet": "Faster R-CNN\nEffNet-B5\nImageNet",
    # ---------------------------------------------------------------- textos sueltos (encontrados en textos.log)
    "2  Proposed method": "2  Método propuesto",
    "3  Output": "3  Salida",
    "sensitivity": "sensibilidad",
    "image\nencoder": "codificador\nde imagen",
    "prompt\nencoder": "codificador\nde indicación",
    "mask decoder": "decodificador de máscara",
    "post-processing\n\n- clip to the box\n- largest region\n- fill holes\n- drop if < 35%\n  of the box":
        "limpieza\n\n- recortar a la caja\n- mayor región\n- rellenar agujeros\n- descartar si cubre\n  < 35 % de la caja",
    "threshold 0.5\n+ central\nregion": "umbral 0.5\n+ región\ncentral",
    "Faster R-CNN\n(3 backbones)": "Faster R-CNN\n(3 redes troncales)",
    "Ensemble of 10\nFaster R-CNN\n(EfficientNet-B5,\nMammo-CLIP)": "Conjunto de 10\nFaster R-CNN\n(EfficientNet-B5,\nMammo-CLIP)",
    "4 detectors kept\n(same accuracy,\n2.4x faster)": "4 detectores elegidos\n(misma precisión,\n2.4x más rápido)",
    "trained with film contours + 945 SAM ViT-L\npseudo-masks from the VinDr-Mammo boxes":
        "entrenadas con contornos de película + 945 pseudo-\nmáscaras de SAM ViT-L en las cajas de VinDr-Mammo",
    # ---------------------------------------------------------------- FROC y ejemplos
    "Baseline (reference cascade)": "Cascada de referencia",
    "Proposed (4 detectors)": "Sistema propuesto (4 detectores)",
    "False positives per image": "Falsos positivos por imagen",
    "Sensitivity (IoU $\\geq$ 0.1)": "Sensibilidad (IoU $\\geq$ 0.1)",
    "missed (Dice 0)": "no detectada (Dice 0)",
    "found only by proposed": "hallada solo por el propuesto",
    "found by both, median gain": "hallada por ambos, diferencia mediana",
    "annotation": "anotación",
    "detected box": "caja detectada",
    "predicted mask": "máscara predicha",
    "Proposed framework": "Sistema propuesto",
    "Baseline": "Cascada de\nreferencia",
    "Proposed": "Sistema\npropuesto",
    " (film)": " (película)",
    " (digital)": " (digital)",
    " masses)": " masas)",
    " masses": " masas",
}
ORDEN = sorted(FRASES, key=len, reverse=True)
LOG = os.environ.get("TEXTOS_LOG")


def _numeros(s: str) -> str:
    s = re.sub(r"SAM 2\.1", "SAM 2§1", s)
    # miles: 1,536 -> 1536 (cuatro digitos); 12,345 -> 12 345 con espacio fino
    s = re.sub(r"(?<![\d.,])(\d),(\d{3})(?![\d,])", r"\1\2", s)
    s = re.sub(r"(?<![\d.,])(\d{2,3}),(\d{3})(?![\d,])", "\\1\u2009\\2", s)
    # intervalos [a, b] con dos numeros -> [a; b]
    s = re.sub(r"\[([+\-−]?\d[\d.]*), ([+\-−]?\d[\d.]*)\]", r"[\1; \2]", s)
    # signo menos tipografico delante de un numero (no en rangos como 1-4 ni en mAP50-95)
    s = re.sub(r"(?<![\w])-(?=\d)", "\u2212", s)
    # coma decimal (fuera de los numeros de paso protegidos con §)
    s = re.sub(r"(?<![\w§.])(\d+)\.(\d+)", r"\1,\2", s)
    return s.replace("§", ".")


def traducir(s: str) -> str:
    if not s or not any(c.isalnum() for c in s):
        return s
    t = s
    if t in FRASES:
        t = FRASES[t]
    else:
        for en in ORDEN:
            if en in t:
                t = t.replace(en, FRASES[en])
    t = _numeros(t)
    if LOG:
        with open(LOG, "a") as f:
            f.write(repr(s) + "\t->\t" + repr(t) + "\n")
    return t


_original = Text.set_text


def _set_text(self, s):
    return _original(self, traducir(s) if isinstance(s, str) else s)


Text.set_text = _set_text

if __name__ == "__main__":
    guion = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(guion)))
    runpy.run_path(guion, run_name="__main__")
