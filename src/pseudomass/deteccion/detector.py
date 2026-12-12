"""Detector de masas sobre la mamografia completa de VinDr-Mammo.

Es el primer experimento de OE2 en el escenario realista: el modelo recibe la
mamografia entera, sin que nadie le diga donde esta la masa, y tiene que
encontrarla entre imagenes que en su mayoria no tienen ninguna. Es lo que
exp002 evito deliberadamente al trabajar con ventanas centradas en la masa.

Decisiones que conviene conocer antes de leer los numeros:

*   **Metrica.** Un detector de masas se juzga con FROC: sensibilidad (fraccion
    de masas encontradas) frente a falsos positivos por imagen. Se informa en
    puntos fijos de FP/imagen. Hay dos criterios de acierto y se publican los
    dos: *centro dentro de la caja anotada*, el habitual en FROC de mamografia,
    e *IoU >= 0,5*, el estricto de deteccion de objetos. Varias detecciones
    sobre la misma masa cuentan un solo acierto y no suman falsos positivos.

*   **Negativas.** La prueba oficial se evalua entera (4.000 imagenes, 237 masas)
    porque el numero de FP/imagen solo significa algo sobre la poblacion real,
    que es abrumadoramente negativa. El entrenamiento usa todas las imagenes con
    masa y un conjunto fijo de imagenes sin masa elegidas al azar.

*   **Particion.** La prueba es la oficial de VinDr-Mammo. La validacion sale del
    entrenamiento **agrupando por estudio**: las cuatro vistas de un examen no
    quedan a ambos lados. VinDr no publica identificador de paciente, asi que un
    mismo paciente con dos estudios podria caer en lados distintos; es una
    limitacion de la base y esta declarada.

*   **Seleccion de modelo.** Se guarda la epoca con mejor sensibilidad media
    en validacion y es esa la que se mide en prueba.

*   **Cabeza de clases.** Una sola clase (masa). Calcificaciones, asimetrias y
    distorsiones de VinDr se tratan como fondo: el experimento mide masas.
"""

from __future__ import annotations

import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FP_POINTS = (0.25, 0.5, 1.0, 2.0, 4.0)


# --- indice y cache -------------------------------------------------------
def _parse_boxes(frame) -> dict[str, list]:
    """Cajas de masa por imagen, en coordenadas de la imagen original."""
    mass = frame[frame.finding_categories.str.contains("Mass")]
    out: dict[str, list] = {}
    for r in mass.itertuples():
        out.setdefault(r.image_id, []).append(
            {"box": [float(r.xmin), float(r.ymin), float(r.xmax), float(r.ymax)],
             "birads": str(r.finding_birads)}
        )
    return out


def build_index(root: Path, config: dict):
    """Una fila por imagen: rol (train/val/test), cajas de masa y metadatos."""
    import pandas as pd
    from sklearn.model_selection import GroupShuffleSplit

    seed = int(config["seed"])
    data = config["data"]
    breast = pd.read_csv(root / "breast-level_annotations.csv")
    findings = pd.read_csv(root / "finding_annotations.csv")
    masses = _parse_boxes(findings)

    meta = breast.rename(columns={"split": "official_split"}).copy()
    meta["n_masses"] = meta.image_id.map(lambda i: len(masses.get(i, [])))
    meta["masses"] = meta.image_id.map(lambda i: json.dumps(masses.get(i, [])))
    meta["is_positive"] = meta.n_masses > 0

    test = meta[meta.official_split == "test"].assign(role="test")
    train = meta[meta.official_split == "training"]
    rng = np.random.default_rng(seed)
    negatives = train[~train.is_positive]
    pick = rng.choice(len(negatives), size=min(int(data["train_negatives"]), len(negatives)), replace=False)
    pool = pd.concat([train[train.is_positive], negatives.iloc[np.sort(pick)]]).reset_index(drop=True)

    splitter = GroupShuffleSplit(n_splits=1, test_size=float(data["val_fraction"]), random_state=seed)
    _, val_idx = next(splitter.split(pool, groups=pool.study_id))
    pool["role"] = "train"
    pool.loc[val_idx, "role"] = "val"
    leaked = set(pool[pool.role == "train"].study_id) & set(pool[pool.role == "val"].study_id)
    if leaked:
        raise RuntimeError(f"{len(leaked)} estudios aparecen en entrenamiento y validacion.")
    return pd.concat([pool, test], ignore_index=True)


def _decode(job):
    """Lee un DICOM, lo normaliza como los parches de CBIS-DDSM y lo reduce."""
    import cv2
    import pydicom
    from pydicom.pixels import apply_voi_lut

    from pseudomass.datos.patches import _normalise

    path, out, long_side = job
    try:
        dataset = pydicom.dcmread(path)
        image = apply_voi_lut(dataset.pixel_array, dataset).astype(np.float32)
        if dataset.PhotometricInterpretation == "MONOCHROME1":
            image = image.max() - image  # en MONOCHROME1 el tejido denso viene oscuro
        height, width = image.shape
        scale = long_side / max(height, width)
        size = (int(round(width * scale)), int(round(height * scale)))
        small = cv2.resize(_normalise(image), size, interpolation=cv2.INTER_AREA)
        np.save(out, (small * 65535.0).astype(np.uint16))
        return {"image_id": Path(out).stem, "scale": scale, "cache_h": size[1], "cache_w": size[0],
                "monochrome1": dataset.PhotometricInterpretation == "MONOCHROME1", "problem": ""}
    except Exception as exc:  # noqa: BLE001 - se reporta en el indice
        return {"image_id": Path(out).stem, "problem": f"{type(exc).__name__}: {exc}"}


def prepare(config_path, workers: int = 24):
    """Decodifica y reduce las imagenes que usa el experimento. Reutilizable: salta las ya hechas."""
    import pandas as pd

    from pseudomass.config import Paths, load_yaml

    config = load_yaml(config_path)
    paths = Paths.load()
    root = paths.dataset("vindr_mammo")
    cache = paths.datasets[config["images"]["cache"]]
    cache.mkdir(parents=True, exist_ok=True)
    long_side = int(config["images"]["long_side"])

    index = build_index(root, config)
    jobs = [(str(root / "images" / r.study_id / f"{r.image_id}.dicom"), str(cache / f"{r.image_id}.npy"),
             long_side) for r in index.itertuples()]
    todo = [j for j in jobs if not Path(j[1]).exists()]
    print(f"{len(index)} imagenes en el indice, {len(todo)} por decodificar "
          f"({(index.role.value_counts().to_dict())})", flush=True)

    started, done = time.time(), []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(_decode, todo, chunksize=4), start=1):
            done.append(result)
            if i % 500 == 0:
                print(f"  {i}/{len(todo)}  {time.time() - started:.0f}s", flush=True)
    info = pd.DataFrame(done)
    if len(info) and (info.problem != "").any():
        bad = info[info.problem != ""]
        print(f"  {len(bad)} imagenes con problema, p. ej.: {bad.problem.iloc[0]}", flush=True)

    # Metadatos de escala: se recalculan desde los ficheros para que la reanudacion no pierda nada.
    rows = []
    for r in index.itertuples():
        path = cache / f"{r.image_id}.npy"
        if not path.exists():
            rows.append({"image_id": r.image_id, "cache_h": 0, "cache_w": 0, "scale": 0.0})
            continue
        h, w = np.load(path, mmap_mode="r").shape
        rows.append({"image_id": r.image_id, "cache_h": h, "cache_w": w, "scale": long_side / max(r.height, r.width)})
    index = index.merge(pd.DataFrame(rows), on="image_id")
    index = index[index.cache_h > 0].reset_index(drop=True)
    index.to_csv(cache / "index.csv", index=False)
    print(f"indice escrito: {cache / 'index.csv'}  ({len(index)} imagenes, "
          f"{index.is_positive.sum()} con masa)", flush=True)
    return index


# --- datos ----------------------------------------------------------------
class DetectionDataset:
    """Mamografias reducidas en disco. En entrenamiento voltea y varia la exposicion."""

    def __init__(self, cache: Path, rows, train: bool, seed: int = 0, scale_jitter: float = 0.0,
                 transforms: dict | None = None, cutout: float = 0.0):
        self.cache, self.rows, self.train = Path(cache), list(rows), train
        self.seed, self.scale_jitter = seed, scale_jitter
        # Transformacion de dominio por fila (columna `domain_transform`), p. ej. VinDr -> pelicula.
        self.transforms, self.cutout = transforms or {}, cutout

    def __len__(self) -> int:
        return len(self.rows)

    def boxes(self, i: int) -> np.ndarray:
        row = self.rows[i]
        found = json.loads(row["masses"])
        if not found:
            return np.zeros((0, 4), np.float32)
        boxes = np.array([m["box"] for m in found], np.float32) * float(row["scale"])
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, row["cache_w"])
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, row["cache_h"])
        # Una caja degenerada tras reducir la imagen se ensancha en vez de descartarse:
        # asi el numero de cajas coincide siempre con el de masas anotadas.
        boxes[:, 2] = np.maximum(boxes[:, 2], boxes[:, 0] + 2)
        boxes[:, 3] = np.maximum(boxes[:, 3], boxes[:, 1] + 2)
        return boxes

    def __getitem__(self, i: int):
        import torch

        row = self.rows[i]
        cache = row.get("cache_dir") if isinstance(row.get("cache_dir"), str) and row.get("cache_dir") else self.cache
        image = np.load(Path(cache) / f"{row['image_id']}.npy").astype(np.float32) / 65535.0
        boxes = self.boxes(i)
        kind = row.get("domain_transform") or ""
        if kind and kind != "none" and kind in self.transforms:
            image = self.transforms[kind](image, np.random.default_rng([self.seed, i, int(time.time_ns() % 2**31)]))
        if self.train:
            rng = np.random.default_rng([self.seed, i, int(time.time_ns() % 2**31)])
            if self.cutout and rng.random() < 0.5:
                # Cutout de bloques de 2x2 px (Garrucho et al. 2022: ~10 % de pixeles, parches de 1-2 px).
                h, w = image.shape
                keep = rng.random(((h + 1) // 2, (w + 1) // 2)) >= self.cutout
                image = image * np.kron(keep, np.ones((2, 2), bool))[:h, :w]
            if rng.random() < 0.5:
                image = image[:, ::-1]
                width = image.shape[1]
                boxes = boxes.copy()
                boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
            # Gamma y ganancia: imitan diferencias de exposicion y de equipo.
            image = np.clip(image ** rng.uniform(0.8, 1.25) * rng.uniform(0.9, 1.1), 0, 1)
            if self.scale_jitter:
                # Reduce la imagen al azar (nunca la agranda: el modelo ya trabaja al lado maximo).
                import cv2

                f = rng.uniform(1 - self.scale_jitter, 1.0)
                h, w = image.shape
                image = cv2.resize(np.ascontiguousarray(image), (max(32, int(w * f)), max(32, int(h * f))),
                                   interpolation=cv2.INTER_AREA)
                boxes = boxes * f
        tensor = torch.from_numpy(np.ascontiguousarray(image))[None].expand(3, -1, -1)
        target = {"boxes": torch.from_numpy(np.ascontiguousarray(boxes)).reshape(-1, 4),
                  "labels": torch.ones(len(boxes), dtype=torch.int64)}
        return tensor, target


def _collate(batch):
    return tuple(zip(*batch))


# --- modelo ---------------------------------------------------------------
def build_detector(spec: dict, long_side: int):
    from torchvision.models.detection import (FasterRCNN_ResNet50_FPN_V2_Weights, FasterRCNN_ResNet50_FPN_Weights,
                                              fasterrcnn_resnet50_fpn, fasterrcnn_resnet50_fpn_v2)
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    arch = spec.get("arch", "fasterrcnn_resnet50_fpn")
    if arch.startswith("fasterrcnn_efficientnet"):
        return _efficientnet_faster_rcnn(spec, long_side)
    coco = spec.get("weights", "coco") == "coco"
    if arch == "fasterrcnn_resnet50_fpn":
        builder, weights = fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights.COCO_V1
    elif arch == "fasterrcnn_resnet50_fpn_v2":
        builder, weights = fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    else:
        raise ValueError(f"Arquitectura de deteccion no soportada: {arch}")
    extra = {"trainable_backbone_layers": int(spec["trainable_layers"])} if "trainable_layers" in spec else {}
    model = builder(
        weights=weights if coco else None, weights_backbone=None, min_size=long_side, max_size=long_side,
        box_score_thresh=0.001, box_detections_per_img=100, **extra,
    )
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    return model


def _efficientnet_faster_rcnn(spec: dict, long_side: int):
    """Faster R-CNN con codificador EfficientNet (smp) y FPN nuevo.

    `weights`: "mammo_clip_b5" / "mammo_clip_b2" (codificador de Mammo-CLIP,
    preentrenado con mamografias e informes de UPMC) o "imagenet". Mismo detector
    con los dos origenes de pesos: aisla el efecto del preentrenamiento de dominio.
    Las cabezas (RPN, FPN, ROI) se entrenan desde cero en ambos casos.
    """
    from collections import OrderedDict

    import segmentation_models_pytorch as smp
    import torch.nn as nn
    from torchvision.models.detection import FasterRCNN
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    from torchvision.ops import FeaturePyramidNetwork, MultiScaleRoIAlign
    from torchvision.ops.feature_pyramid_network import LastLevelMaxPool

    variant = spec["arch"].rsplit("_", 1)[-1]  # b5, b2...
    weights = spec.get("weights", "imagenet")
    encoder = smp.create_model("Unet", encoder_name=f"efficientnet-{variant}", encoder_weights=None if weights.startswith("mammo_clip") else "imagenet",
                               in_channels=3, classes=1).encoder
    if weights.startswith("mammo_clip"):
        from pseudomass.caracteristicas.deep import MAMMO_CLIP_MEAN, MAMMO_CLIP_STD, mammo_clip_state_dict

        encoder.load_state_dict(mammo_clip_state_dict(weights.split("_")[-1]), strict=False)
        mean, std = [MAMMO_CLIP_MEAN] * 3, [MAMMO_CLIP_STD] * 3
    else:
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    frozen = int(spec.get("freeze_stages", 0))
    if frozen:
        # Ajuste parcial (idea de Trujillo, 2026): se congelan el tallo y las primeras etapas del
        # codificador preentrenado y solo se ajustan las ultimas, para no sobreajustar con ~1.000 imagenes.
        for name, param in encoder.named_parameters():
            if name.startswith(("_conv_stem", "_bn0")):
                param.requires_grad_(False)
            elif name.startswith("_blocks."):
                # Limites de las 7 etapas de EfficientNet (repeticiones de B5: 3, 5, 5, 7, 7, 9, 3).
                ends = np.cumsum([3, 5, 5, 7, 7, 9, 3]) if len(encoder._blocks) == 39 else \
                    np.linspace(0, len(encoder._blocks), 8)[1:].round().astype(int)
                if int(name.split(".")[1]) < ends[frozen - 1]:
                    param.requires_grad_(False)
    channels = list(encoder.out_channels[3:6])  # estrides 8, 16, 32

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = encoder
            self.fpn = FeaturePyramidNetwork(channels, 256, extra_blocks=LastLevelMaxPool())
            self.out_channels = 256

        def forward(self, x):
            feats = self.body(x)[3:6]
            return self.fpn(OrderedDict((str(i), f) for i, f in enumerate(feats)))

    anchors = AnchorGenerator(sizes=((32,), (64,), (128,), (256,)), aspect_ratios=((0.5, 1.0, 2.0),) * 4)
    pooler = MultiScaleRoIAlign(featmap_names=["0", "1", "2"], output_size=7, sampling_ratio=2)
    return FasterRCNN(Backbone(), num_classes=2, rpn_anchor_generator=anchors, box_roi_pool=pooler,
                      min_size=long_side, max_size=long_side, image_mean=mean, image_std=std,
                      box_score_thresh=0.001, box_detections_per_img=100)


def predict(model, dataset: DetectionDataset, device, batch_size: int = 4, workers: int = 8):
    """Cajas y puntuaciones de cada imagen, en el orden del dataset (coordenadas de la cache)."""
    import torch

    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                         num_workers=workers, collate_fn=_collate)
    out = []
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for images, _ in loader:
            for result in model([im.to(device) for im in images]):
                out.append({"boxes": result["boxes"].float().cpu().numpy(),
                            "scores": result["scores"].float().cpu().numpy()})
    return out


# --- metricas -------------------------------------------------------------
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU de cada caja de `a` (N,4) con cada una de `b` (M,4), formato x0,y0,x1,y1."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def hit_matrix(pred: np.ndarray, gt: np.ndarray, criterion: str) -> np.ndarray:
    """(N,M) booleano: la deteccion i acierta la masa j segun el criterio."""
    if len(pred) == 0 or len(gt) == 0:
        return np.zeros((len(pred), len(gt)), bool)
    if criterion == "center":
        cx = (pred[:, 0] + pred[:, 2]) / 2
        cy = (pred[:, 1] + pred[:, 3]) / 2
        return ((cx[:, None] >= gt[None, :, 0]) & (cx[:, None] <= gt[None, :, 2])
                & (cy[:, None] >= gt[None, :, 1]) & (cy[:, None] <= gt[None, :, 3]))
    if criterion == "iou50":
        return box_iou(pred, gt) >= 0.5
    if criterion == "iou10":  # convencion de Garrucho et al. 2022 (10.1016/j.artmed.2022.102386): IoU de cajas >= 0,1
        return box_iou(pred, gt) >= 0.1
    raise ValueError(f"Criterio de acierto desconocido: {criterion}")


def froc_inputs(preds: list[dict], gts: list[np.ndarray], criterion: str):
    """Por masa, la mayor puntuacion que la acierta; por imagen, las puntuaciones de sus FP.

    Una masa que ninguna deteccion acierta lleva -inf, no un numero finito: si el
    umbral llega a -inf (hay menos FP que los permitidos) debe seguir sin contar.
    """
    gt_best, fp_scores = [], []
    for p, g in zip(preds, gts):
        hits = hit_matrix(p["boxes"], g, criterion)
        for j in range(len(g)):
            gt_best.append(float(p["scores"][hits[:, j]].max()) if hits[:, j].any() else -np.inf)
        fp_scores.append(p["scores"][~hits.any(axis=1)] if len(g) else p["scores"])
    return np.array(gt_best), fp_scores


def sensitivity_at(gt_best: np.ndarray, fp_all: np.ndarray, n_images: int, fp_per_image: float) -> float:
    """Mayor sensibilidad alcanzable sin pasar de `fp_per_image` FP por imagen."""
    if len(gt_best) == 0:
        return float("nan")
    allowed = int(np.floor(fp_per_image * n_images))
    ordered = np.sort(fp_all)[::-1]
    # Umbral: la puntuacion del FP numero (allowed+1); se acepta todo lo estrictamente por encima.
    threshold = ordered[allowed] if allowed < len(ordered) else -np.inf
    return float(np.mean(gt_best > threshold))


def froc_table(preds, gts, criterion: str, points=FP_POINTS) -> dict[float, float]:
    gt_best, fp_scores = froc_inputs(preds, gts, criterion)
    fp_all = np.concatenate(fp_scores) if fp_scores else np.array([])
    return {f: sensitivity_at(gt_best, fp_all, len(preds), f) for f in points}


def froc_ponderado(gt_best: np.ndarray, fp_scores: np.ndarray, w_masa: np.ndarray, w_fp: np.ndarray, n_images: float,
                   puntos=(), max_fp: float = 1.0) -> dict:
    """Sensibilidad en `puntos` (FP/img) y AUC de la FROC en FP/img in [0, max_fp] (dividida por `max_fp`), con pesos enteros.

    Los pesos son multiplicidades (remuestreo de pacientes: cada masa / FP pesa lo que su paciente), `n_images` = suma de
    pesos de las imagenes. Con pesos 1 coincide con `sensitivity_at`. La sensibilidad es una escalera en FP/img: vale
    `S_k` en [k/N, (k+1)/N) con `S_k` = fraccion de masas con `gt_best` > la puntuacion del FP numero k (-inf si no hay tantos),
    asi que la integral es exacta: sum_k S_k * ancho_k / max_fp.
    """
    o = np.argsort(-fp_scores, kind="stable")
    fs = np.append(fp_scores[o], -np.inf)
    cw = np.cumsum(w_fp[o])
    om = np.argsort(-gt_best, kind="stable")
    neg_gs = -gt_best[om]
    cm = np.concatenate([[0.0], np.cumsum(w_masa[om])])
    total = cm[-1]

    def sens(permitidos: np.ndarray) -> np.ndarray:
        umbral = fs[np.searchsorted(cw, permitidos, side="right")]
        return cm[np.searchsorted(neg_gs, -umbral, side="left")] / total if total > 0 else np.full(len(permitidos), np.nan)

    out = {"sens": {f: float(sens(np.array([np.floor(f * n_images)]))[0]) for f in puntos}}
    k = np.arange(int(np.ceil(max_fp * n_images - 1e-9)))
    ancho = np.minimum((k + 1) / n_images, max_fp) - k / n_images
    out["auc"] = float((sens(k) * ancho).sum() / max_fp)
    return out


def froc_auc(preds, gts, criterion: str, max_fp: float = 1.0) -> float:
    """AUC de la FROC (sensibilidad frente a FP/img) en [0, max_fp], normalizada por `max_fp` (0 a 1)."""
    gt_best, fp_scores = froc_inputs(preds, gts, criterion)
    fp = np.concatenate(fp_scores) if fp_scores else np.array([])
    return froc_ponderado(gt_best, fp, np.ones(len(gt_best)), np.ones(len(fp)), len(preds), max_fp=max_fp)["auc"]


def froc_bootstrap(preds, gts, criterion: str, points=FP_POINTS, resamples: int = 200, seed: int = 0):
    """Intervalo del 95 % por bootstrap sobre imagenes."""
    gt_best, fp_scores = froc_inputs(preds, gts, criterion)
    counts = np.array([len(g) for g in gts])
    offsets = np.concatenate([[0], np.cumsum(counts)])
    rng = np.random.default_rng(seed)
    draws = {f: [] for f in points}
    for _ in range(resamples):
        pick = rng.integers(0, len(preds), len(preds))
        best = np.concatenate([gt_best[offsets[i] : offsets[i + 1]] for i in pick])
        fps = np.concatenate([fp_scores[i] for i in pick])
        for f in points:
            draws[f].append(sensitivity_at(best, fps, len(pick), f))
    return {f: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for f, v in draws.items()}


def average_precision(preds, gts, iou: float = 0.5) -> float:
    """AP estilo VOC (todos los puntos) con emparejamiento voraz por puntuacion."""
    records, total = [], sum(len(g) for g in gts)
    for p, g in zip(preds, gts):
        order = np.argsort(-p["scores"])
        overlaps = box_iou(p["boxes"][order], g) if len(g) else np.zeros((len(order), 0))
        taken = np.zeros(len(g), bool)
        for rank, k in enumerate(order):
            tp = False
            if overlaps.shape[1]:
                j = int(overlaps[rank].argmax())
                if overlaps[rank, j] >= iou and not taken[j]:
                    taken[j], tp = True, True
            records.append((float(p["scores"][k]), tp))
    if total == 0 or not records:
        return float("nan")
    records.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in records])
    fp = np.cumsum([not r[1] for r in records])
    recall, precision = tp / total, tp / np.maximum(tp + fp, 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    steps = np.concatenate([[0], recall])
    return float(np.sum((steps[1:] - steps[:-1]) * precision))


def mean_sensitivity(preds, gts, criterion: str = "center") -> float:
    return float(np.mean(list(froc_table(preds, gts, criterion).values())))


# --- una corrida ----------------------------------------------------------
def _rows(index, role: str):
    return index[index.role == role].to_dict("records")


def _gts(dataset: DetectionDataset):
    return [dataset.boxes(i) for i in range(len(dataset))]


def train(config_path, device: str = "cuda", smoke: bool = False, status=None, label: str = "exp003", sin_prueba: bool = False):
    """Entrena el detector, elige la epoca en validacion y lo mide en prueba (salvo `skip_test` en el YAML o `sin_prueba`)."""
    import pandas as pd
    import torch

    from pseudomass.config import Paths, load_yaml
    from pseudomass.utils.gpu import report_status

    config = load_yaml(config_path)
    paths = Paths.load()
    cache = paths.datasets[config["images"]["cache"]]
    seed = int(config["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    index = pd.read_csv(cache / "index.csv", keep_default_na=False)
    index["masses"] = index["masses"].astype(str)
    out_dir = paths.outputs / "experiments" / config["name"] / ("_smoke" if smoke else "faster_rcnn_r50_fpn")
    out_dir.mkdir(parents=True, exist_ok=True)

    training = dict(config["training"])
    if smoke:
        # Mitad con masa y mitad sin ella, para que la prueba de humo ejercite todo el flujo.
        sample = {"train": 120, "val": 16, "test": 40}
        picks = []
        for role, n in sample.items():
            part = index[index.role == role]
            for positive in (True, False):
                group = part[part.is_positive == positive]
                picks.append(group.sample(min(n // 2, len(group)), random_state=seed))
        index = pd.concat(picks)
        training["epochs"] = 1
    fraction = float(training.get("train_fraction", 1.0))
    if fraction < 1.0 and not smoke:
        # Curva de aprendizaje: se queda con una fraccion de los PACIENTES de entrenamiento.
        studies = np.sort(index[index.role == "train"].study_id.unique())
        keep = np.random.default_rng(seed).choice(studies, size=max(1, int(round(fraction * len(studies)))), replace=False)
        index = index[(index.role != "train") | index.study_id.isin(keep)]
    index["domain_transform"] = config["images"].get("transform", "none")
    index["source"] = "primary"
    extra_ratio = {}
    for k, extra in enumerate(config["images"].get("extra_train", [])):
        # Datos de entrenamiento de otra base (otra cache): se suman al entrenamiento; validacion y prueba no cambian.
        extra_cache = paths.datasets[extra["cache"]]
        more = pd.read_csv(extra_cache / "index.csv", keep_default_na=False)
        more = more[more.role.isin(extra.get("roles", ["train", "val"]))].copy()
        more["role"] = "train"
        more["cache_dir"] = str(extra_cache)
        more["masses"] = more["masses"].astype(str)
        more["domain_transform"] = extra.get("transform", "none")
        more["source"] = f"extra{k}"
        if extra.get("ratio") is not None:
            # Muestreo equilibrado: en cada epoca entran `ratio` imagenes de esta base por cada imagen propia.
            extra_ratio[f"extra{k}"] = float(extra["ratio"])
        index = pd.concat([index, more], ignore_index=True)
    transforms = {}
    kinds = set(index.domain_transform) - {"none", ""}
    if kinds:
        from pseudomass.deteccion import domain

        state = domain.load_state(paths.outputs / "experiments" / config["images"].get(
            "domain_state", "exp016_dominio/domain_reference.json"))
        cbis_cache = paths.datasets["cbis_detection_1536"]
        cbis_train = pd.read_csv(cbis_cache / "index.csv", keep_default_na=False).query("role == 'train'").image_id
        transforms = {k: domain.DomainTransform(k, state, cbis_cache, cbis_train) for k in kinds}
    long_side = int(config["images"]["long_side"])
    jitter = float(training.get("scale_jitter", 0.0))
    cutout = float(training.get("cutout", 0.0))
    parts = {name: DetectionDataset(cache, _rows(index, name), train=(name == "train"), seed=seed,
                                    scale_jitter=jitter if name == "train" else 0.0, transforms=transforms,
                                    cutout=cutout if name == "train" else 0.0)
             for name in ("train", "val", "test")}
    sizes = {name: len(d) for name, d in parts.items()}
    print(f"[{label}] imagenes: {sizes}; masas: "
          f"{ {n: int(sum(len(d.boxes(i)) for i in range(len(d)))) for n, d in parts.items()} }", flush=True)

    workers = int(training.get("workers", 8))
    sampler = None
    if extra_ratio:
        sources = np.array([r["source"] for r in parts["train"].rows])
        n_primary = int((sources == "primary").sum())
        weights = np.zeros(len(sources))
        weights[sources == "primary"] = 1.0
        epoch_size = n_primary
        for src, ratio in extra_ratio.items():
            n_src = max(1, int((sources == src).sum()))
            weights[sources == src] = ratio * n_primary / n_src
            epoch_size += int(round(ratio * n_primary))
        # Las propias se ven ~una vez por epoca; las de la otra base, `ratio` veces mas en total.
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(weights), num_samples=epoch_size,
                                                         replacement=True, generator=torch.Generator().manual_seed(seed))
        print(f"[{label}] muestreo equilibrado: {epoch_size} imagenes por epoca ({extra_ratio})", flush=True)
    loader = torch.utils.data.DataLoader(
        parts["train"], batch_size=int(training["batch_size"]), shuffle=sampler is None, sampler=sampler,
        drop_last=True, num_workers=workers, collate_fn=_collate, persistent_workers=workers > 0,
    )
    model = build_detector(config["model"], long_side).to(device)
    if config["model"].get("init_from"):
        # Transferencia secuencial: se parte de un detector ya entrenado en otra base (p. ej. VinDr).
        init = paths.outputs / "experiments" / config["model"]["init_from"] / "faster_rcnn_r50_fpn" / "best.pt"
        model.load_state_dict(torch.load(init, map_location=device))
        print(f"[{label}] pesos iniciales de {init}", flush=True)
    ema = None
    if float(training.get("ema", 0.0)) > 0:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(float(training["ema"])), use_buffers=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.SGD(params, lr=float(training["lr"]), momentum=0.9, weight_decay=1e-4)
    accumulate = int(training.get("accumulate", 1))
    epochs = int(training["epochs"])
    total_steps = max(1, epochs * len(loader) // accumulate)
    warmup = min(int(training.get("warmup_steps", 200)), total_steps // 4)

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + np.cos(np.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_scale)

    history, best, start_epoch, elapsed_before = [], -1.0, 1, 0.0
    last = out_dir / "last.pt"
    if last.exists() and not smoke:
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        scheduler.load_state_dict(state["scheduler"])
        if ema is not None and state.get("ema") is not None:
            ema.load_state_dict(state["ema"])
        history, best = state["history"], state["best"]
        start_epoch, elapsed_before = state["epoch"] + 1, state["elapsed"]
        print(f"[{label}] reanudando desde la epoca {start_epoch}", flush=True)

    val_gts = _gts(parts["val"])
    started = time.time()
    non_finite = 0
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        epoch_start, losses, step_in_acc = time.time(), [], 0
        torch.cuda.reset_peak_memory_stats()
        for images, targets in loader:
            images = [im.to(device, non_blocking=True) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                non_finite += 1
                optimiser.zero_grad(set_to_none=True)
                if non_finite > 20:
                    raise RuntimeError("Perdida no finita en mas de 20 lotes: el entrenamiento diverge.")
                continue
            (loss / accumulate).backward()
            step_in_acc += 1
            if step_in_acc == accumulate:
                torch.nn.utils.clip_grad_norm_(params, 10.0)
                optimiser.step()
                scheduler.step()
                optimiser.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update_parameters(model)
                step_in_acc = 0
            losses.append(loss.item())
        judged = ema.module if ema is not None else model
        val_preds = predict(judged, parts["val"], device, workers=workers)
        val_sens = mean_sensitivity(val_preds, val_gts, "center")
        val_ap = average_precision(val_preds, val_gts, 0.5)
        peak = torch.cuda.max_memory_allocated() / 2**20
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_mean_sens_center": val_sens,
               "val_ap50": val_ap, "epoch_seconds": round(time.time() - epoch_start, 1),
               "peak_gpu_mib": round(peak), "lr": optimiser.param_groups[0]["lr"]}
        history.append(row)
        if val_sens > best:
            best = val_sens
            torch.save(judged.state_dict(), out_dir / "best.pt")
        elapsed = elapsed_before + time.time() - started
        if not smoke and not training.get("no_resume_state"):
            torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                        "scheduler": scheduler.state_dict(), "history": history, "best": best,
                        "ema": ema.state_dict() if ema is not None else None,
                        "epoch": epoch, "elapsed": elapsed}, last)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        per_epoch = np.mean([h["epoch_seconds"] for h in history[-3:]])
        print(f"[{label}] epoca {epoch:3d}/{epochs}  perdida {row['train_loss']:.3f}  "
              f"sens val {val_sens:.3f}  AP50 val {val_ap:.3f}  (mejor {best:.3f})  "
              f"{row['epoch_seconds']:.0f}s  pico {peak:.0f} MiB", flush=True)
        report_status(status, label, "entrenando", epoch=epoch, epochs=epochs,
                      best_val_mean_sens=round(best, 4), epoch_seconds=row["epoch_seconds"],
                      eta_min=round(per_epoch * (epochs - epoch) / 60, 1), peak_gpu_mib=round(peak))
    train_minutes = (elapsed_before + time.time() - started) / 60

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    if sin_prueba or training.get("skip_test"):
        # Corridas de busqueda: se eligen solo con validacion; la prueba se mide despues, una vez.
        summary = {"test": "no medida (corrida de busqueda)"}
    else:
        summary = evaluate_test(model, parts["test"], config, device, out_dir, workers)
    summary |= {"name": "faster_rcnn_r50_fpn", "train_minutes": round(train_minutes, 1),
                "best_val_mean_sens_center": round(float(best), 4),
                "best_epoch": int(max(history, key=lambda h: h["val_mean_sens_center"])["epoch"]),
                "parameters_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                "sizes": sizes, "smoke": smoke, "peak_gpu_mib": max(h["peak_gpu_mib"] for h in history)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_status(status, label, "terminado" if not smoke else "humo_ok", summary={
        k: summary[k] for k in ("mean_sens_center", "mean_sens_iou50", "ap50", "train_minutes") if k in summary})
    return summary


def evaluate_test(model, dataset: DetectionDataset, config: dict, device, out_dir: Path, workers: int = 8):
    """FROC, AP y desglose en la prueba oficial. Escribe predicciones y tablas."""
    import pandas as pd

    evaluation = config.get("evaluation", {})
    points = tuple(evaluation.get("fp_per_image", FP_POINTS))
    resamples = int(evaluation.get("bootstrap", 200))
    started = time.time()
    preds = predict(model, dataset, device, workers=workers)
    seconds = time.time() - started
    gts = _gts(dataset)

    rows = [{"image_id": dataset.rows[i]["image_id"], "x0": b[0], "y0": b[1], "x1": b[2], "y1": b[3], "score": s}
            for i, p in enumerate(preds) for b, s in zip(p["boxes"], p["scores"]) if s >= 0.01]
    pd.DataFrame(rows).to_csv(out_dir / "test_predictions.csv", index=False)

    summary: dict = {"test_images": len(dataset), "test_masses": int(sum(len(g) for g in gts)),
                     "inference_images_per_second": round(len(dataset) / seconds, 2)}
    froc_rows = []
    for criterion in ("center", "iou50"):
        table = froc_table(preds, gts, criterion, points)
        ci = froc_bootstrap(preds, gts, criterion, points, resamples, seed=int(config["seed"]))
        summary[f"froc_{criterion}"] = {str(f): round(v, 4) for f, v in table.items()}
        summary[f"mean_sens_{criterion}"] = round(float(np.mean(list(table.values()))), 4)
        for f in points:
            froc_rows.append({"criterion": criterion, "fp_per_image": f, "sensitivity": round(table[f], 4),
                              "ci95_low": round(ci[f][0], 4), "ci95_high": round(ci[f][1], 4)})
    summary["ap50"] = round(average_precision(preds, gts, 0.5), 4)
    pd.DataFrame(froc_rows).to_csv(out_dir / "test_froc.csv", index=False)

    # Por masa: se acierta al punto de operacion de 1 FP por imagen?
    best, fp_scores = froc_inputs(preds, gts, "center")
    fp_all = np.concatenate(fp_scores)
    threshold = np.sort(fp_all)[::-1][int(np.floor(1.0 * len(preds)))] if len(fp_all) > len(preds) else -np.inf
    per_lesion, k = [], 0
    for i, row in enumerate(dataset.rows):
        found = json.loads(row["masses"])
        for m in found:
            per_lesion.append({"image_id": row["image_id"], "birads": m["birads"],
                               "density": row["breast_density"], "view": row["view_position"],
                               "laterality": row["laterality"], "best_score": best[k],
                               "detected_at_1fp": bool(best[k] > threshold)})
            k += 1
    lesions = pd.DataFrame(per_lesion, columns=["image_id", "birads", "density", "view", "laterality",
                                                "best_score", "detected_at_1fp"])
    lesions.to_csv(out_dir / "test_per_lesion.csv", index=False)
    breakdown = []
    for column in ("birads", "density", "view", "laterality"):
        for value, group in lesions.groupby(column):
            breakdown.append({"factor": column, "value": value, "n": len(group),
                              "sens_at_1fp": round(float(group.detected_at_1fp.mean()), 3)})
    pd.DataFrame(breakdown).to_csv(out_dir / "test_breakdown.csv", index=False)
    _froc_figure(froc_rows, preds, gts, out_dir / "froc.png")
    return summary


def _froc_figure(froc_rows, preds, gts, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for criterion, colour in (("center", "tab:blue"), ("iou50", "tab:red")):
        gt_best, fp_scores = froc_inputs(preds, gts, criterion)
        fp_all = np.concatenate(fp_scores)
        xs = np.linspace(0.05, 4, 80)
        ax.plot(xs, [sensitivity_at(gt_best, fp_all, len(preds), x) for x in xs], color=colour,
                label={"center": "centro dentro de la caja", "iou50": "IoU >= 0,5"}[criterion])
    ax.set_xlabel("falsos positivos por imagen")
    ax.set_ylabel("sensibilidad")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate_saved(config_path, device: str = "cuda", checkpoint: str = "best"):
    """Re-evalua en validacion y prueba un modelo ya entrenado, sin volver a entrenar.

    `checkpoint`: "best" (la epoca elegida en validacion) o "last" (la ultima).
    Escribe en `eval_<checkpoint>/` para no pisar los resultados originales.
    """
    import pandas as pd
    import torch

    from pseudomass.config import Paths, load_yaml

    config = load_yaml(config_path)
    paths = Paths.load()
    cache = paths.datasets[config["images"]["cache"]]
    index = pd.read_csv(cache / "index.csv", keep_default_na=False)
    run_dir = paths.outputs / "experiments" / config["name"] / "faster_rcnn_r50_fpn"
    out_dir = run_dir / f"eval_{checkpoint}"
    out_dir.mkdir(exist_ok=True)
    model = build_detector(config["model"], int(config["images"]["long_side"])).to(device)
    if checkpoint == "best":
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    else:
        state = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
    workers = int(config["training"].get("workers", 8))
    val = DetectionDataset(cache, _rows(index, "val"), train=False)
    val_preds = predict(model, val, device, workers=workers)
    val_gts = _gts(val)
    val_metrics = {"val_mean_sens_center": mean_sensitivity(val_preds, val_gts, "center"),
                   "val_mean_sens_iou50": mean_sensitivity(val_preds, val_gts, "iou50"),
                   "val_ap50": average_precision(val_preds, val_gts, 0.5)}
    test = DetectionDataset(cache, _rows(index, "test"), train=False)
    summary = evaluate_test(model, test, config, device, out_dir, workers) | val_metrics
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


warnings.filterwarnings("ignore", message=".*meta parameter.*")
