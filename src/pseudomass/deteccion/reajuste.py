"""Reajuste de cajas con la mascara del segmentador (etapa 3 del conjunto).

En CBIS-DDSM la caja anotada es el rectangulo que envuelve la mascara del radiologo.
Un detector aprende esa caja de forma indirecta, por regresion, y a 1.536 px pierde
precision en el borde: el conjunto de exp020 halla el 84 % de las masas pero solo el
19 % de sus cajas pasa IoU 0,75. El segmentador del laboratorio (U-Net ConvNeXt-T,
exp005) delinea la masa con Dice 0,83 a resolucion completa; el rectangulo de su
mascara es una estimacion directa de la caja anotada.

Por cada caja fundida (las `top_k` de mayor puntuacion de cada imagen):
1.  ventana de lado 3x la caja sobre la mamografia original (como la cascada exp009),
    reducida a 768 y recortada al centro de 512;
2.  probabilidad de masa con TTA de volteos; componente conexa que contiene el centro
    (o la mayor si el centro queda fuera);
3.  caja nueva = alpha * caja de la mascara + (1 - alpha) * caja del detector;
4.  puntuacion nueva = puntuacion * (confianza media de la mascara) ** beta.
`alpha` y `beta` se eligen en validacion.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

WINDOW, CONTEXT = 768, 3.0


def _windows(job):
    """Ventanas de todas las cajas de una imagen, leyendo el DICOM una sola vez."""
    import cv2
    import pydicom

    from pseudomass.datos.patches import _crop, _normalise
    from pseudomass.segmentacion.segmentation import CROP

    image_path, boxes = job
    image = _normalise(pydicom.dcmread(image_path).pixel_array.astype(np.float32))
    c = (WINDOW - CROP) // 2
    out, geo = [], []
    for x0, y0, x1, y1 in boxes:
        side = max(int(round(max(y1 - y0, x1 - x0) * CONTEXT)), 64)
        top, left = int((y0 + y1) // 2 - side // 2), int((x0 + x1) // 2 - side // 2)
        patch = cv2.resize(_crop(image, top, left, side), (WINDOW, WINDOW), interpolation=cv2.INTER_AREA)
        out.append((patch[c : c + CROP, c : c + CROP] * 65535).astype(np.uint16))
        geo.append((top, left, side))
    return out, geo


def load_segmenter(device: str):
    import torch

    from pseudomass.config import CONFIG_DIR, Paths, load_yaml
    from pseudomass.segmentacion import seg_lab

    cfg = load_yaml(CONFIG_DIR / "experiments" / "exp005_lab_segmentacion.yaml")
    spec = next(r for r in cfg["runs"] if r["name"] == "r1_enc_convnext_t")
    seg = seg_lab.build(spec | {"weights": None}).to(device)
    seg.load_state_dict(torch.load(Paths.load().outputs / "experiments" / cfg["name"] / spec["name"] / "best.pt",
                                   map_location=device))
    return seg.eval()


def mask_box(prob: np.ndarray, thr: float = 0.5):
    """(caja en coordenadas del recorte, confianza media) de la componente central; None si vacia."""
    from scipy import ndimage

    fg = prob > thr
    if not fg.any():
        return None, float(prob.max())
    lab, n = ndimage.label(fg)
    h, w = fg.shape
    k = lab[h // 2, w // 2]
    if k == 0:
        sizes = ndimage.sum(fg, lab, range(1, n + 1))
        k = int(np.argmax(sizes)) + 1
    ys, xs = np.nonzero(lab == k)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32), float(prob[lab == k].mean())


def segment_boxes(preds: list[dict], rows: list[dict], device: str = "cuda", top_k: int = 10,
                  workers: int = 24, seg=None) -> list[dict]:
    """Anade a cada prediccion `mask_boxes` (cache px, NaN si no hay mascara) y `mask_conf` para sus top_k cajas."""
    import pandas as pd

    from pseudomass.config import Paths
    from pseudomass.segmentacion import seg_lab
    from pseudomass.segmentacion.segmentation import CROP

    paths = Paths.load()
    patch_index = pd.read_csv(paths.datasets["cbis_ddsm_patches"] / "index.csv", dtype=str, keep_default_na=False)
    image_path = patch_index.groupby("image_id").image_path.first()
    jobs, picks = [], []
    for p, r in zip(preds, rows):
        order = np.argsort(-p["scores"])[:top_k]
        picks.append(order)
        jobs.append((image_path[r["image_id"]], (p["boxes"][order] / float(r["scale"])).tolist()))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        windows = list(pool.map(_windows, jobs, chunksize=2))
    seg = seg or load_segmenter(device)
    flat = np.stack([w for ws, _ in windows for w in ws]) if any(ws for ws, _ in windows) else np.zeros((0, CROP, CROP))
    probs = seg_lab.predict(seg, flat, device, tta=True) if len(flat) else flat
    c = (WINDOW - CROP) // 2
    out, k = [], 0
    for p, r, order, (_, geo) in zip(preds, rows, picks, windows):
        mb = np.full((len(p["boxes"]), 4), np.nan, np.float32)
        mc = np.full(len(p["boxes"]), np.nan, np.float32)
        for idx, (top, left, side) in zip(order, geo):
            box, conf = mask_box(probs[k])
            k += 1
            mc[idx] = conf
            if box is None:
                continue
            f = side / WINDOW
            orig = np.array([left + (box[0] + c) * f, top + (box[1] + c) * f, left + (box[2] + c) * f, top + (box[3] + c) * f])
            mb[idx] = orig * float(r["scale"])
        out.append(p | {"mask_boxes": mb, "mask_conf": mc})
    return out


def apply(preds: list[dict], alpha: float, beta: float) -> list[dict]:
    """Caja y puntuacion reajustadas (las cajas sin mascara se quedan como estaban)."""
    out = []
    for p in preds:
        boxes, scores = p["boxes"].copy(), p["scores"].copy()
        ok = ~np.isnan(p["mask_boxes"][:, 0])
        boxes[ok] = alpha * p["mask_boxes"][ok] + (1 - alpha) * boxes[ok]
        seen = ~np.isnan(p["mask_conf"])
        if beta:
            scores[seen] = scores[seen] * np.clip(p["mask_conf"][seen], 1e-3, 1) ** beta
        out.append({"boxes": boxes, "scores": scores})
    return out


def save(path: Path, preds: list[dict]) -> None:
    np.savez_compressed(path, **{f"{i}|{k}": v for i, p in enumerate(preds) for k, v in p.items()})


def load(path: Path) -> list[dict]:
    data = np.load(path)
    out: dict = {}
    for key in data.files:
        i, k = key.split("|")
        out.setdefault(int(i), {})[k] = data[key]
    return [out[i] for i in sorted(out)]
