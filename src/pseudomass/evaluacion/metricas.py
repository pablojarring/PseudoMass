"""Metricas de deteccion: mAP estilo COCO, FROC y Dice de cajas.

*   **mAP50-95** (Lin et al., ECCV 2014, COCO): AP promedio sobre 10 umbrales de IoU
    (0,50:0,05:0,95), con precision interpolada en 101 puntos de recall y emparejamiento
    voraz por puntuacion. Una sola clase (masa), asi que AP = mAP.
*   **FROC**: sensibilidad a FP/imagen fijos, con criterio de centro; se reutiliza la
    implementacion de `pseudomass` para que las cifras sean comparables con exp020/exp022.
*   **Dice de caja**: 2|A∩B|/(|A|+|B|) entre la caja predicha que acierta y la anotada.
"""

from __future__ import annotations

import numpy as np

IOUS = np.round(np.arange(0.5, 0.951, 0.05), 2)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, np.float64).reshape(-1, 4), np.asarray(b, np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def ap_coco(preds: list[dict], gts: list[np.ndarray], iou: float, max_det: int = 100) -> float:
    """AP de una clase a un umbral de IoU, precision interpolada en 101 puntos (pycocotools)."""
    records, total = [], sum(len(g) for g in gts)
    for p, g in zip(preds, gts):
        order = np.argsort(-p["scores"], kind="stable")[:max_det]
        overlaps = box_iou(p["boxes"][order], g)
        taken = np.zeros(len(g), bool)
        for rank, k in enumerate(order):
            tp = False
            if overlaps.shape[1]:
                cand = np.where(~taken, overlaps[rank], -1.0)
                j = int(cand.argmax())
                if cand[j] >= iou:
                    taken[j], tp = True, True
            records.append((float(p["scores"][k]), tp))
    if total == 0 or not records:
        return float("nan")
    records.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in records])
    fp = np.cumsum([not r[1] for r in records])
    recall, precision = tp / total, tp / np.maximum(tp + fp, 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    grid = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, grid, side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in idx]))


def coco_summary(preds: list[dict], gts: list[np.ndarray]) -> dict:
    aps = {f"AP{int(t * 100)}": ap_coco(preds, gts, t) for t in IOUS}
    return {"mAP50_95": float(np.mean(list(aps.values()))), "mAP50": aps["AP50"], "mAP75": aps["AP75"], **aps}


def bootstrap(preds, gts, fn, resamples: int = 500, seed: int = 0) -> tuple[float, float]:
    """IC95 percentil remuestreando imagenes."""
    rng = np.random.default_rng(seed)
    n, vals = len(preds), []
    for _ in range(resamples):
        k = rng.integers(0, n, n)
        vals.append(fn([preds[i] for i in k], [gts[i] for i in k]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def box_dice(pred_boxes: np.ndarray, gts: np.ndarray) -> np.ndarray:
    """Dice de la mejor caja predicha (por IoU) para cada caja anotada; 0 si no hay ninguna."""
    if not len(gts):
        return np.zeros(0)
    if not len(pred_boxes):
        return np.zeros(len(gts))
    iou = box_iou(pred_boxes, gts).max(0)
    return 2 * iou / (1 + iou)
