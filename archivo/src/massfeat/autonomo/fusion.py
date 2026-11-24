"""WBF rapido con agregaciones alternativas, para la busqueda evolutiva."""

from __future__ import annotations

import numpy as np

AGG = ("sum_total", "mean_penal", "max")


def _iou_one(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x0 = np.maximum(box[0], boxes[:, 0]); y0 = np.maximum(box[1], boxes[:, 1])
    x1 = np.minimum(box[2], boxes[:, 2]); y1 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(a + b - inter, 1e-9)


def wbf(boxes: np.ndarray, scores: np.ndarray, w: np.ndarray, total_w: float, iou_thr: float,
        agg: str = "sum_total", skip: float = 1e-3, n_views: int = 1) -> dict:
    """`boxes`/`scores`/`w` ya concatenados (una fila por caja de cada vista)."""
    keep = scores >= skip
    boxes, scores, w = boxes[keep], scores[keep], w[keep]
    order = np.argsort(-scores * w)
    clusters: list[list[int]] = []
    fused = np.zeros((len(order), 4))
    n = 0
    for i in order:
        if n:
            ious = _iou_one(boxes[i], fused[:n])
            j = int(ious.argmax())
            if ious[j] > iou_thr:
                clusters[j].append(i)
                c = clusters[j]
                sw = scores[c] * w[c]
                fused[j] = (boxes[c] * sw[:, None]).sum(0) / sw.sum()
                continue
        clusters.append([i])
        fused[n] = boxes[i]
        n += 1
    out = np.zeros(n, np.float32)
    for k, c in enumerate(clusters):
        sw = scores[c] * w[c]
        if agg == "sum_total":
            out[k] = min(sw.sum() / total_w, 1.0)
        elif agg == "mean_penal":
            out[k] = min(sw.sum() / w[c].sum() * min(w[c].sum() / total_w * 1.0, 1.0), 1.0)
        else:  # max
            out[k] = float(sw.max() / max(w[c].max(), 1e-9))
    return {"boxes": fused[:n].astype(np.float32), "scores": out}
