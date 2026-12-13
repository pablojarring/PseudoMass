"""Genoma de la cascada y aptitud de la etapa 1 (solo deteccion, sin GPU).

Genes de la etapa 1 (se evaluan aqui): miembros del conjunto y su peso (0 = fuera, 1, 2), IoU de
WBF, calibracion, uso del espejo, agregacion de la puntuacion y cajas por vista.
Genes de la etapa 2 (se evaluan con la cascada real, en GPU): alfa y beta del reajuste por
mascara, contexto de la ventana, segmentador, TTA del segmentador y umbral de binarizacion.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from pseudomass.descartados.autonomo import fusion
from pseudomass.evaluacion.pool import Pool

STAGE1 = {
    "iou": [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70],
    "calib": ["platt", "none"],
    "flip": [True, False],
    "agg": list(fusion.AGG),
    "top": [20, 40, 60],
}
WEIGHTS = (0, 1, 2)
STAGE2 = {  # se anotan ya, pero la etapa 1 no los evalua
    "alpha": [0.0, 0.25, 0.5, 0.75, 1.0], "beta": [0.0, 0.5, 1.0], "context": [2.0, 3.0, 4.0],
    "seg_tta": [True, False], "bin_thr": [0.4, 0.5, 0.6],
}
SIZE_PENALTY = 0.002  # por miembro activo
FP_POINTS = (0.25, 0.5, 1.0, 2.0, 4.0)


def key(g: dict) -> str:
    return hashlib.sha1(json.dumps(g, sort_keys=True).encode()).hexdigest()[:10]


def random_genome(names: list[str], rng, n_active: int | None = None) -> dict:
    n_active = min(n_active or int(rng.integers(3, 15)), len(names))
    w = np.zeros(len(names), int)
    w[rng.choice(len(names), n_active, replace=False)] = rng.choice([1, 2], n_active, p=[0.7, 0.3])
    g = {k: v[int(rng.integers(len(v)))] for k, v in STAGE1.items()}
    g["w"] = w.tolist()
    return g


def evaluate(pool: Pool, g: dict, idx: tuple[int, ...], fit_idx: tuple[int, ...] | None = None) -> dict:
    """Fusiona y mide en las imagenes `idx`. Platt se ajusta en `fit_idx` (por defecto, las mismas)."""
    from pseudomass.deteccion import detector

    fit_idx = fit_idx or idx
    active = [(n, w) for n, w in zip(pool.names, g["w"]) if w > 0]
    total = 0.0
    for n, w in active:
        total += w
    ab = {n: (pool.platt(n, fit_idx) if g["calib"] == "platt" else None) for n, _ in active}
    preds, gts = [], []
    for i in idx:
        bx, sc, ww = [], [], []
        for n, w in active:
            views = pool.preds[n][i] if g["flip"] else pool.preds[n][i][:1]
            for v in views:
                s, b = v["scores"][: g["top"]], v["boxes"][: g["top"]]
                if ab[n] is not None:
                    a0, b0 = ab[n]
                    s = np.clip(s, 1e-4, 1 - 1e-4)
                    s = 1 / (1 + np.exp(-(a0 * np.log(s / (1 - s)) + b0)))
                bx.append(b), sc.append(s.astype(np.float32)), ww.append(np.full(len(s), w / len(views), np.float32))
        preds.append(fusion.wbf(np.concatenate(bx).reshape(-1, 4), np.concatenate(sc), np.concatenate(ww), total,
                                g["iou"], g["agg"]))
        gts.append(pool.gts[i])
    froc = detector.froc_table(preds, gts, "center", FP_POINTS)
    sens1, mean = froc[1.0], float(np.mean(list(froc.values())))
    n_active = len(active)
    return {"sens_1fp": sens1, "sens_mean": mean, "n": n_active,
            "fitness": 0.6 * sens1 + 0.4 * mean - SIZE_PENALTY * n_active, "preds": preds}
