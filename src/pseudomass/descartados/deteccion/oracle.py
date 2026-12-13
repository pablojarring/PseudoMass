"""Esquema de oraculos de la cascada (bucle 3, exp015).

Un oraculo sustituye una etapa por la verdad anotada y mide cuanto sube el
resultado final. La diferencia es lo maximo que se ganaria mejorando esa etapa,
y dice donde invertir. Para el detector se separan tres preguntas:

*   **Generar**: la masa aparece en la lista de candidatas con *alguna*
    puntuacion? (recuperacion de candidatas, sin umbral). Si no aparece, ningun
    reordenamiento la salva: hacen falta mejores rasgos o mas datos.
*   **Ordenar**: si aparece, cuantas falsas alarmas de su misma imagen quedan por
    encima? Si quedan pocas, un segundo paso que reordene (filtro de falsos
    positivos, contexto entre vistas) la recuperaria.
*   **Situar**: si se encuentra, cuanto se parece la caja a la anotada (IoU), y
    cuanto Dice cuesta eso (cascada frente a oraculo sobre las mismas masas).

Todo se calcula con el detector de exp009 (o el que se indique), sobre
validacion y prueba; no se elige nada con la prueba.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def candidate_table(preds, dataset, criterion: str = "center") -> "pd.DataFrame":
    """Una fila por masa: si alguna candidata la acierta, su mejor puntuacion y su rango en la imagen."""
    import pandas as pd

    from pseudomass.deteccion import detector

    rows = []
    for i, p in enumerate(preds):
        gts = dataset.boxes(i)
        hits = detector.hit_matrix(p["boxes"], gts, criterion)
        order = np.argsort(-p["scores"])
        fp_scores = p["scores"][~hits.any(axis=1)] if len(gts) else p["scores"]
        for j in range(len(gts)):
            found = hits[:, j].any()
            best = float(p["scores"][hits[:, j]].max()) if found else np.nan
            rank = int(np.where(hits[order, j])[0][0]) + 1 if found else np.nan
            iou = float(detector.box_iou(p["boxes"][hits[:, j]], gts[j : j + 1]).max()) if found else np.nan
            rows.append({"image": dataset.rows[i]["image_id"], "found_any": bool(found), "best_score": best,
                         "rank_in_image": rank, "fp_above_in_image": int((fp_scores > best).sum()) if found else np.nan,
                         "best_iou": iou, "n_candidates": int(len(p["scores"]))})
    return pd.DataFrame(rows)


def threshold_at(preds, dataset, fp_per_image: float) -> float:
    from pseudomass.deteccion import detector

    _, fp_scores = detector.froc_inputs(preds, detector._gts(dataset), "center")
    fps = np.sort(np.concatenate(fp_scores))[::-1]
    allowed = int(np.floor(fp_per_image * len(preds)))
    return float(fps[allowed]) if allowed < len(fps) else 0.0


def run(config_path, device: str = "cuda", out_name: str = "exp015_oraculos") -> dict:
    import pandas as pd
    import torch

    from pseudomass.config import Paths, load_yaml
    from pseudomass.deteccion import detector

    config = load_yaml(config_path)
    paths = Paths.load()
    cache = paths.datasets[config["images"]["cache"]]
    index = pd.read_csv(cache / "index.csv", keep_default_na=False)
    run_dir = paths.outputs / "experiments" / config["name"] / "faster_rcnn_r50_fpn"
    out = paths.outputs / "experiments" / out_name
    out.mkdir(parents=True, exist_ok=True)
    model = detector.build_detector(config["model"], int(config["images"]["long_side"])).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    summary = {"detector": config["name"]}
    val_threshold = None
    for role in ("val", "test"):
        data = detector.DetectionDataset(cache, index[index.role == role].to_dict("records"), train=False)
        preds = detector.predict(model, data, device, workers=8)
        table = candidate_table(preds, data)
        if role == "val":
            val_threshold = threshold_at(preds, data, 1.0)
        table["detected_at_1fp"] = table.best_score > val_threshold
        table.to_csv(out / f"candidatas_{role}.csv", index=False)
        n = len(table)
        topk = {k: round(float(((table.rank_in_image <= k) & table.found_any).mean()), 4) for k in (1, 2, 3, 5, 10, 20)}
        missed = table[~table.detected_at_1fp]
        summary[role] = {
            "masses": n,
            "candidates_per_image_median": float(table.n_candidates.median()),
            "recall_any_candidate": round(float(table.found_any.mean()), 4),
            "recall_top_k_in_image": topk,
            "sensitivity_at_1fp_val_threshold": round(float(table.detected_at_1fp.mean()), 4),
            "missed_at_1fp": int(len(missed)),
            "missed_but_among_candidates": int(missed.found_any.sum()),
            "missed_rank_median": float(missed.rank_in_image.median()) if missed.found_any.any() else None,
            "missed_fp_above_median": float(missed.fp_above_in_image.median()) if missed.found_any.any() else None,
            "missed_top3_in_image": int(((missed.rank_in_image <= 3) & missed.found_any).sum()),
            "detected_iou_median": round(float(table[table.detected_at_1fp].best_iou.median()), 4),
            "detected_iou_below_05": round(float((table[table.detected_at_1fp].best_iou < 0.5).mean()), 4),
        }
    (out / "oraculo_detector.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary
