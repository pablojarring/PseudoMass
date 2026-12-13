"""Filtro de falsos positivos para el detector de la cascada (exp014, bucle 2).

El detector de exp009 encuentra el 88 % de las masas si se le permiten 4 falsos
positivos por imagen, pero solo el 79 % a 1 FP/imagen. Las masas que faltan
estan entre sus candidatas de puntuacion baja, mezcladas con muchos falsos
positivos. Un segundo modelo que mire cada candidata de cerca puede reordenarlas:
subir las masas reales y bajar los falsos positivos.

Como se hace:

1.  El detector propone hasta `max_candidates` cajas por imagen con puntuacion
    >= `min_score`, en entrenamiento, validacion y prueba.
2.  Cada candidata es positiva si su centro cae dentro de una masa anotada.
3.  Rasgos: DINOv2 (el mejor embedding de exp006) sobre un recorte cuadrado de
    2x el lado mayor de la caja, promediado dentro de la caja y en todo el
    recorte; mas la puntuacion del detector, el tamano, la forma y la posicion
    de la caja en la mama.
4.  Clasificador: regresion logistica con pesos de clase, ajustada con las
    candidatas de entrenamiento. Se compara en validacion con la puntuacion
    original; el umbral de operacion se fija en validacion.
5.  Explicabilidad: importancia por permutacion de cada grupo de rasgos en
    validacion (cuanto empeora el AUC al barajarlo).

Limitacion: el detector se entreno con las mismas imagenes de entrenamiento, asi
que sus candidatas ahi son mas faciles que en prueba. Por eso las decisiones se
toman en validacion.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def _candidates(preds, dataset, min_score: float, max_candidates: int):
    """Lista de candidatas: (fila, indice de imagen, caja en la cache, puntuacion, etiqueta)."""
    from pseudomass.deteccion.detector import hit_matrix

    out = []
    for i, p in enumerate(preds):
        keep = np.flatnonzero(p["scores"] >= min_score)[:max_candidates]
        boxes, scores = p["boxes"][keep], p["scores"][keep]
        gts = dataset.boxes(i)
        hits = hit_matrix(boxes, gts, "center").any(axis=1) if len(gts) else np.zeros(len(boxes), bool)
        for b, s, h in zip(boxes, scores, hits):
            out.append((i, b, float(s), bool(h)))
    return out


def _crop(image: np.ndarray, box, size: int = 224, context: float = 2.0):
    import cv2

    from pseudomass.datos.patches import _crop as crop_pad

    x0, y0, x1, y1 = box
    side = max(int(round(max(x1 - x0, y1 - y0) * context)), 32)
    top, left = int((y0 + y1) / 2 - side / 2), int((x0 + x1) / 2 - side / 2)
    patch = crop_pad(image, top, left, side)
    inner = np.zeros((side, side), bool)
    r0, c0 = int(y0 - top), int(x0 - left)
    inner[max(r0, 0) : max(r0 + int(y1 - y0), 1), max(c0, 0) : max(c0 + int(x1 - x0), 1)] = True
    return (cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA),
            cv2.resize(inner.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0)


def _features(candidates, dataset, device, size: int = 224):
    """Rasgos de cada candidata: DINOv2 (caja y recorte) + geometria + puntuacion."""
    import torch
    import torch.nn.functional as F
    import timm

    model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=size).eval().to(device)
    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
    side = size // 14
    by_image = {}
    for k, (i, *_rest) in enumerate(candidates):
        by_image.setdefault(i, []).append(k)
    deep = np.zeros((len(candidates), 2 * 768), np.float32)
    geo = np.zeros((len(candidates), 7), np.float32)
    batch_x, batch_m, batch_k = [], [], []

    def flush():
        if not batch_x:
            return
        x = torch.from_numpy(np.stack(batch_x))[:, None].to(device).repeat(1, 3, 1, 1)
        m = torch.from_numpy(np.stack(batch_m).astype(np.float32))[:, None].to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = model.forward_features((x - mean) / std)[:, -side * side :].float()
        fmap = tokens.transpose(1, 2).reshape(len(batch_x), -1, side, side)
        w = F.interpolate(m, size=(side, side), mode="area")
        w = torch.where(w.sum(dim=(2, 3), keepdim=True) > 0, w, torch.ones_like(w))
        box_mean = (fmap * w).sum(dim=(2, 3)) / w.sum(dim=(2, 3))
        deep[batch_k] = torch.cat([box_mean, fmap.mean(dim=(2, 3))], dim=1).cpu().numpy()
        batch_x.clear(), batch_m.clear(), batch_k.clear()

    for i, ks in by_image.items():
        row = dataset.rows[i]
        image = np.load(Path(dataset.cache) / f"{row['image_id']}.npy").astype(np.float32) / 65535.0
        h, w = image.shape
        breast = image > 0.05
        cols = np.flatnonzero(breast.any(axis=0))
        width = (cols.max() - cols.min() + 1) if len(cols) else w
        for k in ks:
            _, box, score, _ = candidates[k]
            patch, inner = _crop(image, box, size)
            batch_x.append(patch.astype(np.float32))
            batch_m.append(inner)
            batch_k.append(k)
            bw, bh = box[2] - box[0], box[3] - box[1]
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            geo[k] = [score, np.log(max(score, 1e-4)), np.log(max(bw * bh, 1.0)), np.log(max(bw, 1) / max(bh, 1)),
                      cy / h, abs(cx - (cols.min() if len(cols) else 0)) / max(width, 1), float(image[int(cy) % h, int(cx) % w])]
            if len(batch_x) == 128:
                flush()
    flush()
    return deep, geo


def run(config_path, device: str = "cuda", min_score: float = 0.01, max_candidates: int = 20):
    import pandas as pd
    import torch
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from pseudomass.config import Paths, load_yaml
    from pseudomass.deteccion import cbis_cascade, detector

    config = load_yaml(config_path)
    paths = Paths.load()
    cache = paths.datasets[config["images"]["cache"]]
    index = pd.read_csv(cache / "index.csv", keep_default_na=False)
    run_dir = paths.outputs / "experiments" / config["name"] / "faster_rcnn_r50_fpn"
    out_dir = paths.outputs / "experiments" / "exp014_filtro_fp"
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    model = detector.build_detector(config["model"], int(config["images"]["long_side"])).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    parts = {r: detector.DetectionDataset(cache, index[index.role == r].to_dict("records"), train=False)
             for r in ("train", "val", "test")}
    preds = {r: detector.predict(model, d, device, workers=8) for r, d in parts.items()}
    del model
    torch.cuda.empty_cache()

    data = {}
    for r, d in parts.items():
        cands = _candidates(preds[r], d, min_score, max_candidates)
        deep, geo = _features(cands, d, device)
        y = np.array([c[3] for c in cands])
        data[r] = (cands, deep, geo, y)
        print(f"[exp014] {r}: {len(cands)} candidatas, {int(y.sum())} sobre masa", flush=True)

    groups = {"dinov2": slice(0, 1536), "puntuacion": slice(1536, 1538), "geometria": slice(1538, 1543)}
    stack = lambda r: np.hstack([data[r][1], data[r][2]])
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=4000, class_weight="balanced"))
    clf.fit(stack("train"), data["train"][3])

    rows = []
    for r in ("val", "test"):
        y, x = data[r][3], stack(r)
        rows.append({"part": r, "auc_detector": round(float(roc_auc_score(y, data[r][2][:, 0])), 4),
                     "auc_filter": round(float(roc_auc_score(y, clf.predict_proba(x)[:, 1])), 4),
                     "candidates": len(y), "positives": int(y.sum())})
    # Explicabilidad: cuanto cae el AUC de validacion al barajar cada grupo de rasgos.
    x_val, y_val = stack("val"), data["val"][3]
    base_auc = roc_auc_score(y_val, clf.predict_proba(x_val)[:, 1])
    rng = np.random.default_rng(0)
    importance = {}
    for name, sl in groups.items():
        drops = []
        for _ in range(5):
            xp = x_val.copy()
            xp[:, sl] = xp[rng.permutation(len(xp))][:, sl]
            drops.append(base_auc - roc_auc_score(y_val, clf.predict_proba(xp)[:, 1]))
        importance[name] = round(float(np.mean(drops)), 4)

    def rescored(r, alpha: float):
        """Fusion geometrica: detector^(1-alpha) * filtro^alpha. alpha=0 es el detector original."""
        out = []
        probs = clf.predict_proba(stack(r))[:, 1]
        k = 0
        for i, p in enumerate(preds[r]):
            keep = np.flatnonzero(p["scores"] >= min_score)[:max_candidates]
            n = len(keep)
            det = p["scores"][keep].astype(np.float64)
            fused = det ** (1 - alpha) * np.clip(probs[k : k + n], 1e-6, 1) ** alpha
            out.append({"boxes": p["boxes"][keep], "scores": fused.astype(np.float32)})
            k += n
        return out

    # alpha se elige en validacion por la sensibilidad media del FROC (criterio del centro).
    alphas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    val_gts = detector._gts(parts["val"])
    alpha_scan = {a: detector.mean_sensitivity(rescored("val", a), val_gts, "center") for a in alphas}
    best_alpha = max(alpha_scan, key=alpha_scan.get)
    print(f"[exp014] barrido de alpha en validacion: { {a: round(v, 4) for a, v in alpha_scan.items()} } -> {best_alpha}", flush=True)
    new_preds = {r: rescored(r, best_alpha) for r in ("val", "test")}
    old_preds = {r: [{"boxes": p["boxes"][p["scores"] >= min_score][:max_candidates],
                      "scores": p["scores"][p["scores"] >= min_score][:max_candidates]} for p in preds[r]] for r in ("val", "test")}
    froc = []
    for name, pr in (("detector", old_preds), (f"fusion_alpha{best_alpha:g}", new_preds)):
        for r in ("val", "test"):
            table = detector.froc_table(pr[r], detector._gts(parts[r]), "center")
            froc.append({"scores": name, "part": r, **{f"sens@{k}": round(v, 4) for k, v in table.items()}})
    summary = {"auc": rows, "permutation_importance_val_auc": importance, "froc": froc,
               "alpha_scan_val_mean_sens": {str(a): round(v, 4) for a, v in alpha_scan.items()}, "alpha": best_alpha,
               "min_score": min_score, "max_candidates": max_candidates}
    # Cascada con las puntuaciones originales recortadas y con las filtradas, a 1 y 2 FP/imagen.
    summary["cascade"] = {}
    for name, pr in (("detector", old_preds), ("filtro", new_preds)):
        if name == "filtro" and best_alpha == 0.0:
            continue  # la fusion elegida es el detector original: nada nuevo que medir
        for fp in (1.0, 2.0):
            s = cbis_cascade.evaluate(config_path, fp_per_image=fp, preds=pr, tag=f"_{name}")
            summary["cascade"][f"{name}_fp{fp:g}"] = {k: s[k] for k in ("sensitivity", "fp_per_image_test", "dice_cascade_all", "dice_cascade_detected")}
    summary["minutes"] = round((time.time() - started) / 60, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary
