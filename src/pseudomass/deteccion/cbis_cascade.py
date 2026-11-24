"""Cascada detector -> segmentador sobre la mamografia completa de CBIS-DDSM (exp009).

Es el escenario que todos los Dice anteriores evitaron: nadie le da al
segmentador la ubicacion de la masa. Un detector la busca en la mamografia
entera, de su caja sale la ventana (exactamente como sale de la caja anotada en
el escenario ROI) y el segmentador la delinea. CBIS-DDSM es la unica base con
mascaras, asi que es la unica donde este Dice se puede medir.

Cifras que produce, todas sobre la prueba oficial:

*   **Dice de cascada por masa**, contando 0 para las masas que el detector no
    encuentra al punto de operacion. Es la cifra realista.
*   **Dice de cascada entre las encontradas**: cuanto empeora la delineacion
    cuando la ventana sale de una caja predicha y no de la anotada.
*   **Dice oraculo**: el mismo segmentador con la ventana de la caja anotada.
    La diferencia con el anterior es lo que cuesta no tener la localizacion.

Limitacion declarada: el subconjunto de masas de CBIS-DDSM no trae imagenes sin
lesion, asi que los falsos positivos por imagen se miden solo sobre imagenes
con al menos una masa. El umbral de operacion se fija en validacion.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


# --- cache para el detector -------------------------------------------------
def _decode_cbis(job):
    """Mamografia y mascaras de una imagen: guarda la imagen reducida y devuelve las cajas."""
    import cv2
    import pydicom

    from pseudomass.datos.patches import _normalise

    image_path, lesions, out, long_side = job
    try:
        image = pydicom.dcmread(image_path).pixel_array.astype(np.float32)
        h, w = image.shape
        scale = long_side / max(h, w)
        size = (int(round(w * scale)), int(round(h * scale)))
        np.save(out, (cv2.resize(_normalise(image), size, interpolation=cv2.INTER_AREA) * 65535).astype(np.uint16))
        boxes = []
        for lesion in lesions:
            mask = pydicom.dcmread(lesion["mask_path"]).pixel_array > 0
            if mask.shape != image.shape:
                mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            rows, cols = np.nonzero(mask)
            if len(rows) == 0:
                continue
            boxes.append({"box": [float(cols.min()), float(rows.min()), float(cols.max() + 1), float(rows.max() + 1)],
                          "birads": f"BI-RADS {lesion['assessment']}", "lesion_id": lesion["lesion_id"]})
        return {"image_id": Path(out).stem, "height": h, "width": w, "scale": scale, "cache_h": size[1],
                "cache_w": size[0], "masses": json.dumps(boxes), "problem": ""}
    except Exception as exc:  # noqa: BLE001
        return {"image_id": Path(out).stem, "problem": f"{type(exc).__name__}: {exc}"}


def prepare(config_path, workers: int = 24):
    """Indice y cache de CBIS-DDSM completo, con los roles de la particion de exp002."""
    import pandas as pd

    from pseudomass.config import Paths, load_yaml

    config = load_yaml(config_path)
    paths = Paths.load()
    cache = paths.datasets[config["images"]["cache"]]
    cache.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(paths.datasets["cbis_ddsm_patches"] / "index.csv", dtype=str, keep_default_na=False)
    split = pd.read_csv(paths.outputs / "experiments" / config["split_from"] / "split.csv", dtype=str,
                        keep_default_na=False).set_index("lesion_id").split
    index["role"] = index.lesion_id.map(split).fillna(index.official_split)
    roles = index.groupby("image_id").role.agg(lambda r: sorted(set(r)))
    if (roles.map(len) > 1).any():
        raise RuntimeError("Una imagen tiene masas en particiones distintas.")
    jobs = []
    for image_id, group in index.groupby("image_id"):
        lesions = group[["lesion_id", "mask_path", "assessment"]].to_dict("records")
        jobs.append((group.image_path.iloc[0], lesions, str(cache / f"{image_id}.npy"), int(config["images"]["long_side"])))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_decode_cbis, jobs, chunksize=2))
    info = pd.DataFrame(rows)
    bad = info[info.problem != ""]
    if len(bad):
        print(f"{len(bad)} imagenes con problema; p. ej. {bad.problem.iloc[0]}")
    info = info[info.problem == ""].drop(columns="problem")
    meta = index.groupby("image_id").agg(study_id=("patient_id", "first"), role=("role", "first"),
                                         laterality=("laterality", "first"), view_position=("view", "first"),
                                         breast_density=("breast_density", "first")).reset_index()
    out = meta.merge(info, on="image_id")
    out["n_masses"] = out.masses.map(lambda m: len(json.loads(m)))
    out["is_positive"] = out.n_masses > 0
    out.to_csv(cache / "index.csv", index=False)
    print(f"indice: {len(out)} imagenes, roles {out.role.value_counts().to_dict()}, masas {int(out.n_masses.sum())}")
    return out


# --- cascada ----------------------------------------------------------------
def _cascade_window(job):
    """Ventana de 768 alrededor de una caja (en coordenadas originales) e imagen y mascara union recortadas."""
    import cv2
    import pydicom

    from pseudomass.datos.patches import _crop, _normalise

    image_path, mask_paths, box, size, context = job
    image = pydicom.dcmread(image_path).pixel_array.astype(np.float32)
    union = np.zeros(image.shape, bool)
    for path in mask_paths:
        m = pydicom.dcmread(path).pixel_array > 0
        if m.shape != image.shape:
            m = cv2.resize(m.astype(np.uint8), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        union |= m
    x0, y0, x1, y1 = box
    side = max(int(round(max(y1 - y0, x1 - x0) * context)), 64)
    top, left = int((y0 + y1) // 2 - side // 2), int((x0 + x1) // 2 - side // 2)
    patch = cv2.resize(_crop(_normalise(image), top, left, side), (size, size), interpolation=cv2.INTER_AREA)
    target = cv2.resize(_crop(union.astype(np.uint8), top, left, side), (size, size), interpolation=cv2.INTER_NEAREST)
    return (patch * 65535).astype(np.uint16), target


def evaluate(config_path, device: str = "cuda", workers: int = 24, fp_per_image: float = 1.0,
             preds: dict | None = None, tag: str = "", save_windows: bool = False):
    """Dice de cascada, de cascada entre las encontradas y oraculo, con el umbral fijado en validacion."""
    import pandas as pd
    import torch

    from pseudomass.config import Paths, load_yaml
    from pseudomass.deteccion import detector
    from pseudomass.segmentacion import seg_lab
    from pseudomass.segmentacion.segmentation import CROP

    config = load_yaml(config_path)
    paths = Paths.load()
    cache = paths.datasets[config["images"]["cache"]]
    index = pd.read_csv(cache / "index.csv", keep_default_na=False)
    run_dir = paths.outputs / "experiments" / config["name"] / "faster_rcnn_r50_fpn"
    out_dir = paths.outputs / "experiments" / config["name"] / "cascade"
    out_dir.mkdir(exist_ok=True)

    # Detector: predicciones de validacion (umbral) y prueba.
    parts = {r: detector.DetectionDataset(cache, index[index.role == r].to_dict("records"), train=False) for r in ("val", "test")}
    if preds is None:
        # `preds` permite pasar puntuaciones reordenadas (p. ej. por el filtro de falsos positivos).
        model = detector.build_detector(config["model"], int(config["images"]["long_side"])).to(device)
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
        preds = {r: detector.predict(model, d, device, workers=8) for r, d in parts.items()}
        del model
    gt_best, fp_scores = detector.froc_inputs(preds["val"], detector._gts(parts["val"]), "center")
    fps = np.sort(np.concatenate(fp_scores))[::-1]
    allowed = int(np.floor(fp_per_image * len(preds["val"])))
    threshold = float(fps[allowed]) if allowed < len(fps) else 0.0
    torch.cuda.empty_cache()

    # Segmentador elegido.
    seg_cfg = load_yaml(Path(config_path).parent / config["segmenter"]["config"])
    spec = next(r for r in seg_cfg["runs"] if r["name"] == config["segmenter"]["run"])
    seg = seg_lab.build(spec if str(spec.get("weights", "")).startswith("mammo_clip") else spec | {"weights": None}).to(device)
    seg.load_state_dict(torch.load(paths.outputs / "experiments" / seg_cfg["name"] / spec["name"] / "best.pt", map_location=device))

    patch_index = pd.read_csv(paths.datasets["cbis_ddsm_patches"] / "index.csv", dtype=str, keep_default_na=False)
    by_image = patch_index.groupby("image_id")
    rows, jobs, kinds = [], [], []
    test = parts["test"]
    n_fp = 0
    for i, row in enumerate(test.rows):
        found = json.loads(row["masses"])
        p = preds["test"][i]
        keep = p["scores"] >= threshold
        boxes, scores = p["boxes"][keep] / float(row["scale"]), p["scores"][keep]
        gts = np.array([m["box"] for m in found], np.float32).reshape(-1, 4)
        hits = detector.hit_matrix(boxes, gts, "center")
        n_fp += int((~hits.any(axis=1)).sum()) if len(gts) else len(boxes)
        group = by_image.get_group(row["image_id"])
        mask_paths = group.mask_path.tolist()
        image_path = group.image_path.iloc[0]
        for j, m in enumerate(found):
            rec = {"lesion_id": m["lesion_id"], "image_id": row["image_id"], "detected": bool(hits[:, j].any())}
            jobs.append((image_path, mask_paths, tuple(m["box"]), 768, 3.0))
            kinds.append((len(rows), "oracle"))
            if rec["detected"]:
                k = int(np.argmax(np.where(hits[:, j], scores, -np.inf)))
                rec["det_score"] = float(scores[k])
                rec["det_iou"] = float(detector.box_iou(boxes[k : k + 1], gts[j : j + 1])[0, 0])
                jobs.append((image_path, mask_paths, tuple(boxes[k].tolist()), 768, 3.0))
                kinds.append((len(rows), "cascade"))
            rows.append(rec)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        windows = list(pool.map(_cascade_window, jobs, chunksize=2))
    c = (768 - CROP) // 2
    imgs = np.stack([w[0][c : c + CROP, c : c + CROP] for w in windows])
    tgts = np.stack([w[1][c : c + CROP, c : c + CROP] > 0 for w in windows])
    probs = seg_lab.predict(seg, imgs, device, tta=bool(config["segmenter"].get("tta", False)))
    if save_windows:
        # Ventanas y mascaras predichas de la cascada, para calcular el embedding de extremo a extremo.
        np.savez_compressed(out_dir / f"windows_{config['segmenter']['run']}{tag}_fp{fp_per_image:g}.npz",
                            lesion_id=np.array([rows[r]["lesion_id"] for r, _ in kinds]),
                            kind=np.array([k for _, k in kinds]), image=imgs,
                            box=np.array([j[2] for j in jobs], np.float32),
                            prob=(np.clip(probs, 0, 1) * 255).round().astype(np.uint8))
    for (r, kind), p, t in zip(kinds, probs, tgts):
        m = seg_lab.contour_metrics(p > 0.5, t)
        rows[r][f"{kind}_dice"] = m["dice"]
        rows[r][f"{kind}_bf1"] = m["bf1"]
    frame = pd.DataFrame(rows)
    frame["cascade_dice_all"] = frame.cascade_dice.fillna(0.0)
    frame.to_csv(out_dir / f"per_lesion_{config['segmenter']['run']}{tag}_fp{fp_per_image:g}.csv", index=False)
    summary = {"segmenter": config["segmenter"], "threshold_from_val": round(threshold, 4), "fp_per_image_target": fp_per_image,
               "test_images": len(test), "test_masses": len(frame), "fp_per_image_test": round(n_fp / len(test), 3),
               "sensitivity": round(float(frame.detected.mean()), 4),
               "dice_cascade_all": round(float(frame.cascade_dice_all.mean()), 4),
               "dice_cascade_detected": round(float(frame.cascade_dice.mean()), 4),
               "dice_oracle_same_lesions": round(float(frame[frame.detected].oracle_dice.mean()), 4),
               "dice_oracle_all": round(float(frame.oracle_dice.mean()), 4),
               "bf1_cascade_detected": round(float(frame.cascade_bf1.mean()), 4),
               "bf1_oracle_all": round(float(frame.oracle_bf1.mean()), 4),
               "det_iou_median": round(float(frame.det_iou.median()), 4)}
    (out_dir / f"summary_{config['segmenter']['run']}{tag}_fp{fp_per_image:g}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary
