"""Reproduccion de MassSeg-Framework bajo el protocolo de esta tesis (bucle 3, exp018).

MassSeg-Framework (Zambrano, Perez-Perez et al., Life 2026, doi:10.3390/life16040653)
es el antecedente del grupo: YOLOv11-nano sobre la mamografia reducida a 640x640,
umbral de confianza 0,4, y un contorno activo de Chan-Vese (mu=3, lambda1=lambda2=1,
nu=0, circulo inicial de radio 40 px en el centro de la caja, 436 iteraciones)
sobre la caja recortada tras CLAHE y mediana 3x3. Informa Dice medio 0,700 en CBIS-DDSM,
con una particion 70/30 propia por imagen.

Sus cifras no se pueden poner junto a las nuestras porque el protocolo cambia el
numero. Aqui se corre **su metodo** con **nuestra** particion (agrupada por
paciente, prueba oficial) y se miden las dos cascadas con las **dos reglas**:

*   regla MassSeg: Dice medio solo sobre las masas detectadas;
*   regla de esta tesis: Dice medio sobre todas las masas, las no detectadas valen 0.

Las dos cascadas se miden en el mismo marco (la mamografia a 640x640, como en
MassSeg), comparando la mascara predicha con la mascara anotada de la masa.

Se respeta la configuracion publicada. Donde el articulo no da un detalle se elige lo
estandar y se declara: CLAHE de OpenCV con clipLimit 2 y teselas 8x8; Chan-Vese de
scikit-image; la region de la masa es la fase que contiene el centro de la caja.
Una masa cuenta como detectada si una caja la acierta con IoU >= 0,5 (el criterio
de MassSeg) y, aparte, con el criterio del centro (el de esta tesis).
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SIZE = 640
PAPER_HYP = dict(lr0=0.000480736, lrf=0.157264, weight_decay=0.000318486, box=0.0473327, cls=0.794108,
                 scale=0.311104, translate=0.0104767, mosaic=0.456487)


# --- datos YOLO ----------------------------------------------------------------------
def _export(job):
    import cv2

    src, dst = job
    image = np.load(src).astype(np.float32) / 65535.0
    cv2.imwrite(dst, (cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA) * 255).round().astype(np.uint8))


def export(out_root: Path, workers: int = 24) -> Path:
    """Mamografias de la cache del detector a 640x640 (sin conservar proporcion, como MassSeg) y etiquetas YOLO."""
    import pandas as pd

    from pseudomass.config import Paths

    paths = Paths.load()
    cache = paths.datasets["cbis_detection_1536"]
    index = pd.read_csv(cache / "index.csv", keep_default_na=False)
    out_root = Path(out_root)
    jobs = []
    for r in index.itertuples():
        split = {"train": "train", "val": "val", "test": "test"}[r.role]
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)
        lines = []
        for m in json.loads(r.masses):
            x0, y0, x1, y1 = (np.array(m["box"]) * float(r.scale)).tolist()
            cx, cy = (x0 + x1) / 2 / r.cache_w, (y0 + y1) / 2 / r.cache_h
            w, h = (x1 - x0) / r.cache_w, (y1 - y0) / r.cache_h
            lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        (out_root / "labels" / split / f"{r.image_id}.txt").write_text("\n".join(lines) + "\n")
        dst = out_root / "images" / split / f"{r.image_id}.png"
        if not dst.exists():
            jobs.append((str(cache / f"{r.image_id}.npy"), str(dst)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_export, jobs, chunksize=8))
    yaml_path = out_root / "cbis_mass.yaml"
    yaml_path.write_text(f"path: {out_root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: mass\n")
    return yaml_path


def train_yolo(data_yaml: Path, project: Path, name: str, paper: bool = True, epochs: int = 200, seed: int = 0):
    """YOLOv11-nano con la configuracion publicada (o con la de Ultralytics por defecto)."""
    from ultralytics import YOLO

    model = YOLO("yolo11n.pt")
    hyp = PAPER_HYP if paper else {}
    model.train(data=str(data_yaml), epochs=epochs, imgsz=SIZE, batch=16, optimizer="Adam" if paper else "auto",
                project=str(project), name=name, seed=seed, deterministic=False, workers=8, exist_ok=True,
                multi_scale=0.5 if paper else 0.0, plots=False, verbose=False, **hyp)
    return Path(project) / name / "weights" / "best.pt"


# --- segmentacion de MassSeg -------------------------------------------------------------
def chan_vese_roi(image640: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Mascara 640x640 de una caja: CLAHE + mediana 3x3 + Chan-Vese con circulo inicial de radio 40."""
    import cv2
    from skimage.segmentation import chan_vese

    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(SIZE, max(x1, x0 + 2)), min(SIZE, max(y1, y0 + 2))
    roi = image640[y0:y1, x0:x1]
    roi = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(roi)
    roi = cv2.medianBlur(roi, 3).astype(np.float64) / 255.0
    h, w = roi.shape
    yy, xx = np.mgrid[0:h, 0:w]
    init = 40.0 - np.hypot(yy - h / 2, xx - w / 2)  # positivo dentro del circulo
    seg = chan_vese(roi, mu=3, lambda1=1, lambda2=1, max_num_iter=436, dt=0.5, init_level_set=init)
    if not seg[min(h - 1, h // 2), min(w - 1, w // 2)]:
        seg = ~seg  # la fase de la masa es la que contiene el centro de la caja
    out = np.zeros((SIZE, SIZE), bool)
    out[y0:y1, x0:x1] = seg
    return out


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 1.0


def _gt640(job):
    """Mascara anotada de una masa en el marco 640x640 de su mamografia."""
    import cv2
    import pydicom

    mask_path, h, w = job
    m = pydicom.dcmread(mask_path).pixel_array > 0
    if m.shape != (h, w):
        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return cv2.resize(m.astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) > 0


def _segment_job(job):
    image_path, boxes = job
    import cv2

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    return [chan_vese_roi(image, b) for b in boxes]


def gt_masks(role: str, workers: int = 24) -> dict:
    """lesion_id -> mascara anotada a 640x640, para las imagenes de `role`."""
    import pandas as pd

    from pseudomass.config import Paths

    paths = Paths.load()
    cache = paths.datasets["cbis_detection_1536"]
    index = pd.read_csv(cache / "index.csv", keep_default_na=False)
    patches = pd.read_csv(paths.datasets["cbis_ddsm_patches"] / "index.csv", dtype=str, keep_default_na=False)
    mask_of = patches.set_index("lesion_id").mask_path
    jobs, ids = [], []
    for r in index[index.role == role].itertuples():
        for m in json.loads(r.masses):
            jobs.append((mask_of[m["lesion_id"]], int(r.height), int(r.width)))
            ids.append(m["lesion_id"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        masks = list(pool.map(_gt640, jobs, chunksize=4))
    return dict(zip(ids, masks))


# --- evaluacion comun de las dos cascadas ------------------------------------------------
def _gt_boxes640(row) -> tuple[list, np.ndarray]:
    found = json.loads(row["masses"])
    sx, sy = SIZE / float(row["width"]), SIZE / float(row["height"])
    boxes = np.array([[m["box"][0] * sx, m["box"][1] * sy, m["box"][2] * sx, m["box"][3] * sy] for m in found],
                     np.float32).reshape(-1, 4)
    return [m["lesion_id"] for m in found], boxes


def _match(pred_boxes, scores, gts, criterion):
    """Por masa, el indice de la deteccion de mayor puntuacion que la acierta (o -1)."""
    from pseudomass.deteccion import detector

    hits = detector.hit_matrix(pred_boxes, gts, criterion)
    out = []
    for j in range(len(gts)):
        out.append(int(np.argmax(np.where(hits[:, j], scores, -np.inf))) if hits[:, j].any() else -1)
    fp = int((~hits.any(axis=1)).sum()) if len(gts) else len(pred_boxes)
    return out, fp


def yolo_predictions(weights: Path, role: str, data_root: Path, max_det: int = 10) -> dict:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    folder = Path(data_root) / "images" / role
    files = sorted(folder.glob("*.png"))
    out = {}
    for k in range(0, len(files), 64):
        for f, r in zip(files[k : k + 64], model.predict([str(f) for f in files[k : k + 64]], imgsz=SIZE, conf=0.001,
                                                          iou=0.5, max_det=max_det, verbose=False)):
            out[f.stem] = {"boxes": r.boxes.xyxy.cpu().numpy(), "scores": r.boxes.conf.cpu().numpy()}
    return out


def _val_threshold(preds: dict, index, fp_per_image: float = 1.0) -> float:
    from pseudomass.deteccion import detector

    rows = index[index.role == "val"].to_dict("records")
    p = [preds[r["image_id"]] for r in rows]
    g = [_gt_boxes640(r)[1] for r in rows]
    _, fp_scores = detector.froc_inputs(p, g, "center")
    fps = np.sort(np.concatenate(fp_scores))[::-1]
    allowed = int(np.floor(fp_per_image * len(rows)))
    return float(fps[allowed]) if allowed < len(fps) else 0.0


def evaluate_massseg(weights: Path, data_root: Path, out_dir: Path, workers: int = 32) -> dict:
    """MassSeg (YOLOv11n + Chan-Vese) en la prueba oficial, con las dos reglas y dos puntos de operacion."""
    import pandas as pd

    from pseudomass.config import Paths

    paths = Paths.load()
    index = pd.read_csv(paths.datasets["cbis_detection_1536"] / "index.csv", keep_default_na=False)
    preds = {r: yolo_predictions(weights, r, data_root) for r in ("val", "test")}
    thresholds = {"conf_0.4_articulo": 0.4, "1fp_validacion": _val_threshold(preds["val"], index, 1.0)}
    gt = gt_masks("test", workers)
    test = index[index.role == "test"].to_dict("records")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"weights": str(weights), "thresholds": thresholds}
    for op, thr in thresholds.items():
        jobs, rows, n_fp = [], [], {"center": 0, "iou50": 0}
        for r in test:
            p = preds["test"][r["image_id"]]
            keep = p["scores"] >= thr
            boxes, scores = p["boxes"][keep], p["scores"][keep]
            ids, gts = _gt_boxes640(r)
            match = {}
            for crit in ("center", "iou50"):
                match[crit], fp = _match(boxes, scores, gts, crit)
                n_fp[crit] += fp
            for j, lid in enumerate(ids):
                rows.append({"lesion_id": lid, "det_center": match["center"][j] >= 0, "det_iou50": match["iou50"][j] >= 0,
                             "k": match["iou50"][j] if match["iou50"][j] >= 0 else match["center"][j]})
            jobs.append((str(Path(data_root) / "images" / "test" / f"{r['image_id']}.png"),
                         [boxes[row["k"]] for row in rows[len(rows) - len(ids):] if row["k"] >= 0]))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            seg_lists = list(pool.map(_segment_job, jobs, chunksize=2))
        k = 0
        segs = iter([s for lst in seg_lists for s in lst])
        for row in rows:
            if row["k"] >= 0:
                row["dice"] = _dice(next(segs), gt[row["lesion_id"]])
            else:
                row["dice"] = np.nan
            k += 1
        frame = pd.DataFrame(rows)
        frame.to_csv(out_dir / f"per_lesion_massseg_{op}.csv", index=False)
        res = {"fp_per_image_test": {c: round(v / len(test), 3) for c, v in n_fp.items()}}
        for crit in ("center", "iou50"):
            det = frame[f"det_{crit}"]
            dice = frame.dice.where(det)
            res[crit] = {"sensitivity": round(float(det.mean()), 4),
                         "dice_detected_regla_massseg": round(float(dice.mean()), 4),
                         "dice_all_regla_tesis": round(float(dice.fillna(0).mean()), 4)}
        summary[op] = res
    (out_dir / "summary_massseg.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def _paste(prob512: np.ndarray, box, height: int, width: int) -> np.ndarray:
    """Mascara del segmentador de la cascada llevada al marco 640x640 de la mamografia."""
    import cv2

    x0, y0, x1, y1 = box
    side = max(int(round(max(y1 - y0, x1 - x0) * 3.0)), 64)
    top, left = int((y0 + y1) // 2 - side // 2), int((x0 + x1) // 2 - side // 2)
    inner = side * 512 / 768
    t, l = top + (side - inner) / 2, left + (side - inner) / 2
    sx, sy = SIZE / width, SIZE / height
    x_a, y_a, x_b, y_b = l * sx, t * sy, (l + inner) * sx, (t + inner) * sy
    w, h = max(1, int(round(x_b - x_a))), max(1, int(round(y_b - y_a)))
    small = cv2.resize(prob512.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
    out = np.zeros((SIZE, SIZE), bool)
    xa, ya = int(round(x_a)), int(round(y_a))
    cx0, cy0 = max(0, xa), max(0, ya)
    cx1, cy1 = min(SIZE, xa + w), min(SIZE, ya + h)
    if cx1 > cx0 and cy1 > cy0:
        out[cy0:cy1, cx0:cx1] = small[cy0 - ya : cy1 - ya, cx0 - xa : cx1 - xa]
    return out


def evaluate_ours(windows: Path, per_lesion: Path, out_path: Path, workers: int = 32) -> dict:
    """Nuestra cascada en el mismo marco 640x640, con las dos reglas (centro e IoU >= 0,5)."""
    import pandas as pd

    from pseudomass.config import Paths

    paths = Paths.load()
    index = pd.read_csv(paths.datasets["cbis_detection_1536"] / "index.csv", keep_default_na=False)
    size_of = {r.image_id: (int(r.height), int(r.width)) for r in index.itertuples()}
    gt = gt_masks("test", workers)
    w = np.load(windows)
    frame = pd.read_csv(per_lesion)
    sel = w["kind"] == "cascade"
    dice = {}
    for lid, prob, box in zip(w["lesion_id"][sel], w["prob"][sel], w["box"][sel]):
        image_id = lid.rsplit("_", 1)[0]
        h, wd = size_of[image_id]
        dice[lid] = _dice(_paste(prob.astype(np.float32) / 255.0, box, h, wd), gt[lid])
    frame["dice640"] = frame.lesion_id.map(dice)
    frame["det_iou50"] = frame.detected & (frame.det_iou >= 0.5)
    res = {}
    for crit, det in (("center", frame.detected), ("iou50", frame.det_iou50)):
        d = frame.dice640.where(det)
        res[crit] = {"sensitivity": round(float(det.mean()), 4),
                     "dice_detected_regla_massseg": round(float(d.mean()), 4),
                     "dice_all_regla_tesis": round(float(d.fillna(0).mean()), 4)}
    Path(out_path).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res
