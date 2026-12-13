"""Transferencia de los segmentadores de CBIS-DDSM a VinDr-Mammo (exp004).

Es `analysis.vindr_shift` generalizado: las ventanas de VinDr se construyen una
sola vez y se pasan por todos los modelos del experimento fuente, en lugar de
un solo modelo. Reutiliza sus piezas (`_vindr_patch`, `_box_agreement`,
`_central_component`) para que las cifras sean comparables con las de exp002.

Ademas desglosa por BI-RADS del hallazgo, densidad y tamano de imagen (que en
VinDr identifica el equipo), que es donde se esperaria ver el cambio de dominio.

Nada se escribe en la carpeta de exp002: los resultados van a la de este
experimento, y el de `unet_resnet34` debe reproducir el que exp002 ya tiene.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def vindr_windows(root: Path, size: int, context: float, workers: int = 32, limit: int | None = None):
    """Ventanas de todas las masas de VinDr y su caja anotada, en coordenadas de la ventana central."""
    import pandas as pd

    from pseudomass.evaluacion.analysis import _vindr_patch
    from pseudomass.segmentacion.segmentation import CROP

    findings = pd.read_csv(root / "finding_annotations.csv")
    findings = findings[findings.finding_categories.str.contains("Mass")]
    findings = findings.assign(
        path=[str(root / "images" / s / f"{i}.dicom") for s, i in zip(findings.study_id, findings.image_id)])
    findings = findings[findings.path.map(lambda p: Path(p).exists())].reset_index(drop=True)
    if limit:
        findings = findings.sample(limit, random_state=0).reset_index(drop=True)
    jobs = [(r.path, (int(r.ymin), int(r.xmin), int(r.ymax), int(r.xmax)), size, context)
            for r in findings.itertuples()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        built = list(pool.map(_vindr_patch, jobs, chunksize=4))
    offset = (size - CROP) // 2
    images = np.stack([b[0] for b in built])[:, offset : offset + CROP, offset : offset + CROP]
    boxes = [tuple(v - offset for v in b[1]) for b in built]
    return findings, images, boxes


def run(config_path, device: str = "cuda", smoke: bool = False, status=None, label: str = "exp004"):
    import pandas as pd
    import torch

    from pseudomass.config import Paths, load_yaml
    from pseudomass.evaluacion.analysis import _box_agreement, _bbox, _center, _central_component, _load
    from pseudomass.segmentacion.segmentation import load_patches
    from pseudomass.utils.gpu import report_status

    config = load_yaml(config_path)
    paths = Paths.load()
    source = Path(config_path).parent / config["source_experiment"]
    out_dir = paths.outputs / "experiments" / config["name"] / ("_smoke" if smoke else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    batch = int(config.get("batch_size", 8))
    window = config.get("window", {})

    started = time.time()
    findings, vindr_images, boxes = vindr_windows(
        paths.dataset("vindr_mammo"), int(window.get("size", 768)), float(window.get("context", 3.0)),
        limit=40 if smoke else None)
    print(f"[{label}] {len(findings)} masas de VinDr en {time.time() - started:.0f}s", flush=True)

    meta = findings[["study_id", "image_id", "finding_birads", "breast_density", "view_position",
                     "laterality", "height", "width"]].copy()
    meta["equipment_proxy"] = meta.height.astype(str) + "x" + meta.width.astype(str)
    meta.loc[~meta.equipment_proxy.isin(meta.equipment_proxy.value_counts().head(2).index),
             "equipment_proxy"] = "otro"

    all_rows, summaries = [], []
    for name in config["models"]:
        report_status(status, label, "segmentando", model=name)
        _, patch_dir, _, split, model = _load(source, name)
        model = model.to(device)

        def segment(images: np.ndarray) -> np.ndarray:
            out = []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for start in range(0, len(images), batch):
                    chunk = torch.from_numpy(images[start : start + batch].astype(np.float32) / 65535.0)
                    out.append((torch.sigmoid(model(chunk[:, None].to(device)).float()) > 0.5)
                               .cpu().numpy()[:, 0])
            return np.stack([_central_component(m) for m in np.concatenate(out)])

        test = split[split.split == "test"]
        if smoke:
            test = test.head(20)
        images, _, masks = load_patches(patch_dir, test.lesion_id)
        reference = segment(_center(images))
        rows = [{"model": name, "dataset": "cbis_ddsm (prueba)", **_box_agreement(p, _bbox(m))}
                for p, m in zip(reference, _center(masks) > 0)]

        predicted = segment(vindr_images)
        out_dir_model = out_dir / name
        out_dir_model.mkdir(exist_ok=True)
        vindr = pd.DataFrame([{"model": name, "dataset": "vindr_mammo", **_box_agreement(p, b)}
                              for p, b in zip(predicted, boxes)])
        pd.concat([vindr, meta.reset_index(drop=True)], axis=1).to_csv(
            out_dir_model / "vindr_per_lesion.csv", index=False)
        np.savez_compressed(out_dir_model / "vindr_examples.npz", images=vindr_images[:24],
                            predicted=predicted[:24], boxes=np.array(boxes[:24]))
        rows += vindr.to_dict("records")
        all_rows += rows
        frame = pd.DataFrame(rows)
        summary = frame.groupby("dataset").agg(
            n=("empty", "size"), sin_prediccion=("empty", "mean"), box_iou_mediana=("box_iou", "median"),
            box_iou_media=("box_iou", "mean"), dentro_de_la_caja=("inside_box", "mean"),
            llenado_de_la_caja=("box_fill", "mean")).round(3).reset_index().assign(model=name)
        summary.to_csv(out_dir_model / "shift.csv", index=False)
        summaries.append(summary)
        print(f"[{label}] {name}\n{summary.to_string(index=False)}", flush=True)
        del model
        torch.cuda.empty_cache()

    table = pd.concat(summaries, ignore_index=True)
    table.to_csv(out_dir / "summary.csv", index=False)

    # Desglose en VinDr: donde se nota el cambio de dominio.
    breakdown = []
    for name in config["models"]:
        per = pd.read_csv(out_dir / name / "vindr_per_lesion.csv")
        for column in ("finding_birads", "breast_density", "equipment_proxy", "view_position"):
            for value, group in per.groupby(column):
                breakdown.append({"model": name, "factor": column, "value": value, "n": len(group),
                                  "box_iou_mediana": round(group.box_iou.median(), 3),
                                  "sin_prediccion": round(group["empty"].mean(), 3)})
    pd.DataFrame(breakdown).to_csv(out_dir / "breakdown.csv", index=False)

    # Control: unet_resnet34 debe reproducir lo que exp002 ya midio.
    control = {}
    previous = paths.outputs / "experiments" / "exp002_segmentacion_roi_cbis" / "unet_resnet34" / "vindr_shift.csv"
    if previous.exists() and not smoke and "unet_resnet34" in config["models"]:
        old = pd.read_csv(previous).set_index("dataset")
        new = table[table.model == "unet_resnet34"].set_index("dataset")
        for dataset in old.index:
            control[dataset] = {"box_iou_mediana_exp002": float(old.loc[dataset, "box_iou_mediana"]),
                                "box_iou_mediana_exp004": float(new.loc[dataset, "box_iou_mediana"])}
    (out_dir / "control.json").write_text(json.dumps(control, indent=2), encoding="utf-8")
    report_status(status, label, "terminado" if not smoke else "humo_ok", control=control)
    return table
