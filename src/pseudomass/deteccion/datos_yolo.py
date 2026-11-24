"""Exporta la cache CBIS-DDSM de 1.536 px a formato YOLO sin cambiar el tamano.

Las imagenes PNG tienen exactamente los pixeles de la cache, asi que las cajas que
predigan YOLO y RT-DETR quedan en las mismas coordenadas que las de los Faster R-CNN
y se pueden fundir sin reescalar. La particion es la de exp002 (por paciente).
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def _export(job):
    import cv2

    src, dst = job
    image = np.load(src).astype(np.float32) / 65535.0
    cv2.imwrite(dst, (image * 255).round().astype(np.uint8))


def rows(role: str):
    """Filas de la cache en el mismo orden que usa pseudomass (y por tanto los .npz de exp020)."""
    import pandas as pd

    from pseudomass.config import Paths

    cache = Paths.load().datasets["cbis_detection_1536"]
    index = pd.read_csv(cache / "index.csv", keep_default_na=False)
    return cache, index[index.role == role].to_dict("records")


def gts(role: str) -> list[np.ndarray]:
    from pseudomass.deteccion import detector

    cache, r = rows(role)
    return detector._gts(detector.DetectionDataset(cache, r, train=False))


def export(out_root: Path, workers: int = 24) -> Path:
    import pandas as pd

    from pseudomass.config import Paths

    cache = Paths.load().datasets["cbis_detection_1536"]
    index = pd.read_csv(cache / "index.csv", keep_default_na=False)
    out_root = Path(out_root)
    jobs = []
    for r in index.itertuples():
        (out_root / "images" / r.role).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / r.role).mkdir(parents=True, exist_ok=True)
        lines = []
        for m in json.loads(r.masses):
            x0, y0, x1, y1 = (np.array(m["box"]) * float(r.scale)).tolist()
            x0, x1 = np.clip([x0, x1], 0, r.cache_w)
            y0, y1 = np.clip([y0, y1], 0, r.cache_h)
            cx, cy = (x0 + x1) / 2 / r.cache_w, (y0 + y1) / 2 / r.cache_h
            w, h = max(x1 - x0, 2) / r.cache_w, max(y1 - y0, 2) / r.cache_h
            lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        (out_root / "labels" / r.role / f"{r.image_id}.txt").write_text("\n".join(lines) + "\n")
        dst = out_root / "images" / r.role / f"{r.image_id}.png"
        if not dst.exists():
            jobs.append((str(cache / f"{r.image_id}.npy"), str(dst)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_export, jobs, chunksize=8))
    yaml_path = out_root / "cbis_mass_1536.yaml"
    yaml_path.write_text(f"path: {out_root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: mass\n")
    return yaml_path


if __name__ == "__main__":
    import sys

    print(export(Path(sys.argv[1])))
