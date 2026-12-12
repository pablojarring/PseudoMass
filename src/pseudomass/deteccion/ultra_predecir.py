"""Predicciones de un miembro Ultralytics (YOLOv11, RT-DETR), con volteo horizontal en inferencia.

Mismo formato que `pseudomass.deteccion.ensemble` (por imagen, una vista original y una espejo
devuelta a su sitio) y mismas coordenadas (pixeles de la cache de 1.536).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pseudomass import rutas

YOLO_ROOT = rutas.derivados("cbis_yolo_1536")


def predict(weights: Path, role: str, device: str = "0", imgsz: int = 1536, flip: bool = True) -> list[list[dict]]:
    import cv2

    from pseudomass.deteccion.datos_yolo import rows

    if "rtdetr" in str(weights):
        from ultralytics import RTDETR as Model
    else:
        from ultralytics import YOLO as Model
    model = Model(str(weights))
    _, rs = rows(role)
    out = []
    for r in rs:
        image = cv2.imread(str(YOLO_ROOT / "images" / role / f"{r['image_id']}.png"))
        views = []
        for mirrored in ([False, True] if flip else [False]):
            im = image[:, ::-1].copy() if mirrored else image
            res = model.predict(im, imgsz=imgsz, conf=0.001, iou=0.6, max_det=100, device=device, verbose=False)[0]
            boxes = res.boxes.xyxy.float().cpu().numpy()
            scores = res.boxes.conf.float().cpu().numpy()
            if mirrored:
                boxes = boxes.copy()
                boxes[:, [0, 2]] = image.shape[1] - boxes[:, [2, 0]]
            views.append({"boxes": boxes, "scores": scores})
        out.append(views)
    return out


def main() -> None:
    from pseudomass.deteccion.ensemble import _save

    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="carpeta en outputs/members, p. ej. yolo11x_s0")
    ap.add_argument("--device", default="0")
    ap.add_argument("--roles", nargs="+", default=["val"], choices=["val", "test"],
                    help="la linea base congelada se predijo en val y test; por defecto, solo validacion")
    args = ap.parse_args()
    root = rutas.campeon() / "outputs"
    weights = root / "members" / args.run / "weights" / "best.pt"
    preds = {role: predict(weights, role, args.device) for role in args.roles}
    (root / "predicciones").mkdir(exist_ok=True)
    _save(root / "predicciones" / f"{args.run}_tta.npz", preds)
    print("guardado", args.run)


if __name__ == "__main__":
    main()
