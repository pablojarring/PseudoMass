"""Entrena los miembros de una etapa (YOLOv11) y transformer (RT-DETR) a 1.536 px.

Aprendizaje por transferencia: se parte de los pesos COCO publicados por Ultralytics y se
ajusta toda la red a CBIS-DDSM. Aumentos pensados para mamografia: sin color (imagen en gris),
volteo horizontal (mama izquierda/derecha), escala moderada, sin rotaciones. La mejor epoca
la elige Ultralytics en **validacion** (fitness = 0,1 mAP50 + 0,9 mAP50-95); la prueba no se toca.
"""

from __future__ import annotations

import argparse
from pathlib import Path

MEMBERS = {
    # nombre: (pesos COCO, epocas, lote, optimizador, lr0)
    "yolo11x": ("yolo11x.pt", 150, 8, "auto", None),
    "yolo11l": ("yolo11l.pt", 150, 8, "auto", None),
    "rtdetr_x": ("rtdetr-x.pt", 100, 4, "AdamW", 1e-4),
}
AUG = dict(hsv_h=0.0, hsv_s=0.0, hsv_v=0.3, degrees=0.0, translate=0.1, scale=0.3, fliplr=0.5, flipud=0.0,
           mosaic=1.0, close_mosaic=15, mixup=0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("member", choices=sorted(MEMBERS))
    ap.add_argument("--data", default="/home/pdjarrin/Datasets/derived/cbis_yolo_1536/cbis_mass_1536.yaml")
    ap.add_argument("--project", default=str(Path(__file__).resolve().parents[2] / "outputs" / "members"))
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=1536)
    args = ap.parse_args()

    weights, epochs, batch, opt, lr0 = MEMBERS[args.member]
    if args.member.startswith("rtdetr"):
        from ultralytics import RTDETR as Model
    else:
        from ultralytics import YOLO as Model
    extra = {"lr0": lr0} if lr0 else {}
    name = f"{args.member}_s{args.seed}"
    Model(weights).train(data=args.data, epochs=epochs, imgsz=args.imgsz, batch=batch, optimizer=opt, device=args.device,
                         project=args.project, name=name, seed=args.seed, deterministic=False, workers=8, exist_ok=True,
                         patience=40, cos_lr=True, plots=True, amp=True, **AUG, **extra)


if __name__ == "__main__":
    main()
