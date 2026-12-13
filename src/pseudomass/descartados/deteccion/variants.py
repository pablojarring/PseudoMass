"""Variantes compactas del conjunto para equipos de hospital (costo frente a exactitud).

Mismas reglas que el conjunto completo: calibracion, pesos y reajuste elegidos en
validacion; la prueba se mide una vez. `flip=False` quita el volteo en prueba (mitad de costo).
"""

from __future__ import annotations

import json

from pseudomass.deteccion import datos_yolo as data, wbf as F, reajuste as refine
from pseudomass.evaluacion import metricas as M

VARIANTS = {
    "compacto_1frcnn_1yolo": ["frcnn:exp022_top2_s3", "ultra:yolo11l_s0"],
    "compacto_2frcnn_1yolo": ["frcnn:exp022_top2_s3", "frcnn:exp022_top1_s3", "ultra:yolo11l_s0"],
    "solo_frcnn_mammoclip": ["frcnn:exp022_top2_s3"],
}


def run(device: str = "cuda") -> dict:
    from pseudomass.deteccion import detector

    g = {r: data.gts(r) for r in ("val", "test")}
    raw = F.load_members()
    seg = refine.load_segmenter(device)
    out = {}
    for tag, names in VARIANTS.items():
        for flip in (True, False):
            mem = {n: {r: [v[:1] if not flip else v for v in raw[n][r]] for r in raw[n]} for n in names}
            cal = {n: F.calibrate(m, F.platt(m, g["val"])) for n, m in mem.items()}
            w = {n: (1.0 if n.startswith("frcnn") else 0.5) for n in names}
            segd = {}
            for r in ("val", "test"):
                _, rows = data.rows(r)
                segd[r] = refine.segment_boxes(F.fuse(cal, names, w, r, 0.55), rows, device, top_k=3, seg=seg)
            ab = {(a, b): F.fitness(refine.apply(segd["val"], a, b), g["val"]) for a in (0.0, 0.5, 0.75, 1.0) for b in (0.0, 1.0)}
            a, b = max(ab, key=ab.get)
            p = refine.apply(segd["test"], a, b)
            s = M.coco_summary(p, g["test"])
            key = f"{tag}{'' if flip else '_sinvolteo'}"
            out[key] = {"members": names, "flip": flip, "alpha": a, "beta": b, "seg_top_k": 3,
                        "test_mAP50_95": round(s["mAP50_95"], 4), "test_mAP50": round(s["mAP50"], 4),
                        "test_sens_1fp": round(detector.froc_table(p, g["test"], "center")[1.0], 4)}
            print(key, out[key], flush=True)
    (F.ROOT / "outputs" / "variantes.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    run()
