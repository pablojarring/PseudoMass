"""Dice de la cascada (detector -> segmentador ConvNeXt-T) con las predicciones del conjunto.

Reutiliza `massfeat.detection.cbis_cascade.evaluate` (exp009) para que el Dice sea el mismo
que el de la tesis: umbral fijado en validacion a 1 FP/img, ventana 3x desde la caja predicha,
Dice 0 a las masas no halladas ("todas") y Dice solo de las halladas.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP009 = Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/configs/experiments/exp009_cascada_cbis.yaml")


def load_final(out_name: str) -> dict:
    data = np.load(ROOT / "outputs" / out_name / "final_predictions.npz")
    out: dict = {}
    for key in data.files:
        role, i, field = key.split("_", 2)
        out.setdefault(role, {}).setdefault(int(i), {})[field] = data[key]
    return {role: [images[i] for i in sorted(images)] for role, images in out.items()}


def main(out_name: str = "conjunto_heterogeneo") -> None:
    from massfeat.detection import cbis_cascade

    preds = load_final(out_name)
    res = {fp: cbis_cascade.evaluate(EXP009, preds=preds, tag=f"_detmax_{out_name}", fp_per_image=fp) for fp in (1.0, 2.0)}
    (ROOT / "outputs" / out_name / "cascade.json").write_text(json.dumps({str(k): v for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
