"""exp024: detectores entrenados solo con CBIS-DDSM aplicados, sin reentrenar, a la prueba oficial de VinDr-Mammo.

Pregunta: ¿se puede llevar el metodo a mamografias digitales de otro hospital (como SIME) sin
reentrenar? VinDr-Mammo es lo mas parecido que tenemos: digital, otra poblacion y, a diferencia de
CBIS-DDSM, con mamografias sin masa (3.763 de las 4.000 de prueba), asi que las falsas alarmas por
imagen se cuentan como en un programa de tamizaje.

Miembros: los cuatro detectores del conjunto de exp020 que nunca vieron VinDr-Mammo (exp013 si lo
vio y queda fuera). Cada uno solo, y los cuatro fusionados con volteo y WBF, como en exp020.
Referencia "reentrenado": exp003, el mismo Faster R-CNN entrenado con VinDr-Mammo.

Uso:  python -m pseudomass.descartados.deteccion.zero_shot_vindr
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MEMBERS = ("exp009_cascada_cbis", "exp010_d1_fpnv2", "exp010_d2_jitter", "exp012_det_effb5_mammoclip")


def run(device: str = "cuda", out_name: str = "exp024_cbis_a_vindr") -> dict:
    import pandas as pd
    import torch

    from pseudomass.config import Paths, load_yaml
    from pseudomass.deteccion import detector, ensemble

    paths = Paths.load()
    root = paths.outputs.parent if (paths.outputs.parent / "configs").exists() else Path.cwd()
    out = paths.outputs / "experiments" / out_name
    out.mkdir(parents=True, exist_ok=True)
    cache = paths.datasets["vindr_detection_1280"]
    index = pd.read_csv(cache / "index.csv", keep_default_na=False)
    test = detector.DetectionDataset(cache, index[index.role == "test"].to_dict("records"), train=False)
    gts = detector._gts(test)

    def metrics(preds) -> dict:
        res = {}
        for crit in ("center", "iou50"):
            table = detector.froc_table(preds, gts, crit)
            res[f"froc_{crit}"] = {str(k): round(v, 4) for k, v in table.items()}
            res[f"mean_sens_{crit}"] = round(float(np.mean(list(table.values()))), 4)
        res["ci95_center"] = {str(k): [round(a, 4), round(b, 4)] for k, (a, b) in
                              detector.froc_bootstrap(preds, gts, "center").items()}
        return res

    configs = {name: p for name, p in ensemble.candidates(root)}
    views = {}
    result = {"test_images": len(test), "test_masses": int(sum(len(g) for g in gts)), "members": list(MEMBERS), "single": {}}
    for name in MEMBERS:
        cfg = load_yaml(configs[name])
        # Mismo tamano con el que se entreno (1.536 px de lado mayor); torchvision reescala la cache de 1.280.
        model = detector.build_detector(cfg["model"], 1536).to(device)
        model.load_state_dict(torch.load(paths.outputs / "experiments" / name / "faster_rcnn_r50_fpn" / "best.pt",
                                         map_location=device))
        views[name] = ensemble.predict_tta(model, test, device, flip=True)
        result["single"][name] = metrics([v[0] for v in views[name]])
        print(f"[exp024] {name}: {result['single'][name]['mean_sens_center']}", flush=True)
        del model
        torch.cuda.empty_cache()
    result["ensemble"] = metrics(ensemble.fuse([views[n] for n in MEMBERS]))
    ref = paths.outputs / "experiments" / "exp003_detector_vindr" / "faster_rcnn_r50_fpn" / "eval_best" / "summary.json"
    if ref.exists():
        r = json.loads(ref.read_text())
        result["reentrenado_exp003"] = {k: r[k] for k in ("froc_center", "mean_sens_center", "froc_iou50", "mean_sens_iou50")}
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "single"}, indent=2))
    return result


if __name__ == "__main__":
    run()
