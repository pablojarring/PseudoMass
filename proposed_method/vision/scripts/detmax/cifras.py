"""Recalcula cada cifra del documento y la guarda con su origen en latex/cifras.json.

Uso (desde BreastMassFeatureExtraction):
    PYTHONPATH=../TESIS/DETECTOR/src .venv/bin/python ../TESIS/DETECTOR/scripts/cifras.py
"""

import json
from pathlib import Path

import numpy as np

from detmax import data, fuse as F, metrics as M, refine
from detmax.cascade import load_final
from massfeat.detection import detector, ensemble

ROOT = Path(__file__).resolve().parents[1]
OUTS = ROOT / "outputs"


def row(p, g):
    s = M.coco_summary(p, g)
    fr = detector.froc_table(p, g, "center")
    return {"mAP50_95": round(s["mAP50_95"], 4), "mAP50": round(s["mAP50"], 4), "mAP75": round(s["mAP75"], 4),
            "sens_0.5fp": round(fr[0.5], 4), "sens_1fp": round(fr[1.0], 4), "sens_2fp": round(fr[2.0], 4)}


def main():
    g = data.gts("test")
    summ = json.loads((OUTS / "conjunto_heterogeneo" / "summary.json").read_text())
    raw = F.load_members()
    cal = {n: F.calibrate(m, tuple(summ["calibration"][n])) for n, m in raw.items()}
    fam = lambda n: n.split(":")[1].split("_")[0] if n.startswith("ultra") else "frcnn"  # noqa: E731
    fr = [n for n in cal if fam(n) == "frcnn"]
    yo = [n for n in cal if fam(n).startswith("yolo")]
    rt = [n for n in cal if fam(n) == "rtdetr"]
    w = {n: (1.0 if fam(n) == "frcnn" else 0.5) for n in cal}
    old = ensemble.load_fused("exp020_conjunto_final")["test"]
    final = load_final("conjunto_heterogeneo")["test"]
    old_seg = refine.load(OUTS / "refine_exp020" / "test.npz")
    grid020 = json.loads((OUTS / "refine_exp020" / "grid.json").read_text())
    best020 = max((k for k in grid020 if k.startswith("val_")), key=lambda k: 0.1 * grid020[k]["mAP50"] + 0.9 * grid020[k]["mAP50_95"])
    a020, b020 = float(best020.split("_a")[1].split("_b")[0]), float(best020.split("_b")[1])
    c = {
        "_origen": "TESIS/DETECTOR/outputs (conjunto_heterogeneo/summary.json, refine_exp020, predicciones) y "
                   "BreastMassFeatureExtraction/outputs/experiments/exp020_conjunto_final; prueba oficial CBIS-DDSM, 361 imagenes, 378 masas",
        "members_single_test": {n: row(F.fuse(raw, [n], {}, "test", 0.55), g) for n in raw},
        "ablation_test": {
            "A_best_single_frcnn": row(F.fuse(raw, ["frcnn:exp022_top2_s3"], {}, "test", 0.55), g),
            "B_previous_ensemble_exp020": row(old, g),
            "B2_previous_ensemble_plus_refine": row(refine.apply(old_seg, a020, b020), g) | {"alpha": a020, "beta": b020},
            "C_8frcnn_calibrated_wbf": row(F.fuse(cal, fr, w, "test", 0.55), g),
            "D_plus_yolo": row(F.fuse(cal, fr + yo, w, "test", 0.55), g),
            "E_plus_yolo_rtdetr": row(F.fuse(cal, fr + yo + rt, w, "test", 0.55), g),
            "F_final_plus_mask_refinement": row(final, g),
            "G_greedy_selection_variant": json.loads((OUTS / "ablacion_seleccion_voraz" / "summary.json").read_text())["test_final"],
        },
        "final_ci95": summ["test_final_ci95"],
        "chosen": {"n_members": len(summ["members"]), "iou_thr": summ["iou_thr"], "alpha": summ["alpha"], "beta": summ["beta"]},
        "val_final": {k: summ["val_final"][k] for k in ("mAP50_95", "mAP50")},
        "cascade": json.loads((OUTS / "conjunto_heterogeneo" / "cascade.json").read_text()),
        "benchmark": json.loads((OUTS / "benchmark.json").read_text()),
        "variants": json.loads((OUTS / "variantes.json").read_text()),
    }
    c["ablation_test"]["G_greedy_selection_variant"] = {k: c["ablation_test"]["G_greedy_selection_variant"][k] for k in ("mAP50_95", "mAP50", "mAP75")}
    # IC95 pareado (remuestreo de imagenes) de la diferencia final - exp020.
    rng = np.random.default_rng(0)
    diffs = {"mAP50_95": [], "mAP50": []}
    for _ in range(500):
        k = rng.integers(0, len(g), len(g))
        gg = [g[i] for i in k]
        sf, so = M.coco_summary([final[i] for i in k], gg), M.coco_summary([old[i] for i in k], gg)
        for m in diffs:
            diffs[m].append(sf[m] - so[m])
    c["paired_diff_final_vs_exp020"] = {m: {"mean": round(float(np.mean(v)), 4), "ci95": [round(float(np.percentile(v, 2.5)), 4),
                                                                                       round(float(np.percentile(v, 97.5)), 4)],
                                            "p_le_0": round(float(np.mean(np.array(v) <= 0)), 4)} for m, v in diffs.items()}
    (ROOT / "latex" / "cifras.json").write_text(json.dumps(c, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in c.items() if k in ("ablation_test", "paired_diff_final_vs_exp020", "final_ci95")}, indent=1))


if __name__ == "__main__":
    main()
