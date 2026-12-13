"""Etapa final del bucle 3 (exp022): semillas de los ganadores, conjunto final, cascada y comparacion.

Se ejecuta cuando termina la busqueda evolutiva (exp017). Todo lo que se elige,
se elige en validacion; la prueba se mide aqui por primera vez para estos modelos.

1.  Las 3 mejores configuraciones de la busqueda (aptitud de validacion) se repiten
    con dos semillas mas; la corrida de la busqueda se mide en prueba con `det-eval`.
2.  Linea base con 3 semillas: exp009, exp011 al 100 % (semilla 2) y exp021 (semilla 3).
3.  Conjunto final: todos los detectores de CBIS-DDSM a 1.536 px ya entrenados son
    candidatos; seleccion voraz hacia delante en validacion, con volteo y WBF.
4.  Cascada a 1, 2 y 4 FP/img para el conjunto, y a 1 FP/img para cada semilla de la
    linea base y del mejor de la busqueda.
5.  Conjunto en el marco 640x640 frente a MassSeg (exp018).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def _cascade(cfg: Path, fp: float, preds=None, tag: str = "", save: bool = False) -> dict:
    """Cascada con el segmentador ganador (ConvNeXt-T + TTA) para todas las filas, sea cual sea su config."""
    import yaml

    from pseudomass.deteccion import cbis_cascade

    config = yaml.safe_load(Path(cfg).read_text())
    config["segmenter"] = {"config": "exp005_lab_segmentacion.yaml", "run": "r1_enc_convnext_t", "tta": True}
    base = next(d for d in Path(cfg).resolve().parents if (d / "exp005_lab_segmentacion.yaml").exists())
    tmp = base / f".final_{config['name']}.yaml"
    tmp.write_text(yaml.safe_dump(config, sort_keys=False))
    try:
        return cbis_cascade.evaluate(tmp, fp_per_image=fp, preds=preds, tag=tag, save_windows=save)
    finally:
        tmp.unlink()


def run(root: Path, gpus: list[int], per_gpu: int = 3, top: int = 3, seeds=(2, 3)) -> dict:
    import yaml

    from pseudomass.deteccion import ensemble, search
    from pseudomass.descartados.deteccion import massseg_repro

    root = Path(root)
    exp = root / "outputs" / "experiments"
    out = exp / "exp022_final"
    out.mkdir(parents=True, exist_ok=True)
    log = lambda m: (print(m, flush=True), open(out / "final.log", "a").write(m + "\n"))  # noqa: E731
    state = json.loads((exp / "exp017_busqueda" / "search_state.json").read_text())
    ranked = sorted((v for v in state["evaluated"].values() if v["fitness"] is not None), key=lambda v: -v["fitness"])
    winners = ranked[:top]
    log(f"ganadores: {[(w['name'], round(w['fitness'], 4), w['describe']) for w in winners]}")

    # 1) semillas extra de los ganadores (con prueba) y prueba de la corrida de la busqueda
    cfg_dir = root / "configs" / "experiments" / "exp022_final"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for k, w in enumerate(winners):
        for seed in seeds:
            name = f"exp022_top{k + 1}_s{seed}"
            path = cfg_dir / f"{name}.yaml"
            path.write_text(yaml.safe_dump(search.to_config(w["genome"], name, seed=seed, skip_test=False), sort_keys=False))
            if not (exp / name / "faster_rcnn_r50_fpn" / "summary.json").exists():
                jobs.append((name, path, search.need_mib(w["genome"])))
    search.Runner(root, gpus, per_gpu, log).run_all(jobs)
    for w in winners:
        cfg = root / "configs" / "experiments" / "exp017_busqueda" / f"{w['name']}.yaml"
        if not (exp / w["name"] / "faster_rcnn_r50_fpn" / "eval_best" / "summary.json").exists():
            subprocess.run([sys.executable, "-m", "pseudomass.cli", "det-eval", str(cfg)], cwd=root, check=True)

    def test_summary(name):
        run_dir = exp / name / "faster_rcnn_r50_fpn"
        f = run_dir / "eval_best" / "summary.json"
        return json.loads((f if f.exists() else run_dir / "summary.json").read_text())

    def cfg_of(name):
        for p in (root / "configs" / "experiments").glob(f"**/{name}.yaml"):
            return p
        raise FileNotFoundError(name)

    groups = {"baseline": ["exp009_cascada_cbis", "exp011_curva_det_f100_s2", "exp021_base_s3"]}
    for k, w in enumerate(winners):
        groups[f"top{k + 1}"] = [w["name"]] + [f"exp022_top{k + 1}_s{s}" for s in seeds]
    result = {"winners": [{"name": w["name"], "fitness": w["fitness"], "describe": w["describe"], "genome": w["genome"]}
                          for w in winners], "groups": {}}
    for g, names in groups.items():
        rows = []
        for n in names:
            s = test_summary(n)
            c = _cascade(cfg_of(n), 1.0, tag=f"_{n}")
            rows.append({"name": n, "mean_sens": s["mean_sens_center"], "sens_1fp": s["froc_center"]["1.0"],
                         "cascade_sens": c["sensitivity"], "dice_all": c["dice_cascade_all"],
                         "dice_detected": c["dice_cascade_detected"]})
        result["groups"][g] = {"runs": rows, **{k: [round(float(np.mean([r[k] for r in rows])), 4),
                                                     round(float(np.std([r[k] for r in rows])), 4)]
                                                  for k in ("mean_sens", "sens_1fp", "cascade_sens", "dice_all", "dice_detected")}}
        log(f"{g}: {result['groups'][g]}")
    (out / "summary.json").write_text(json.dumps(result, indent=2))

    # 3) conjunto final
    ens = ensemble.run(root, out_name="exp020_conjunto_final")
    result["ensemble"] = {k: v for k, v in ens.items() if k != "fused"}
    fused = ensemble.load_fused("exp020_conjunto_final")
    base_cfg = root / "configs" / "experiments" / "exp009_cascada_cbis.yaml"
    result["ensemble_cascade"] = {}
    for fp in (1.0, 2.0, 4.0):
        c = _cascade(base_cfg, fp, preds=fused, tag="_conjunto_final", save=(fp == 1.0))
        result["ensemble_cascade"][str(fp)] = c
    (out / "summary.json").write_text(json.dumps(result, indent=2, default=str))

    # 5) marco 640x640 frente a MassSeg
    cc = exp / "exp009_cascada_cbis" / "cascade"
    result["massseg_frame"] = massseg_repro.evaluate_ours(
        cc / "windows_r1_enc_convnext_t_conjunto_final_fp1.npz", cc / "per_lesion_r1_enc_convnext_t_conjunto_final_fp1.csv",
        exp / "exp018_massseg" / "nuestra_conjunto_final_640.json")
    (out / "summary.json").write_text(json.dumps(result, indent=2, default=str))
    log("etapa final terminada")
    return result


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--per-gpu", type=int, default=3)
    a = p.parse_args()
    run(Path(a.root).resolve(), [int(g) for g in a.gpus.split(",")], a.per_gpu)
