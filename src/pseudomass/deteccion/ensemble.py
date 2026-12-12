"""Conjunto de detectores con volteo en prueba y Weighted Boxes Fusion (bucle 3, exp020).

El oraculo de exp015 mostro que el detector genera una candidata para el 97 % de
las masas y que las que pierde quedan, en mediana, detras de 2-3 falsas alarmas
de su misma imagen: el problema es **ordenar**, no **encontrar**. Promediar las
puntuaciones de varios modelos reduce la varianza de cada uno y es la forma mas
barata de ordenar mejor.

*   Volteo horizontal en prueba (TTA): cada modelo ve la imagen y su espejo.
*   Fusion: Weighted Boxes Fusion (Solovyev et al., Image Vis. Comput. 2021). Las
    cajas que se solapan (IoU > umbral) se funden en una caja promedio ponderada por
    la puntuacion; la puntuacion fundida es la media, penalizada si pocos modelos
    vieron la caja.
*   Seleccion de miembros: hacia delante y voraz, **en validacion**, sobre la
    sensibilidad media 0,25-4 FP/img. La prueba solo se mide con el conjunto final.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def predict_tta(model, dataset, device, flip: bool = True) -> list[list[dict]]:
    """Por imagen, una lista de predicciones: la original y, si `flip`, la del espejo devuelta a su sitio."""
    import torch

    from pseudomass.deteccion.detector import _collate

    loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=False, num_workers=8, collate_fn=_collate)
    out = []
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for images, _ in loader:
            images = [im.to(device) for im in images]
            base = model(images)
            mirrored = model([im.flip(-1) for im in images]) if flip else [None] * len(images)
            for im, b, m in zip(images, base, mirrored):
                views = [{"boxes": b["boxes"].float().cpu().numpy(), "scores": b["scores"].float().cpu().numpy()}]
                if m is not None:
                    boxes = m["boxes"].float().cpu().numpy().copy()
                    width = im.shape[-1]
                    boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
                    views.append({"boxes": boxes, "scores": m["scores"].float().cpu().numpy()})
                out.append(views)
    return out


def wbf(views: list[dict], iou_thr: float = 0.55, skip: float = 0.001) -> dict:
    """Weighted Boxes Fusion de las predicciones de una imagen (una entrada por modelo o vista)."""
    from pseudomass.deteccion.detector import box_iou

    n_models = len(views)
    boxes = np.concatenate([v["boxes"] for v in views]) if views else np.zeros((0, 4))
    scores = np.concatenate([v["scores"] for v in views]) if views else np.zeros(0)
    keep = scores >= skip
    boxes, scores = boxes[keep], scores[keep]
    order = np.argsort(-scores)
    clusters, fused = [], []
    for i in order:
        if fused:
            ious = box_iou(boxes[i : i + 1], np.array(fused))[0]
            j = int(np.argmax(ious))
            if ious[j] > iou_thr:
                clusters[j].append(i)
                members = clusters[j]
                w = scores[members]
                fused[j] = (boxes[members] * w[:, None]).sum(0) / w.sum()
                continue
        clusters.append([i])
        fused.append(boxes[i].copy())
    out_boxes = np.array(fused, np.float32).reshape(-1, 4)
    out_scores = np.array([scores[c].mean() * min(len(c), n_models) / n_models for c in clusters], np.float32)
    return {"boxes": out_boxes, "scores": out_scores}


def fuse(member_preds: list[list[list[dict]]], iou_thr: float = 0.55) -> list[dict]:
    """`member_preds[m][i]`: vistas del modelo m en la imagen i. Devuelve una prediccion por imagen."""
    n_images = len(member_preds[0])
    return [wbf([v for m in member_preds for v in m[i]], iou_thr) for i in range(n_images)]


def candidates(root: Path) -> list[tuple[str, Path]]:
    """Detectores de CBIS-DDSM a 1.536 px ya entrenados: nombre y config."""
    import yaml

    from pseudomass import rutas

    cfgs = []
    for path in sorted((root / "configs" / "experiments").glob("**/*.yaml")):
        try:
            cfg = yaml.safe_load(path.read_text())
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(cfg, dict) or cfg.get("dataset") != "cbis_ddsm" or "model" not in cfg:
            continue
        if cfg.get("images", {}).get("cache") != "cbis_detection_1536" or not str(cfg["model"].get("arch", "")).startswith("fasterrcnn"):
            continue
        best = rutas.experimento(cfg["name"]) / "faster_rcnn_r50_fpn" / "best.pt"
        if best.exists():
            cfgs.append((cfg["name"], path))
    return cfgs


def run(root: Path, members: list[str] | None = None, device: str = "cuda", max_members: int = 8,
        out_name: str = "exp020_conjunto", flip: bool = True, iou_thr: float = 0.55, pool_top: int = 15,
        roles: tuple[str, ...] = ("val",)) -> dict:
    """Predice cada candidato (con TTA) y elige miembros en validacion. Con `"test"` en `roles` ademas predice y mide la
    prueba de CBIS-DDSM, como se hizo en octubre para la linea base congelada."""
    import pandas as pd
    import torch

    from pseudomass.config import Paths, load_yaml
    from pseudomass.deteccion import detector

    root = Path(root)
    paths = Paths.load()
    out = paths.outputs / "experiments" / out_name
    out.mkdir(parents=True, exist_ok=True)
    cache = paths.datasets["cbis_detection_1536"]
    index = pd.read_csv(cache / "index.csv", keep_default_na=False)
    parts = {r: detector.DetectionDataset(cache, index[index.role == r].to_dict("records"), train=False) for r in roles}
    gts = {r: detector._gts(d) for r, d in parts.items()}
    pool = candidates(root)
    if members:
        pool = [c for c in pool if c[0] in members]
        faltan = sorted(set(members) - {n for n, _ in pool})
        if faltan:
            raise FileNotFoundError(f"sin `best.pt` o sin config: {', '.join(faltan)}")
    store = out / "predicciones"
    store.mkdir(exist_ok=True)
    preds = {}
    for name, cfg_path in pool:
        f = store / f"{name}{'_tta' if flip else ''}.npz"
        if f.exists():
            preds[name] = _load(f)
            continue
        cfg = load_yaml(cfg_path)
        model = detector.build_detector(cfg["model"], 1536).to(device)
        model.load_state_dict(torch.load(paths.outputs / "experiments" / name / "faster_rcnn_r50_fpn" / "best.pt",
                                         map_location=device))
        preds[name] = {r: predict_tta(model, d, device, flip) for r, d in parts.items()}
        _save(f, preds[name])
        del model
        torch.cuda.empty_cache()
        print(f"[conjunto] predicho {name}", flush=True)

    def score(names, role="val"):
        fused = fuse([preds[n][role] for n in names], iou_thr)
        return detector.mean_sensitivity(fused, gts[role], "center"), fused

    single = {n: round(score([n])[0], 4) for n in preds}
    # La seleccion voraz solo considera los `pool_top` mejores por separado (en validacion): menos
    # grados de libertad para sobreajustar los 188 casos de validacion, y menos tiempo.
    shortlist = sorted(single, key=lambda n: -single[n])[:pool_top]
    chosen, best = [], -1.0
    while len(chosen) < max_members:
        trial = {n: score(chosen + [n])[0] for n in shortlist if n not in chosen}
        if not trial:
            break
        name, value = max(trial.items(), key=lambda kv: kv[1])
        if value <= best + 1e-4:
            break
        chosen.append(name)
        best = value
        print(f"[conjunto] + {name}: val {value:.4f}", flush=True)
    result = {"members": chosen, "val_mean_sens_center": round(best, 4), "single_val_tta": single, "flip": flip,
              "iou_thr": iou_thr, "pool_top": pool_top, "candidates": len(preds)}
    fused = {r: score(chosen, r)[1] for r in roles}
    for crit in ("center", "iou50") if "test" in roles else ():
        result[f"test_froc_{crit}"] = {str(k): round(v, 4) for k, v in detector.froc_table(fused["test"], gts["test"], crit).items()}
        result[f"test_mean_sens_{crit}"] = round(float(np.mean(list(result[f"test_froc_{crit}"].values()))), 4)
    if "test" in roles:
        result["test_ci95_center"] = {str(k): [round(a, 4), round(b, 4)] for k, (a, b) in
                                      detector.froc_bootstrap(fused["test"], gts["test"], "center").items()}
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(out / "fused_predictions.npz", **{f"{r}_{i}_{k}": v for r in fused for i, p in enumerate(fused[r])
                                                          for k, v in p.items()})
    print(json.dumps(result, indent=2))
    return result | {"fused": fused}


def _save(path: Path, preds: dict) -> None:
    flat = {}
    for role, images in preds.items():
        for i, views in enumerate(images):
            for v, p in enumerate(views):
                flat[f"{role}|{i}|{v}|boxes"] = p["boxes"]
                flat[f"{role}|{i}|{v}|scores"] = p["scores"]
    np.savez_compressed(path, **flat)


def _load(path: Path) -> dict:
    data = np.load(path)
    out: dict = {}
    for key in data.files:
        role, i, v, field = key.split("|")
        out.setdefault(role, {}).setdefault(int(i), {}).setdefault(int(v), {})[field] = data[key]
    return {role: [[views[v] for v in sorted(views)] for _, views in sorted(images.items())] for role, images in out.items()}


def load_fused(out_name: str = "exp020_conjunto") -> dict:
    """Predicciones fundidas guardadas, en el formato que espera cbis_cascade.evaluate(preds=...)."""
    from pseudomass.config import Paths

    data = np.load(Paths.load().outputs / "experiments" / out_name / "fused_predictions.npz")
    out: dict = {}
    for key in data.files:
        role, i, field = key.split("_", 2)
        out.setdefault(role, {}).setdefault(int(i), {})[field] = data[key]
    return {role: [images[i] for i in sorted(images)] for role, images in out.items()}


def main() -> None:
    import argparse
    import os

    from pseudomass.config import REPO_ROOT

    ap = argparse.ArgumentParser(description="Predicciones con volteo de los Faster R-CNN (formato que lee `wbf`) y su seleccion voraz en validacion.")
    ap.add_argument("--miembros", nargs="+", required=True)
    ap.add_argument("--out-name", default="exp020_conjunto_final", help="carpeta dentro de los experimentos")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--roles", nargs="+", default=["val"], choices=["val", "test"], help="la linea base congelada se predijo en octubre en val y test")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    run(REPO_ROOT, members=a.miembros, out_name=a.out_name, roles=tuple(a.roles))


if __name__ == "__main__":
    main()
