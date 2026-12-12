"""Conjunto heterogeneo: calibracion por miembro, WBF ponderado, seleccion voraz y reajuste por mascara.

Etapas (todas las elecciones en **validacion**; la prueba se mide una vez al final):
1.  Calibracion de Platt por miembro: cada familia (Faster R-CNN, YOLO, RT-DETR) puntua en
    escalas distintas; una logistica sobre logit(puntuacion) -> acierto (IoU >= 0,5) las lleva a
    probabilidad comparable. Es monotona, asi que no cambia el orden dentro de un miembro.
2.  Weighted Boxes Fusion (Solovyev et al. 2021) con un peso por miembro.
3.  Seleccion en validacion de las familias que entran, su peso y el IoU de WBF, con aptitud
    0,1 mAP50 + 0,9 mAP50-95 (la de Ultralytics/COCO).
4.  Reajuste de las cajas fundidas con la mascara del segmentador (`refine.py`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pseudomass.evaluacion import metricas as M
from pseudomass import rutas

ROOT = rutas.campeon()  # carpeta del conjunto heterogeneo (antes, la raiz del repositorio DETECTOR)
FRCNN_STORE = rutas.experimento("exp020_conjunto_final") / "predicciones"


def fitness(preds, gts) -> float:
    s = M.coco_summary(preds, gts)
    return 0.1 * s["mAP50"] + 0.9 * s["mAP50_95"]


def load_members(frcnn_top: int = 8) -> dict:
    """Predicciones con volteo de los Faster R-CNN de la tesis (los `frcnn_top` mejores en val) y de los nuevos."""
    from pseudomass.deteccion.ensemble import _load

    single = json.loads((FRCNN_STORE.parent / "summary.json").read_text())["single_val_tta"]
    best = sorted(single, key=lambda n: -single[n])[:frcnn_top]
    members = {f"frcnn:{n}": _load(FRCNN_STORE / f"{n}_tta.npz") for n in best}
    for f in sorted((ROOT / "outputs" / "predicciones").glob("*_tta.npz")):
        members[f"ultra:{f.stem[:-4]}"] = _load(f)
    return members


def platt(member: dict, gts: list[np.ndarray]) -> tuple[float, float]:
    """(a, b) de sigmoid(a * logit(s) + b) ajustados en validacion."""
    from sklearn.linear_model import LogisticRegression

    x, y = [], []
    for views, g in zip(member["val"], gts):
        for v in views:
            s = np.clip(v["scores"], 1e-4, 1 - 1e-4)
            hit = M.box_iou(v["boxes"], g).max(1) >= 0.5 if len(g) else np.zeros(len(s), bool)
            x.append(np.log(s / (1 - s)))
            y.append(hit)
    x, y = np.concatenate(x)[:, None], np.concatenate(y)
    lr = LogisticRegression(C=1e3).fit(x, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def calibrate(member: dict, ab: tuple[float, float]) -> dict:
    a, b = ab
    out = {}
    for role, images in member.items():
        out[role] = []
        for views in images:
            new = []
            for v in views:
                s = np.clip(v["scores"], 1e-4, 1 - 1e-4)
                new.append({"boxes": v["boxes"], "scores": (1 / (1 + np.exp(-(a * np.log(s / (1 - s)) + b)))).astype(np.float32)})
            out[role].append(new)
    return out


def wbf(views: list[dict], weights: list[float], iou_thr: float = 0.55, skip: float = 1e-3) -> dict:
    """WBF con peso por vista; puntuacion = suma ponderada / suma de pesos de todos los modelos."""
    boxes = np.concatenate([v["boxes"] for v in views]).reshape(-1, 4)
    scores = np.concatenate([v["scores"] for v in views])
    w = np.concatenate([np.full(len(v["scores"]), wt, np.float32) for v, wt in zip(views, weights)])
    keep = scores >= skip
    boxes, scores, w = boxes[keep], scores[keep], w[keep]
    order = np.argsort(-scores * w)
    clusters, fused = [], []
    for i in order:
        if fused:
            ious = M.box_iou(boxes[i : i + 1], np.array(fused))[0]
            j = int(np.argmax(ious))
            if ious[j] > iou_thr:
                clusters[j].append(i)
                c = clusters[j]
                sw = scores[c] * w[c]
                fused[j] = (boxes[c] * sw[:, None]).sum(0) / sw.sum()
                continue
        clusters.append([i])
        fused.append(boxes[i].copy())
    total = float(sum(weights))
    out_scores = [min(float((scores[c] * w[c]).sum()) / total, 1.0) for c in clusters]
    return {"boxes": np.array(fused, np.float32).reshape(-1, 4), "scores": np.array(out_scores, np.float32)}


def fuse(members: dict, names: list[str], weights: dict, role: str, iou_thr: float) -> list[dict]:
    n = len(members[names[0]][role])
    out = []
    for i in range(n):
        views, ws = [], []
        for name in names:
            for v in members[name][role][i]:
                views.append(v)
                ws.append(weights.get(name, 1.0) / len(members[name][role][i]))
        out.append(wbf(views, ws, iou_thr))
    return out


def run(out_name: str = "conjunto_heterogeneo", device: str = "cuda", roles: tuple[str, ...] = ("val",)) -> dict:
    """Elige el conjunto en validacion y guarda sus predicciones. `roles=("val", "test")` ademas lee la prueba de CBIS-DDSM
    (asi se hizo la linea base congelada, en octubre); con `("val",)` no se toca."""
    from pseudomass.deteccion import detector

    from pseudomass.deteccion import datos_yolo as data, reajuste as refine

    out = ROOT / "outputs" / out_name
    out.mkdir(parents=True, exist_ok=True)
    gts = {r: data.gts(r) for r in roles}
    raw = {n: {r: m[r] for r in roles} for n, m in load_members().items()}
    cal = {n: platt(m, gts["val"]) for n, m in raw.items()}
    members = {n: calibrate(m, cal[n]) for n, m in raw.items()}

    report = {"calibration": cal, "single": {}}
    for n in members:
        p = fuse(members, [n], {}, "val", 0.55)
        report["single"][n] = {"val_fitness": round(fitness(p, gts["val"]), 4)}
        print(f"[solo] {n}: {report['single'][n]}", flush=True)

    # 3. Seleccion por familias en validacion. La voraz miembro a miembro (Caruana et al. 2004) se
    #    queda con un solo Faster R-CNN: con 188 imagenes de validacion las diferencias entre
    #    conjuntos parecidos (~0,01) son del orden del ruido. Elegir entre pocas opciones
    #    razonadas (que familias entran y con que peso) tiene menos grados de libertad.
    fam = lambda n: n.split(":")[1].split("_")[0] if n.startswith("ultra") else "frcnn"  # noqa: E731
    by_fam = {}
    for n in members:
        by_fam.setdefault(fam(n), []).append(n)
    options = {"frcnn": ["frcnn"], "frcnn+yolo": ["frcnn", "yolo11l", "yolo11x"],
               "frcnn+yolo+rtdetr": ["frcnn", "yolo11l", "yolo11x", "rtdetr"]}
    grid, best_cfg = [], (-1.0, None, None, None)
    for tag, fams in options.items():
        names = [n for f in fams for n in by_fam.get(f, [])]
        for w_new in (0.25, 0.5, 1.0):
            if tag == "frcnn" and w_new != 1.0:
                continue
            weights = {n: (1.0 if fam(n) == "frcnn" else w_new) for n in names}
            for iou_thr in (0.45, 0.55, 0.65):
                v = fitness(fuse(members, names, weights, "val", iou_thr), gts["val"])
                grid.append({"families": tag, "w_new": w_new, "iou_thr": iou_thr, "val_fitness": round(v, 4)})
                print(f"[familias] {tag} w={w_new} iou={iou_thr}: val {v:.4f}", flush=True)
                if v > best_cfg[0] + 1e-4:
                    best_cfg = (v, names, weights, iou_thr)
    _, chosen, weights, iou_thr = best_cfg
    print(f"[elegido] {len(chosen)} miembros, pesos nuevos {set(weights.values())}, iou {iou_thr}", flush=True)

    fused = {r: fuse(members, chosen, weights, r, iou_thr) for r in roles}

    # 4. Reajuste con la mascara: alpha y beta en validacion.
    seg = refine.load_segmenter(device)
    segd = {}
    for r in roles:
        _, rows = data.rows(r)
        segd[r] = refine.segment_boxes(fused[r], rows, device, seg=seg)
        refine.save(out / f"fused_seg_{r}.npz", segd[r])
    ab_grid = {(a, b): fitness(refine.apply(segd["val"], a, b), gts["val"])
               for a in (0.0, 0.25, 0.5, 0.75, 1.0) for b in (0.0, 0.5, 1.0)}
    alpha, beta = max(ab_grid, key=ab_grid.get)
    print(f"[reajuste] alpha {alpha} beta {beta}: val {ab_grid[(alpha, beta)]:.4f}", flush=True)
    final = {r: refine.apply(segd[r], alpha, beta) for r in roles}

    def describe(preds, g):
        s = M.coco_summary(preds, g)
        d = {k: round(v, 4) for k, v in s.items()}
        d["froc_center"] = {str(k): round(v, 4) for k, v in detector.froc_table(preds, g, "center").items()}
        d["froc_iou50"] = {str(k): round(v, 4) for k, v in detector.froc_table(preds, g, "iou50").items()}
        return d

    report |= {"members": chosen, "weights": weights, "iou_thr": iou_thr, "alpha": alpha, "beta": beta,
               "family_grid": grid, "alpha_beta_grid": {f"{a}_{b}": round(v, 4) for (a, b), v in ab_grid.items()}}
    for r in roles:
        report[f"{r}_fused"] = describe(fused[r], gts[r])
        report[f"{r}_final"] = describe(final[r], gts[r])
    if "test" in roles:
        # Prueba de cada miembro solo (calibrado, con volteo) para la tabla.
        for n in members:
            report["single"][n]["test"] = describe(fuse(members, [n], {}, "test", 0.55), gts["test"])
        report["test_final_ci95"] = {
            "mAP50_95": M.bootstrap(final["test"], gts["test"], lambda p, g: M.coco_summary(p, g)["mAP50_95"], 300),
            "mAP50": M.bootstrap(final["test"], gts["test"], lambda p, g: M.ap_coco(p, g, 0.5), 300),
        }
    (out / "summary.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    np.savez_compressed(out / "final_predictions.npz", **{f"{r}_{i}_{k}": v for r in final for i, p in enumerate(final[r])
                                                           for k, v in p.items()})
    print(json.dumps({k: v for k, v in report.items() if k.startswith(f"{roles[-1]}_") or k in ("members", "alpha", "beta")}, indent=1))
    return report


if __name__ == "__main__":
    run()


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-name", default="conjunto_heterogeneo", help="carpeta dentro de <campeon>/outputs")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--roles", nargs="+", default=["val"], choices=["val", "test"], help="la linea base congelada se hizo en octubre con val y test")
    a = ap.parse_args()
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    run(a.out_name, roles=tuple(a.roles))


if __name__ == "__main__":
    main()
