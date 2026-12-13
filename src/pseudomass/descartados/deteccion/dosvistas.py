"""Reordenamiento por dos vistas (CC y MLO de la misma mama) de las cajas del conjunto campeón.

Idea clínica: una masa real aparece en las dos proyecciones de la misma mama y a una distancia
parecida del pezón; una sombra casual (superposición de tejido) suele aparecer en una sola. Es la
base de los CAD de dos vistas clásicos:

*   Paquerault, Petrick, Chan et al., Med. Phys. 29:238-247, 2002 (doi:10.1118/1.1446098): fusión
    de la información de dos vistas emparejando candidatas por distancia radial al pezón.
*   van Engeland y Karssemeijer, Med. Phys. 34:898-905, 2007 (doi:10.1118/1.2436974): combinar las
    dos proyecciones en la detección de masas con rasgos de la región correspondiente.
*   Samulski y Karssemeijer, IEEE TMI 30:1001-1009, 2011 (doi:10.1109/TMI.2011.2105886).
*   Variantes profundas: Yan et al., MedIA 71:102083, 2021 (doi:10.1016/j.media.2021.102083);
    Yang et al. (MommiNet-v2), MedIA 73:102204, 2021 (doi:10.1016/j.media.2021.102204); Liu et al.,
    IEEE TPAMI 2022 (doi:10.1109/TPAMI.2021.3085783).

Aquí NO se entrena ninguna red: sobre las cajas finales del campeón (`conjunto_heterogeneo`) se
calcula, para cada candidata, la evidencia de la otra vista,

    e = max_{c' en la otra vista} s(c') * exp(-(r - r')^2 / (2 sigma^2)),

con r = distancia al pezón / profundidad de la mama (distancia pezón-pared torácica), y una
regresión logística sobre [logit s, logit e, tiene_pareja] da la nueva puntuación. Las cajas no
cambian, solo su orden. Todo se elige en validación con validación cruzada agrupada por paciente;
la prueba se mide una vez.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from pseudomass.descartados.deteccion import cascade
from pseudomass.deteccion import datos_yolo as data

ROOT = Path(__file__).resolve().parents[2]
EPS = 1e-4
SIGMAS = (0.05, 0.1, 0.2, 0.4, None)  # None = sin posición (control: solo "la otra vista está segura")


# --- anatomía: pared torácica y pezón ------------------------------------------------------
def anatomy(image: np.ndarray) -> dict:
    """Mama = mayor componente conexa sobre un umbral; pared = borde lateral que más toca; pezón = punto más lejano."""
    import cv2

    small = cv2.resize(image, (image.shape[1] // 4, image.shape[0] // 4), interpolation=cv2.INTER_AREA)
    # La película escaneada trae marcos brillantes en los bordes: se borra un margen del 3 % y se
    # erosiona fuerte para cortar los puentes finos entre el marco y la mama.
    hh, ww = small.shape
    my, mx = max(2, int(0.03 * hh)), max(2, int(0.03 * ww))
    small = small.copy()
    small[:my], small[-my:], small[:, :mx], small[:, -mx:] = 0, 0, 0, 0
    thr = max(0.05, 0.5 * float(np.percentile(small[small > 0.02], 10)) if (small > 0.02).any() else 0.05)
    mask = (small > thr).astype(np.uint8)
    mask = cv2.erode(mask, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        h, w = image.shape
        return {"wall": "left", "nipple": (w / 2, h / 2), "depth": w / 2}
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = cv2.dilate((lab == k).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    left, right = m[:, : mx + 4].sum(), m[:, -(mx + 4):].sum()
    wall = "left" if left >= right else "right"
    cols = np.where(m.any(0))[0]
    # profundidad de cada fila = distancia desde la pared hasta el último píxel de mama
    rows = np.where(m.any(1))[0]
    if wall == "left":
        reach = np.array([np.where(m[r])[0].max() for r in rows])
        depth = reach.max()
    else:
        reach = np.array([m.shape[1] - 1 - np.where(m[r])[0].min() for r in rows])
        depth = reach.max()
    tip = rows[reach >= 0.98 * depth]
    ny = float(np.median(tip))
    nx = float(depth) if wall == "left" else float(m.shape[1] - 1 - depth)
    return {"wall": wall, "nipple": (nx * 4 + 2, ny * 4 + 2), "depth": float(depth * 4 + 2), "cols": int(len(cols))}


def rel_dist(boxes: np.ndarray, an: dict) -> np.ndarray:
    if not len(boxes):
        return np.zeros(0)
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    nx, ny = an["nipple"]
    return np.hypot(cx - nx, cy - ny) / max(an["depth"], 1.0)


# --- rasgos ----------------------------------------------------------------------------------
def partners(rows: list[dict]) -> list[int]:
    """Índice de la otra vista (misma paciente y mama) o -1."""
    key = {(r["study_id"], r["laterality"], r["view_position"]): i for i, r in enumerate(rows)}
    other = {"CC": "MLO", "MLO": "CC"}
    return [key.get((r["study_id"], r["laterality"], other.get(r["view_position"], "")), -1) for r in rows]


TOPK = 8  # solo se reordenan las K mejores candidatas de cada imagen (las demás quedan por debajo)


def topk(p: dict, k: int = TOPK) -> dict:
    keep = np.argsort(-p["scores"], kind="stable")[:k]
    return {"boxes": p["boxes"][keep], "scores": p["scores"][keep]}


def features(preds: list[dict], rows: list[dict], anat: list[dict], sigma) -> list[np.ndarray]:
    preds = [topk(p) for p in preds]
    part = partners(rows)
    rd = [rel_dist(p["boxes"], a) for p, a in zip(preds, anat)]
    out = []
    for i, p in enumerate(preds):
        s = np.clip(p["scores"].astype(np.float64), EPS, 1 - EPS)
        j = part[i]
        has = np.full(len(s), float(j >= 0))
        if j >= 0 and len(preds[j]["scores"]):
            s2 = np.clip(preds[j]["scores"].astype(np.float64), EPS, 1 - EPS)
            if sigma is None:
                e = np.full(len(s), s2.max())
            else:
                w = np.exp(-((rd[i][:, None] - rd[j][None, :]) ** 2) / (2 * sigma**2))
                e = (w * s2[None, :]).max(1) if len(s) else np.zeros(0)
        else:
            e = np.full(len(s), EPS)
        e = np.clip(e, EPS, 1 - EPS)
        out.append(np.stack([np.log(s / (1 - s)), np.log(e / (1 - e)) * has, has], 1) if len(s) else np.zeros((0, 3)))
    return out


def labels(preds: list[dict], gts: list[np.ndarray]) -> list[np.ndarray]:
    from pseudomass.deteccion import detector

    preds = [topk(p) for p in preds]
    return [detector.hit_matrix(p["boxes"], g, "center").any(1) if len(g) else np.zeros(len(p["scores"]), bool)
            for p, g in zip(preds, gts)]


def rescore(preds, feats, model) -> list[dict]:
    """Las K mejores reciben la probabilidad de la logística; el resto, su puntuación × 1e-3 (siguen debajo)."""
    out = []
    for p, f in zip(preds, feats):
        order = np.argsort(-p["scores"], kind="stable")
        top, rest = order[:TOPK], order[TOPK:]
        new = np.empty(len(order), np.float32)
        if len(top):
            new[top] = model.predict_proba(f)[:, 1]
        new[rest] = p["scores"][rest] * 1e-3
        out.append({"boxes": p["boxes"], "scores": new})
    return out


def fit(feats, labs):
    from sklearn.linear_model import LogisticRegression

    x, y = np.concatenate(feats), np.concatenate(labs)
    return LogisticRegression(C=1.0, max_iter=1000).fit(x, y)


def oof(preds, rows, anat, gts, sigma, folds: int = 5, seed: int = 0) -> list[dict]:
    """Puntuaciones fuera de pliegue en validación, pliegues agrupados por paciente."""
    patients = sorted({r["study_id"] for r in rows})
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(patients), np.arange(len(patients)) % folds))
    fid = np.array([fold_of[r["study_id"]] for r in rows])
    feats, labs = features(preds, rows, anat, sigma), labels(preds, gts)
    out = [None] * len(preds)
    for k in range(folds):
        tr = np.where(fid != k)[0]
        m = fit([feats[i] for i in tr], [labs[i] for i in tr])
        for i in np.where(fid == k)[0]:
            out[i] = rescore([preds[i]], [feats[i]], m)[0]
    return out


def describe(preds, gts) -> dict:
    from pseudomass.deteccion import detector

    from pseudomass.evaluacion import metricas as M

    s = M.coco_summary(preds, gts)
    return {"mAP50_95": round(s["mAP50_95"], 4), "mAP50": round(s["mAP50"], 4),
            "froc_center": {str(k): round(v, 4) for k, v in detector.froc_table(preds, gts, "center").items()},
            "froc_iou50": {str(k): round(v, 4) for k, v in detector.froc_table(preds, gts, "iou50").items()}}


def anatomies(role: str) -> list[dict]:
    cache, rows = data.rows(role)
    return [anatomy(np.load(cache / f"{r['image_id']}.npy").astype(np.float32) / 65535.0) for r in rows]


def run_val(out_name: str = "dos_vistas") -> dict:
    """Desarrollo: solo validación (CV por paciente). No toca la prueba."""
    out = ROOT / "outputs" / out_name
    out.mkdir(parents=True, exist_ok=True)
    final = cascade.load_final("conjunto_heterogeneo")
    _, rows = data.rows("val")
    gts = data.gts("val")
    anat = anatomies("val")
    rep = {"base_val": describe(final["val"], gts), "cv": {}}
    for sigma in SIGMAS:
        seeds = [describe(oof(final["val"], rows, anat, gts, sigma, seed=sd), gts) for sd in range(5)]
        mean = lambda f: round(float(np.mean([f(d) for d in seeds])), 4)  # noqa: E731
        rep["cv"][str(sigma)] = {"sens_1fp": mean(lambda d: d["froc_center"]["1.0"]),
                                 "sens_0.5fp": mean(lambda d: d["froc_center"]["0.5"]),
                                 "sens_0.25fp": mean(lambda d: d["froc_center"]["0.25"]),
                                 "sens_mean": mean(lambda d: np.mean(list(d["froc_center"].values()))),
                                 "mAP50_95": mean(lambda d: d["mAP50_95"]), "mAP50": mean(lambda d: d["mAP50"])}
        print(f"[cv] sigma={sigma}: {rep['cv'][str(sigma)]}", flush=True)
    b = rep["base_val"]
    print(f"[base] sens_1fp {b['froc_center']['1.0']} sens_mean {np.mean(list(b['froc_center'].values())):.4f} "
          f"mAP50_95 {b['mAP50_95']}", flush=True)
    rep["anatomy_wall_counts"] = {w: sum(a["wall"] == w for a in anat) for w in ("left", "right")}
    (out / "val_cv.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


def run_test(sigma: float | None, out_name: str = "dos_vistas") -> dict:
    """Medición única en prueba con sigma fijado en validación; guarda predicciones para la cascada."""
    out = ROOT / "outputs" / out_name
    final = cascade.load_final("conjunto_heterogeneo")
    res, new = {}, {}
    _, vrows = data.rows("val")
    vg, va = data.gts("val"), anatomies("val")
    vf = features(final["val"], vrows, va, sigma)
    model = fit(vf, labels(final["val"], vg))
    new["val"] = oof(final["val"], vrows, va, vg, sigma, seed=0)  # el umbral de 1 FP/img se fija con val fuera de pliegue
    _, trows = data.rows("test")
    tg, ta = data.gts("test"), anatomies("test")
    new["test"] = rescore(final["test"], features(final["test"], trows, ta, sigma), model)
    res = {"sigma": sigma, "coef": model.coef_.tolist(), "intercept": model.intercept_.tolist(),
           "test_base": describe(final["test"], tg), "test_dos_vistas": describe(new["test"], tg)}
    np.savez_compressed(out / "final_predictions.npz", **{f"{r}_{i}_{k}": v for r in new for i, p in enumerate(new[r])
                                                           for k, v in p.items()})
    (out / "test.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1), flush=True)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "val":
        run_val()
    else:
        run_test(None if sys.argv[2] == "None" else float(sys.argv[2]))


# --- variante 2: fusión geométrica s^(1-a) · e^a (2 parámetros, sin logística) ----------------
ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def evidence(preds, rows, anat, sigma) -> list[np.ndarray]:
    """Evidencia de la otra vista para TODAS las candidatas (con las K mejores de la pareja); NaN si no hay pareja."""
    part = partners(rows)
    rd = [rel_dist(p["boxes"], a) for p, a in zip(preds, anat)]
    out = []
    for i, p in enumerate(preds):
        j = part[i]
        if j < 0 or not len(preds[j]["scores"]):
            out.append(np.full(len(p["scores"]), np.nan))
            continue
        k = np.argsort(-preds[j]["scores"])[:TOPK]
        s2, r2 = preds[j]["scores"][k].astype(np.float64), rd[j][k]
        if sigma is None:
            out.append(np.full(len(p["scores"]), s2.max()))
        else:
            w = np.exp(-((rd[i][:, None] - r2[None, :]) ** 2) / (2 * sigma**2))
            out.append((w * s2[None, :]).max(1))
    return out


def geo(preds, ev, alpha) -> list[dict]:
    out = []
    for p, e in zip(preds, ev):
        s = np.clip(p["scores"].astype(np.float64), EPS, 1)
        e2 = np.where(np.isnan(e), s, np.clip(e, EPS, 1))  # sin pareja: no cambia
        out.append({"boxes": p["boxes"], "scores": (s ** (1 - alpha) * e2**alpha).astype(np.float32)})
    return out


def run_val_geo(out_name: str = "dos_vistas", folds: int = 5) -> dict:
    from pseudomass.deteccion import detector

    out = ROOT / "outputs" / out_name
    out.mkdir(parents=True, exist_ok=True)
    final = cascade.load_final("conjunto_heterogeneo")["val"]
    _, rows = data.rows("val")
    gts, anat = data.gts("val"), anatomies("val")
    evs = {sg: evidence(final, rows, anat, sg) for sg in SIGMAS}
    msens = lambda P, G: float(np.mean(list(detector.froc_table(P, G, "center").values())))  # noqa: E731
    grid = {}
    for sg in SIGMAS:
        for a in ALPHAS:
            p = geo(final, evs[sg], a)
            ft = detector.froc_table(p, gts, "center")
            grid[f"{sg}_{a}"] = {"sens_1fp": round(ft[1.0], 4), "sens_mean": round(float(np.mean(list(ft.values()))), 4)}
    best = max(grid, key=lambda k: grid[k]["sens_mean"])
    print(f"[rejilla en toda val] mejor {best}: {grid[best]} | base {grid['None_0.0']}", flush=True)
    # CV anidada agrupada por paciente: (sigma, alpha) elegidos en 4/5, medidos en 1/5; 5 semillas.
    nested = []
    for seed in range(5):
        patients = sorted({r["study_id"] for r in rows})
        rng = np.random.default_rng(seed)
        fold_of = dict(zip(rng.permutation(patients), np.arange(len(patients)) % folds))
        fid = np.array([fold_of[r["study_id"]] for r in rows])
        pooled, chosen = [None] * len(final), []
        for k in range(folds):
            tr, te = np.where(fid != k)[0], np.where(fid == k)[0]
            sc = {(sg, a): msens(geo([final[i] for i in tr], [evs[sg][i] for i in tr], a), [gts[i] for i in tr])
                  for sg in SIGMAS for a in ALPHAS}
            sg, a = max(sc, key=sc.get)
            chosen.append((sg, a))
            for i, p in zip(te, geo([final[i] for i in te], [evs[sg][i] for i in te], a)):
                pooled[i] = p
        ft = detector.froc_table(pooled, gts, "center")
        nested.append({"sens_1fp": ft[1.0], "sens_mean": float(np.mean(list(ft.values()))), "chosen": [str(c) for c in chosen]})
        print(f"[anidada s{seed}] sens_1fp {ft[1.0]:.4f} media {nested[-1]['sens_mean']:.4f} elegidos {chosen}", flush=True)
    rep = {"grid": grid, "best_full_val": best, "nested": nested,
           "nested_mean": {k: round(float(np.mean([n[k] for n in nested])), 4) for k in ("sens_1fp", "sens_mean")},
           "base": grid["None_0.0"]}
    print(f"[resumen] anidada {rep['nested_mean']} | base {rep['base']}", flush=True)
    (out / "val_geo.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep
