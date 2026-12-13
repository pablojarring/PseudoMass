"""Fusion de las mascaras de detecciones duplicadas (sin entrenar, sin mirar la anotacion).

Problema (exp030): la metrica oficial da a cada masa el Dice de la MEJOR de sus detecciones, que solo se puede
elegir conociendo la mascara anotada. Con la deteccion de mayor puntuacion (lo desplegable) el Dice baja 0,013 en
CBIS y 0,046 en TOMPEI, donde 147 de 320 masas tienen varias detecciones aceptadas de tamanos distintos.

Metodo: en cada imagen, las detecciones aceptadas se ordenan por puntuacion. La primera es lider de un grupo; cada
deteccion siguiente se une al primer lider cuya mascara binaria solapa con la suya (IoU >= `iou_min`, calculado en
la ventana del lider) y, si no, funda un grupo nuevo. La mascara del grupo es la media ponderada por puntuacion de
las probabilidades de sus miembros, llevadas a la ventana del lider con la transformacion afin exacta entre
ventanas, y umbralizada en 0,5. Todo se decide con predicciones; la anotacion solo se usa para medir.

Medida por masa (0 si no se hallo): Dice de la mascara fusionada del grupo cuyo lider tiene mayor puntuacion entre
los lideres que aciertan la masa (centro dentro). Se compara, pareado, con `top` (mascara de la deteccion de mayor
puntuacion que acierta) y con `max` (oficial). Una masa cuyo unico acierto quedo absorbido en un grupo de lider
falso cuenta 0 (conservador). Solo validacion.

Uso:  python -m pseudomass.descartados.autonomo.fusion_mascaras --gpu 2 --out <carpeta> [--pesos best.pt]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from pseudomass.evaluacion import cascada_val as C

CENTRO = (C.VENTANA - 512) // 2
VARIANTES = ("media", "union", "mayor_mascara", "menor_mascara", "mayor_confianza", "mediana")


def geometria(caja_orig, contexto: float) -> tuple[int, int, float]:
    """(top, left, f) de la ventana de una caja en px originales; f = px originales por px de la ventana de 768."""
    x0, y0, x1, y1 = caja_orig
    side = max(int(round(max(y1 - y0, x1 - x0) * contexto)), 64)
    return int((y0 + y1) // 2 - side // 2), int((x0 + x1) // 2 - side // 2), side / C.VENTANA


def afin(ga, gb) -> np.ndarray:
    """Matriz 2x3 que lleva coordenadas (x, y) del centro de 512 de la ventana A al de la ventana B."""
    (ta, la, fa), (tb, lb, fb) = ga, gb
    s = fa / fb
    return np.array([[s, 0, (la - lb) / fb + CENTRO * s - CENTRO], [0, s, (ta - tb) / fb + CENTRO * s - CENTRO]], np.float64)


def llevar(prob: np.ndarray, ga, gb) -> tuple[np.ndarray, np.ndarray]:
    """Probabilidad de la ventana A remuestreada en la ventana B y mascara de lo que A cubre en B."""
    import cv2

    m = afin(ga, gb)
    tam = (prob.shape[1], prob.shape[0])
    return (cv2.warpAffine(prob.astype(np.float32), m, tam, flags=cv2.INTER_LINEAR, borderValue=0),
            cv2.warpAffine(np.ones_like(prob, np.float32), m, tam, flags=cv2.INTER_NEAREST, borderValue=0))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def agrupar(probs: list[np.ndarray], geos: list, scores, iou_min: float = 0.3, umbral_bin: float = 0.5) -> list[dict]:
    """Grupos [{"lider": idx, "miembros": [idx...], "prob": fusion en la ventana del lider}] (indices de entrada)."""
    orden = np.argsort(-np.asarray(scores), kind="stable")
    grupos: list[dict] = []
    for k in orden:
        puesto = False
        for g in grupos:
            p, cubre = llevar(probs[k], geos[k], geos[g["lider"]])
            if iou(p > umbral_bin, probs[g["lider"]] > umbral_bin) >= iou_min:
                g["miembros"].append(int(k))
                g["num"] += scores[k] * p
                g["den"] += scores[k] * cubre
                g["llevadas"].append(p)
                puesto = True
                break
        if not puesto:
            grupos.append({"lider": int(k), "miembros": [int(k)], "num": scores[k] * probs[k].astype(np.float32),
                           "den": np.full(probs[k].shape, float(scores[k]), np.float32),
                           "llevadas": [probs[k].astype(np.float32)]})
    for g in grupos:
        g["prob"] = g.pop("num") / np.maximum(g.pop("den"), 1e-6)
        ll = g.pop("llevadas")
        bins = [x > umbral_bin for x in ll]
        conf = [float(x[b].mean()) if b.any() else 0.0 for x, b in zip(ll, bins)]
        # reglas de eleccion sin anotacion (todas en la ventana del lider)
        g["variantes"] = {"media": g["prob"], "union": np.max(ll, axis=0), "mayor_mascara": ll[int(np.argmax([b.sum() for b in bins]))],
                          "menor_mascara": ll[int(np.argmin([b.sum() if b.any() else 1e9 for b in bins]))],
                          "mayor_confianza": ll[int(np.argmax(conf))], "mediana": np.median(ll, axis=0)}
    return grupos


def evaluar(cv: C.CascadaVal, preds: list[dict], umbral: float, iou_min: float = 0.3, contexto: float = C.CONTEXTO_REPORTE) -> dict:
    """Dice por masa: `max` (oficial), `top` (mayor puntuacion) y `fusion` (grupo del lider de mayor puntuacion que acierta)."""
    from pseudomass.evaluacion.evaluar_seg import dice_top
    from pseudomass.evaluacion.analysis import _central_component

    d = cv.datos
    cv.exigir(d["val"].to_dict("records"))
    gts = d["gts"]
    dets = C.asignar_detecciones(preds, gts, umbral)  # todas las aceptadas, falsas alarmas incluidas
    probs, tgts = cv.probabilidades([(x["i"], x["box"]) for x in dets], contexto, True)
    dice1 = [C.dice_binario(_central_component(p > 0.5), t) for p, t in zip(probs, tgts)]
    hits = [(x, v) for x, v in zip(dets, dice1) if x["masa"] >= 0]
    n_por_img = [len(g) for g in gts]
    t_max = C.tabla_masas(gts, [x | {"dice": float(v)} for x, v in hits])
    top = dice_top(n_por_img, [x for x, _ in hits], [v for _, v in hits])
    por_img: dict[int, list[int]] = {}
    for k, x in enumerate(dets):
        por_img.setdefault(x["i"], []).append(k)
    lideres, tam = {v: [] for v in VARIANTES}, []
    for i, ks in por_img.items():
        geos = [geometria(cv._clave(i, dets[k]["box"], contexto)[1], contexto) for k in ks]
        for g in agrupar([np.asarray(probs[k], np.float32) for k in ks], geos, [dets[k]["score"] for k in ks], iou_min):
            k = ks[g["lider"]]
            tam.append(len(g["miembros"]))
            if dets[k]["masa"] >= 0:
                for v in VARIANTES:
                    lideres[v].append(dets[k] | {"dice": C.dice_binario(_central_component(g["variantes"][v] > 0.5), tgts[k])})
    variantes = {v: dice_top(n_por_img, lideres[v], [x["dice"] for x in lideres[v]]) for v in VARIANTES}
    fusion = variantes["media"]
    return {"max": t_max.dice.to_numpy(), "top": top, "fusion": fusion, "variantes": variantes, "i": t_max.i.to_numpy(), "hallada": t_max.hallada.to_numpy(),
            "n_detecciones": len(dets), "n_grupos": len(tam), "grupos_con_varios": int(np.sum(np.array(tam) > 1)),
            "masas_halladas_por_lider": int((fusion > 0).sum())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pesos", type=Path, default=None)
    ap.add_argument("--iou-min", type=float, nargs="+", default=[0.3])
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    from pseudomass.evaluacion.auditoria import paciente_de
    from pseudomass.deteccion.diagnostico_digital import ic_pareado
    from pseudomass.evaluacion import campeon as E

    a.out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    cbis = C.CascadaVal(device, max_entradas=20000)
    if a.pesos is not None:
        from pseudomass.evaluacion.evaluar_seg import cargar_modelo

        cbis._modelo = cargar_modelo(a.pesos, device)
    boxes, scores = C.cargar_npz_val(E.NPZ_CAMPEON)
    preds = [{"boxes": np.asarray(b, np.float32).reshape(-1, 4), "scores": np.asarray(s, np.float32)} for b, s in zip(boxes, scores)]
    umbral, _, _ = C.umbral_a_fp(preds, cbis.datos["gts"], 1.0)
    filas = E.cargar_filas()
    tompei = E.CascadaExterna(filas, E.CACHE, json.loads((E.SALIDA / "rutas_dicom.json").read_text()), device=device, max_entradas=20000)
    tompei._modelo = cbis.modelo
    res = {"umbral": umbral}
    for nombre, cv, p, pac in (("cbis_val", cbis, preds, [paciente_de(s) for s in cbis.datos["val"].image_id]),
                               ("tompei_val_ext", tompei, E.cargar_preds(E.SALIDA / "pred_val_ext.npz"), filas.study_id.tolist())):
        res[nombre] = {}
        for u in a.iou_min:
            r = evaluar(cv, p, umbral, u)
            g = np.array([pac[i] for i in r["i"]])
            fila = {k: float(r[k].mean()) for k in ("max", "top", "fusion")} | {k: r[k] for k in ("n_detecciones", "n_grupos", "grupos_con_varios", "masas_halladas_por_lider")}
            fila["n_halladas"] = int(r["hallada"].sum())
            for ref in ("top", "max"):
                dif, lo, hi = ic_pareado(r["fusion"] - r[ref], g)
                fila[f"fusion_menos_{ref}"] = {"dif": dif, "ic95": [lo, hi]}
            fila["variantes"] = {}
            for v in VARIANTES:
                dif, lo, hi = ic_pareado(r["variantes"][v] - r["top"], g)
                fila["variantes"][v] = {"dice": float(r["variantes"][v].mean()), "menos_top": {"dif": dif, "ic95": [lo, hi]}}
            print(f"   {nombre} iou_min {u:g} reglas (dif. con top): " + " | ".join(
                f"{v} {x['dice']:.4f} {x['menos_top']['dif']:+.4f} [{x['menos_top']['ic95'][0]:+.4f}; {x['menos_top']['ic95'][1]:+.4f}]"
                for v, x in fila["variantes"].items()), flush=True)
            res[nombre][f"iou_{u:g}"] = fila
            np.savez_compressed(a.out / f"dice_{nombre}_iou{u:g}.npz", **{k: r[k] for k in ("max", "top", "fusion", "i", "hallada")})
            print(f"{nombre} iou_min {u:g}: max {fila['max']:.4f} top {fila['top']:.4f} fusion {fila['fusion']:.4f} | fusion-top "
                  f"{fila['fusion_menos_top']['dif']:+.4f} [{fila['fusion_menos_top']['ic95'][0]:+.4f}; {fila['fusion_menos_top']['ic95'][1]:+.4f}] | fusion-max "
                  f"{fila['fusion_menos_max']['dif']:+.4f} [{fila['fusion_menos_max']['ic95'][0]:+.4f}; {fila['fusion_menos_max']['ic95'][1]:+.4f}] | "
                  f"{r['n_detecciones']} dets -> {r['n_grupos']} grupos ({r['grupos_con_varios']} con varios); halladas por lider "
                  f"{r['masas_halladas_por_lider']}/{fila['n_halladas']}", flush=True)
    (a.out / "fusion_mascaras.json").write_text(json.dumps(res, indent=1))
    print("TERMINADO", flush=True)


if __name__ == "__main__":
    main()
