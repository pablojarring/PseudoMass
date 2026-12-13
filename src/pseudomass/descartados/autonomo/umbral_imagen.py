"""Apuesta A8: reglas de aceptacion por imagen (sin entrenar) frente al umbral global, al mismo presupuesto de FP/img.

Cada regla es una re-puntuacion de los candidatos fundidos, de modo que el FROC y el umbral a 1 FP/img se calculan igual:

    top1        la deteccion de mayor puntuacion de cada imagen se acepta siempre; el resto, por umbral
    rel_L       logit(p) - L * logit(p maxima de la imagen): L = 0 es el umbral global, L = 1 es puramente relativa

    python -m pseudomass.descartados.autonomo.umbral_imagen --pred DIR_exp041 --conjunto EV=det1,det2,...

Solo validacion: CBIS val y TOMPEI val_ext. La sensibilidad se compara pareada (IC por paciente) con el umbral global.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LAMBDAS = (0.25, 0.5, 0.75, 1.0)


def reglas(c: dict) -> dict[str, np.ndarray]:
    """Re-puntuaciones por regla para los candidatos `c` de `verificador.candidatos`."""
    from pseudomass.evaluacion.verificador import logit

    l = logit(np.clip(c["score"], 0, 1))
    lmax = np.full(int(c["img"].max()) + 1 if len(l) else 0, -np.inf)
    np.maximum.at(lmax, c["img"], l)
    out = {"top1": np.where(c["rango"] == 0, l.max() + 1.0 + l - l.min(), l)}
    for lam in LAMBDAS:
        out[f"rel_{lam:g}"] = l - lam * lmax[c["img"]]
    return out


def comparar(preds_por_base: dict, gts: dict, pac: dict, k: int = 20, reps: int = 2000) -> dict:
    from pseudomass.evaluacion import verificador as V

    res: dict = {}
    for base, preds in preds_por_base.items():
        c = V.candidatos(preds, gts[base], k)
        n = [len(g) for g in gts[base]]
        ref = V.por_imagen(c, V.logit(np.clip(c["score"], 0, 1)), n)
        for nombre, s in reglas(c).items():
            res[f"{base}|{nombre}"] = V.comparar_froc(V.por_imagen(c, s, n), ref, np.asarray(pac[base]).astype(str), reps)
    return res


def dice(pred: Path, miembros: list[str], device: str, k: int = 20) -> dict:
    """Dice de cascada de cada regla frente al umbral global, con el conjunto `miembros` fundido y reajustado como el campeon.

    Umbral `cbis`: 1 FP/img en CBIS val con la misma regla, trasladado; `propio`: 1 FP/img en la propia base.
    """
    from pseudomass.evaluacion import auditoria as A
    from pseudomass.evaluacion import cascada_val as C
    from pseudomass.deteccion import factores_digital as F
    from pseudomass.evaluacion import verificador as V
    from pseudomass.deteccion.diagnostico_digital import ic_pareado

    bases = {"cbis_val": ("val",) + A.cargar_cbis(device), "tompei_val_ext": ("val_ext",) + A.cargar_tompei(device)}
    gts_val = bases["cbis_val"][3]
    cand = {b: V.candidatos(C.reajustar(F.fundir_conjunto(miembros, pred, rol, gts_val), cv, 0.5, 1.0, C.CONTEXTO_REPORTE, True, 0.5), gts, k)
            for b, (rol, cv, _, gts, _) in bases.items()}
    punt = {b: {"global": V.logit(np.clip(c["score"], 0, 1))} | reglas(c) for b, c in cand.items()}
    res: dict = {}
    for b, (rol, cv, _, gts, pac) in bases.items():
        c, n, pac = cand[b], [len(g) for g in gts], np.asarray(pac).astype(str)
        filas = {}
        for regla, s in punt[b].items():
            for modo, u in (("cbis", V.umbral_fp_img(cand["cbis_val"], punt["cbis_val"][regla], len(gts_val))), ("propio", V.umbral_fp_img(c, s, len(gts)))):
                filas[(regla, modo)] = V.dice_cascada(cv, c, s, u, n) | {"fp_img": float(((s > u) & (c["masa"] < 0)).sum() / len(gts))}
        for (regla, modo), t in filas.items():
            r = {"fp_img": t["fp_img"], "sens": float((t["mejor"] > 0).mean()), "dice": float(t["mejor"].mean()), "dice_top": float(t["top"].mean())}
            if regla != "global":
                for m in ("mejor", "top"):
                    dif, lo, hi = ic_pareado(t[m] - filas[("global", modo)][m], pac[t["img"]])
                    r[f"dif_{m}"] = {"dif": float(dif), "ic95": [float(lo), float(hi)]}
            res[f"{b}|{regla}|{modo}"] = r
            print(f"{b:15s} {regla:9s} umbral {modo:6s} FP/img {r['fp_img']:.2f} sens {r['sens']:.3f} Dice {r['dice']:.4f} top {r['dice_top']:.4f} " + " ".join(
                f"dif_{m} {r[f'dif_{m}']['dif']:+.4f} [{r[f'dif_{m}']['ic95'][0]:+.4f}; {r[f'dif_{m}']['ic95'][1]:+.4f}]" for m in ("mejor", "top") if f"dif_{m}" in r), flush=True)
    return res


def main(argv=None):
    from pseudomass.evaluacion import auditoria as A
    from pseudomass.deteccion import factores_digital as F

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--conjunto", nargs="*", default=[])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--dice-gpu", type=int, default=None, help="si se da: Dice de cascada del primer --conjunto en esa GPU")
    a = ap.parse_args(argv)
    if a.dice_gpu is not None:
        import os

        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.dice_gpu)
        r = dice(a.pred, a.conjunto[0].split("=")[1].split(","), "cuda:0")
        if a.out:
            a.out.write_text(json.dumps(r, indent=1))
        print("TERMINADO", flush=True)
        return
    _, p_cbis, g_cbis, pac_cbis = A.cargar_cbis("cpu")
    _, p_tom, g_tom, pac_tom = A.cargar_tompei("cpu")
    gts, pac = {"cbis_val": g_cbis, "tompei_val_ext": g_tom}, {"cbis_val": pac_cbis, "tompei_val_ext": pac_tom}
    conj = {"campeon": {"cbis_val": p_cbis, "tompei_val_ext": p_tom}}
    for cdef in a.conjunto:
        nombre, miembros = cdef.split("=")[0], cdef.split("=")[1].split(",")
        conj[nombre] = {"cbis_val": F.fundir_conjunto(miembros, a.pred, "val", g_cbis), "tompei_val_ext": F.fundir_conjunto(miembros, a.pred, "val_ext", g_cbis)}
    todo = {}
    for nombre, preds in conj.items():
        todo[nombre] = comparar(preds, gts, pac)
        for clave, r in todo[nombre].items():
            print(f"{nombre:8s} {clave:28s} " + "  ".join(f"{f}: {x['a']:.3f} ({x['dif']:+.3f} [{x['ic95'][0]:+.3f}; {x['ic95'][1]:+.3f}])" for f, x in r.items()), flush=True)
    if a.out:
        a.out.write_text(json.dumps(todo, indent=1))


if __name__ == "__main__":
    main()
