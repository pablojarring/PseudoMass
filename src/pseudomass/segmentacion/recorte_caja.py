"""A11 (diagnostico, sin entrenar): cuanto Dice se pierde por segmentar FUERA de la caja de la masa.

El segmentador de pelicula sobre-segmenta en digital (precision 0,74 con caja anotada). El detector con cajas de VinDr
(H4) si conoce la extension de las masas digitales. Si recortar la mascara a la caja (dilatada un margen `m` relativo
a cada lado) recupera Dice con la caja ANOTADA, la caja lleva informacion que el segmentador no usa y tiene sentido
darsela como entrada (segmentador condicionado a la caja). Con la caja anotada es una cota superior, no un resultado
desplegable. El margen se elige en CBIS val y se traslada a las bases digitales.

Solo validacion (`val`, `val_ext`); las guardas de `CascadaVal` / `CascadaExterna` impiden leer pruebas.

Uso:  python -m pseudomass.segmentacion.recorte_caja --gpu 0 --out <exp049>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from pseudomass import rutas

MARGENES = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)


def caja_de(mascara: np.ndarray) -> tuple[int, int, int, int] | None:
    """(y0, x0, y1, x1) de la mascara, extremos exclusivos; None si esta vacia."""
    ys, xs = np.flatnonzero(mascara.any(1)), np.flatnonzero(mascara.any(0))
    if len(ys) == 0:
        return None
    return int(ys[0]), int(xs[0]), int(ys[-1]) + 1, int(xs[-1]) + 1


def recortar(pred: np.ndarray, caja, m: float) -> np.ndarray:
    """Pone a cero la prediccion fuera de la caja dilatada `m` veces su lado por cada borde."""
    if caja is None:
        return pred
    y0, x0, y1, x1 = caja
    dy, dx = m * (y1 - y0), m * (x1 - x0)
    out = np.zeros_like(pred)
    a, b = max(0, int(np.floor(y0 - dy))), max(0, int(np.floor(x0 - dx)))
    c, d = int(np.ceil(y1 + dy)), int(np.ceil(x1 + dx))
    out[a:c, b:d] = pred[a:c, b:d]
    return out


def evaluar(cv, pacientes, device: str, contexto: float = 3.0) -> dict:
    from pseudomass.evaluacion import cascada_val as C
    from pseudomass.deteccion import diagnostico_digital as D
    from pseudomass.evaluacion.analysis import _central_component

    imgs, tgts, meta = D.ventanas_oraculo(cv, contexto)
    probs = D.predecir(cv.modelo, imgs.astype(np.float32) / 65535.0, device)
    pac = np.asarray(pacientes).astype(str)[[i for i, _, _ in meta]]
    base = np.array([C.dice_binario(_central_component(p > 0.5), t) for p, t in zip(probs, tgts)])
    fuera = np.array([float(((p > 0.5) & ~recortar(np.ones_like(t), caja_de(t), 0.0)).sum() / max((p > 0.5).sum(), 1)) for p, t in zip(probs, tgts)])
    r = {"n": len(base), "sin_recorte": float(base.mean()), "fraccion_fuera_de_caja": float(fuera.mean()), "margen": {}}
    por_masa = {"sin": base}
    for m in MARGENES:
        d = np.array([C.dice_binario(_central_component(recortar(p > 0.5, caja_de(t), m)), t) for p, t in zip(probs, tgts)])
        dif, lo, hi = D.ic_pareado(d - base, pac)
        r["margen"][str(m)] = {"dice": float(d.mean()), "dif": dif, "ic95": [lo, hi]}
        por_masa[str(m)] = d
    return r | {"_por_masa": por_masa}


# --- version desplegable: recorte a la caja DETECTADA dentro de la cascada -------------------------
def caja_en_ventana(caja, contexto: float = 3.0, ventana: int = 768, recorte: int = 512) -> tuple[float, float, float, float]:
    """(y0, x0, y1, x1) de la caja detectada dentro de la ventana que ve el segmentador (centrada, ver `cortar_ventanas`)."""
    w, h = float(caja[2] - caja[0]), float(caja[3] - caja[1])
    lado = max(max(w, h) * contexto, 64.0)
    mw, mh, c = w / (2 * lado) * ventana, h / (2 * lado) * ventana, recorte / 2
    return c - mh, c - mw, c + mh, c + mw


def dice_cascada_recorte(cv, c: dict, umbral: float, n_masas: list[int], margenes=MARGENES) -> dict:
    """Como `verificador.dice_cascada`, con la mascara recortada a la caja detectada. Clave `sin`: sin recorte."""
    from pseudomass.evaluacion.cascada_val import dice_binario
    from pseudomass.evaluacion.analysis import _central_component

    ac = np.flatnonzero((c["score"] > umbral) & (c["masa"] >= 0))
    probs, tgts = cv.probabilidades([(int(c["img"][a]), c["caja"][a]) for a in ac], 3.0, True) if len(ac) else ([], [])
    claves = [(i, j) for i, n in enumerate(n_masas) for j in range(n)]
    out = {"img": np.array([k[0] for k in claves])}
    for m in ("sin",) + tuple(margenes):
        mejor, top = {}, {}
        for a, p, t in zip(ac, probs, tgts):
            b = p > 0.5
            k = (int(c["img"][a]), int(c["masa"][a]))
            d = dice_binario(_central_component(b if m == "sin" else recortar(b, caja_en_ventana(c["caja"][a]), m)), t)
            mejor[k] = max(mejor.get(k, 0.0), d)
            if k not in top or c["score"][a] > top[k][0]:
                top[k] = (float(c["score"][a]), d)
        out[str(m)] = {"mejor": np.array([mejor.get(k, 0.0) for k in claves]), "top": np.array([top.get(k, (0, 0.0))[1] for k in claves])}
    return out


def cascada(out: Path, pred: Path, miembros: list[str], cesm: Path, device: str = "cuda:0", k: int = 20) -> dict:
    """Cascada con las cajas fundidas de `miembros` SIN reajuste, recortando la mascara a la caja detectada.

    Referencia: el flujo actual (reajuste de la caja con la mascara, sin recorte). Umbral propio de cada base a 1 FP/img.
    El margen se elige en CBIS val (metrica `top`, la desplegable) y se traslada a las bases digitales.
    """
    from pseudomass.evaluacion import auditoria as A
    from pseudomass.evaluacion import cascada_val as C
    from pseudomass.deteccion import diagnostico_digital as D
    from pseudomass.deteccion import factores_digital as F
    from pseudomass.evaluacion import verificador as V
    from pseudomass.datos.externas import cdd_cesm as K

    bases = {"cbis_val": ("val", pred, A.cargar_cbis(device)), "tompei_val_ext": ("val_ext", pred, A.cargar_tompei(device)),
             "cesm_val_ext": ("val_ext", pred / "cesm", K.cargar(cesm, device))}
    gts_val = bases["cbis_val"][2][2]
    res, por_masa = {}, {}
    for base, (rol, carpeta, (cv, _, gts, pac)) in bases.items():
        n, pac = [len(g) for g in gts], np.asarray(pac).astype(str)
        fund = F.fundir_conjunto(miembros, carpeta, rol, gts_val)
        c = V.candidatos(fund, gts, k)
        r = dice_cascada_recorte(cv, c, V.umbral_fp_img(c, c["score"], len(gts)), n)
        cr = V.candidatos(C.reajustar(fund, cv, 0.5, 1.0, C.CONTEXTO_REPORTE, True, 0.5), gts, k)
        ref = V.dice_cascada(cv, cr, cr["score"], V.umbral_fp_img(cr, cr["score"], len(gts)), n)
        pm = pac[r["img"]]
        res[base] = {"reajuste_actual": {"mejor": float(ref["mejor"].mean()), "top": float(ref["top"].mean())}}
        for m in ("sin",) + tuple(str(x) for x in MARGENES):
            fila = {}
            for met in ("mejor", "top"):
                fila[met] = float(r[m][met].mean())
                for nombre, otro in (("dif_sin", r["sin"][met]), ("dif_actual", ref[met])):
                    dif, lo, hi = D.ic_pareado(r[m][met] - otro, pm)
                    fila[f"{nombre}_{met}"] = [dif, lo, hi]
            res[base][m] = fila
            print(f"{base:15s} m={m:5s} mejor {fila['mejor']:.4f} top {fila['top']:.4f} | frente a sin recorte: mejor {fila['dif_sin_mejor'][0]:+.4f} [{fila['dif_sin_mejor'][1]:+.4f}; {fila['dif_sin_mejor'][2]:+.4f}] "
                  f"top {fila['dif_sin_top'][0]:+.4f} [{fila['dif_sin_top'][1]:+.4f}; {fila['dif_sin_top'][2]:+.4f}] | frente al flujo actual: mejor {fila['dif_actual_mejor'][0]:+.4f} "
                  f"[{fila['dif_actual_mejor'][1]:+.4f}; {fila['dif_actual_mejor'][2]:+.4f}] top {fila['dif_actual_top'][0]:+.4f} [{fila['dif_actual_top'][1]:+.4f}; {fila['dif_actual_top'][2]:+.4f}]", flush=True)
        print(f"{base:15s} flujo actual (reajuste): mejor {res[base]['reajuste_actual']['mejor']:.4f} top {res[base]['reajuste_actual']['top']:.4f}", flush=True)
        por_masa[base] = {f"{m}_{met}": r[m][met] for m in r if m != "img" for met in ("mejor", "top")} | {"actual_mejor": ref["mejor"], "actual_top": ref["top"]}
        np.savez_compressed(out / f"cascada_por_masa_{base}.npz", **por_masa[base])
    m_cbis = max((str(x) for x in MARGENES), key=lambda m: res["cbis_val"][m]["top"])
    res["margen_elegido_en_cbis"] = m_cbis
    print("margen elegido en CBIS val (top):", m_cbis)
    (out / "cascada_recorte.json").write_text(json.dumps({"miembros": miembros, "resultados": res}, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cesm", type=Path, default=rutas.experimento("exp047_cdd_cesm"))
    ap.add_argument("--miembros", nargs="*", default=[], help="si se dan: cascada con las cajas detectadas de ese conjunto")
    ap.add_argument("--pred", type=Path, help="carpeta con pred/<miembro>.npz (y cesm/pred/)")
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    from pseudomass.evaluacion import auditoria as A
    from pseudomass.datos.externas import cdd_cesm as K

    a.out.mkdir(parents=True, exist_ok=True)
    if a.miembros:
        cascada(a.out, a.pred, a.miembros, a.cesm)
        print("TERMINADO", flush=True)
        return
    res = {}
    for nombre, carga in (("cbis_val", lambda: A.cargar_cbis("cuda:0")), ("tompei_val_ext", lambda: A.cargar_tompei("cuda:0")),
                          ("cesm_val_ext", lambda: K.cargar(a.cesm, "cuda:0"))):
        cv, _, _, pac = carga()
        r = evaluar(cv, pac, "cuda:0")
        np.savez_compressed(a.out / f"por_masa_{nombre}.npz", **r.pop("_por_masa"))
        res[nombre] = r
        print(f"{nombre:15s} n {r['n']} sin recorte {r['sin_recorte']:.4f} fuera de caja {r['fraccion_fuera_de_caja']:.3f} | " +
              " | ".join(f"m={m} {v['dice']:.4f} ({v['dif']:+.4f} [{v['ic95'][0]:+.4f}; {v['ic95'][1]:+.4f}])" for m, v in r["margen"].items()), flush=True)
    m_cbis = max(res["cbis_val"]["margen"], key=lambda m: res["cbis_val"]["margen"][m]["dice"])
    res["margen_elegido_en_cbis"] = m_cbis
    print("margen elegido en CBIS val:", m_cbis, {b: res[b]["margen"][m_cbis] for b in res if b != "margen_elegido_en_cbis"})
    (a.out / "recorte.json").write_text(json.dumps(res, indent=1))
    print("TERMINADO", flush=True)


if __name__ == "__main__":
    main()
