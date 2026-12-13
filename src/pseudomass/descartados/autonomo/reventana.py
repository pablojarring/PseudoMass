"""Re-ventaneo iterativo del segmentador en la cascada (sin entrenar nada).

Motivo (diagnostico `diagnostico_digital`, exp031): el segmentador es muy sensible a la escala de la ventana.
Se entreno con ventanas de 3 veces el lado de la mascara anotada, y con la caja anotada pierde 0,05-0,07 de
Dice si el contexto pasa de 3,0 a 2,5 o 3,6. En la cascada la ventana sale de la caja del detector, que no
tiene el tamano exacto. Remedio sin entrenar: segmentar, tomar la caja de la mascara predicha, volver a
recortar la ventana con esa caja y segmentar de nuevo (`n_iter` veces):

    caja_{t+1} = alfa * caja(mascara_t) + (1 - alfa) * caja_t

Lo que NO cambia: las detecciones, el umbral del detector y que deteccion acierta que masa (se deciden con las
cajas del campeon, antes de iterar). Solo cambia la ventana con la que se segmenta cada acierto; la sensibilidad
es identica y la comparacion de Dice es pareada masa a masa.

Solo validacion: usa `CascadaVal` (CBIS `val`) y `CascadaExterna` (TOMPEI `val_ext`) con sus guardas.

Uso:  python -m pseudomass.descartados.autonomo.reventana --gpu 2 --out <carpeta>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from pseudomass.evaluacion import cascada_val as C


def caja_de_mascara_en_cache(prob: np.ndarray, caja_cache, escala: float, contexto: float, umbral_bin: float = 0.5):
    """Caja (px de la cache) de la componente central de `prob > umbral_bin`; None si la mascara esta vacia.

    `prob` es el centro de 512 de la ventana de 768 recortada con `contexto` veces el lado de `caja_cache`
    (misma geometria que `cascada_val.cortar_ventanas`, con la caja redondeada como en la clave de cache).
    """
    from pseudomass.deteccion import reajuste as refine

    box, _ = refine.mask_box(prob, umbral_bin)
    if box is None:
        return None
    c = (C.VENTANA - prob.shape[0]) // 2
    x0, y0, x1, y1 = np.round(np.asarray(caja_cache, np.float64) / escala, C.REDONDEO)
    side = max(int(round(max(y1 - y0, x1 - x0) * contexto)), 64)
    top, left = int((y0 + y1) // 2 - side // 2), int((x0 + x1) // 2 - side // 2)
    f = side / C.VENTANA
    orig = np.array([left + (box[0] + c) * f, top + (box[1] + c) * f, left + (box[2] + c) * f, top + (box[3] + c) * f])
    return (orig * escala).astype(np.float32)


def cascada_iterativa(cv: C.CascadaVal, preds: list[dict], umbral: float, n_iter: int = 3, alfa: float = 1.0,
                      contexto: float = C.CONTEXTO_REPORTE, tta: bool = True, umbral_bin: float = 0.5) -> dict:
    """Dice por masa tras 0..n_iter re-ventaneos. Devuelve {"tablas": [DataFrame por iteracion], "cajas": [...]}.

    La tabla de la iteracion 0 es exactamente la de `evaluar_cascada_val` con ese umbral.
    """
    from pseudomass.evaluacion.analysis import _central_component

    d = cv.datos
    cv.exigir(d["val"].to_dict("records"))
    gts, ids = d["gts"], d["val"].image_id.tolist()
    golpes = [x for x in C.asignar_detecciones(preds, gts, umbral) if x["masa"] >= 0]
    cajas = [np.asarray(x["box"], np.float32) for x in golpes]
    tablas, historial = [], [list(cajas)]
    for it in range(n_iter + 1):
        probs, tgts = cv.probabilidades([(x["i"], b) for x, b in zip(golpes, cajas)], contexto, tta)
        dets = [x | {"dice": C.dice_binario(_central_component(p > umbral_bin), t)} for x, p, t in zip(golpes, probs, tgts)]
        tablas.append(C.tabla_masas(gts, dets, ids))
        if it == n_iter:
            break
        nuevas = []
        for x, b, p in zip(golpes, cajas, probs):
            m = caja_de_mascara_en_cache(p, b, float(d["escala"][x["i"]]), contexto, umbral_bin)
            nuevas.append(b if m is None else (alfa * m + (1 - alfa) * b).astype(np.float32))
        cajas = nuevas
        historial.append(list(cajas))
    return {"tablas": tablas, "cajas": historial, "n_aciertos": len(golpes)}


def comparar(tablas, pacientes, n: int = 2000) -> list[dict]:
    """Dice de cada iteracion y diferencia pareada con la iteracion 0 (IC95 por remuestreo de pacientes)."""
    from pseudomass.deteccion.diagnostico_digital import ic_pareado

    base = tablas[0]
    grupos = np.array([pacientes[i] for i in base.i])
    out = []
    for it, t in enumerate(tablas):
        dif, lo, hi = ic_pareado(t.dice.to_numpy() - base.dice.to_numpy(), grupos, n)
        todas, halladas = C.resumen_masas(t)
        out.append({"iter": it, "dice_todas": todas, "dice_halladas": halladas, "dif_todas": dif, "ic95_dif": [lo, hi],
                    "mejoran": int((t.dice > base.dice + 1e-9).sum()), "empeoran": int((t.dice < base.dice - 1e-9).sum())})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iter", type=int, default=4)
    ap.add_argument("--alfas", type=float, nargs="+", default=[1.0, 0.5])
    ap.add_argument("--pesos", type=Path, default=None, help="best.pt de otro segmentador (por defecto, el campeon)")
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    from pseudomass.evaluacion import campeon as E

    a.out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    res = {}
    # CBIS validacion: umbral a 1 FP/img de la propia validacion (definicion de la metrica principal)
    cbis = C.CascadaVal(device)
    if a.pesos is not None:  # p. ej. un segmentador robusto a la escala de `entrenar_seg`
        from pseudomass.evaluacion.evaluar_seg import cargar_modelo

        cbis._modelo = cargar_modelo(a.pesos, device)
    boxes, scores = C.cargar_npz_val(E.NPZ_CAMPEON)
    preds = [{"boxes": np.asarray(b, np.float32).reshape(-1, 4), "scores": np.asarray(s, np.float32)} for b, s in zip(boxes, scores)]
    umbral, _, _ = C.umbral_a_fp(preds, cbis.datos["gts"], 1.0)
    pac = ["_".join(s.split("_")[:2]) for s in cbis.datos["val"].image_id]
    # TOMPEI val_ext: mismo umbral, sin reajustar
    filas = E.cargar_filas()
    tompei = E.CascadaExterna(filas, E.CACHE, json.loads((E.SALIDA / "rutas_dicom.json").read_text()), device=device)
    tompei._modelo = cbis.modelo
    preds_t = E.cargar_preds(E.SALIDA / "pred_val_ext.npz")
    for nombre, cv, p, grupos in (("cbis_val", cbis, preds, pac), ("tompei_val_ext", tompei, preds_t, filas.study_id.tolist())):
        res[nombre] = {"umbral": umbral}
        for alfa in a.alfas:
            r = cascada_iterativa(cv, p, umbral, a.iter, alfa)
            filas_it = comparar(r["tablas"], grupos)
            res[nombre][f"alfa_{alfa:g}"] = filas_it
            for t_i, t in enumerate(r["tablas"]):
                t.to_csv(a.out / f"tabla_{nombre}_alfa{alfa:g}_iter{t_i}.csv", index=False)
            for f in filas_it:
                print(f"{nombre} alfa {alfa:g} iter {f['iter']}: todas {f['dice_todas']:.4f} halladas {f['dice_halladas']:.4f} "
                      f"dif {f['dif_todas']:+.4f} [{f['ic95_dif'][0]:+.4f}; {f['ic95_dif'][1]:+.4f}] "
                      f"(+{f['mejoran']}/-{f['empeoran']})", flush=True)
    (a.out / "reventana.json").write_text(json.dumps(res, indent=1))
    print("TERMINADO", flush=True)


if __name__ == "__main__":
    main()
