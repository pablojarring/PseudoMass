"""Que calibracion usar antes de fundir los cuatro detectores: sin calibrar, temperatura, Platt o isotonica (solo validacion).

Pregunta de revisor: por que Platt y no el escalado de temperatura (Guo et al., ICML 2017), que es lo mas usado en redes profundas.
Para una puntuacion binaria, la temperatura es Platt sin termino independiente: sigmoid(logit(s) / T) frente a sigmoid(a logit(s) + b).
Las cuatro son monotonas, asi que no cambian el orden de las cajas de un detector suelto; solo cambian la fusion de los cuatro
(WBF promedia las puntuaciones calibradas) y, con ella, la FROC del conjunto.

Igual que el sistema: cada calibrador se ajusta por detector en la validacion de CBIS-DDSM (caja acertada = IoU >= 0,5 con una masa),
pesos uniformes y WBF con IoU 0,55. Se mide la FROC del conjunto fundido (acierto IoU >= 0,1) en la validacion de las cuatro bases.
No incluye el reajuste de cajas con la mascara, que va despues y es el mismo para todos. No lee ninguna particion de prueba ni cambia
el sistema congelado: es un analisis a posteriori.

    PYTHONPATH=src python scripts/estudios/calibracion.py [--out DIR]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from pseudomass import rutas

E4 = ["exp042_vd_cut_s11", "exp042_vd_cut_s13", "exp042_vd_cut_s12", "exp042_vd_top3_s4"]
EXP = rutas.experimentos()
CARPETAS = {"cbis": (EXP / "exp041_factores_digital", "val"), "tompei": (EXP / "exp041_factores_digital", "val_ext"),
            "cesm": (EXP / "exp048_ultra_digital" / "cesm", "val_ext"), "inbreast": (EXP / "exp059_inbreast" / "ev10", "val_ext")}
PUNTOS = (0.25, 0.5, 1.0, 2.0, 4.0)
METODOS = ("ninguna", "temperatura", "platt", "isotonica")


def logit(s):
    s = np.clip(np.asarray(s, np.float64), 1e-4, 1 - 1e-4)
    return np.log(s / (1 - s))


def ejemplos(miembro_val, gts_val):
    """(puntuaciones, acierto IoU >= 0,5) de todas las cajas de un detector en CBIS val: lo mismo que `wbf.platt`."""
    from pseudomass.evaluacion import metricas as M

    s, y = [], []
    for vistas, g in zip(miembro_val, gts_val):
        for v in vistas:
            s.append(np.asarray(v["scores"], np.float64))
            y.append(M.box_iou(v["boxes"], g).max(1) >= 0.5 if len(g) else np.zeros(len(v["scores"]), bool))
    return np.concatenate(s), np.concatenate(y)


def ajustar(metodo, s, y):
    """Funcion puntuacion -> probabilidad, ajustada en CBIS val."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    if metodo == "ninguna":
        return lambda x: np.asarray(x, np.float32), {}
    if metodo == "temperatura":
        lr = LogisticRegression(C=1e3, fit_intercept=False).fit(logit(s)[:, None], y)
        a = float(lr.coef_[0, 0])
        return (lambda x: (1 / (1 + np.exp(-a * logit(x)))).astype(np.float32)), {"T": 1 / a}
    if metodo == "platt":  # identico a `wbf.platt` + `wbf.calibrate`
        lr = LogisticRegression(C=1e3).fit(logit(s)[:, None], y)
        a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return (lambda x: (1 / (1 + np.exp(-(a * logit(x) + b)))).astype(np.float32)), {"a": a, "b": b}
    iso = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(s, y)
    return (lambda x: np.asarray(iso.predict(np.asarray(x, np.float64)), np.float32)), {"escalones": int(len(iso.X_thresholds_))}


def aplicar(f, imagenes):
    return [[{"boxes": v["boxes"], "scores": f(v["scores"]) if len(v["scores"]) else np.zeros(0, np.float32)} for v in vistas] for vistas in imagenes]


def anotaciones(base):
    from pseudomass.evaluacion import auditoria as A

    if base == "cbis":
        return A.cargar_cbis("cpu")[2]
    if base == "tompei":
        return A.cargar_tompei("cpu")[2]
    if base == "cesm":
        from pseudomass.datos.externas import cdd_cesm as CC

        return CC.cargar(CARPETAS["cesm"][0], "cpu")[2]
    from pseudomass.datos.externas import inbreast as IB

    return IB.cargar(EXP / "exp059_inbreast", "cpu")[2]


def main(argv=None):
    from pseudomass.deteccion import detector, ensemble
    from pseudomass.deteccion import wbf as fuse
    from pseudomass.evaluacion import roles as R

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=EXP / "exp072_calibracion")
    a = ap.parse_args(argv)
    R.activar("val")
    a.out.mkdir(parents=True, exist_ok=True)
    gts = {b: anotaciones(b) for b in CARPETAS}
    preds = {b: {m: ensemble._load(c / "pred" / f"{m}.npz") for m in E4} for b, (c, _) in CARPETAS.items()}
    res = {"miembros": E4, "ajuste": "CBIS-DDSM val, acierto IoU >= 0,5", "acierto_froc": "IoU >= 0,1", "puntos_fp": list(PUNTOS),
           "parametros": {}, "froc": {}}
    for metodo in METODOS:
        cal = {}
        for m in E4:
            s, y = ejemplos(preds["cbis"][m]["val"], gts["cbis"])
            f, par = ajustar(metodo, s, y)
            res["parametros"].setdefault(metodo, {})[m] = par
            cal[m] = f
        for b, (_, rol) in CARPETAS.items():
            miembros = {m: {rol: aplicar(cal[m], preds[b][m][rol])} for m in E4}
            fundidas = fuse.fuse(miembros, E4, {}, rol, 0.55)
            fundidas = [{"boxes": np.asarray(x["boxes"], np.float32).reshape(-1, 4), "scores": np.asarray(x["scores"], np.float32).reshape(-1)}
                        for x in fundidas]
            t = detector.froc_table(fundidas, gts[b], "iou10", PUNTOS)
            res["froc"].setdefault(b, {})[metodo] = {str(k): round(float(v), 4) for k, v in t.items()} | {
                "media": round(float(np.mean(list(t.values()))), 4)}
        print(metodo, {b: res["froc"][b][metodo]["1.0"] for b in CARPETAS}, flush=True)
    (a.out / "calibracion.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("TERMINADO", a.out / "calibracion.json")


if __name__ == "__main__":
    main()
