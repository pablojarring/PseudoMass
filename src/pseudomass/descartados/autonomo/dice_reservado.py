"""Dice de la cascada en el pliegue RESERVADO de la validacion cruzada anidada del motor (solo validacion).

Para cada pliegue externo k: el genoma ganador de la busqueda (hecha con los otros 4 pliegues) se aplica a las
imagenes del pliegue k con la fusion del propio motor (`genome.evaluate`, Platt ajustado en los 4 pliegues de
busqueda) y se mide el Dice de la cascada con `cascada_val.evaluar_cascada_val(..., indices=<pliegue k>)`
(umbral a 1 FP/img fijado en las imagenes del pliegue). Metodos:

*   `motor:<etiqueta>`  genoma ganador de cada pliegue (json del motor), con reajuste de caja por mascara;
*   `campeon_aprox`     8 mejores Faster R-CNN + 4 YOLO/RT-DETR, Platt, WBF 0,55 (`motor.reference_genomes`),
                        con reajuste (el motor no lo aplica);
*   `campeon_real`      cajas de `conjunto_heterogeneo/final_predictions.npz` (ya reajustadas), sin reajuste.

Despues se juntan las masas de los 5 pliegues, se calcula el Dice_todas por metodo y la diferencia pareada
(motor - campeon real) con IC 95 % bootstrap POR PACIENTE. Nunca se lee la prueba (el pool solo lee `val|`).

Uso:  python -m pseudomass.descartados.autonomo.dice_reservado --motor exp025=<motor.json> --motor exp026=<motor.json>
          --out <dir> --figura <png> --gpu 3
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pseudomass import rutas

NPZ_CAMPEON = rutas.campeon() / "outputs" / "conjunto_heterogeneo" / "final_predictions.npz"
REAJUSTE = {"alfa": 0.5, "beta": 1.0}


def indices_pliegue(pool, k: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(imagenes de busqueda, imagenes reservadas) del pliegue externo k, como en `motor.run`."""
    train = tuple(int(i) for i in np.where(pool.fold != k)[0])
    test = tuple(int(i) for i in np.where(pool.fold == k)[0])
    return train, test


def cajas_fusionadas(pool, genoma: dict, k: int) -> tuple[list[np.ndarray], list[np.ndarray], tuple[int, ...]]:
    """Cajas/puntuaciones por imagen (alineadas con las 188; vacias fuera del pliegue k) con la fusion del motor.

    Platt (si el genoma lo usa) se ajusta en las imagenes de los otros 4 pliegues. Devuelve tambien `test`.
    """
    from pseudomass.descartados.autonomo import genome as G

    train, test = indices_pliegue(pool, k)
    r = G.evaluate(pool, genoma, test, fit_idx=train)
    vacio = (np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
    boxes = [vacio[0]] * pool.n_images
    scores = [vacio[1]] * pool.n_images
    for i, p in zip(test, r["preds"]):
        boxes[i], scores[i] = p["boxes"], p["scores"]
    return boxes, scores, test


def cajas_campeon_real(ruta=NPZ_CAMPEON):
    """Cajas del campeon (solo claves `val_*`)."""
    from pseudomass.evaluacion.cascada_val import cargar_npz_val

    return cargar_npz_val(ruta)


def bootstrap_pareado(a: np.ndarray, b: np.ndarray, pacientes: np.ndarray, reps: int = 2000, seed: int = 0) -> dict:
    """Diferencia de medias (a - b) de Dice por masa, con IC 95 % remuestreando PACIENTES completos.

    `a`, `b` alineados masa a masa; `pacientes[i]` = paciente de la masa i.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    ids, inv = np.unique(pacientes, return_inverse=True)
    n_p = len(ids)
    sa, sb = np.bincount(inv, a, n_p), np.bincount(inv, b, n_p)  # suma por paciente
    cnt = np.bincount(inv, minlength=n_p).astype(float)
    rng = np.random.default_rng(seed)
    d = np.empty(reps)
    for r in range(reps):
        m = rng.integers(0, n_p, n_p)
        d[r] = (sa[m].sum() - sb[m].sum()) / cnt[m].sum()
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"dif": float(a.mean() - b.mean()), "ic95": [float(lo), float(hi)], "n_masas": int(len(a)),
            "n_pacientes": int(n_p), "reps": reps, "seed": seed}


def _medir(cv, boxes, scores, test, reajuste: bool) -> dict:
    from pseudomass.evaluacion import cascada_val as C

    r = C.evaluar_cascada_val(boxes, scores, fp_img=1.0, reajuste=reajuste, cache=cv, indices=test, **(REAJUSTE if reajuste else {}))
    return r


def medir_todo(pool, cv, genomas: dict[str, list[dict]], log=print) -> dict:
    """Devuelve {metodo: {"tablas": [DataFrame por pliegue], "pliegues": [resumen por pliegue]}}."""
    from pseudomass.descartados.autonomo import motor

    champ = motor.reference_genomes(pool)["campeon_aprox"]
    real_b, real_s = cajas_campeon_real()
    out: dict = {}
    metodos = [(m, gs, True) for m, gs in genomas.items()] + [("campeon_aprox", [champ] * pool.folds, True),
                                                              ("campeon_real", None, False)]
    for nombre, gs, reajuste in metodos:
        out[nombre] = {"tablas": [], "pliegues": []}
        for k in range(pool.folds):
            t0 = time.time()
            if gs is None:
                _, test = indices_pliegue(pool, k)
                boxes, scores = real_b, real_s
            else:
                boxes, scores, test = cajas_fusionadas(pool, gs[k], k)
            r = _medir(cv, boxes, scores, test, reajuste)
            out[nombre]["tablas"].append(r["tabla"])
            res = {"fold": k, "dice_todas": r["dice_todas"], "dice_halladas": r["dice_halladas"], "sens_1fp": r["sens_1fp"],
                   "umbral": r["umbral"], "n_masas": r["n_masas"], "n_halladas": r["n_halladas"], "n_imagenes": r["n_imagenes"]}
            out[nombre]["pliegues"].append(res)
            log(f"  {nombre} pliegue {k}: Dice_todas {res['dice_todas']:.4f} sens@1FP {res['sens_1fp']:.3f} "
                f"({res['n_halladas']}/{res['n_masas']} halladas, {time.time() - t0:.0f}s)")
    return out


def resumir(pool, medido: dict, reps: int = 2000, seed: int = 0, referencia: str = "campeon_real") -> dict:
    """Junta las masas de los 5 pliegues y compara cada metodo contra `referencia` (pareado, por paciente)."""
    import pandas as pd

    juntas = {m: pd.concat(v["tablas"], ignore_index=True) for m, v in medido.items()}
    ref = juntas[referencia]
    paciente = np.array([pool.rows[int(i)]["study_id"] for i in ref.i])
    res: dict = {}
    for m, t in juntas.items():
        if not (t.i.to_numpy() == ref.i.to_numpy()).all() or not (t.masa.to_numpy() == ref.masa.to_numpy()).all():
            raise RuntimeError(f"{m}: las masas no estan alineadas con {referencia}")
        res[m] = {"dice_todas": float(t.dice.mean()), "dice_halladas": float(t[t.hallada].dice.mean()),
                  "n_masas": int(len(t)), "n_halladas": int(t.hallada.sum()),
                  "por_pliegue": [p["dice_todas"] for p in medido[m]["pliegues"]],
                  "sens_1fp_por_pliegue": [p["sens_1fp"] for p in medido[m]["pliegues"]]}
        if m != referencia:
            res[m]["vs_" + referencia] = bootstrap_pareado(t.dice.to_numpy(), ref.dice.to_numpy(), paciente, reps, seed)
    return res


def figura(res: dict, ruta, etiquetas: dict[str, str]) -> None:
    """Dice reservado por pliegue (barras agrupadas) y juntando los 5 pliegues."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colores = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#eda100"]
    metodos = list(res)
    ncol = len(res[metodos[0]]["por_pliegue"])
    x = np.arange(ncol + 1)
    w = 0.8 / len(metodos)
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    for j, m in enumerate(metodos):
        v = res[m]["por_pliegue"] + [res[m]["dice_todas"]]
        barras = ax.bar(x + (j - (len(metodos) - 1) / 2) * w, v, w * 0.88, color=colores[j], label=etiquetas.get(m, m))
        for b, val in zip(barras, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=6.5, color="#52514e")
    ax.set_xticks(x, [f"Pliegue {k}" for k in range(ncol)] + ["5 pliegues\n(todas las masas)"])
    ax.set_ylabel("Dice de la cascada (todas las masas)")
    lo = min(min(res[m]["por_pliegue"]) for m in metodos)
    ax.set_ylim(max(0, lo - 0.08), 1.0)
    ax.set_title("Dice de la cascada en el pliegue reservado, a 1 FP/img (solo validacion)", fontsize=11, loc="left")
    ax.legend(frameon=False, ncol=len(metodos), loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color="#e5e4df", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta)
    plt.close(fig)


def genomas_de_json(ruta) -> list[dict]:
    """Genoma ganador de cada pliegue externo, en orden de pliegue (solo claves del genoma de la etapa 1)."""
    from pseudomass.descartados.autonomo import genome as G

    ext = sorted(json.loads(Path(ruta).read_text())["externos"], key=lambda e: e["fold"])
    return [{k: e["genoma"][k] for k in (*G.STAGE1, "w")} for e in ext]


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Dice de la cascada en el pliegue reservado del motor (solo validacion).")
    ap.add_argument("--motor", action="append", required=True, metavar="ETIQUETA=JSON")
    ap.add_argument("--out", required=True, help="directorio de salida (json y csv)")
    ap.add_argument("--figura", default=None)
    ap.add_argument("--gpu", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args(argv)
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    from pseudomass.evaluacion.cascada_val import CascadaVal
    from pseudomass.evaluacion.pool import Pool

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pool = Pool()
    cv = CascadaVal("cuda", workers=a.workers)
    # el orden de las imagenes del pool debe coincidir con el de la cascada
    gts_c = cv.datos["gts"]
    assert len(gts_c) == pool.n_images and all(np.allclose(g1, g2) for g1, g2 in zip(gts_c, pool.gts)), "GT desalineadas"
    genomas = {}
    for s in a.motor:
        et, ruta = s.split("=", 1)
        genomas["motor_" + et] = genomas_de_json(ruta)
    medido = medir_todo(pool, cv, genomas)
    res = resumir(pool, medido, a.reps, a.semilla)
    (out / "dice_reservado.json").write_text(json.dumps({"fecha": time.strftime("%F"), "resultados": res,
                                                         "genomas": {m: g for m, g in genomas.items()}}, indent=1))
    import pandas as pd

    pd.concat([t.assign(metodo=m, pliegue=k) for m, v in medido.items() for k, t in enumerate(v["tablas"])]
              ).to_csv(out / "dice_reservado_masas.csv", index=False)
    for m, r in res.items():
        extra = r.get("vs_campeon_real")
        print(f"{m}: Dice_todas {r['dice_todas']:.4f} ({r['n_halladas']}/{r['n_masas']} halladas)"
              + (f"  dif vs campeon real {extra['dif']:+.4f} IC95 [{extra['ic95'][0]:+.4f}, {extra['ic95'][1]:+.4f}]" if extra else ""))
    if a.figura:
        et = {m: m.replace("motor_", "Motor ") for m in res} | {"campeon_aprox": "Campeon aprox. (con reajuste)",
                                                                "campeon_real": "Campeon real (sin reajuste extra)"}
        figura(res, a.figura, et)
    return res


if __name__ == "__main__":
    main()
