"""Barrido de los genes de segmentacion/posprocesado de la cascada (exp027), con validacion cruzada anidada.

Genes: contexto de la ventana, umbral de binarizacion, TTA, origen de las cajas (las ya reajustadas del
campeon o el reajuste desde `fused_seg_val.npz` con alfa/beta) y segmentador (U-Net ConvNeXt-T de exp005,
U-Net++ ResNet34 de exp023). Rejilla completa, 2 x (1 + 9) x 5 x 4 x 2 = 800 configuraciones.

Protocolo (solo imagenes `role == "val"`; la prueba esta bloqueada por `cascada_val.exigir_val`):
*   Pliegues por paciente: los de `pool.Pool` (misma particion y semilla que el motor genetico).
*   Para cada configuracion se miden, con `evaluar_cascada_val(indices=...)`: las 188 imagenes (en muestra),
    cada pliegue k reservado (umbral a 1 FP/img fijado en el pliegue k, igual que la linea base) y los otros
    4 pliegues (umbral fijado en ellos; es donde se "busca").
*   Analisis: para cada pliegue externo k se elige la configuracion con mejor Dice_todas en los otros 4; se
    mide en k. Se juntan las masas de los 5 pliegues reservados y se compara con la configuracion por defecto
    (campeon) medida igual. IC 95 % de la diferencia pareada por bootstrap por paciente.

Uso:
    python -m pseudomass.descartados.autonomo.barrido_seg barrer  --seg exp005 --gpu 0 --out DIR
    python -m pseudomass.descartados.autonomo.barrido_seg barrer  --seg unetpp --gpu 1 --out DIR
    python -m pseudomass.descartados.autonomo.barrido_seg analizar --out DIR [--figura PNG]
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from pseudomass import rutas

PRED_DIR = rutas.campeon() / "outputs" / "conjunto_heterogeneo"
SEGMENTADORES = {
    "exp005": {"config": "exp005_lab_segmentacion.yaml", "run": "r1_enc_convnext_t"},
    "unetpp": {"config": "exp005_lab_segmentacion.yaml", "run": "b4_unetpp_r34"},  # el de exp023
}
CONTEXTOS = (2.0, 2.5, 3.0, 3.5, 4.0)
UMBRALES = (0.3, 0.4, 0.5, 0.6)
TTAS = (True, False)
ALFAS = (0.3, 0.5, 0.7)
BETAS = (0.5, 1.0, 1.5)
DEFECTO = {"seg": "exp005", "fuente": "campeon", "alfa": None, "beta": None, "contexto": 3.0, "umbral_bin": 0.5,
           "tta": True}
SEMILLA_BOOT, N_BOOT = 0, 2000


def clave(c: dict) -> str:
    return json.dumps([c[k] for k in ("seg", "fuente", "alfa", "beta", "contexto", "umbral_bin", "tta")])


def fuentes() -> list[tuple[str, float | None, float | None]]:
    return [("campeon", None, None)] + [("fused", a, b) for a in ALFAS for b in BETAS]


def rejilla(seg: str) -> list[dict]:
    """Todas las configuraciones de un segmentador; la de defecto (si es de ese segmentador) va primera."""
    cfgs = [{"seg": seg, "fuente": f, "alfa": a, "beta": b, "contexto": c, "umbral_bin": u, "tta": t}
            for c, t, u, (f, a, b) in itertools.product(CONTEXTOS, TTAS, UMBRALES, fuentes())]
    cfgs.sort(key=lambda c: clave(c) != clave(DEFECTO))
    return cfgs


def pliegues_pool():
    """(fold por imagen, study_id por imagen, image_id por imagen) con la particion EXACTA del motor (`Pool`)."""
    from pseudomass.evaluacion.pool import Pool

    p = Pool()
    return p.fold.copy(), [r["study_id"] for r in p.rows], [r["image_id"] for r in p.rows]


def _res(r: dict) -> dict:
    return {"dice_todas": r["dice_todas"], "dice_halladas": r["dice_halladas"], "sens_1fp": r["sens_1fp"],
            "umbral": r["umbral"], "n_masas": r["n_masas"], "n_halladas": r["n_halladas"]}


def barrer(seg: str, out: Path, device: str = "cuda", limite: int | None = None, workers: int = 64,
           tta: str = "ambos") -> None:
    from pseudomass.deteccion import reajuste as refine

    from pseudomass.evaluacion import cascada_val as C

    out.mkdir(parents=True, exist_ok=True)
    fold, studies, image_ids = pliegues_pool()
    cv = C.CascadaVal(device, SEGMENTADORES[seg], workers=workers, max_entradas=24000)
    d = cv.datos
    assert d["val"].image_id.tolist() == image_ids, "el orden de la validacion no coincide con el del Pool"
    boxes_c, scores_c = C.cargar_npz_val(PRED_DIR / "final_predictions.npz")
    z = np.load(PRED_DIR / "fused_seg_val.npz")  # sin reajustar, solo val
    n = len(boxes_c)
    base_f = [{"boxes": z[f"{i}|boxes"], "scores": z[f"{i}|scores"]} for i in range(n)]
    n_img = len(fold)
    todos = np.arange(n_img)
    rutas = out / f"parcial_{seg}_{tta}.jsonl"  # un archivo por (segmentador, tta): se pueden lanzar en paralelo
    hechas = set()
    if rutas.exists():
        hechas = {clave(json.loads(l)["cfg"]) for l in rutas.read_text().splitlines() if l.strip()}
    cfgs = [c for c in rejilla(seg) if clave(c) not in hechas and tta in ("ambos", "si" if c["tta"] else "no")]
    if limite:
        cfgs = cfgs[:limite]
    print(f"[{seg}] {len(cfgs)} configuraciones por evaluar ({len(hechas)} ya hechas)", flush=True)
    canon: dict[tuple[int, int], int] | None = None
    mascaras_cache: dict = {}
    t0 = time.time()
    with open(rutas, "a") as f:
        for n_cfg, c in enumerate(cfgs):
            t1 = time.time()
            if c["fuente"] == "campeon":
                b, s = boxes_c, scores_c
            else:  # reajuste desde las cajas fusionadas sin reajustar; las mascaras no dependen de alfa/beta
                mk = (c["contexto"], c["tta"], c["umbral_bin"])
                if mk not in mascaras_cache:
                    mascaras_cache.clear()
                    mascaras_cache[mk] = C.mascaras_de_cajas(base_f, cv, *mk)
                nuevas = refine.apply(mascaras_cache[mk], c["alfa"], c["beta"])
                b, s = [p["boxes"] for p in nuevas], [p["scores"] for p in nuevas]
            kw = dict(cache=cv, tta=c["tta"], umbral_bin=c["umbral_bin"], contexto=c["contexto"])
            full = C.evaluar_cascada_val(b, s, **kw)
            if canon is None:
                canon = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(full["tabla"].i, full["tabla"].masa))}
            held_vec = np.full(len(canon), np.nan)
            held, search = [], []
            for k in range(int(fold.max()) + 1):
                r = C.evaluar_cascada_val(b, s, indices=todos[fold == k], **kw)
                held.append(_res(r))
                for i, j, dc in zip(r["tabla"].i, r["tabla"].masa, r["tabla"].dice):
                    held_vec[canon[(int(i), int(j))]] = dc
                search.append(_res(C.evaluar_cascada_val(b, s, indices=todos[fold != k], **kw)))
            assert not np.isnan(held_vec).any()
            rec = {"cfg": c, "full": _res(full), "held": held, "search": search,
                   "held_dice": [round(float(x), 6) for x in held_vec],
                   "mass_i": [k[0] for k in canon], "mass_j": [k[1] for k in canon]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[{seg}] {n_cfg + 1}/{len(cfgs)} {clave(c)} full {full['dice_todas']:.4f} "
                  f"{time.time() - t1:.1f}s (total {(time.time() - t0) / 60:.1f} min) cache {cv.stats}", flush=True)


# --- analisis --------------------------------------------------------------------------------------
def cargar(out: Path) -> list[dict]:
    recs = []
    for p in sorted(out.glob("parcial_*.jsonl")):
        recs += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return recs


def bootstrap_pacientes(dif: np.ndarray, paciente: np.ndarray, n_boot: int = N_BOOT, semilla: int = SEMILLA_BOOT):
    """IC 95 % (percentiles) de la media de `dif` (por masa) remuestreando PACIENTES completos."""
    pac, inv = np.unique(paciente, return_inverse=True)
    suma = np.bincount(inv, weights=dif, minlength=len(pac))
    cuenta = np.bincount(inv, minlength=len(pac)).astype(float)
    rng = np.random.default_rng(semilla)
    idx = rng.integers(0, len(pac), size=(n_boot, len(pac)))
    medias = suma[idx].sum(1) / cuenta[idx].sum(1)
    return float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5)), medias


def analizar(out: Path, figura: Path | None = None) -> dict:
    import pandas as pd

    recs = cargar(out)
    mi = recs[0]  # orden canonico de masas (el mismo en todos los registros)
    mass_i, mass_j = np.array(mi["mass_i"]), np.array(mi["mass_j"])
    fold, studies, _ = pliegues_pool()
    n_pl = int(fold.max()) + 1
    fold_masa = fold[mass_i]
    pac_masa = np.array(studies)[mass_i]
    n_masas = len(mass_i)
    cfgs = [r["cfg"] for r in recs]
    claves = [clave(c) for c in cfgs]
    i_def = claves.index(clave(DEFECTO))
    held = np.array([r["held_dice"] for r in recs])                               # (n_cfg, n_masas)
    search = np.array([[r["search"][k]["dice_todas"] for k in range(n_pl)] for r in recs])  # (n_cfg, n_pl)
    full = np.array([r["full"]["dice_todas"] for r in recs])

    elegidas, por_pliegue = [], []
    for k in range(n_pl):
        mejor = int(np.argmax(search[:, k]))
        if search[i_def, k] >= search[mejor, k] - 1e-12:  # empate: se queda el defecto
            mejor = i_def
        elegidas.append(mejor)
        m = fold_masa == k
        por_pliegue.append({"fold": k, "n_masas": int(m.sum()), "n_imagenes": int((fold == k).sum()),
                            "config_elegida": cfgs[mejor], "dice_busqueda_4_pliegues": float(search[mejor, k]),
                            "dice_busqueda_defecto": float(search[i_def, k]),
                            "dice_reservado_elegida": float(held[mejor, m].mean()),
                            "dice_reservado_defecto": float(held[i_def, m].mean())})
    res_proc = np.empty(n_masas)
    for k in range(n_pl):
        res_proc[fold_masa == k] = held[elegidas[k], fold_masa == k]
    res_def = held[i_def]
    dif = res_proc - res_def
    lo, hi, _ = bootstrap_pacientes(dif, pac_masa)
    lo_p, hi_p, _ = bootstrap_pacientes(res_proc, pac_masa)
    lo_d, hi_d, _ = bootstrap_pacientes(res_def, pac_masa)
    busq = float(np.mean([p["dice_busqueda_4_pliegues"] for p in por_pliegue]))
    busq_def = float(np.mean([p["dice_busqueda_defecto"] for p in por_pliegue]))

    # tabla de todas las configuraciones
    df = pd.DataFrame(cfgs)
    df["dice_full_todas"] = full
    df["dice_full_halladas"] = [r["full"]["dice_halladas"] for r in recs]
    df["sens_full_1fp"] = [r["full"]["sens_1fp"] for r in recs]
    for k in range(n_pl):
        df[f"dice_reservado_f{k}"] = [r["held"][k]["dice_todas"] for r in recs]
    for k in range(n_pl):
        df[f"dice_busqueda_sin_f{k}"] = search[:, k]
    df["dice_reservado_agrupado"] = held.mean(1)
    df["dice_busqueda_media"] = search.mean(1)
    df.sort_values("dice_full_todas", ascending=False).to_csv(out / "configuraciones.csv", index=False, float_format="%.5f")

    # mejor en muestra (informativo) y efectos marginales sobre las 188 imagenes completas
    orden = np.argsort(-full)
    mejores = [{"config": cfgs[i], "dice_full_todas": float(full[i]), "dice_full_halladas": df.dice_full_halladas[i],
                "sens_full_1fp": df.sens_full_1fp[i]} for i in orden[:10]]
    df["fuente_ab"] = np.where(df.fuente == "campeon", "campeon",
                               "fused a" + df.alfa.astype(str) + " b" + df.beta.astype(str))
    marg = {}
    for g in ("contexto", "umbral_bin", "tta", "seg", "fuente", "alfa", "beta"):
        sub = df if g not in ("alfa", "beta") else df[df.fuente == "fused"]
        gr = sub.groupby(g, dropna=False).dice_full_todas
        marg[g] = {str(k): {"media": float(v.mean()), "max": float(v.max())} for k, v in gr}
    marg_seg = {s: {g: {str(k): float(v.mean()) for k, v in df[df.seg == s].groupby(g).dice_full_todas}
                    for g in ("contexto", "umbral_bin")} for s in df.seg.unique()}

    res = {
        "n_configuraciones": len(recs), "n_esperado_rejilla": 2 * len(fuentes()) * len(CONTEXTOS) * len(UMBRALES) * len(TTAS),
        "segmentadores": sorted(df.seg.unique().tolist()),
        "protocolo": {"pliegues": n_pl, "n_masas": n_masas, "n_imagenes": int(len(fold)), "bootstrap_replicas": N_BOOT,
                      "bootstrap_semilla": SEMILLA_BOOT, "unidad_bootstrap": "paciente (study_id)",
                      "particion": "pool.Pool(folds=5, seed=0).fold (la del motor genetico)",
                      "umbral": "1 FP/img fijado en el conjunto donde se mide (pliegue reservado o los 4 de busqueda)"},
        "defecto": DEFECTO,
        "dice_todas_reservado_procedimiento": float(res_proc.mean()), "ic95_procedimiento": [lo_p, hi_p],
        "dice_todas_reservado_defecto": float(res_def.mean()), "ic95_defecto": [lo_d, hi_d],
        "diferencia_procedimiento_menos_defecto": float(dif.mean()), "ic95_diferencia_bootstrap_paciente": [lo, hi],
        "dice_busqueda_media_procedimiento": busq, "dice_busqueda_media_defecto": busq_def,
        "optimismo_procedimiento": busq - float(res_proc.mean()),
        "optimismo_defecto": busq_def - float(res_def.mean()),
        "por_pliegue": por_pliegue,
        "elegidas_estables": len({clave(cfgs[e]) for e in elegidas}) == 1,
        "n_elegidas_distintas": len({clave(cfgs[e]) for e in elegidas}),
        "mejor_en_muestra_188": mejores[0], "top10_en_muestra": mejores,
        "efectos_marginales_dice_full_media": marg, "efectos_marginales_por_segmentador": marg_seg,
        "defecto_dice_full": float(full[i_def]),
    }
    (out / "resumen.json").write_text(json.dumps(res, indent=1, default=str))
    if figura is not None:
        hacer_figura(res, df, figura)
    return res


def hacer_figura(res: dict, df, ruta: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    az, na, gr = "#1f77b4", "#d95f02", "#6b6b6b"
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    pl = res["por_pliegue"]
    x = np.arange(len(pl))
    a = ax[0]
    a.bar(x - 0.2, [p["dice_reservado_defecto"] for p in pl], 0.4, color=gr, label="Defecto (campeon)")
    a.bar(x + 0.2, [p["dice_reservado_elegida"] for p in pl], 0.4, color=az, label="Elegida con los otros 4 pliegues")
    for xi, p in zip(x, pl):
        a.text(xi - 0.2, p["dice_reservado_defecto"] + 0.005, f"{p['dice_reservado_defecto']:.3f}", ha="center", fontsize=8)
        a.text(xi + 0.2, p["dice_reservado_elegida"] + 0.005, f"{p['dice_reservado_elegida']:.3f}", ha="center", fontsize=8)
    lo, hi = res["ic95_diferencia_bootstrap_paciente"]
    a.set_xticks(x, [f"Pliegue {p['fold']}\n(n={p['n_masas']})" for p in pl])
    a.set_ylim(0.5, 0.88)
    a.set_ylabel("Dice (todas las masas), pliegue reservado")
    a.set_title(f"Dice reservado: agrupado {res['dice_todas_reservado_procedimiento']:.4f} vs "
                f"{res['dice_todas_reservado_defecto']:.4f}\ndif. {res['diferencia_procedimiento_menos_defecto']:+.4f} "
                f"(IC95 % paciente {lo:+.4f}, {hi:+.4f})", fontsize=10)
    a.legend(loc="upper center", ncol=2, fontsize=8, frameon=False)
    for a_, g, tit in ((ax[1], "contexto", "Contexto de la ventana (x lado de la caja)"),
                       (ax[2], "umbral_bin", "Umbral de binarizacion")):
        for seg, col in (("exp005", az), ("unetpp", na)):
            sub = df[df.seg == seg]
            if len(sub) == 0:
                continue
            m = sub.groupby(g).dice_full_todas
            a_.plot(m.mean().index, m.mean().values, "o-", color=col, label=f"{seg}: media")
            a_.plot(m.max().index, m.max().values, "s--", color=col, alpha=0.5, label=f"{seg}: mejor")
        a_.set_xlabel(tit)
        a_.set_ylabel("Dice (todas), 188 imagenes, en muestra")
        a_.set_title("Efecto marginal de " + g.replace("_", " "), fontsize=10)
        a_.legend(fontsize=7, frameon=False)
        a_.grid(alpha=0.25)
    fig.suptitle("exp027: barrido de genes de segmentacion, validacion cruzada anidada por paciente (solo validacion)",
                 fontsize=11)
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=140)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("barrer")
    b.add_argument("--seg", choices=sorted(SEGMENTADORES), required=True)
    b.add_argument("--gpu", type=int, default=0)
    b.add_argument("--out", required=True)
    b.add_argument("--limite", type=int)
    b.add_argument("--workers", type=int, default=64)
    b.add_argument("--tta", choices=["si", "no", "ambos"], default="ambos", help="subconjunto de la rejilla (para paralelizar)")
    a = sub.add_parser("analizar")
    a.add_argument("--out", required=True)
    a.add_argument("--figura")
    args = ap.parse_args(argv)
    if args.cmd == "barrer":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        barrer(args.seg, Path(args.out), limite=args.limite, workers=args.workers, tta=args.tta)
    else:
        r = analizar(Path(args.out), Path(args.figura) if args.figura else None)
        print(json.dumps({k: r[k] for k in ("dice_todas_reservado_procedimiento", "dice_todas_reservado_defecto",
                                            "diferencia_procedimiento_menos_defecto",
                                            "ic95_diferencia_bootstrap_paciente", "optimismo_procedimiento")}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
