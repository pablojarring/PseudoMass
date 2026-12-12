"""N7: Dice de cascada de conjuntos de 10 Faster R-CNN SIN VinDr (variabilidad del contraste (i) a nivel de sistema). SOLO VALIDACION.

    python scripts/estudios/n7_sin_vindr_cascada.py ejecutar --out DIR --gpu G --n-conjuntos N [--bases cbis tompei cesm] [--solo E_V10 s00 ...]
    python scripts/estudios/n7_sin_vindr_cascada.py resumir  --out DIR --n-conjuntos N

Sistema evaluado (el "intermedio" de la tabla oficial, `exp057_prueba_unica_saml/val/tabla.json`): detecciones de un conjunto de 10 detectores
(Platt por miembro ajustado en CBIS val, pesos uniformes, WBF con IoU 0,55: `factores_digital.fundir_conjunto`), reajuste de cada caja con la mascara
del segmentador del campeon (`cascada_val.reajustar`), segmentador del campeon, Dice de la deteccion de mayor puntuacion que acierta cada masa
(masa no hallada = 0), umbral de 1 FP/img de la propia validacion de cada base (regla `propio`/(b); en CBIS val coincide con la regla (a)).
Es el mismo camino que `evaluar_seg --detecciones ... --regla propio` (columna `campeon` del modelo, serie `cascada_top`), sin los segmentadores del candidato.

Conjuntos: los mismos de R1.4 (`exp062_r1_sin_vindr`): `r1_sin_vindr.conjuntos_al_azar` sobre los 13 EfficientNet-B5 Mammo-CLIP con `vindr = 0`
de `exp041_factores_digital/tabla.csv`; aqui se usan los `N` primeros (s00, s01, ...). No toca `test`, `test_ext` ni VinDr `test`. No elige nada.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from pseudomass import rutas

REPO = Path(__file__).resolve().parents[2]
EXP = rutas.experimentos()
EXP041, EXP047, EXP048 = EXP / "exp041_factores_digital", EXP / "exp047_cdd_cesm", EXP / "exp048_ultra_digital"
EXP057 = EXP / "exp057_prueba_unica_saml" / "val" / "tabla.json"
EXP062 = EXP / "exp062_r1_sin_vindr"
SALIDA = EXP / "exp070_n7_sin_vindr_cascada"
BASES = {"cbis": "cbis_val", "tompei": "tompei_val_ext", "cesm": "cesm_val_ext"}
ETIQUETA = {"cbis": "CBIS val", "tompei": "TOMPEI val_ext", "cesm": "CDD-CESM val_ext"}
ROL = {"cbis": "val", "tompei": "val_ext", "cesm": "val_ext"}
TOL_REPRO = 0.001
N_COMPLETO, N_REDUCIDO, LIMITE_HORAS = 30, 10, 2.0  # regla de decision (fijada antes de ver cifras de Dice sin VinDr, ver docs/historico/n7_sin_vindr_cascada.md)

_spec = importlib.util.spec_from_file_location("r1_sin_vindr", REPO / "scripts" / "estudios" / "r1_sin_vindr.py")
R1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R1)


# --- seleccion de conjuntos (pura, sin GPU) -------------------------------------------------------
def sin_vindr() -> list[str]:
    """Los 13 EfficientNet-B5 Mammo-CLIP con `vindr = 0` de `exp041_factores_digital/tabla.csv`."""
    return R1.sin_vindr()


def seleccionar(n: int = N_COMPLETO) -> dict[str, list[str]]:
    """Los `n` primeros conjuntos de R1.4 (`s00`, `s01`, ...): mismos miembros que `exp062_r1_sin_vindr` (determinista, semilla de R1)."""
    todos = R1.conjuntos_al_azar(sin_vindr(), N_COMPLETO, R1.TAM, R1.SEMILLA)
    return {k: todos[k] for k in list(todos)[:n]}


def con_vindr(miembros: list[str]) -> list[str]:
    """Miembros con `vindr = 1` en `exp041_factores_digital/tabla.csv` (debe ser vacio en un conjunto sin VinDr)."""
    filas = {r["nombre"]: r for r in csv.DictReader(open(EXP041 / "tabla.csv"))}
    return [m for m in miembros if filas[m]["vindr"] != "0"]


def estadisticos(ev: float, sets: np.ndarray) -> dict:
    """Resumen de un Dice de E_V10 frente al de los conjuntos sin VinDr (misma base)."""
    d = ev - sets
    return {"E_V10": float(ev), "media": float(sets.mean()), "de": float(sets.std(ddof=1)) if len(sets) > 1 else float("nan"),
            "min": float(sets.min()), "max": float(sets.max()), "dif_media": float(d.mean()), "dif_min": float(d.min()), "dif_max": float(d.max()),
            "supera": int((d > 1e-12).sum()), "empata": int((np.abs(d) <= 1e-12).sum()), "de_n": int(len(sets))}


# --- cargadores (los mismos que `evaluar_seg`) ---------------------------------------------------
def cargar_base(base: str, device: str):
    """(cv, gts, pacientes por imagen) de la VALIDACION de la base, con los cargadores de `evaluar_seg.main`."""
    from pseudomass.evaluacion import cascada_val as C
    from pseudomass.evaluacion.auditoria import paciente_de
    from pseudomass.evaluacion import campeon as E

    if base == "cbis":
        cv = C.CascadaVal(device)
        return cv, cv.datos["gts"], [paciente_de(s) for s in cv.datos["val"].image_id]
    if base == "tompei":
        filas = E.cargar_filas()
        cv = E.CascadaExterna(filas, E.CACHE, json.loads(E.ruta_rutas(E.SALIDA).read_text()), device=device)
        return cv, cv.datos["gts"], filas.study_id.tolist()
    from pseudomass.datos.externas import cdd_cesm

    cv, _, gts, pac = cdd_cesm.cargar(EXP047, device)
    return cv, gts, [str(x) for x in pac]


def carpeta(base: str, nombre: str) -> Path:
    """Carpeta con `pred/<miembro>.npz`: E_V10 como en la tabla oficial (exp048); los sin VinDr como en R1.4 (exp041; CDD-CESM: `exp062/cesm`, CPU fp32)."""
    if nombre == "E_V10":
        return EXP048 / "cesm" if base == "cesm" else EXP048
    return EXP062 / "cesm" if base == "cesm" else EXP041


def un_sistema(nombre: str, miembros: list[str], base: str, cv, gts, pac, modelo, device: str, platt: dict) -> dict:
    from pseudomass.evaluacion import cascada_val as C
    from pseudomass.evaluacion import evaluar_seg as ES
    from pseudomass.deteccion import factores_digital as F
    from pseudomass.segmentacion import seg_lab

    t0 = time.time()
    fus = F.fundir_conjunto(miembros, carpeta(base, nombre), ROL[base], None, platt={m: tuple(platt[m]) for m in miembros})
    p = C.reajustar(fus, cv, 0.5, 1.0, C.CONTEXTO_REPORTE, True, 0.5)
    t1 = time.time()
    u = float(C.umbral_a_fp(p, gts, 1.0)[0])
    cv.exigir(cv.datos["val"].to_dict("records"))
    golpes = [x for x in C.asignar_detecciones(p, gts, u) if x["masa"] >= 0]
    xg, tg = ES.ventanas(cv, [(x["i"], x["box"]) for x in golpes], C.CONTEXTO_REPORTE, 16)
    dg = ES.dices(seg_lab.predict(modelo, xg, device, tta=True), tg)
    top = ES.dice_top([len(g) for g in gts], golpes, dg)
    tabla = C.tabla_masas(gts, [x | {"dice": float(v)} for x, v in zip(golpes, dg)])
    det = ES.metricas_detector(p, gts, u)
    r = {"nombre": nombre, "base": base, "umbral": u, "dice_top": float(top.mean()), "dice_mejor": float(tabla.dice.mean()),
         "sens_umbral": float(tabla.hallada.mean()), "n_masas": int(len(top)), "sens_froc_1fp": det["sens_centro"]["1.0"],
         "auc_froc01_center": det["auc_froc01"]["center"], "segundos_reajuste": t1 - t0, "segundos_total": time.time() - t0, "miembros": miembros}
    return r | {"_top": top, "_hallada": tabla.hallada.to_numpy(), "_grupos": np.array([str(pac[i]) for i in tabla.i])}


def ejecutar(out: Path, gpu: int, n: int, bases: list[str], solo: list[str] | None) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    from pseudomass.evaluacion import roles as R
    from pseudomass.deteccion import factores_digital as F
    from pseudomass.evaluacion import prueba_unica as P

    R.activar("val")  # solo validacion: nunca `test`
    device = "cuda:0"
    conj = {"E_V10": list(P.E_V10)} | seleccionar(n)
    for k, m in conj.items():
        if k != "E_V10":
            assert not con_vindr(m), f"{k} incluye miembros con VinDr"
    if solo:
        conj = {k: v for k, v in conj.items() if k in solo}
    (out / "res").mkdir(parents=True, exist_ok=True)
    (out / "conjuntos.json").write_text(json.dumps({"E_V10": list(P.E_V10)} | seleccionar(n), indent=1))
    cbis_cv = None
    for base in bases:
        cv, gts, pac = cargar_base(base, device)
        if base == "cbis":
            cbis_cv = cv
        elif cbis_cv is None:
            cbis_cv = cargar_base("cbis", device)[0]  # el segmentador y los gts de CBIS val (Platt) son los del campeon
        modelo = cbis_cv.modelo  # segmentador del campeon
        platt = F.platt_miembros(sorted({m for v in conj.values() for m in v if m not in P.E_V10}), EXP041, cbis_cv.datos["gts"])
        platt |= F.platt_miembros(P.E_V10, EXP048, cbis_cv.datos["gts"])
        for nombre, miembros in conj.items():
            f = out / "res" / f"{nombre}__{base}.json"
            if f.exists():
                continue
            r = un_sistema(nombre, miembros, base, cv, gts, pac, modelo, device, platt)
            np.savez_compressed(out / "res" / f"{nombre}__{base}.npz", dice_top=r.pop("_top"), hallada=r.pop("_hallada"), grupos=r.pop("_grupos"))
            f.write_text(json.dumps(r, indent=1))
            print(f"{nombre:6s} {base:7s} Dice top {r['dice_top']:.4f} sens umbral {r['sens_umbral']:.4f} u {r['umbral']:.4f} | reajuste {r['segundos_reajuste']:.0f} s, total {r['segundos_total']:.0f} s", flush=True)
    print("TERMINADO ejecutar", flush=True)


# --- resumen ------------------------------------------------------------------------------------
def reproduccion(out: Path) -> dict:
    """E_V10 recalculado frente al intermedio de `exp057_prueba_unica_saml/val/tabla.json` (regla propio): Dice de mayor puntuacion y sens. al umbral."""
    tj = json.loads(EXP057.read_text())["bases"]
    res = {}
    for b, nb in BASES.items():
        f = out / "res" / f"E_V10__{b}.json"
        if not f.exists():
            continue
        r, ref = json.loads(f.read_text()), tj[nb]["sistemas"]["intermedio|propio"]
        res[b] = {"dice_top": r["dice_top"], "ref_dice_top": ref["dice_top"], "dif_dice_top": r["dice_top"] - ref["dice_top"],
                  "sens_umbral": r["sens_umbral"], "ref_sens_umbral": ref["sens_umbral"], "dif_sens_umbral": r["sens_umbral"] - ref["sens_umbral"]}
        res[b]["coincide"] = bool(abs(res[b]["dif_dice_top"]) <= TOL_REPRO and abs(res[b]["dif_sens_umbral"]) <= TOL_REPRO)
    return res


def resumir(out: Path, n: int) -> dict:
    from pseudomass.deteccion.diagnostico_digital import ic_pareado

    tj = json.loads(EXP057.read_text())["bases"]
    nombres = list(seleccionar(n))
    res: dict = {"n_conjuntos": n, "conjuntos": seleccionar(n), "reproduccion": reproduccion(out), "bases": {}}
    for b, nb in BASES.items():
        ev = np.load(out / "res" / f"E_V10__{b}.npz")
        top = np.stack([np.load(out / "res" / f"{s}__{b}.npz")["dice_top"] for s in nombres])
        medias = top.mean(1)
        j = {s: json.loads((out / "res" / f"{s}__{b}.json").read_text()) for s in nombres}
        sistemas = tj[nb]["sistemas"]
        fila = {"n_masas": int(top.shape[1]), "E_V10": estadisticos(float(ev["dice_top"].mean()), medias),
                "por_conjunto": {s: float(m) for s, m in zip(nombres, medias)},
                "sens_umbral_conjuntos": {"media": float(np.mean([j[s]["sens_umbral"] for s in nombres])),
                                          "min": float(min(j[s]["sens_umbral"] for s in nombres)), "max": float(max(j[s]["sens_umbral"] for s in nombres)),
                                          "E_V10": json.loads((out / "res" / f"E_V10__{b}.json").read_text())["sens_umbral"]},
                "sens_froc_1fp_conjuntos": {"media": float(np.mean([j[s]["sens_froc_1fp"] for s in nombres])), "min": float(min(j[s]["sens_froc_1fp"] for s in nombres)),
                                            "max": float(max(j[s]["sens_froc_1fp"] for s in nombres)),
                                            "E_V10": json.loads((out / "res" / f"E_V10__{b}.json").read_text())["sens_froc_1fp"]},
                "campeon_propio": sistemas["campeon|propio"]["dice_top"], "campeon_cbis": sistemas["campeon|cbis"]["dice_top"],
                "intermedio_oficial_propio": sistemas["intermedio|propio"]["dice_top"],
                "efecto_i_oficial_propio": tj[nb]["diferencias"]["(i) detector (propio): intermedio - campeon"]}
        # efecto (i) con cada conjunto sin VinDr: conjunto - campeon (regla propio)
        fila["efecto_i_sin_vindr"] = {"media": float(medias.mean() - sistemas["campeon|propio"]["dice_top"]),
                                      "min": float(medias.min() - sistemas["campeon|propio"]["dice_top"]), "max": float(medias.max() - sistemas["campeon|propio"]["dice_top"]),
                                      "conjuntos_que_superan_al_campeon": int((medias > sistemas["campeon|propio"]["dice_top"]).sum())}
        # E_V10 frente a la media de los conjuntos, pareado por masa, IC por paciente
        d, lo, hi = ic_pareado(ev["dice_top"] - top.mean(0), ev["grupos"].astype(str), n=2000)
        fila["E_V10_menos_media_conjuntos"] = {"dif": float(d), "ic95": [float(lo), float(hi)]}
        res["bases"][b] = fila
    (out / "n7.json").write_text(json.dumps(res, indent=1))
    (out / "n7.md").write_text(a_markdown(res))
    return res


F3 = lambda x: f"{x:.3f}".replace(".", ",")  # noqa: E731
F4 = lambda x: f"{x:.4f}".replace(".", ",")  # noqa: E731
FS = lambda x: f"{x:+.3f}".replace(".", ",")  # noqa: E731


def a_markdown(res: dict) -> str:
    L = ["| Base | Campeon (oficial) | E_V10 (intermedio) | Sin VinDr: media ± DE | Sin VinDr: rango | E_V10 - conjunto: media [min.; max.] | E_V10 supera a | Efecto (i) oficial | Efecto (i) sin VinDr: media [min.; max.] |",
         "|---|---|---|---|---|---|---|---|---|"]
    for b, f in res["bases"].items():
        e = f["E_V10"]
        i = f["efecto_i_oficial_propio"]
        s = f["efecto_i_sin_vindr"]
        L.append(f"| {ETIQUETA[b]} ({f['n_masas']} masas) | {F3(f['campeon_propio'])} | {F3(e['E_V10'])} | {F3(e['media'])} ± {F3(e['de'])} | {F3(e['min'])}-{F3(e['max'])} | "
                 f"{FS(e['dif_media'])} [{FS(e['dif_min'])}; {FS(e['dif_max'])}] | {e['supera']} de {e['de_n']} | {FS(i['dif'])} [{FS(i['ic95'][0])}; {FS(i['ic95'][1])}] | "
                 f"{FS(s['media'])} [{FS(s['min'])}; {FS(s['max'])}] |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("orden", choices=["ejecutar", "resumir"])
    ap.add_argument("--out", type=Path, default=SALIDA)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--n-conjuntos", type=int, default=N_COMPLETO)
    ap.add_argument("--bases", nargs="+", default=list(BASES), choices=list(BASES))
    ap.add_argument("--solo", nargs="*", default=None, help="nombres de sistemas (E_V10, s00, ...) a calcular")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.orden == "ejecutar":
        ejecutar(a.out, a.gpu, a.n_conjuntos, a.bases, a.solo)
    else:
        r = resumir(a.out, a.n_conjuntos)
        print(json.dumps(r["reproduccion"], indent=1))
        print((a.out / "n7.md").read_text())


if __name__ == "__main__":
    main()
