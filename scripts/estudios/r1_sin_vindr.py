"""R1 (analisis 4 de `docs/historico/revision_capitulo.md` §5): linea base pareada SIN VinDr a nivel de deteccion (FROC), objeciones M5 y M7.

    python scripts/estudios/r1_sin_vindr.py predecir  --out DIR [--parte 0 --de 4]   # CPU: detectores sin VinDr en CDD-CESM `val_ext`
    python scripts/estudios/r1_sin_vindr.py evaluar   --out DIR [--reajuste]         # FROC de conjuntos de 10 sin VinDr frente a E_V10
    python scripts/estudios/r1_sin_vindr.py documento --out DIR                      # docs/historico/r1_sin_vindr.md y figura

SOLO VALIDACION (CBIS val, TOMPEI val_ext, CDD-CESM val_ext). No toca la prueba ni ningun `test*`. No elige nada.

Fusion identica a la de E_V10 (`factores_digital.fundir_conjunto`): Platt por miembro ajustado en CBIS val, pesos uniformes y WBF (IoU 0,55).
Con `--reajuste` se aplica ademas el reajuste de cajas con la mascara del segmentador del campeon (`cascada_val.reajustar`, como
`evaluar_seg --detecciones`), que es lo que lleva `exp057_prueba_unica_saml/val/tabla.json`. Metricas con las funciones de `detection.detector`
(las mismas que `evaluar_seg.metricas_detector`): sensibilidad a FP/img fijos, TPR a 0,75 FP/img con IoU >= 0,1 y AUC de la FROC en [0, 1] FP/img.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from pseudomass import rutas

EXP = rutas.experimentos()
EXP041 = EXP / "exp041_factores_digital"
EXP048 = EXP / "exp048_ultra_digital"
EXP057 = EXP / "exp057_prueba_unica_saml" / "val" / "tabla.json"
SALIDA = EXP / "exp062_r1_sin_vindr"
REPO = Path(__file__).resolve().parents[2]
FIG = rutas.diario() / "2026-11-17"
BASES = {"cbis": "cbis_val", "tompei": "tompei_val_ext", "cesm": "cesm_val_ext"}
ETIQUETA = {"cbis": "CBIS val", "tompei": "TOMPEI val_ext", "cesm": "CDD-CESM val_ext"}
ROL = {"cbis": "val", "tompei": "val_ext", "cesm": "val_ext"}
PUNTOS = (0.25, 0.5, 1.0, 2.0, 4.0)
CRITERIOS = ("center", "iou10")
N_CONJUNTOS, TAM, SEMILLA = 30, 10, 20261117
REPLICAS = 2000


# --- que detectores -----------------------------------------------------------------------------
def tabla_detectores() -> list[dict]:
    return list(csv.DictReader(open(EXP041 / "tabla.csv")))


def sin_vindr() -> list[str]:
    """EfficientNet-B5 Mammo-CLIP sin VinDr de `exp041_factores_digital/tabla.csv` (columnas `arch` y `vindr`), con predicciones en CBIS val y TOMPEI val_ext."""
    return sorted(r["nombre"] for r in tabla_detectores() if r["arch"] == "effb5_mc" and r["vindr"] == "0")


def conjuntos_al_azar(miembros: list[str], n: int = N_CONJUNTOS, k: int = TAM, semilla: int = SEMILLA) -> dict[str, list[str]]:
    """`n` subconjuntos distintos de tamano `k` (o el maximo posible), semilla fija. Con `len(miembros) == k` solo hay uno."""
    k = min(k, len(miembros))
    rng, vistos = np.random.default_rng(semilla), []
    while len(vistos) < n:
        c = tuple(sorted(rng.choice(len(miembros), k, replace=False).tolist()))
        if c not in vistos:
            vistos.append(c)
        if len(vistos) >= _comb(len(miembros), k):
            break
    return {f"s{j:02d}": [miembros[i] for i in c] for j, c in enumerate(vistos)}


def _comb(n: int, k: int) -> int:
    from math import comb

    return comb(n, k)


def carpeta_pred(base: str, nombre: str, out: Path) -> Path:
    """Carpeta (con subcarpeta `pred/`) de las predicciones de un detector en una base."""
    if base == "cesm":
        return out / "cesm"
    return EXP041


# --- prediccion en CDD-CESM (CPU) -----------------------------------------------------------------
def predecir(out: Path, detectores: list[str], parte: int = 0, de: int = 1) -> None:
    """Cada detector en CDD-CESM `val_ext` (vista original + espejo) -> `out/cesm/pred/<n>.npz` con las claves de exp041 (`val` copiado, `val_ext`).

    Se hace en CPU en fp32 (no hay GPU asignada): `ensemble.predict_tta` pide autocast `cuda`, que sin GPU no actua. La comprobacion de
    `comparar_cpu_gpu` mide cuanto se parece a la inferencia en GPU de un miembro de E_V10.
    """
    import torch

    from pseudomass.deteccion import factores_digital as F
    from pseudomass.datos.externas import cdd_cesm as CC
    from pseudomass.evaluacion import campeon as E
    from pseudomass.deteccion import detector
    from pseudomass.deteccion import ensemble

    torch.set_num_threads(int(os.environ.get("R1_HILOS", "48")))
    filas = E.cargar_filas(CC.SALIDA)
    E.exigir_val_ext(filas)  # guarda: solo val_ext
    en_disco = {d["nombre"]: d for d in F.detectores_en_disco()}
    (out / "cesm" / "pred").mkdir(parents=True, exist_ok=True)
    for n in detectores[parte::de]:
        f = out / "cesm" / "pred" / f"{n}.npz"
        if f.exists():
            continue
        t0 = time.time()
        ext = ensemble.predict_tta(F._modelo(en_disco[n], "cpu"), detector.DetectionDataset(CC.SALIDA, E._registros(filas), train=False), "cpu", True)
        ensemble._save(f, {"val": ensemble._load(EXP041 / "pred" / f"{n}.npz")["val"], "val_ext": ext})
        print(f"[{n}] {time.time() - t0:.0f} s", flush=True)
    print("TERMINADO predecir", flush=True)


# --- datos y fusion -----------------------------------------------------------------------------
def datos_base(base: str, device: str = "cpu"):
    """(cv, gts, pacientes por imagen) de la VALIDACION de cada base (los mismos cargadores que `evaluar_seg`)."""
    from pseudomass.evaluacion import auditoria as A

    if base == "cbis":
        cv, _, gts, pac = A.cargar_cbis(device)
    elif base == "tompei":
        cv, _, gts, pac = A.cargar_tompei(device)
    else:
        from pseudomass.datos.externas import cdd_cesm as CC

        cv, _, gts, pac = CC.cargar(EXP048 / "cesm", device)
    return cv, gts, np.asarray(pac).astype(str)


def carpeta_de(base: str, miembros: list[str], out: Path) -> Path:
    """Carpeta con `pred/<miembro>.npz` de la base. CBIS y TOMPEI: exp041 (todos). CDD-CESM: E_V10 en exp048/cesm, los sin VinDr en `out/cesm`."""
    if base != "cesm":
        return EXP041
    return EXP048 / "cesm" if all((EXP048 / "cesm" / "pred" / f"{m}.npz").exists() for m in miembros) else out / "cesm"


def entradas_froc(preds: list[dict], gts: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Insumos de la FROC por criterio: mayor puntuacion que acierta cada masa (-inf si ninguna) y puntuaciones de los FP con su imagen."""
    from pseudomass.deteccion import detector

    r = {}
    for c in CRITERIOS:
        gb, fp = detector.froc_inputs(preds, gts, c)
        r[f"gt_best_{c}"] = gb
        r[f"fp_{c}"] = np.concatenate(fp) if fp else np.zeros(0)
        r[f"fp_img_{c}"] = np.concatenate([np.full(len(f), i) for i, f in enumerate(fp)]).astype(int) if fp else np.zeros(0, int)
    return r


def metricas(preds: list[dict], gts: list[np.ndarray]) -> dict:
    """Sensibilidad a PUNTOS FP/img (centro e IoU >= 0,1), TPR a 0,75 FP/img (IoU >= 0,1) y AUC de la FROC en [0, 1] FP/img (ambos criterios)."""
    from pseudomass.deteccion import detector

    pts = PUNTOS + (0.75,)
    m = {f"sens_{c}": {str(f): float(v) for f, v in detector.froc_table(preds, gts, c, pts).items()} for c in CRITERIOS}
    m["auc"] = {c: float(detector.froc_auc(preds, gts, c, 1.0)) for c in CRITERIOS}
    return m


_G: dict = {}  # estado compartido con los procesos hijos (fork)


def _tarea(arg):
    nombre, base = arg
    from pseudomass.deteccion import factores_digital as F

    miembros = _G["conjuntos"][nombre]
    carpeta = carpeta_de(base, miembros, _G["out"])
    fus = F.fundir_conjunto(miembros, carpeta, ROL[base], None, platt=_G["platt"])
    gts = _G["gts"][base]
    return nombre, base, metricas(fus, gts), entradas_froc(fus, gts)


def evaluar(out: Path, procesos: int = 24) -> dict:
    """FROC de E_V10, de los N conjuntos de 10 sin VinDr y del conjunto con los 13, en las tres bases de validacion."""
    from concurrent.futures import ProcessPoolExecutor

    from pseudomass.deteccion import factores_digital as F
    from pseudomass.evaluacion import prueba_unica as P

    sv = sin_vindr()
    conjuntos = {"E_V10": list(P.E_V10), "sinVD_todos": sv} | conjuntos_al_azar(sv)
    datos = {b: datos_base(b) for b in BASES}
    gts = {b: d[1] for b, d in datos.items()}
    platt = F.platt_miembros(sorted({m for c in conjuntos.values() for m in c}), EXP041, gts["cbis"])
    _G.update(conjuntos=conjuntos, out=out, platt=platt, gts=gts)
    tareas = [(n, b) for b in BASES for n in conjuntos]
    res: dict = {n: {} for n in conjuntos}
    (out / "entradas").mkdir(exist_ok=True)
    with ProcessPoolExecutor(procesos) as ex:
        for n, b, m, ent in ex.map(_tarea, tareas):
            res[n][b] = m
            np.savez_compressed(out / "entradas" / f"{n}__{b}.npz", **ent)
            print(f"{n:12s} {b:7s} sens@1 {m['sens_center']['1.0']:.4f} AUC {m['auc']['center']:.4f}", flush=True)
    r = {"detectores_sin_vindr": sv, "conjuntos": conjuntos, "semilla": SEMILLA, "n_pacientes": {b: int(len(set(d[2]))) for b, d in datos.items()},
         "n_pacientes_con_masa": {b: int(len(set(np.repeat(d[2], [len(g) for g in d[1]])))) for b, d in datos.items()},
         "n_imagenes": {b: len(d[1]) for b, d in datos.items()}, "n_masas": {b: int(sum(len(g) for g in d[1])) for b, d in datos.items()},
         "platt": platt, "metricas": res}
    (out / "r1_metricas.json").write_text(json.dumps(r, indent=1))
    return r


def reajustar(out: Path, nombres: list[str], base: str) -> dict:
    """Con reajuste de cajas por mascara (CPU, fp32): FROC de los conjuntos `nombres` de `r1_metricas.json` en una base. Lento: se hace solo para E_V10 y el mediano."""
    from pseudomass.evaluacion import cascada_val as C
    from pseudomass.deteccion import factores_digital as F

    import torch

    torch.set_num_threads(int(os.environ.get("R1_HILOS", "48")))
    r = json.loads((out / "r1_metricas.json").read_text())
    cv, gts, _ = datos_base(base)
    res = {}
    for n in nombres:
        t0 = time.time()
        miembros = r["conjuntos"][n]
        fus = F.fundir_conjunto(miembros, carpeta_de(base, miembros, out), ROL[base], None, platt={k: tuple(v) for k, v in r["platt"].items()})
        p = C.reajustar(fus, cv, 0.5, 1.0, C.CONTEXTO_REPORTE, True, 0.5)
        res[n] = metricas(p, gts)
        np.savez_compressed(out / "entradas" / f"{n}__{base}__reaj.npz", **entradas_froc(p, gts))
        print(f"{n} {base} reajustado {time.time() - t0:.0f} s sens@1 {res[n]['sens_center']['1.0']:.4f} AUC {res[n]['auc']['center']:.4f}", flush=True)
        (out / f"r1_reajuste_{base}__{n}.json").write_text(json.dumps({n: res[n]}, indent=1))
    print("TERMINADO reajustar", flush=True)
    return res


# --- resumen, IC por paciente ---------------------------------------------------------------------
def _indices(gts, pac):
    pacientes, inv_img = np.unique(pac, return_inverse=True)
    return len(pacientes), inv_img, np.repeat(inv_img, [len(g) for g in gts])


def _uno(ent, crit, inv_img, inv_masa, k, puntos):
    from pseudomass.deteccion.detector import froc_ponderado

    gb, fp, fi = np.asarray(ent[f"gt_best_{crit}"], float), np.asarray(ent[f"fp_{crit}"], float), np.asarray(ent[f"fp_img_{crit}"], int)
    inv_fp = inv_img[fi]
    return lambda w: froc_ponderado(gb, fp, w[inv_masa], w[inv_fp], float(w[inv_img].sum()), puntos)


def dif_bootstrap(a, b, gts, pac, n: int = REPLICAS, semilla: int = 0) -> dict:
    """a - b (entradas de `entradas_froc`), pareada, IC 95 % remuestreando pacientes (mismos pesos en a y b).

    Devuelve sens a PUNTOS (centro), TPR a 0,75 (IoU >= 0,1) y AUC (centro e IoU >= 0,1)."""
    k, inv_img, inv_masa = _indices(gts, pac)
    puntos = PUNTOS
    fc = {c: (_uno(a, c, inv_img, inv_masa, k, puntos + (0.75,)), _uno(b, c, inv_img, inv_masa, k, puntos + (0.75,))) for c in CRITERIOS}

    def vec(w):
        v = {}
        for c in CRITERIOS:
            ra, rb = fc[c][0](w), fc[c][1](w)
            if c == "center":
                for f in puntos:
                    v[f"sens_{f:g}"] = (ra["sens"][f], rb["sens"][f])
            v[f"auc_{c}"] = (ra["auc"], rb["auc"])
            if c == "iou10":
                v["tpr075_iou10"] = (ra["sens"][0.75], rb["sens"][0.75])
        return v

    p = vec(np.ones(k))
    rng, reps = np.random.default_rng(semilla), []
    for _ in range(n):
        reps.append(vec(np.bincount(rng.integers(0, k, k), minlength=k).astype(float)))
    out = {}
    for m, (va, vb) in p.items():
        d = np.array([r[m][0] - r[m][1] for r in reps])
        out[m] = {"a": float(va), "b": float(vb), "dif": float(va - vb), "ic95": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]}
    return out


def metricas_planas(m: dict) -> dict[str, float]:
    """Las 8 cifras de una base: sens a 0,25/0,5/1/2/4 (centro), TPR a 0,75 (IoU >= 0,1) y AUC (centro, IoU >= 0,1)."""
    v = {f"sens_{f:g}": m["sens_center"][str(f)] for f in PUNTOS}
    v["tpr075_iou10"] = m["sens_iou10"]["0.75"]
    v["auc_center"], v["auc_iou10"] = m["auc"]["center"], m["auc"]["iou10"]
    return v


def resumir(out: Path, replicas: int = REPLICAS) -> dict:
    r = json.loads((out / "r1_metricas.json").read_text())
    azar = [n for n in r["conjuntos"] if re.fullmatch(r"s\d\d", n)]
    res: dict = {"bases": {}, "n_conjuntos": len(azar), "tamano": TAM, "semilla": SEMILLA, "detectores_sin_vindr": r["detectores_sin_vindr"],
                 "conjuntos": {n: r["conjuntos"][n] for n in azar}, "E_V10": r["conjuntos"]["E_V10"]}
    for b in BASES:
        plano = {n: metricas_planas(r["metricas"][n][b]) for n in r["conjuntos"]}
        claves = list(plano["E_V10"])
        banda = {k: np.array([plano[n][k] for n in azar]) for k in claves}
        ev = plano["E_V10"]
        mediano = azar[int(np.argsort(banda["auc_center"], kind="stable")[len(azar) // 2])]  # mediano por AUC (centro)
        fila = {"n_masas": r["n_masas"][b], "n_pacientes": r["n_pacientes"][b], "n_pacientes_con_masa": r["n_pacientes_con_masa"][b], "n_imagenes": r["n_imagenes"][b], "mediano": mediano,
                "E_V10": ev, "sinVD_todos": plano["sinVD_todos"], "por_conjunto": {n: plano[n] for n in azar}, "banda": {}, "gana_E_V10": {}}
        for k in claves:
            x = banda[k]
            fila["banda"][k] = {"media": float(x.mean()), "min": float(x.min()), "max": float(x.max()), "mediana": float(np.median(x)),
                                "p2.5": float(np.percentile(x, 2.5)), "p97.5": float(np.percentile(x, 97.5))}
            fila["gana_E_V10"][k] = {"gana": int((ev[k] > x + 1e-12).sum()), "empata": int((np.abs(ev[k] - x) <= 1e-12).sum()),
                                     "pierde": int((ev[k] < x - 1e-12).sum()), "de": len(x)}
        _, gts, pac = datos_base(b)
        ent = lambda n: dict(np.load(out / "entradas" / f"{n}__{b}.npz"))  # noqa: E731
        ent_r = lambda n: dict(np.load(out / "entradas" / f"{n}__{b}__reaj.npz"))  # noqa: E731
        fila["dif_mediano"] = dif_bootstrap(ent("E_V10"), ent(mediano), gts, pac, replicas)
        fila["dif_todos13"] = dif_bootstrap(ent("E_V10"), ent("sinVD_todos"), gts, pac, replicas)
        rj = leer_reajuste(out, b)
        if {"E_V10", mediano} <= set(rj):  # con reajuste por mascara (CPU): solo E_V10 y el mediano
            fila["reajustado"] = {"E_V10": metricas_planas(rj["E_V10"]), "mediano": metricas_planas(rj[mediano])}
            fila["dif_mediano_reajustado"] = dif_bootstrap(ent_r("E_V10"), ent_r(mediano), gts, pac, replicas)
        res["bases"][b] = fila
        print(b, "mediano", mediano, {k: round(v["dif"], 4) for k, v in fila["dif_mediano"].items()}, flush=True)
    return res


def leer_reajuste(out: Path, base: str) -> dict:
    """Une `r1_reajuste_<base>.json` (primera version) y `r1_reajuste_<base>__<conjunto>.json` (uno por conjunto)."""
    r: dict = {}
    for f in sorted(out.glob(f"r1_reajuste_{base}*.json")):
        r |= json.loads(f.read_text())
    return r


def comprobacion(out: Path) -> dict:
    """E_V10 recalculado frente a `exp057_prueba_unica_saml/val/tabla.json`: diferencia maxima y si coincide a 3 decimales (sin y con reajuste)."""
    tj = json.loads(EXP057.read_text())["bases"]
    r = json.loads((out / "r1_metricas.json").read_text())
    res: dict = {}
    for b, nb in BASES.items():
        d = tj[f"{nb}"]["detector"]["ev10"]
        ref = {f"sens_{f:g}": d["sens_centro"][str(f)] for f in PUNTOS} | {"tpr075_iou10": d["sens_iou10"]["0.75"], "sens_iou10_1": d["sens_iou10"]["1.0"],
                                                                            "auc_center": d["auc_froc01"]["center"], "auc_iou10": d["auc_froc01"]["iou10"]}
        fuentes = {"sin_reajuste": r["metricas"]["E_V10"][b]}
        rj = leer_reajuste(out, b)
        if "E_V10" in rj:
            fuentes["con_reajuste"] = rj["E_V10"]
        res[b] = {"referencia": ref}
        for nombre, m in fuentes.items():
            v = metricas_planas(m) | {"sens_iou10_1": m["sens_iou10"]["1.0"]}
            dif = {k: float(v[k] - ref[k]) for k in ref}
            res[b][nombre] = {"valores": {k: v[k] for k in ref}, "dif_max": float(max(abs(x) for x in dif.values())), "dif": dif,
                              "coincide_3_decimales": bool(all(round(v[k], 3) == round(ref[k], 3) for k in ref))}
    return res


def curva(ent: dict, gts, crit: str = "center", malla=None) -> np.ndarray:
    """Sensibilidad (acierto `crit`) en la malla de FP/img a partir de las entradas guardadas."""
    from pseudomass.deteccion.detector import froc_ponderado

    malla = tuple(np.linspace(0.05, 4.0, 80)) if malla is None else malla
    gb, fp, fi = np.asarray(ent[f"gt_best_{crit}"], float), np.asarray(ent[f"fp_{crit}"], float), np.asarray(ent[f"fp_img_{crit}"], int)
    n_img = len(gts)
    r = froc_ponderado(gb, fp, np.ones(len(gb)), np.ones(len(fp)), float(n_img), malla)
    return np.array([r["sens"][f] for f in malla])


def figura(out: Path, destino: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = json.loads((out / "r1_metricas.json").read_text())
    azar = [n for n in r["conjuntos"] if re.fullmatch(r"s\d\d", n)]
    malla = tuple(np.linspace(0.05, 4.0, 80))
    fig, ejes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=False)
    for ax, b in zip(ejes, BASES):
        _, gts, _ = datos_base(b)
        cs = np.array([curva(dict(np.load(out / "entradas" / f"{n}__{b}.npz")), gts, malla=malla) for n in azar])
        ev = curva(dict(np.load(out / "entradas" / f"E_V10__{b}.npz")), gts, malla=malla)
        x = np.array(malla)
        ax.fill_between(x, cs.min(0), cs.max(0), color="#9ecae1", alpha=0.45, label=f"{len(azar)} conjuntos sin VinDr: min-max")
        ax.fill_between(x, np.percentile(cs, 2.5, 0), np.percentile(cs, 97.5, 0), color="#3182bd", alpha=0.45, label="percentiles 2,5-97,5")
        ax.plot(x, np.median(cs, 0), color="#08519c", lw=1.2, label="mediana sin VinDr")
        ax.plot(x, ev, color="#d94801", lw=2, label="E_V10 (con VinDr)")
        ax.axvline(1.0, color="gray", ls=":", lw=0.8)
        ax.set_title(f"{ETIQUETA[b]} ({r['n_masas'][b]} masas)")
        ax.set_xlabel("FP por imagen")
        ax.set_xlim(0, 4)
        ax.grid(alpha=0.25)
    ejes[0].set_ylabel("Sensibilidad (acierto por centro)")
    ejes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("FROC de E_V10 frente a conjuntos de 10 detectores sin VinDr (fusion sin reajuste; solo validacion)", fontsize=11)
    fig.tight_layout()
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=150)
    return destino


ETQ = {"sens_0.25": "Sens. 0,25 FP/img", "sens_0.5": "Sens. 0,5 FP/img", "sens_1": "Sens. 1 FP/img", "sens_2": "Sens. 2 FP/img", "sens_4": "Sens. 4 FP/img",
       "tpr075_iou10": "TPR 0,75 FP/img (IoU >= 0,1)", "auc_center": "AUC FROC [0, 1] (centro)", "auc_iou10": "AUC FROC [0, 1] (IoU >= 0,1)"}
F3 = lambda x: f"{x:.3f}".replace(".", ",")  # noqa: E731
FD = lambda d: f"{d['dif']:+.3f} [{d['ic95'][0]:+.3f}; {d['ic95'][1]:+.3f}]".replace(".", ",")  # noqa: E731


def a_markdown(res: dict, lectura: str) -> str:
    L = ["# R1.4: linea base pareada sin VinDr, a nivel de deteccion (FROC)", "",
         "Respuesta a las objeciones M5 y M7 de `docs/historico/revision_capitulo.md` (§5, punto 4). **Solo validacion** (CBIS val, TOMPEI `val_ext`, CDD-CESM `val_ext`); "
         "no se toca ninguna prueba ni se elige nada. Codigo: `scripts/estudios/r1_sin_vindr.py`; cifras: `exp062_r1_sin_vindr/r1.json` (`r1_metricas.json`, `entradas/`).", "",
         f"**Detectores.** {len(res['detectores_sin_vindr'])} Faster R-CNN EfficientNet-B5 Mammo-CLIP sin VinDr (`exp041_factores_digital/tabla.csv`: `arch = effb5_mc`, `vindr = 0`): "
         + ", ".join(f"`{n}`" for n in res["detectores_sin_vindr"]) + ".", "",
         f"**Conjuntos.** {res['n_conjuntos']} subconjuntos distintos de {res['tamano']} de esos 13 (`numpy.default_rng({res['semilla']})`), con la misma fusion que E_V10 "
         "(`factores_digital.fundir_conjunto`: Platt por miembro ajustado en CBIS val, pesos uniformes, WBF con IoU 0,55). E_V10 = los 10 EfficientNet-B5 Mammo-CLIP **con** VinDr de "
         "`prueba_unica.E_V10`. Metricas con `detection.detector` (`froc_table`, `froc_auc`): sensibilidad a FP/img fijos (acierto por centro), TPR a 0,75 FP/img con IoU de cajas >= 0,1 y "
         "AUC de la FROC en [0, 1] FP/img. IC 95 % de la diferencia: bootstrap de pacientes (2000 replicas; los mismos pacientes remuestreados en ambos sistemas, todos los de la base). "
         "El \"conjunto sin VinDr mediano\" es, en cada base, el que ocupa el puesto central por AUC (centro) entre los 30.", ""]
    for b, f in res["bases"].items():
        L += [f"## {ETIQUETA[b]} ({f['n_masas']} masas, {f['n_pacientes_con_masa']} pacientes con masa, {f['n_pacientes']} pacientes remuestreados, {f['n_imagenes']} imagenes)", "",
              "Fusion sin reajuste por mascara (igual para E_V10 y los conjuntos sin VinDr).", "",
              f"| Metrica | E_V10 | Sin VinDr: media | min.-max. | p2,5-p97,5 | Mediano ({f['mediano']}) | E_V10 - mediano [IC 95 %] | E_V10 gana (de {res['n_conjuntos']}) | Los 13 juntos |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k, e in ETQ.items():
            x, g, d = f["banda"][k], f["gana_E_V10"][k], f["dif_mediano"][k]
            L.append(f"| {e} | {F3(f['E_V10'][k])} | {F3(x['media'])} | {F3(x['min'])}-{F3(x['max'])} | {F3(x['p2.5'])}-{F3(x['p97.5'])} | {F3(d['b'])} | {FD(d)} | "
                     f"{g['gana']}" + (f" (+{g['empata']} empates)" if g["empata"] else "") + f" | {F3(f['sinVD_todos'][k])} |")
        L.append("")
        if "dif_mediano_reajustado" in f:
            L += ["Con reajuste de cajas por mascara (`cascada_val.reajustar`, segmentador del campeon; CPU, fp32), solo E_V10 y el mediano:", "",
                  "| Metrica | E_V10 reajustado | Mediano reajustado | E_V10 - mediano [IC 95 %] |", "|---|---|---|---|"]
            for k in ("sens_1", "tpr075_iou10", "auc_center", "auc_iou10"):
                d = f["dif_mediano_reajustado"][k]
                L.append(f"| {ETQ[k]} | {F3(d['a'])} | {F3(d['b'])} | {FD(d)} |")
            L.append("")
    L += ["## Reproduccion de `exp057_prueba_unica_saml/val/tabla.json` (E_V10, detector)", "",
          "| Base | Sin reajuste: dif. max. | a 3 decimales | Con reajuste (CPU): dif. max. | a 3 decimales |", "|---|---|---|---|---|"]
    for b, x in res["reproduccion_tabla_json"].items():
        sr, cr = x["sin_reajuste"], x.get("con_reajuste")
        L.append(f"| {ETIQUETA[b]} | {F3(sr['dif_max'])} | {'si' if sr['coincide_3_decimales'] else 'no'} | "
                 + (f"{F3(cr['dif_max'])} | {'si' if cr['coincide_3_decimales'] else 'no'} |" if cr else "- | - |"))
    L += ["", "La referencia (`tabla.json`) incluye el reajuste por mascara; la columna sin reajuste solo comprueba la fusion y las metricas.", "", "## Lectura", "", lectura.strip(), ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("orden", choices=["predecir", "evaluar", "reajustar", "resumir", "documento"])
    ap.add_argument("--out", type=Path, default=SALIDA)
    ap.add_argument("--parte", type=int, default=0)
    ap.add_argument("--de", type=int, default=1)
    ap.add_argument("--nombres", nargs="*", default=["E_V10"], help="reajustar: conjuntos de r1_metricas.json")
    ap.add_argument("--lectura", type=Path)
    ap.add_argument("--base", choices=list(BASES), default="cbis")
    ap.add_argument("--figura", type=Path, default=FIG / "r1_sin_vindr.png")
    ap.add_argument("--extra", nargs="*", default=[], help="predecir: solo estos detectores (p. ej. un miembro de E_V10 para la comprobacion CPU/GPU)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.orden == "predecir":
        predecir(a.out, a.extra or sin_vindr(), a.parte, a.de)
    elif a.orden == "evaluar":
        evaluar(a.out)
    elif a.orden == "reajustar":
        reajustar(a.out, a.nombres, a.base)
    elif a.orden == "resumir":
        res = resumir(a.out)
        res["reproduccion_tabla_json"] = comprobacion(a.out)
        (a.out / "r1.json").write_text(json.dumps(res, indent=1))
        figura(a.out, a.figura)
    elif a.orden == "documento":
        res = json.loads((a.out / "r1.json").read_text())
        lectura = a.lectura.read_text() if a.lectura else "(pendiente)"
        (REPO / "docs" / "historico" / "r1_sin_vindr.md").write_text(a_markdown(res, lectura))


if __name__ == "__main__":
    main()
