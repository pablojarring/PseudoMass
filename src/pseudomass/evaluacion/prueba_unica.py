"""Prueba unica (docs/protocolo_prueba.md): huella del sistema congelado y tabla campeon / candidato.

    python -m pseudomass.evaluacion.prueba_unica congelar  --out <exp055>      # tras el ensayo en validacion: escribe estado/congelado.json
    python -m pseudomass.evaluacion.prueba_unica verificar --out <exp055>      # sale con error si algun sha256 cambio
    python -m pseudomass.evaluacion.prueba_unica tabla     --out <exp055> --rol val|test

`tabla` no lee imagenes: junta los `dice_por_masa_<base>.npz` y `evaluar_seg.json` que `evaluar_seg` dejo en
`<out>/<rol>/{campeon,ev10}_{cbis,propio}/` (dos conjuntos de detecciones x dos reglas de umbral). Todas las series van
en el orden de las masas anotadas, asi que las diferencias entre corridas son pareadas masa a masa; IC 95 % por
bootstrap de pacientes (5.000 replicas). Con `--rol test`, `evaluar_seg` ya exigio `estado/PRUEBA_DESBLOQUEADA`; aqui se
vuelve a exigir.

Sistemas: campeon = detecciones del campeon + su segmentador; candidato = E_V10 + `c_saml` (maestro SAM ViT-L; decision de Pablo del
15/11, `c_sam` = SAM 2.1 queda como ablacion: `--seg sam`); intermedio = E_V10 +
segmentador del campeon (para separar el efecto del detector del del segmentador, enmienda 3).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from pseudomass import rutas

ESTADO = rutas.estado()
EXP = rutas.experimentos()
E_V10 = ["exp017_g2_05_5a29ab1d", "exp017_g3_07_db1f1c00", "exp022_top3_s2", "exp022_top3_s3", "exp042_vd_cut_s11", "exp042_vd_cut_s12",
         "exp042_vd_cut_s13", "exp042_vd_top3_s4", "exp042_vd_top3_s5", "exp042_vd_top3_s6"]
OFICIAL = "saml"  # segmentador del candidato congelado en `estado/congelado.json`; `--seg sam` (SAM 2.1) es la ablacion y congela en `<out>/congelado.json`
SEG = [f"{OFICIAL}_s{i}" for i in (1, 2, 3, 4)]
CONJUNTO = f"c_{OFICIAL}"
CORRIDAS = [(d, r) for d in ("campeon", "ev10") for r in ("cbis", "propio")]
BASES = ("cbis", "tompei", "cesm")
REPLICAS = 5000
REPLICAS_FROC = 2000  # bootstrap de pacientes de la FROC (reordena puntuaciones en cada replica)
PUNTOS_IC = (0.75, 1.0)  # puntos de la FROC con IC en la tabla de Markdown (el JSON lleva todos)


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for trozo in iter(lambda: f.read(1 << 20), b""):
            h.update(trozo)
    return h.hexdigest()


def git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, capture_output=True, text=True).stdout.strip()


def archivos_congelados(out: Path, detectores: list[str] = E_V10) -> dict[str, Path]:
    """Todo lo que define a los dos sistemas: pesos, parametros del campeon y umbrales / Platt fijados en validacion.

    `detectores`: los de la prueba unica de la tesis son los diez de E_V10 (superconjunto de E_4); `prueba_reentrenada.py`
    congela solo los cuatro de E_4 de un sistema reentrenado."""
    from pseudomass.evaluacion import cascada_val as C
    from pseudomass.deteccion import factores_digital as F
    from pseudomass.evaluacion import campeon as E
    from pseudomass.config import REPO_ROOT, Paths, load_yaml

    a: dict[str, Path] = {}
    en_disco = {d["nombre"]: d for d in F.detectores_en_disco()}
    for n in detectores:
        a[f"ev10/{n}/best.pt"], a[f"ev10/{n}/config"] = Path(en_disco[n]["pesos"]), Path(en_disco[n]["cfg"])
    for s in SEG:
        a[f"{CONJUNTO}/{s}/best.pt"] = EXP / "exp054_pseudo_sam" / s / "best.pt"
    cfg = load_yaml(REPO_ROOT / "configs" / "experiments" / C.SEG_CAMPEON["config"])
    a["campeon/segmentador/best.pt"] = Paths.load().outputs / "experiments" / cfg["name"] / C.SEG_CAMPEON["run"] / "best.pt"
    a["campeon/summary.json"], a["campeon/final_predictions.npz"] = E.RESUMEN_CAMPEON, E.NPZ_CAMPEON
    for m in E.parametros_campeon()["members"]:
        tipo, _, id_ = m.partition(":")
        a[f"campeon/{m}/best.pt"] = (rutas.experimento(id_) / "faster_rcnn_r50_fpn" / "best.pt" if tipo == "frcnn"
                                     else rutas.campeon() / "outputs" / "members" / id_ / "weights" / "best.pt")
    for d, r in CORRIDAS:
        a[f"validacion/{d}_{r}/evaluar_seg.json"] = out / "val" / f"{d}_{r}" / "evaluar_seg.json"
    return a


def congelar(out: Path, destino: Path) -> dict:
    c = {"fecha": datetime.datetime.now().isoformat(timespec="seconds"), "git_head": git_head(), "salida": str(out),
         "sha256": {k: {"ruta": str(v), "sha256": sha256(v)} for k, v in archivos_congelados(out).items()},
         "umbrales": {f"{d}_{r}": json.loads((out / "val" / f"{d}_{r}" / "evaluar_seg.json").read_text())["congelado"]["umbral"] for d, r in CORRIDAS}}
    destino.write_text(json.dumps(c, indent=1))
    return c


def verificar(out: Path, origen: Path) -> list[str]:
    """Lista de diferencias entre `estado/congelado.json` y el disco (vacia = todo coincide)."""
    c, mal = json.loads(origen.read_text()), []
    actuales = archivos_congelados(out)
    if set(actuales) != set(c["sha256"]):
        mal.append(f"cambio la lista de archivos: {sorted(set(actuales) ^ set(c['sha256']))}")
    for k, v in c["sha256"].items():
        ruta = Path(v["ruta"])
        if not ruta.exists():
            mal.append(f"falta {k}: {ruta}")
        elif sha256(ruta) != v["sha256"]:
            mal.append(f"cambio {k}: {ruta}")
    return mal


# --- tabla ----------------------------------------------------------------------------------------
def ic(dif: np.ndarray, grupos: np.ndarray) -> dict:
    from pseudomass.deteccion.diagnostico_digital import ic_pareado

    d, lo, hi = ic_pareado(dif, grupos, n=REPLICAS)
    return {"dif": d, "ic95": [lo, hi]}


def ic_media(valores: np.ndarray, grupos: np.ndarray, n: int = REPLICAS, semilla: int = 0) -> dict:
    """Media de `valores` sobre las masas con valor (no NaN) e IC 95 % remuestreando TODOS los pacientes de la base (como las demas cifras)."""
    v, grupos = np.asarray(valores, np.float64), np.asarray(grupos)
    ok = ~np.isnan(v)
    if not ok.any():
        return {"media": float("nan"), "mediana": float("nan"), "ic95": [float("nan")] * 2, "n": 0}
    _, inv = np.unique(grupos, return_inverse=True)
    k = inv.max() + 1
    suma, cuenta = np.bincount(inv, np.where(ok, v, 0.0), k), np.bincount(inv, ok.astype(float), k)
    idx = np.random.default_rng(semilla).integers(0, k, size=(n, k))
    den = cuenta[idx].sum(1)
    medias = suma[idx].sum(1)[den > 0] / den[den > 0]
    return {"media": float(v[ok].mean()), "mediana": float(np.median(v[ok])), "n": int(ok.sum()),
            "ic95": [float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))]}


def froc_con_ic(zz: dict, criterio: str, puntos, n: int = REPLICAS_FROC, semilla: int = 0) -> dict | None:
    """Sensibilidad en `puntos` (FP/img) y AUC de la FROC en [0, 1] FP/img con IC 95 % remuestreando pacientes.

    `zz`: npz de `evaluar_seg` (`froc_gt_best_*`, `froc_fp_*`, `froc_fp_img_*`, `grupos_cascada` por masa, `grupos_imagen`).
    Cada replica da a cada masa / FP / imagen el peso (multiplicidad) de su paciente; con pesos 1 es la cifra puntual."""
    from pseudomass.deteccion.detector import froc_ponderado

    if f"froc_gt_best_{criterio}" not in zz:
        return None
    gt_best, fp = np.asarray(zz[f"froc_gt_best_{criterio}"], float), np.asarray(zz[f"froc_fp_{criterio}"], float)
    img_fp = np.asarray(zz[f"froc_fp_img_{criterio}"], int)
    g_img, g_masa = np.asarray(zz["grupos_imagen"]).astype(str), np.asarray(zz["grupos_cascada"]).astype(str)
    pacientes, inv_img = np.unique(g_img, return_inverse=True)
    inv_masa = np.searchsorted(pacientes, g_masa)
    inv_fp, k = inv_img[img_fp], len(pacientes)
    uno = lambda w: froc_ponderado(gt_best, fp, w[inv_masa], w[inv_fp], float(w[inv_img].sum()), puntos)  # noqa: E731
    p = uno(np.ones(k))
    rng, reps = np.random.default_rng(semilla), []
    for _ in range(n):
        reps.append(uno(np.bincount(rng.integers(0, k, k), minlength=k).astype(float)))
    cola = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]  # noqa: E731
    return {"sens": {str(f): {"valor": p["sens"][f], "ic95": cola([r["sens"][f] for r in reps])} for f in puntos},
            "auc01": {"valor": p["auc"], "ic95": cola([r["auc"] for r in reps])}}


def tabla_base(z: dict[tuple[str, str], dict], j: dict[tuple[str, str], dict]) -> dict:
    """Cifras de una base. `z[(detecciones, regla)]`: series por masa del npz; `j[...]`: resumen de `evaluar_seg` de la base."""
    g = np.asarray(z[("campeon", "cbis")]["grupos_cascada"]).astype(str)
    sistemas = {"campeon": ("campeon", "campeon"), "intermedio": ("ev10", "campeon"), "candidato": ("ev10", CONJUNTO)}
    t: dict = {"n_masas": int(len(g)), "n_pacientes": int(len(set(g))), "sistemas": {}, "diferencias": {}, "detector": {}}

    def serie(sis: str, regla: str, metrica: str = "cascada_top") -> np.ndarray:
        det, seg = sistemas[sis]
        return np.asarray(z[(det, regla)][f"{metrica}__{seg}"], np.float64)

    for sis, (det, seg) in sistemas.items():
        for regla in ("cbis", "propio"):
            zz, hall = z[(det, regla)], np.asarray(z[(det, regla)]["hallada"], bool)
            f = {"dice_top": float(serie(sis, regla).mean()), "dice_mejor": float(serie(sis, regla, "cascada").mean()),
                 "dice_halladas": float(serie(sis, regla, "cascada")[hall].mean()) if hall.any() else float("nan"),
                 "sens_umbral": float(hall.mean())}
            if f"bf1_top__{seg}" in zz:
                f["bf1_top"] = float(serie(sis, regla, "bf1_top").mean())
            for m in ("iou", "hd95"):  # de la deteccion de mayor puntuacion que acierta; solo masas halladas
                if f"{m}_top__{seg}" in zz:
                    f[f"{m}_halladas"] = ic_media(serie(sis, regla, f"{m}_top"), g)
            t["sistemas"][f"{sis}|{regla}"] = f
    for det in ("campeon", "ev10"):
        t["detector"][det] = j[(det, "propio")]["detector"] | {"fp_img_regla_cbis": j[(det, "cbis")]["detector"]["punto_operativo"]["fp_img"]}
        ic_froc = {c: froc_con_ic(z[(det, "propio")], c, (0.25, 0.5, 0.75, 1.0, 2.0, 4.0)) for c in ("center", "iou10", "iou50")}
        if all(v is not None for v in ic_froc.values()):
            t["detector"][det]["froc_ic"] = ic_froc
    semillas = [float(np.mean(z[("ev10", "propio")][f"cascada_top__{s}"])) for s in SEG if f"cascada_top__{s}" in z[("ev10", "propio")]]
    if semillas:
        t["semillas_sam_propio"] = {"media": float(np.mean(semillas)), "min": float(np.min(semillas)), "max": float(np.max(semillas))}
    d = t["diferencias"]
    d["registrada: candidato(propio) - campeon(cbis)"] = ic(serie("candidato", "propio") - serie("campeon", "cbis"), g)
    for regla in ("cbis", "propio"):
        d[f"igual regla ({regla}): candidato - campeon"] = ic(serie("candidato", regla) - serie("campeon", regla), g)
        d[f"(i) detector ({regla}): intermedio - campeon"] = ic(serie("intermedio", regla) - serie("campeon", regla), g)
        d[f"(ii) segmentador ({regla}): candidato - intermedio"] = ic(serie("candidato", regla) - serie("intermedio", regla), g)
    d["(i) detector (registrada): intermedio(propio) - campeon(cbis)"] = ic(serie("intermedio", "propio") - serie("campeon", "cbis"), g)
    return t


def leer(out: Path, rol: str) -> dict:
    sufijo = {"cbis": rol, "tompei": f"{rol}_ext", "cesm": f"{rol}_ext"}
    res = {}
    for base in BASES:
        nombre = f"{base}_{sufijo[base]}"
        z = {c: dict(np.load(out / rol / f"{c[0]}_{c[1]}" / f"dice_por_masa_{nombre}.npz")) for c in CORRIDAS}
        j = {c: json.loads((out / rol / f"{c[0]}_{c[1]}" / "evaluar_seg.json").read_text())[nombre] for c in CORRIDAS}
        res[nombre] = tabla_base(z, j)
    return res


def a_markdown(res: dict, cabecera: dict) -> str:
    f3 = lambda x: f"{x:.3f}".replace(".", ",")  # noqa: E731
    f1 = lambda x: f"{x:.1f}".replace(".", ",")  # noqa: E731
    fm = lambda m, f: "-" if m is None else f"{f(m['media'])} [{f(m['ic95'][0])}; {f(m['ic95'][1])}]"  # noqa: E731
    fd = lambda v: f"{v['dif']:+.3f} [{v['ic95'][0]:+.3f}; {v['ic95'][1]:+.3f}]".replace(".", ",")  # noqa: E731
    L = [f"# Prueba unica: tabla ({cabecera['rol']})", "", f"Fecha {cabecera['fecha']} · git {cabecera['git_head']} · {REPLICAS} replicas por paciente.",
         "Dice de cascada con la deteccion de mayor puntuacion (masa no hallada = 0). IoU (de mascaras) y HD95 (distancia de Hausdorff al 95 %, "
         "en **pixeles de la ventana de evaluacion**: 512 x 512 px = 3 veces el lado de la caja detectada; prediccion vacia = diagonal, 724 px) "
         "son medias sobre las masas halladas con la deteccion de mayor puntuacion que acierta. Regla `cbis`: umbral de 1 FP/img de CBIS val trasladado; "
         "`propio`: el de la validacion de cada base.", ""]
    for base, t in res.items():
        L += [f"## {base} ({t['n_masas']} masas, {t['n_pacientes']} pacientes)", "",
              "| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k, f in t["sistemas"].items():
            s, r = k.split("|")
            L.append(f"| {s} | {r} | {f3(f['dice_top'])} | {f3(f['dice_mejor'])} | {f3(f['dice_halladas'])} | {f3(f['sens_umbral'])} | "
                     f"{f3(f['bf1_top']) if 'bf1_top' in f else '-'} | {fm(f.get('iou_halladas'), f3)} | {fm(f.get('hd95_halladas'), f1)} |")
        L += ["", "| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |", "|---|---|"] + [f"| {k} | {fd(v)} |" for k, v in t["diferencias"].items()]
        crit = [(k, e) for k, e in (("sens_centro", "centro"), ("sens_iou10", "IoU10"), ("sens_iou50", "IoU50")) if k in t["detector"]["campeon"]]
        puntos = list(t["detector"]["campeon"]["sens_centro"])
        L += ["", "| Detector | " + " | ".join(f"{e} {k}" for c, e in crit for k in puntos) + " | AUC centro | AUC IoU10 | AUC IoU50 | mAP50 | mAP50-95 | FP/img con regla cbis |",
              "|---|" + "---|" * (len(crit) * len(puntos) + 6)]
        for det, m in t["detector"].items():
            auc = m.get("auc_froc01", {})
            L.append(f"| {det} | " + " | ".join(f3(v) for c, _ in crit for v in m[c].values()) + " | " +
                     " | ".join(f3(auc[c]) if c in auc else "-" for c in ("center", "iou10", "iou50")) +
                     f" | {f3(m['mAP50'])} | {f3(m['mAP50_95'])} | {m['fp_img_regla_cbis']:.2f} |".replace(".", ","))
        if all("froc_ic" in m for m in t["detector"].values()):
            L += ["", "| Detector | Acierto | " + " | ".join(f"Sens. {str(f).replace('.', ',')} FP/img [IC 95 %]" for f in PUNTOS_IC) + " | AUC FROC en [0, 1] FP/img [IC 95 %] |",
                  "|---|---|" + "---|" * (len(PUNTOS_IC) + 1)]
            nombres = {"center": "centro", "iou10": "IoU >= 0,1", "iou50": "IoU >= 0,5"}
            for det, m in t["detector"].items():
                for c, v in m["froc_ic"].items():
                    L.append(f"| {det} | {nombres[c]} | " + " | ".join(fm({"media": v["sens"][str(f)]["valor"], "ic95": v["sens"][str(f)]["ic95"]}, f3) for f in PUNTOS_IC) +
                             f" | {fm({'media': v['auc01']['valor'], 'ic95': v['auc01']['ic95']}, f3)} |")
            L += ["", f"IC 95 % por bootstrap de pacientes ({REPLICAS_FROC} replicas). AUC: area bajo sensibilidad frente a FP/img entre 0 y 1 (exacta, escalera)."]
        if "semillas_sam_propio" in t:
            s = t["semillas_sam_propio"]
            L += ["", f"Semillas sueltas de `{CONJUNTO[2:]}` (E_V10, regla propio): media {f3(s['media'])}, de {f3(s['min'])} a {f3(s['max'])}."]
        L.append("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("orden", choices=["congelar", "verificar", "tabla"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rol", choices=["val", "test"], default="val")
    ap.add_argument("--congelado", type=Path, default=ESTADO / "congelado.json")
    ap.add_argument("--seg", default=OFICIAL, help="prefijo del segmentador del candidato en exp054 (saml = oficial, SAM ViT-L | sam = ablacion, SAM 2.1)")
    a = ap.parse_args(argv)
    global SEG, CONJUNTO
    SEG, CONJUNTO = [f"{a.seg}_s{i}" for i in (1, 2, 3, 4)], f"c_{a.seg}"
    if a.seg != OFICIAL and a.congelado == ESTADO / "congelado.json":
        a.congelado = a.out / "congelado.json"  # el congelado oficial es el del candidato del protocolo; las ablaciones congelan aparte
    if a.orden == "congelar":
        c = congelar(a.out, a.congelado)
        print(f"congelado: {len(c['sha256'])} archivos, git {c['git_head'][:8]} -> {a.congelado}")
    elif a.orden == "verificar":
        mal = verificar(a.out, a.congelado)
        print("\n".join(mal) if mal else "congelado: todo coincide")
        if mal:
            raise SystemExit(1)
    else:
        from pseudomass.evaluacion import roles as R

        R.activar(a.rol)
        cab = {"rol": a.rol, "fecha": datetime.datetime.now().isoformat(timespec="seconds"), "git_head": git_head()}
        res = leer(a.out, a.rol)
        (a.out / a.rol / "tabla.json").write_text(json.dumps(cab | {"bases": res}, indent=1))
        (a.out / a.rol / "tabla.md").write_text(a_markdown(res, cab))
        print(a_markdown(res, cab))


if __name__ == "__main__":
    main()
