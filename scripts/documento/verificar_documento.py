"""Comprueba que cada cifra del documento final sale de las salidas guardadas en `resultados/`.

Hace dos cosas, sin imagenes, pesos ni GPU:

1.  Recalcula las tablas de la evaluacion final (Dice, reparto por fases, FROC, HD95 e intervalos por paciente) desde las series
    por masa, y las compara con las tablas guardadas.
2.  Arma, con esos numeros, cada fila de tabla y cada frase con cifras tal como debe aparecer en `main.tex`, y la busca en el texto.
    Al final lista las cifras con decimales que ninguna comprobacion cubre (parametros de entrenamiento y cifras de otros trabajos).

    python scripts/documento/verificar_documento.py                       # documento del repositorio
    python scripts/documento/verificar_documento.py --tex otro/main.tex   # otra version
    python scripts/documento/verificar_documento.py --rapido              # sin el paso 1 (bootstrap, unos 3 minutos)

Sale con error si el paso 1 no coincide o si falta una frase que no este en la lista de erratas conocidas.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

from pseudomass.config import REPO_ROOT

RES = REPO_ROOT / "resultados" / "experiments"
TEX = REPO_ROOT / "entregables" / "final" / "latex" / "main.tex"
BASES = {"CBIS-DDSM": ("", "cbis_{}"), "TOMPEI-CMMD": ("", "tompei_{}_ext"), "CDD-CESM": ("", "cesm_{}_ext"), "INbreast": ("inbreast", "cesm_{}_ext")}
PRUEBA_UNICA = {"exp064_e4_saml": "exp064_e4_saml/inbreast", "exp057_prueba_unica_saml": "exp059_inbreast"}
PROPIO, CBIS = "igual regla (propio): candidato - campeon", "igual regla (cbis): candidato - campeon"


def leer(ruta: str):
    return json.loads((RES / ruta).read_text())


def tabla(exp: str, rol: str, base: str) -> dict:
    sub, clave = BASES[base]
    carpeta = PRUEBA_UNICA[exp] if sub else exp
    return leer(f"{carpeta}/{rol}/tabla.json")["bases"][clave.format(rol)]


# --- formato del documento --------------------------------------------------------------------------
def f(x: float, n: int = 3) -> str:
    return f"{x:.{n}f}"


def s(x: float, n: int = 3) -> str:
    return f"{x:+.{n}f}"


def ic(v, n: int = 3, signo: bool = False) -> str:
    g = s if signo else f
    return f"[{g(v[0], n)}, {g(v[1], n)}]"


def miles(n: int) -> str:
    return f"{n:,}"


def sin_comentarios(t: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", t)


def limpiar(t: str) -> str:
    """Quita el marcado de LaTeX que no cambia la cifra: negritas, modo matematico, espacios y separadores."""
    t = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", t)
    for a, b in ((r"$-$", "-"), (r"$\rightarrow$", "->"), (r"\%", "%"), (r"{,}", ","), (r"\times", "x"), ("$", ""), (r"\,", " "), ("~", " "), (r"\geq", ">=")):
        t = t.replace(a, b)
    return re.sub(r"\s+", " ", t)


# --- paso 1: recalcular desde las series por masa -----------------------------------------------------
def iguales(a, b, tol: float, donde: str, mal: list[str]) -> int:
    """Compara dos estructuras numericas; devuelve cuantos numeros comparo y anota los que difieren."""
    if isinstance(a, dict):
        return sum(iguales(a[k], b[k], tol, f"{donde}/{k}", mal) if k in b else mal.append(f"{donde}/{k}: falta") or 0 for k in a)
    if isinstance(a, (list, tuple)):
        return sum(iguales(x, y, tol, f"{donde}[{i}]", mal) for i, (x, y) in enumerate(zip(a, b)))
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        if not (abs(a - b) <= tol or (np.isnan(a) and np.isnan(b))):
            mal.append(f"{donde}: {a} frente a {b}")
        return 1
    return 0


def recalcular(roles=("val", "test")) -> tuple[int, list[str]]:
    sys.path.insert(0, str(Path(__file__).parent))
    import e3_dice_condicionado as D
    from pseudomass.evaluacion import prueba_unica as P

    n, mal = 0, []
    for rol in roles:
        condicionado = leer(f"exp064_e4_saml/dice_condicionado{'' if rol == 'val' else '_test'}.json")
        for base, (sub, clave) in BASES.items():
            carpeta, nombre = RES / "exp064_e4_saml" / sub / rol, clave.format(rol)
            z = {c: dict(np.load(carpeta / f"{c[0]}_{c[1]}" / f"dice_por_masa_{nombre}.npz")) for c in P.CORRIDAS}
            j = {c: json.loads((carpeta / f"{c[0]}_{c[1]}" / "evaluar_seg.json").read_text())[nombre] for c in P.CORRIDAS}
            nueva = P.tabla_base(z, j)
            nueva.pop("semillas_sam_propio", None)
            k = iguales(nueva, tabla("exp064_e4_saml", rol, base), 1e-9, f"{rol}/{base}", mal)
            b, p = z[("campeon", "propio")], z[("ev10", "propio")]
            k += iguales(D.condicionado(b, p), condicionado[base], 1e-9, f"{rol}/{base}/condicionado", mal)
            print(f"  {rol:4s} {base:12s} {k} cifras recalculadas", flush=True)
            n += k
    return n, mal


# --- paso 2: frases y filas esperadas -----------------------------------------------------------------
def esperado() -> list[tuple[str, str, str]]:
    """(lugar, archivo de origen, texto que debe aparecer)."""
    e: list[tuple[str, str, str]] = []
    E4 = "exp064_e4_saml"
    T = {b: tabla(E4, "test", b) for b in BASES}
    V = {b: tabla(E4, "val", b) for b in BASES}
    origen = f"{E4}/test/tabla.json"

    def anadir(lugar: str, de: str, *textos: str) -> None:
        e.extend((lugar, de, t) for t in textos)

    def det(b: str, k: str, p: str) -> tuple[float, float]:
        d = T[b]["detector"]
        return d["campeon"][k][p], d["ev10"][k][p]

    # Tabla I
    for nombre, crit, k, p in (("Sensitivity at 0.75 FP/img", "iou10", "sens_iou10", "0.75"), ("Sensitivity at 1 FP/img", "iou10", "sens_iou10", "1.0"),
                               ("Sensitivity at 1 FP/img, IoU >= 0.5", "iou50", "sens_iou50", "1.0"), ("FROC area, 0--1 FP/img", "iou10", "auc_froc01", "iou10")):
        celdas = []
        for b in BASES:
            x, y = det(b, k, p)
            froc = T[b]["detector"]["ev10"]["froc_ic"][crit]
            celdas.append(f"{f(x)} -> {f(y)} {ic((froc['auc01'] if k == 'auc_froc01' else froc['sens'][p])['ic95'])}")
        anadir("Tabla I", origen, f"{nombre} & " + " & ".join(celdas))
    for nombre, k in (("mAP50", "mAP50"), ("mAP50-95", "mAP50_95")):
        anadir("Tabla I", origen, f"{nombre} & " + " & ".join(f"{f(T[b]['detector']['campeon'][k])} -> {f(T[b]['detector']['ev10'][k])}" for b in BASES))
    froc = T["TOMPEI-CMMD"]["detector"]["campeon"]["froc_ic"]["iou10"]
    auc = [T["TOMPEI-CMMD"]["detector"][d]["auc_froc01"]["iou10"] for d in ("campeon", "ev10")]
    a, b = det("TOMPEI-CMMD", "sens_iou10", "1.0")
    anadir("Deteccion", origen, f"detected {100 * b:.1f}% of the 745 masses at 1 FP/img, compared with {100 * a:.1f}% for the baseline {ic(froc['sens']['1.0']['ic95'])}",
           f"the FROC area increased from {f(auc[0])} {ic(froc['auc01']['ic95'])} to {f(auc[1])}", f"({100 * (1 - a):.1f}%), the proposed detection phase halves that proportion ({100 * (1 - b):.1f}%)",
           "with the stricter IoU of 0.5, the sensitivity increased from {} to {}".format(*map(f, det("TOMPEI-CMMD", "sens_iou50", "1.0"))).replace("with", "With", 1),
           "the sensitivity at 1 FP/img increased from {} to {}".format(*map(f, det("CDD-CESM", "sens_iou10", "1.0"))),
           "mAP50 from {} to {}".format(*(f(T["CDD-CESM"]["detector"][d]["mAP50"]) for d in ("campeon", "ev10"))),
           "with the FROC area increasing from {} to {}".format(*(f(T["INbreast"]["detector"][d]["auc_froc01"]["iou10"]) for d in ("campeon", "ev10"))),
           "with a sensitivity of {1} against {0} at 1 FP/img".format(*map(f, det("CBIS-DDSM", "sens_iou10", "1.0"))),
           "a FROC area of {1} against {0}".format(*(f(T["CBIS-DDSM"]["detector"][d]["auc_froc01"]["iou10"]) for d in ("campeon", "ev10"))),
           "produces {} FP/img for the baseline and {} FP/img for the proposed framework on the TOMPEI-CMMD test set".format(
               *(f(T["TOMPEI-CMMD"]["detector"][d]["fp_img_regla_cbis"], 2) for d in ("campeon", "ev10"))))
    anadir("Comparacion con otros trabajos", origen, "detected {:.1f}%, {:.1f}%, and {:.0f}% on the three external digital test sets".format(
        *(100 * det(b, "sens_iou10", "0.75")[1] for b in ("TOMPEI-CMMD", "CDD-CESM", "INbreast"))))

    # Tabla II: diez frente a cuatro detectores
    V10, T10 = ({b: tabla("exp057_prueba_unica_saml", r, b) for b in BASES} for r in ("val", "test"))
    for b in BASES:
        s10 = [x[b]["detector"]["ev10"]["sens_iou10"]["1.0"] for x in (V10, V, T10, T)]
        d10 = [x[b]["sistemas"]["candidato|propio"]["dice_top"] for x in (V10, V, T10, T)]
        anadir("Tabla II", "exp057, exp059, exp064", f"{b} & Sensitivity & " + " & ".join(map(f, s10)), "& End-to-end Dice & " + " & ".join(map(f, d10)))
    dif_s = max(T10[b]["detector"]["ev10"]["sens_iou10"]["1.0"] - T[b]["detector"]["ev10"]["sens_iou10"]["1.0"] for b in BASES)
    dif_d = max(T10[b]["sistemas"]["candidato|propio"]["dice_top"] - T[b]["sistemas"]["candidato|propio"]["dice_top"] for b in BASES)
    anadir("Diez frente a cuatro", "exp057, exp059, exp064", f"by at most {f(dif_s)} of sensitivity and {f(dif_d)} of end-to-end Dice")
    d10 = [T10[b]["diferencias"][PROPIO] for b in BASES]
    anadir("Sistema completo", "exp057, exp059", f"({s(d10[0]['dif'])} {ic(d10[0]['ic95'], signo=True)} on film, and {s(d10[1]['dif'])}, {s(d10[2]['dif'])}, and {s(d10[3]['dif'])} on the digital databases)")

    # Tabla III: Fase 2 sola
    C = leer(f"{E4}/dice_condicionado_test.json")
    for b in BASES:
        m, o = C[b]["fase2_mismas_cajas"], C[b]["caja_anotada"]
        anadir("Tabla III", f"{E4}/dice_condicionado_test.json",
               f"{b} ({m['n']} / {C[b]['n_masas']}) & {f(m['base'])} -> {f(m['prop'])} & {s(m['dif'])} {ic(m['ic_dif'], signo=True)} & "
               f"{s(m['dif_hd95'], 1)} {ic(m['ic_dif_hd95'], 1, True)} & & {f(o['base'])} -> {f(o['prop'])} ({s(o['dif'])} {ic(o['ic_dif'], signo=True)})")
    m = C["TOMPEI-CMMD"]["fase2_mismas_cajas"]
    anadir("Fase 2", f"{E4}/dice_condicionado_test.json", f"HD95 decreased by {-m['dif_hd95']:.1f} pixels, from {f(m['hd95_base'], 1)} to {f(m['hd95_prop'], 1)}",
           f"the Dice of the found masses on TOMPEI-CMMD was {f(C['TOMPEI-CMMD']['sistema_cond_base']['dice'])} with the baseline boxes and {f(m['base'])} with the proposed boxes",
           f"reached {f(m['prop'])} conditioned on detection and {f(C['TOMPEI-CMMD']['caja_anotada']['prop'])} with the annotated box")

    x, o = ({b: C[b][k]["dif"] for b in BASES} for k in ("fase2_mismas_cajas", "caja_anotada"))
    anadir("Fase 2", f"{E4}/dice_condicionado_test.json", f"matched the baseline on film ({s(x['CBIS-DDSM'])}) and improved the Dice conditioned on detection by {f(x['TOMPEI-CMMD'])} on TOMPEI-CMMD and by {f(x['INbreast'])} on INbreast",
           f"on CDD-CESM the gain was smaller ({s(x['CDD-CESM'])})",
           f"improved on TOMPEI-CMMD ({s(o['TOMPEI-CMMD'])}) and INbreast ({s(o['INbreast'])}), and lost on film ({s(o['CBIS-DDSM'])}) and on CDD-CESM ({s(o['CDD-CESM'])})",
           f"the segmenter alone reduced HD95 by only {-m['dif_hd95']:.1f} pixels on TOMPEI-CMMD")

    # Tabla IV: reparto por fases
    for b in BASES:
        d = [T[b]["diferencias"][k] for k in ("(i) detector (propio): intermedio - campeon", "(ii) segmentador (propio): candidato - intermedio", PROPIO)]
        anadir("Tabla IV", origen, f"{b} & " + " & ".join(s(x["dif"]) for x in d) + r" \\ & " + " & ".join(ic(x["ic95"], signo=True) for x in d))

    d = [T[b]["diferencias"][k]["dif"] for b, k in (("TOMPEI-CMMD", "(i) detector (propio): intermedio - campeon"), ("TOMPEI-CMMD", "(ii) segmentador (propio): candidato - intermedio"),
                                                    ("CBIS-DDSM", "(i) detector (propio): intermedio - campeon"))]
    anadir("Reparto por fases", origen, f"came from Phase 1 ({s(d[0])}) and one quarter from Phase 2 ({s(d[1])})", f"the small loss of the whole system comes from Phase 1 ({s(d[2])})")

    # Tabla VI y texto del sistema completo
    for b in BASES:
        x, y, d, h = (T[b]["sistemas"][f"{k}|propio"]["dice_top"] for k in ("campeon", "candidato")), None, T[b]["diferencias"][PROPIO], C[b]["sistema_ambos"]
        x, y = x
        anadir("Tabla VI", origen, f"& {f(x)} -> {f(y)} & {s(d['dif'])} {ic(d['ic95'], signo=True)} &", f"& {f(h['hd95_base'], 1)} -> {f(h['hd95_prop'], 1)} \\\\")
    D = {b: T[b]["diferencias"][PROPIO] for b in BASES}
    dice = {b: [T[b]["sistemas"][f"{k}|propio"]["dice_top"] for k in ("campeon", "candidato")] for b in BASES}
    dig = ("TOMPEI-CMMD", "CDD-CESM", "INbreast")
    anadir("Sistema completo", origen, "the baseline reached {} on TOMPEI-CMMD, {} on CDD-CESM, and {} on INbreast".format(*(f(dice[b][0]) for b in dig)),
           "the proposed framework reached {}, {}, and {}".format(*(f(dice[b][1]) for b in dig)),
           "The paired differences were " + ", and ".join(", ".join(f"{s(D[b]['dif'])} {ic(D[b]['ic95'], signo=True)}" for b in g) for g in (dig[:2], dig[2:])),
           f"its validation value ({s(V['TOMPEI-CMMD']['diferencias'][PROPIO]['dif'])})", f"smaller than in validation ({s(V['CDD-CESM']['diferencias'][PROPIO]['dif'])})",
           f"larger gain than in validation ({s(V['INbreast']['diferencias'][PROPIO]['dif'])})",
           "the differences were {}, {}, {}, and {}, so the conclusion does not depend".format(*(s(T[b]["diferencias"][CBIS]["dif"]) for b in BASES)),
           f"On film, the difference was {s(D['CBIS-DDSM']['dif'])} {ic(D['CBIS-DDSM']['ic95'], signo=True)}", f"since it reached {s(D['CBIS-DDSM']['ic95'][0])}, non-inferiority")
    anadir("Comparacion con otros trabajos", origen, f"the proposed framework reached {f(det('TOMPEI-CMMD', 'sens_iou10', '1.0')[1])} at 1 FP/img on TOMPEI-CMMD without any target image in training",
           f"reached an end-to-end Dice score of {f(dice['INbreast'][1])} on the INbreast test set", f"and {f(dice['CBIS-DDSM'][1])} on the official CBIS-DDSM test set")
    h = {b: C[b]["sistema_ambos"] for b in BASES}

    def baja(b: str) -> str:
        return f"{-h[b]['dif_hd95']:.1f} [{-h[b]['ic_dif_hd95'][1]:.1f}, {-h[b]['ic_dif_hd95'][0]:.1f}] pixels on {b}"

    t = h["TOMPEI-CMMD"]
    anadir("HD95", f"{E4}/dice_condicionado_test.json", f"HD95 decreased by {baja('TOMPEI-CMMD')}, from {f(t['hd95_base'], 1)} to {f(t['hd95_prop'], 1)}", f"by {baja('CDD-CESM')}",
           f"by {baja('INbreast')}", f"on film it did not change ({s(h['CBIS-DDSM']['dif_hd95'], 1)} {ic(h['CBIS-DDSM']['ic_dif_hd95'], 1, True)})",
           # la ventana que ve la U-Net mide 2 veces la caja: 256 px = un lado
           f"from about {t['hd95_base'] / 256:.2f} to {t['hd95_prop'] / 256:.2f} of the box side")
    sem = [leer(f"{E4}/{r}/tabla.json")["bases"][f"tompei_{r}_ext"]["semillas_sam_propio"] for r in ("test", "val")]
    anadir("Semillas", f"{E4}/test/tabla.json", f"end-to-end Dice values within {f(sem[0]['max'] - sem[0]['min'])} of each other on TOMPEI-CMMD",
           f"ranged from {f(sem[1]['min'])} to {f(sem[1]['max'])} of end-to-end Dice on TOMPEI-CMMD and their average reached {f(V['TOMPEI-CMMD']['sistemas']['candidato|propio']['dice_top'])}")

    # Resumen
    a, b = det("TOMPEI-CMMD", "sens_iou10", "1.0")
    for lugar in ("Resumen", "Conclusiones"):
        anadir(lugar, origen, f"from {f(a)} to {f(b)}")
    anadir("Resumen", origen, f"conditioned on detection by {f(C['TOMPEI-CMMD']['fase2_mismas_cajas']['dif'])}", "increased from {} to {}".format(*map(f, dice["TOMPEI-CMMD"])),
           f"decreased from {f(t['hd95_base'], 1)} to {f(t['hd95_prop'], 1)} pixels", f"increased by {f(D['CDD-CESM']['dif'])} on CDD-CESM and on INbreast",
           f"on film the difference was {s(D['CBIS-DDSM']['dif'])} {ic(D['CBIS-DDSM']['ic95'], signo=True)}")
    anadir("Conclusiones", origen, "increased the end-to-end Dice score by {}, {}, and {}".format(*(f(D[b]["dif"]) for b in dig)))

    # Umbrales
    umbral = [json.loads((REPO_ROOT / "resultados" / "estado" / f"congelado_{x}.json").read_text())["umbrales"]["ev10_propio"] for x in ("e4", "e4_inbreast")]
    anadir("Umbrales", "estado/congelado_e4*.json", f"gives {f(umbral[0]['cbis'])} on CBIS-DDSM, {f(umbral[0]['tompei'])} on TOMPEI-CMMD, {f(umbral[0]['cesm'])} on CDD-CESM, and {f(umbral[1]['cesm'])} on INbreast",
           "operates at {1:.2f} FP/img and the baseline at {0:.2f} FP/img".format(*(V["TOMPEI-CMMD"]["detector"][d]["fp_img_regla_cbis"] for d in ("campeon", "ev10"))))

    # Justificacion del diseno (validacion)
    with open(RES / "exp041_factores_digital" / "tabla.csv") as g:
        filas = [r | {k: float(r[k]) for k in ("cbis_1", "tompei_1")} for r in csv.DictReader(g)]
    antes = [r for r in filas if not r["nombre"].startswith("exp042")]
    sin = [r for r in antes if r["vindr"] == "0"]
    digital = [r for r in antes if r["vindr"] == "1" and r["vindr_transf"] != "film"]
    pelicula = [r for r in antes if r["vindr_transf"] == "film"]
    media = lambda g, k: float(np.mean([r[k] for r in g]))  # noqa: E731
    rng, boot = np.random.default_rng(0), {}
    for nombre, g in (("con", [r for r in antes if r["vindr"] == "1"]), ("digital", digital), ("pelicula", pelicula)):  # mismo orden que tablas_tesis.py
        for k in ("cbis_1", "tompei_1"):
            x, y = np.array([r[k] for r in g]), np.array([r[k] for r in sin])
            d = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(5000)]
            boot[nombre, k] = (x.mean() - y.mean(), np.percentile(d, [2.5, 97.5]))
    frase = lambda n, k: f"{s(boot[n, k][0])} {ic(boot[n, k][1], signo=True)}"  # noqa: E731
    x42 = sorted(r["tompei_1"] for r in filas if r["nombre"].startswith("exp042"))
    c42 = sorted(r["cbis_1"] for r in filas if r["nombre"].startswith("exp042"))
    o41 = "exp041_factores_digital/tabla.csv"
    anadir("Cajas digitales", o41, f"the {len(digital)} trained with digital-looking", f"found {100 * media(digital, 'tompei_1'):.1f}% of the TOMPEI-CMMD masses at 1 FP/img, against {100 * media(sin, 'tompei_1'):.1f}% for the {len(sin)} trained without them",
           f"({s(boot['digital', 'tompei_1'][0])} {ic(boot['digital', 'tompei_1'][1], signo=True)}, interval over detectors)", f"improving slightly on film ({frase('digital', 'cbis_1')})",
           f"the gain dropped to {frase('pelicula', 'tompei_1')}", f"({f(x42[0])} to {f(x42[-1])} on TOMPEI-CMMD)", f"achieved between {f(c42[0])} and {f(c42[-1])}", f"compared with {f(x42[0])} to {f(x42[-1])} for Faster R-CNN",
           f"{len(filas)} Faster R-CNN")
    A = leer("exp043_apuestas_dominio/tabla.json")
    d43 = {k: A[k]["conjunto"]["1"]["dif"] for k in ("EV|igualar", "EV|fda_0.005", "EV|adabn", "SV|adabn")}
    anadir("Otras adaptaciones", "exp043_apuestas_dominio/tabla.json", f"reduced its sensitivity by {f(-d43['EV|igualar'])}", f"by {f(-d43['EV|fda_0.005'])}, and re-estimating",
           f"changed it by only {s(d43['EV|adabn'])}", f"a detector trained on film alone ({s(round(d43['SV|adabn'], 4) + 1e-9)})")
    mc, im = (next(r for r in filas if r["nombre"] == n) for n in ("exp012_det_effb5_mammoclip", "exp012_det_effb5_imagenet"))
    anadir("Pesos de Mammo-CLIP", o41, f"found {100 * mc['cbis_1']:.1f}% of the CBIS-DDSM validation masses at 1 FP/img and the ImageNet backbone {100 * im['cbis_1']:.1f}%",
           f"both stayed below {np.ceil(100 * max(mc['tompei_1'], im['tompei_1'])):.0f}%")
    U = {r["nombre"]: r for r in leer("exp048_ultra_digital/tabla_ultra.json")}
    ycb, yto = ([round(U[n][k], 3) for n in ("ultra_yolo11l_vd_s0", "ultra_yolo11l_vd_s1", "ultra_yolo11x_vd_s0")] for k in ("cbis_1", "tompei_1"))
    pares = [U[a]["tompei_1"] - U[b]["tompei_1"] for a, b in (("ultra_rtdetr_x_vd_s0", "ultra_rtdetr_x_s0"), ("ultra_yolo11l_vd_s0", "ultra_yolo11l_s0"),
                                                             ("ultra_yolo11l_vd_s1", "ultra_yolo11l_s1"), ("ultra_yolo11x_vd_s0", "ultra_yolo11x_s0"))]
    anadir("YOLOv11 y RT-DETR", "exp048_ultra_digital/tabla_ultra.json", f"sensitivities between {f(min(ycb))} and {f(max(ycb))} and RT-DETR-X reached {f(U['ultra_rtdetr_x_vd_s0']['cbis_1'])}",
           f"the YOLOv11 detectors reached between {f(min(yto))} and {f(max(yto))}", f"by {f(float(np.mean(pares)))} on average for the Ultralytics detectors", f"{len(U)} YOLOv11 or RT-DETR")
    K = leer("exp048_ultra_digital/p4_subconjuntos.json")["resultados"]
    grupo = lambda b, k: float(np.mean([v["dice_top"] for n, v in K[b].items() if re.match(rf"k{k}_.*\|propio$", n)]))  # noqa: E731
    lejos = max(abs(grupo(b, 4) - grupo(b, 10)) for b in K)
    anadir("Tamano del conjunto", "exp048_ultra_digital/p4_subconjuntos.json", f"a single detector lost about {f(grupo('tompei_val_ext', 4) - grupo('tompei_val_ext', 1))} of end-to-end Dice on TOMPEI-CMMD with respect to four",
           f"four stayed within {f(lejos)} of ten")
    S = leer("exp051_sam_control/sam_control.json")
    so = S["tompei_val_ext"]["oraculo"]
    caidas = [-S["cbis_val"][c]["sam_l"][k][0] for c in ("cascada_fundida", "cascada_reajustada") for k in ("dif_top", "dif_mejor")]
    anadir("SAM como maestro", "exp051_sam_control/sam_control.json", f"with a Dice of {f(so['sam_l']['dice'])}, against {f(so['campeon']['dice'])} for the film-trained reference segmenter",
           f"with the annotated box it reached {f(so['medsam']['dice'])} on TOMPEI-CMMD", f"already reaches a Dice of {f(S['cesm_val_ext']['oraculo']['elipse']['dice'])} on its validation set",
           f"it lost about {min(caidas):.2f} of Dice on film" if f"{min(caidas):.2f}" == f"{max(caidas):.2f}" else f"it lost between {min(caidas):.2f} and {max(caidas):.2f} of Dice on film")
    el = leer("exp054_pseudo_sam/eval7_ev10/incertidumbre_elipse_ev4.json")["resultados"]["eval7_ev10/dice_por_masa_tompei_val_ext|cascada_top"]
    te = leer("exp052_techo_digital/techo.json")["tompei_val_ext"]["oraculo_3"]
    co = leer("exp050_codificador/eval4_ev10/incertidumbre_ev4_in.json")["resultados"]["eval4_ev10/dice_por_masa_tompei_val_ext|cascada_top"]
    anadir("Pseudo-mascaras", "exp054/eval7_ev10/incertidumbre_elipse_ev4.json", f"{s(el['dif'])} {ic(el['ic95_pacientes'], signo=True)} with respect to a segmenter without digital data")
    anadir("Techo con contornos reales", "exp052_techo_digital/techo.json", f"raised the Dice with the annotated box by {f(te['dif'])} {ic(te['ic95'], signo=True)}")
    anadir("Codificador del detector", "exp050/eval4_ev10/incertidumbre_ev4_in.json", f"by {f(co['dif'])} {ic(co['ic95_pacientes'], signo=True)} with respect to ImageNet weights")
    lab = lambda ns, k: float(np.mean([leer(f"exp005_lab_segmentacion/{n}/summary.json")[k] for n in ns]))  # noqa: E731
    upp, cnx = ("b4_unetpp_r34", "b4_unetpp_r34_s2", "b4_unetpp_r34_s3"), ("r1_enc_convnext_t", "r2_convnext_t_s2", "r2_convnext_t_s3")
    anadir("U-Net frente a UNet++", "exp005_lab_segmentacion/*/summary.json", f"the same shifted Dice ({f(lab(upp, 'val_dice_shifted'))} and {f(lab(cnx, 'val_dice_shifted'))})")
    # Ventana: el recorte de k veces la caja se lleva a 768 px y la U-Net ve los 512 centrales, es decir 2k/3 veces la caja
    W = leer("exp054_pseudo_sam/eval4_ev10/evaluar_seg.json")
    dW = {b: {k: W[b]["modelos"]["c_sam"][f"cascada_top_{k}x"] - W[b]["modelos"]["c_sam"]["cascada_top"] for k in ("2.2", "2.5", "2.75", "3.3")}
          for b in ("cbis_val", "tompei_val_ext")}
    cerca = max(abs(dW[b][k]) for b in dW for k in ("2.75", "3.3"))
    o54 = "exp054/eval4_ev10/evaluar_seg.json"
    anadir("Ventana", o54, f"a tighter window of 1.5 times the box lost {f(-dW['cbis_val']['2.2'])} of end-to-end Dice on CBIS-DDSM and {f(-dW['tompei_val_ext']['2.2'])} on TOMPEI-CMMD",
           f"windows of 1.8 and 2.2 times the box changed the Dice by at most {f(cerca)} on both databases",
           f"Up to {s(min(dW[b]['2.2'] for b in dW))} at 1.5; at most {f(cerca)} at 1.8--2.2")

    # Tabla de seleccion (validacion)
    anadir("Tabla de seleccion", o41, f"Film boxes only ({len(sin)} detectors); film and digital boxes ({len(digital)}); digital boxes made to look like film ({len(pelicula)})",
           f"{f(media(sin, 'tompei_1'))} / {f(media(digital, 'tompei_1'))}; film-like digital boxes gained only {s(boot['pelicula', 'tompei_1'][0])}",
           f"Faster R-CNN, Mammo-CLIP backbone ({len(c42)})", f"{f(c42[0])}--{f(c42[-1])} / {f(min(ycb))}--{f(max(ycb))} / {f(U['ultra_rtdetr_x_vd_s0']['cbis_1'])}",
           f"& {f(mc['cbis_1'])} / {f(im['cbis_1'])} &")
    anadir("Tabla de seleccion", "exp043_apuestas_dominio/tabla.json", f"{s(d43['EV|igualar'])} / {s(d43['EV|fda_0.005'])} / {s(d43['EV|adabn'])}")
    anadir("Tabla de seleccion", "exp005, exp050", f"& {f(lab(upp, 'val_dice_shifted'))} / {f(lab(cnx, 'val_dice_shifted'))} &", f"& {s(co['dif'])} {ic(co['ic95_pacientes'], signo=True)} &")

    # Regla de los cuatro detectores (scripts/sistema/e4_regla.py), sobre la misma tabla
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "sistema"))
    import e4_regla
    c4 = e4_regla.elegir_e4(RES / "exp041_factores_digital" / "tabla.csv", k=10 ** 6)
    anadir("Regla E4", o41, f"among the {len(c4)} Faster R-CNN detectors trained with VinDr-Mammo that had never been run on a test set",
           f"had means between {f(c4[3][1])} and {f(c4[0][1])} and the fifth {f(c4[4][1])}", f"{len(c4)} Faster R-CNN trained with digital boxes",
           f"Four highest: {f(c4[3][1])}--{f(c4[0][1])}; fifth: {f(c4[4][1])}")
    if [n for n, _ in c4[:4]] != e4_regla.lista_sh():
        anadir("Regla E4", "scripts/entorno.sh", "LA REGLA NO DA LOS CUATRO DETECTORES QUE USA EL SISTEMA (E4 en scripts/entorno.sh)")

    # Tamano del conjunto y detectores de Ultralytics anadidos a los diez
    Cj = leer("exp048_ultra_digital/conjuntos.json")["resultados"]
    du = {b: Cj[b]["H14|propio"]["dice_top"] - Cj[b]["E_V10|propio"]["dice_top"] for b in ("cbis_val", "tompei_val_ext")}
    anadir("Tamano del conjunto", "exp048_ultra_digital/p4_subconjuntos.json, conjuntos.json",
           " / ".join(f(grupo("tompei_val_ext", k)) for k in (1, 2, 4, 6, 10)) + f"; Ultralytics: {s(du['tompei_val_ext'])}",
           f"changed the end-to-end Dice by {s(du['cbis_val'])} on CBIS-DDSM and {s(du['tompei_val_ext'])} on TOMPEI-CMMD, so they were not used")

    # Calibracion (exp072, cuatro detectores finales, solo validacion)
    Fc = leer("exp072_calibracion/calibracion.json")
    Fr = Fc["froc"]
    bc = ("cbis", "tompei", "cesm", "inbreast")
    o72 = "exp072_calibracion/calibracion.json"
    for m, nombre in (("ninguna", "None"), ("temperatura", "Temperature"), ("platt", "Platt (used)"), ("isotonica", "Isotonic")):
        anadir("Tabla de calibracion", o72, f"{nombre} & " + " & ".join(f"{f(Fr[b][m]['1.0'])} ({f(Fr[b][m]['media'])})" for b in bc))
    pt = [Fr[b]["platt"]["1.0"] - Fr[b]["temperatura"]["1.0"] for b in bc]
    T = [v["T"] for v in Fc["parametros"]["temperatura"].values()]
    anadir("Calibracion", o72, (f"Platt scaling was equal to or better than temperature scaling at 1 FP/img on all four databases, by at most {f(max(pt))}" if min(pt) >= 0
                                else "PLATT NO ES MEJOR O IGUAL QUE LA TEMPERATURA EN LAS CUATRO BASES"),
           f"the fitted temperatures were between {f(min(T), 2)} and {f(max(T), 2)}")
    rango = {b: sorted(Fr[b], key=lambda m: Fr[b][m]["1.0"]) for b in bc}
    iso = (max(Fr["cbis"], key=lambda m: Fr["cbis"][m]["1.0"]) == "isotonica"
           and all(Fr[b]["isotonica"]["1.0"] < min(Fr[b][m]["1.0"] for m in Fr[b] if m != "isotonica") for b in ("tompei", "cesm")))
    anadir("Calibracion", o72, "Isotonic regression was the best on the CBIS-DDSM images used to fit it but the worst on TOMPEI-CMMD and CDD-CESM" if iso
           else "LA ISOTONICA NO ES LA MEJOR EN CBIS Y LA PEOR EN TOMPEI Y CDD-CESM")

    # Maestros de las pseudo-mascaras: cuatro semillas de cada U-Net, cajas de diez detectores
    E6 = leer("exp054_pseudo_sam/eval6b_ev10/evaluar_seg.json")
    mt = lambda b, p: float(np.mean([E6[b]["modelos"][f"{p}_s{i}"]["cascada_top"] for i in (1, 2, 3, 4)]))  # noqa: E731
    to, cb, ce = "tompei_val_ext", "cbis_val", "cesm_val_ext"
    o6 = "exp054_pseudo_sam/eval6b_ev10/evaluar_seg.json"
    anadir("Maestros", o6, f"{f(mt(to, 'ev4'))} / {s(el['dif'])} vs. none / {f(mt(to, 'saml'))} / {f(mt(to, 'sam'))} / {f(mt(to, 'medsam'))}",
           "gave the same end-to-end Dice on TOMPEI-CMMD ({}), against {} without digital data".format(
               f(mt(to, 'saml')) if f(mt(to, 'saml')) == f(mt(to, 'sam')) else f"{f(mt(to, 'saml'))} and {f(mt(to, 'sam'))}", f(mt(to, 'ev4'))),
           f"on film the three teachers were within {f(max(mt(cb, p) for p in ('saml', 'sam', 'medsam')) - min(mt(cb, p) for p in ('saml', 'sam', 'medsam')))} of each other",
           f"SAM 2.1 was better ({f(mt(ce, 'sam'))} against {f(mt(ce, 'saml'))})", f"the segmenter trained with its masks reached only {f(mt(to, 'medsam'))}")
    X = leer("exp054_pseudo_sam/saml/pseudo_sam.json")
    anadir("Pseudo-mascaras", "exp054_pseudo_sam/saml/pseudo_sam.json", f"keeps {X['aceptadas']} of the {X['n']} boxes", f"less than {100 * X['minimo_llenado']:.0f}% of the box")

    # Integridad
    with open(REPO_ROOT / "docs" / "historico" / "n3_comparaciones_val_ext.csv") as g:
        n3 = [r for r in csv.DictReader(g) if r["en_familia"] == "1"]
    cuenta = lambda b: sum(r["base"].startswith(b) for r in n3)  # noqa: E731
    anadir("Comparaciones de diseno", "docs/historico/n3_comparaciones_val_ext.csv", f"({cuenta('CDD-CESM')} of the {len(n3)} comparisons made after the digital databases were added, against {cuenta('TOMPEI')} on TOMPEI-CMMD)")
    F, G = leer(f"{E4}/auditoria_fuga.json"), leer(f"{E4}/auditoria_duplicados_test.json")
    caches = ("tompei_cmmd_1536", "cdd_cesm_1536", "inbreast_1536", "cbis_detection_1536")
    mx = [(float(re.search(r"entrenamiento (0\.\d+)", F[f"sin_duplicados_{c}"]["detalle"]).group(1)), G[c]["max"]) for c in caches]
    anadir("Casi duplicados", f"{E4}/auditoria_*.json", "was {} and {} for the validation and test images of TOMPEI-CMMD, {} and {} for CDD-CESM, {} and {} for INbreast, and {} and {} for CBIS-DDSM".format(
        *(f(v, 2) for par in mx for v in par)))
    N = leer("exp068_n5_cv_regla_b/n5.json")["bases"]
    peor = max(abs(x["optimismo"]["dice_top"]["media"]) for b in N.values() for x in b["sistemas"].values())
    anadir("Validacion cruzada del umbral", "exp068_n5_cv_regla_b/n5.json", f"changed the end-to-end Dice by at most {f(peor)} and did not change the sign of any difference")

    # Huella
    H = leer(f"{E4}/huella.json")
    md = [leer(f"exp042_vd_{n}/faster_rcnn_r50_fpn/summary.json") for n in ("top3_s4", "cut_s11", "cut_s12", "cut_s13")]
    mu = [leer(f"exp054_pseudo_sam/saml_s{i}/summary.json")["minutos"] for i in (1, 2, 3, 4)]
    mins = [d["train_minutes"] for d in md]
    anadir("Tabla V", f"{E4}/huella.json", f"Parameters per model (M) & {H['parametros_detector_M']:.1f} & {H['parametros_segmentador_M']:.1f}",
           f"GFLOPs per view & {2 * H['gmacs_detector_una_vista']:.0f} (1,536 x 1,282) & {2 * H['gmacs_segmentador_una_vista']:.1f} (512 x 512)",
           f"GPU time & {H['fase1_gpu_s_por_mamografia_4det']:.2f} s per mammogram & {H['fase2_gpu_s_por_masa']:.2f} s per mass",
           f"CPU time & {H['fase1_cpu8_s_por_mamografia_4det']:.1f} s per mammogram & {H['fase2_cpu8_s_por_masa']:.1f} s per mass",
           f"{H['pico_memoria_gpu_GB']:.1f} GB", f"Training time & 4 x {np.mean(mins):.0f} min & 4 x {min(mu):.0f}--{max(mu):.0f} min",
           f"Detector parameters (M)}} & {10 * H['parametros_detector_M']:.0f} & {4 * H['parametros_detector_M']:.0f}",
           f"Detection time per mammogram}} & {H['fase1_gpu_s_por_mamografia_10det_estimado']:.2f} s & {H['fase1_gpu_s_por_mamografia_4det']:.2f} s")
    g1, g2 = H["fase1_gpu_s_por_mamografia_4det"], H["fase2_gpu_s_por_masa"]
    anadir("Huella", f"{E4}/huella.json", f"Phase 1 takes {g1:.2f} s per mammogram and Phase 2 {g2:.2f} s per detected mass, so a mammogram with one mass is processed in about {g1 + g2:.2f} s with a peak memory of {H['pico_memoria_gpu_GB']:.1f} GB",
           f"about {4 * round(np.mean(mins)) / 60:.1f} GPU hours for the detectors, {sum(mu) / 60:.0f} hours for the segmenters")
    # Reajuste de caja, medido aparte (scripts/documento/e3_huella_reajuste.py) sobre la version de diez detectores
    Hr = leer("exp067_n4_huella_ev10/huella.json")
    rg = Hr["gpu_s"]
    anadir("Huella", "exp067_n4_huella_ev10/huella.json",
           ("on the ten-detector version" if len(Hr["miembros"]) == 10 else f"EL REAJUSTE SE MIDIO CON {len(Hr['miembros'])} DETECTORES, NO CON DIEZ"),
           f"it took a median of {rg['reajuste_por_mamografia']['mediana']:.2f} s per mammogram, of which only {rg['reajuste_solo_segmentador_GPU']['mediana']:.2f} s was network time")
    return e


# Erratas conocidas de la version 3 del documento: lo que dicen los resultados -> lo que dice el texto. El documento final las corrige.
ERRATAS = {
    "by at most 0.007 of sensitivity and 0.017 of end-to-end Dice": "dice 0.006; la diferencia sin redondear es 0,0067",
    "from about 0.39 to 0.29 of the box side": "dice 0.58 y 0.44; la ventana que ve la U-Net mide 2 veces la caja, no 3 (256 px = un lado)",
    "it lost about 0.06 of Dice on film": "dice entre 0.04 y 0.07, que es el rango de SAM ViT-L, SAM 2.1 y MedSAM juntos",
    "the same shifted Dice (0.842 and 0.841)": "dice 0.831 y 0.832, que son de la prueba de CBIS-DDSM (octubre) y no de validacion",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tex", type=Path, default=TEX)
    ap.add_argument("--rapido", action="store_true", help="no recalcular las tablas desde las series por masa")
    a = ap.parse_args()
    error = False
    if not a.rapido:
        print("1. Tablas recalculadas desde las series por masa")
        n, mal = recalcular()
        print(f"   {n} cifras, {len(mal)} distintas")
        print("\n".join(f"   DISTINTA {m}" for m in mal[:20]))
        error |= bool(mal)
    texto = limpiar(sin_comentarios(a.tex.read_text()))
    frases = esperado()
    faltan = [x for x in frases if limpiar(x[2]) not in texto]
    print(f"2. {len(frases)} frases y filas con cifras: {len(frases) - len(faltan)} coinciden con los resultados, {len(faltan)} no")
    nuevas = [x for x in faltan if x[2] not in ERRATAS]
    for lugar, de, t in faltan:
        print(f"   {'ERRATA CONOCIDA' if t in ERRATAS else 'NO COINCIDE'} [{lugar}] segun {de} debe decir: {t}" + (f"  ({ERRATAS[t]})" if t in ERRATAS else ""))
    cubierto = np.zeros(len(texto), bool)
    for _, _, t in frases:
        for m in re.finditer(re.escape(limpiar(t)), texto):
            cubierto[m.start():m.end()] = True
    cuerpo = texto.find(r"\subsection{Proposed method}"), texto.find(r"\section{Conclusions")
    sueltas = [m for m in re.finditer(r"(?<![\w.])\d+\.\d+(?![\w.]*\.(?:png|pdf))", texto) if cuerpo[0] <= m.start() < cuerpo[1] and not cubierto[m.start()]]
    print(f"3. Cifras con decimales sin comprobacion automatica, entre el metodo y las conclusiones: {len(sueltas)}")
    for m in sueltas:
        print(f"   {m.group():>8s}  ...{texto[max(0, m.start() - 60):m.end() + 30]}...")
    raise SystemExit(1 if error or nuevas else 0)


if __name__ == "__main__":
    main()
