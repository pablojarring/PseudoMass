"""P2 (nucleo): tablas de la tesis desde un solo guion, sin GPU, cada cifra con su archivo de origen. Solo validacion.

    PYTHONPATH=src python scripts/documento/tablas_tesis.py [--figuras ../diario/<fecha>]

Escribe `docs/resultados_tesis.md` con: (1) sistema completo en las tres bases, (2) descomposicion detector / segmentador
con las dos reglas de umbral (de `exp057_prueba_unica_sam/val/tabla.json` y `exp057_prueba_unica_saml/val/tabla.json`), y (4) contrastes del segmentador con IC que
incluyen las semillas (`incertidumbre_semillas`), (3) H4 (60 detectores, replicas, control de estilo, P4), (5) tabla de
resultados negativos, (6) Dice por tercil de tamano de masa (campeon, c_sam, c_saml; IC por paciente), (7) INbreast val_ext (exp059_inbreast) y
(8) Dice de cascada segun el criterio de acierto (R2: centro, IoU >= 0,1 e IoU >= 0,5) y Tabla 2 con IC por paciente (exp063_r2_dice_iou). Sin GPU.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from pseudomass.evaluacion import incertidumbre_semillas as I
from pseudomass import rutas

EXP = rutas.experimentos()
X = EXP / "exp054_pseudo_sam"
s = lambda p, k: [f"{p}_s{i}" for i in range(1, k + 1)]  # noqa: E731
# (etiqueta, carpeta de evaluar_seg, brazo A, brazo B)
CONTRASTES = [
    ("A16: pseudo-máscaras de SAM 2.1 (`sam` − `ev4`), 6 semillas", X / "eval2_ev10", s("sam", 6), s("ev4", 6)),
    ("Control: elipse inscrita como máscara (`elipse` − `ev4`), 4 semillas", X / "eval7_ev10", s("elipse", 4), s("ev4", 4)),
    ("A16 frente al control de la elipse (`sam` − `elipse`), 4 semillas", X / "eval7_ev10", s("sam", 4), s("elipse", 4)),
    ("Maestro SAM ViT-L (`saml` − `ev4`), 4 semillas", X / "eval6b_ev10", s("saml", 4), s("ev4", 4)),
    ("Maestro SAM ViT-L, 6 semillas (`saml` − `ev4`), eval8", X / "eval8_ev10", s("saml", 6), s("ev4", 6)),
    ("Maestro SAM ViT-L frente a SAM 2.1 (`saml` − `sam`), 6 semillas, eval8", X / "eval8_ev10", s("saml", 6), s("sam", 6)),
    ("Maestro MedSAM (`medsam` − `ev4`), 4 semillas", X / "eval6b_ev10", s("medsam", 4), s("ev4", 4)),
    ("Dosis 1/8 de las cajas (`octavo` − `ev4`), 4 semillas", X / "eval5_ev10", s("octavo", 4), s("ev4", 4)),
    ("Dosis 1/4 (`cuarto` − `ev4`), 4 semillas", X / "eval5_ev10", s("cuarto", 4), s("ev4", 4)),
    ("Dosis 1/2 (`mitad` − `ev4`), 4 semillas", X / "eval5_ev10", s("mitad", 4), s("ev4", 4)),
    ("Dosis 1/2, otra mitad (`mitadB` − `ev4`), 4 semillas", X / "eval5_ev10", s("mitadB", 4), s("ev4", 4)),
    ("A13: codificador del detector, 4 capas congeladas (`ev4` − `in`), 4 semillas", EXP / "exp050_codificador" / "eval4_ev10", s("ev4", 4), s("in", 4)),
    ("A13 + A16 (`sam` − `in`), 6 y 2 semillas", X / "eval2_ev10", s("sam", 6), s("in", 2)),
]
SERIES = [("tompei_val_ext", "cascada_top", "TOMPEI cascada"), ("tompei_val_ext", "oraculo_3", "TOMPEI caja anotada"), ("cbis_val", "cascada_top", "CBIS cascada")]
f3 = lambda x: f"{x:.3f}".replace(".", ",")  # noqa: E731
fi = lambda d, v: f"{d:+.3f} [{v[0]:+.3f}; {v[1]:+.3f}]".replace(".", ",")  # noqa: E731


fi_ = lambda x: f"{x:+.3f}".replace(".", ",")  # noqa: E731


def sistema(t: dict) -> list[str]:
    L = ["## 1. Sistema completo en validación (Dice de cascada; masa no hallada = 0)", "",
         "Origen: `exp057_prueba_unica_sam/val/tabla.json` (ablación con `c_sam`, SAM 2.1-L; ensayo de `scripts/sistema/prueba_unica.sh`, git " + t["git_head"][:8] + "). Regla (a): umbral de 1 FP/img de "
         "CBIS val trasladado; regla (b): 1 FP/img en la validación de cada base.", "",
         "| Base | Sistema | Regla | Mayor puntuación | Mejor detección | Halladas | Sens. al umbral | F1 de borde |", "|---|---|---|---|---|---|---|---|"]
    for base, b in t["bases"].items():
        for k, f in b["sistemas"].items():
            sis, regla = k.split("|")
            if base.startswith("cbis") and regla == "propio":
                continue
            L.append(f"| {base} ({b['n_masas']} masas) | {sis} | {'(a)' if regla == 'cbis' else '(b)'} | {f3(f['dice_top'])} | {f3(f['dice_mejor'])} | "
                     f"{f3(f['dice_halladas'])} | {f3(f['sens_umbral'])} | {f3(f['bf1_top'])} |")
    L += ["", "## 2. Diferencias pareadas por masa (mayor puntuación; IC 95 % por paciente, 5.000 réplicas)", "", "| Base | Contraste | Diferencia |", "|---|---|---|"]
    for base, b in t["bases"].items():
        for k, v in b["diferencias"].items():
            if base.startswith("cbis") and "propio" in k:
                continue
            L.append(f"| {base} | {k} | {fi(v['dif'], v['ic95'])} |")
    L += ["", "Detector solo (FROC, criterio de centro e IoU ≥ 0,5; mAP):", "", "| Base | Detector | Sens. 0,25 / 0,5 / 0,75 / 1 / 2 / 4 FP/img (centro) | Ídem con IoU ≥ 0,5 | mAP50 | mAP50-95 |", "|---|---|---|---|---|---|"]
    for base, b in t["bases"].items():
        for det, m in b["detector"].items():
            L.append(f"| {base} | {det} | " + " / ".join(f3(v) for v in m["sens_centro"].values()) + " | " + " / ".join(f3(v) for v in m["sens_iou50"].values()) +
                     f" | {f3(m['mAP50'])} | {f3(m['mAP50_95'])} |")
    return L


def contrastes() -> tuple[list[str], list[tuple]]:
    L = ["", "## 4. Efectos de entrenamiento del segmentador, con la varianza entre semillas", "",
         "Cajas de E_V10. \"Pacientes\": IC por bootstrap de pacientes con los modelos fijos. \"Con semillas\": varianza de pacientes + varianza entre semillas "
         "(cuantil t), `pseudomass/autonomo/incertidumbre_semillas.py`. Manda el segundo.", "",
         "| Contraste | Serie | Dif. [IC pacientes] | IC con semillas | Origen |", "|---|---|---|---|---|"]
    datos = []
    for etiqueta, carpeta, a, b in CONTRASTES:
        for base, serie, nombre in SERIES:
            f = carpeta / f"dice_por_masa_{base}.npz"
            if not f.exists():
                continue
            r = I.de_npz(f, a, b, serie)
            L.append(f"| {etiqueta} | {nombre} | {fi(r['dif'], r['ic95_pacientes'])} | " + f"[{r['ic95_analitico'][0]:+.3f}; {r['ic95_analitico'][1]:+.3f}] | ".replace(".", ",") +
                     f"`{carpeta.parent.name}/{carpeta.name}` |")
            if (base, serie) == ("tompei_val_ext", "cascada_top"):
                datos.append((etiqueta.split(" (")[0], r))
    return L, datos


# --- (2b) candidato con SAM ViT-L -----------------------------------------------------------------
SAML = EXP / "exp057_prueba_unica_saml" / "val"  # candidato oficial (c_saml)
SAMD = EXP / "exp057_prueba_unica_sam" / "val"  # ablación (c_sam)


def sistema_saml() -> list[str]:
    t = json.loads((SAML / "tabla.json").read_text())
    L = ["", "### 2b. Candidato oficial desde el 15/11: E_V10 + `c_saml` (maestro SAM ViT-L; ICCV 2023)", "",
         f"Origen: `exp057_prueba_unica_saml/val/tabla.json` (mismo guion, `SEGP=saml`, git {t['git_head'][:8]}). Regla (b), mayor puntuación; diferencia pareada con el campeón, IC 95 % por paciente.", "",
         "| Base | Dice candidato `c_saml` (regla b) | Dice campeón (regla b) | Candidato − campeón (misma regla) | (i) detector | (ii) segmentador |", "|---|---|---|---|---|---|"]
    for base, b in t["bases"].items():
        d, S = b["diferencias"], b["sistemas"]
        L.append(f"| {base} ({b['n_masas']} masas) | {f3(S['candidato|propio']['dice_top'])} | {f3(S['campeon|propio']['dice_top'])} | {fi(d['igual regla (propio): candidato - campeon']['dif'], d['igual regla (propio): candidato - campeon']['ic95'])} | "
                 f"{fi(d['(i) detector (propio): intermedio - campeon']['dif'], d['(i) detector (propio): intermedio - campeon']['ic95'])} | "
                 f"{fi(d['(ii) segmentador (propio): candidato - intermedio']['dif'], d['(ii) segmentador (propio): candidato - intermedio']['ic95'])} |")
    return L


# --- (2c) metricas estandar de deteccion y segmentacion (IC por paciente) -----------------------------
PUNTOS = ("0.25", "0.5", "0.75", "1.0", "2.0", "4.0")
CRITERIOS = (("iou10", "IoU ≥ 0,1"), ("center", "centro"), ("iou50", "IoU ≥ 0,5"))
NOM_DET = {"campeon": "Campeón (12 detectores)", "ev10": "Candidato (E_V10, 10 detectores; el mismo con `c_sam` y `c_saml`)"}
ic3 = lambda v, lo, hi: f"{f3(v)} [{f3(lo)}; {f3(hi)}]"  # noqa: E731
ic1 = lambda m: f"{m['media']:.1f} [{m['ic95'][0]:.1f}; {m['ic95'][1]:.1f}]".replace(".", ",")  # noqa: E731


def metricas_estandar() -> list[str]:
    tl, ts = json.loads((SAML / "tabla.json").read_text()), json.loads((SAMD / "tabla.json").read_text())
    L = ["", "### 2c. Métricas estándar de detección (FROC) y de segmentación, con IC 95 % por paciente", "",
         f"Origen: `exp057_prueba_unica_saml/val/tabla.json` (candidato oficial `c_saml`, git {tl['git_head'][:8]}) y `exp057_prueba_unica_sam/val/tabla.json` (ablación `c_sam`, git {ts['git_head'][:8]}); "
         "solo validación. IC 95 % por bootstrap de pacientes (la detección: 2.000 réplicas; la segmentación: 5.000). Los detectores no dependen del segmentador: la detección del candidato es la de E_V10 "
         "(la misma con `c_sam` y con `c_saml`; se comprueba que las tablas de las dos carpetas coinciden).", "",
         "**Detección.** Sensibilidad (TPR) a 0,25 / 0,5 / 0,75 / 1 / 2 / 4 falsos positivos por imagen (FP/img) y AUC de la FROC en [0, 1] FP/img (área bajo sensibilidad frente a FP/img entre 0 y 1; el ancho es 1, así que va de 0 a 1; "
         "exacta, por escalera). Acierto: IoU de cajas ≥ 0,1 (convención de Garrucho et al. 2022, la principal), centro de la detección dentro de la caja anotada, e IoU ≥ 0,5. "
         "Umbral de la FROC: el propio de cada base (curva completa, sin regla de umbral).", ""]
    for base, b in tl["bases"].items():
        if json.dumps(b["detector"], sort_keys=True) != json.dumps(ts["bases"][base]["detector"], sort_keys=True):
            raise RuntimeError(f"{base}: el detector difiere entre `exp057_prueba_unica_sam` y `exp057_prueba_unica_saml`")
        L += [f"**{base}** ({b['n_masas']} masas, {b['n_pacientes']} pacientes)", "",
              "| Detector | Acierto | " + " | ".join(f"TPR a {p.replace('.', ',')} FP/img" for p in PUNTOS) + " | AUC FROC [0, 1] |", "|---|---|" + "---|" * 7]
        for crit, nom in CRITERIOS:
            for det in ("campeon", "ev10"):
                fi_c = b["detector"][det]["froc_ic"][crit]
                L.append(f"| {NOM_DET[det].split(' (')[0]} | {nom} | " + " | ".join(ic3(fi_c["sens"][p]["valor"], *fi_c["sens"][p]["ic95"]) for p in PUNTOS) +
                         f" | {ic3(fi_c['auc01']['valor'], *fi_c['auc01']['ic95'])} |")
        L.append("")
    L += ["**Segmentación.** IoU de máscaras y distancia de Hausdorff al 95 % (HD95) entre la máscara predicha y la anotada, **medias sobre las masas halladas** (la detección de mayor puntuación que acierta "
          "la masa es la que se segmenta; las masas no halladas no entran). HD95 en **píxeles de la ventana de evaluación**: la ventana es de 512 × 512 px y mide 3 veces el lado de la caja detectada "
          "(no son píxeles de la imagen original ni milímetros); una predicción vacía vale la diagonal (724 px). Como el conjunto de masas halladas cambia con el detector, las filas con detector distinto no "
          "comparan las mismas masas (en TOMPEI, regla (b), el campeón halla 263 de 320 y el candidato 290): para comparar segmentadores a igual detector, usar las filas con E_V10 "
          "(candidato `c_saml` frente a ablación `c_sam`). Regla (a): umbral de 1 FP/img de CBIS val trasladado; regla (b): 1 FP/img en la validación de cada base.", "",
          "| Base | Sistema | Regla | Masas halladas | IoU de halladas [IC 95 %] | HD95 de halladas, px [IC 95 %] |", "|---|---|---|---|---|---|"]
    for base, b in tl["bases"].items():
        for etq, sis, t, regla in [(e, s_, t_, r) for e, s_, t_ in (("campeón", "campeon", tl), ("candidato `c_saml` (oficial)", "candidato", tl), ("ablación `c_sam`", "candidato", ts)) for r in ("cbis", "propio")]:
            if base.startswith("cbis") and regla == "propio":
                continue
            f = t["bases"][base]["sistemas"][f"{sis}|{regla}"]
            L.append(f"| {base} | {etq} | {'(a)' if regla == 'cbis' else '(b)'} | {f['iou_halladas']['n']} de {b['n_masas']} | {ic3(f['iou_halladas']['media'], *f['iou_halladas']['ic95'])} | {ic1(f['hd95_halladas'])} |")
    return L + [""]


def curva_froc(npz: Path, criterio: str, malla: np.ndarray) -> np.ndarray:
    """Sensibilidad en `malla` (FP/img) de la curva completa guardada por `evaluar_seg` (`froc_*` del npz); misma función que la de `prueba_unica`."""
    from pseudomass.deteccion.detector import froc_ponderado

    z = np.load(npz)
    gt, fp, img = np.asarray(z[f"froc_gt_best_{criterio}"], float), np.asarray(z[f"froc_fp_{criterio}"], float), np.asarray(z["grupos_imagen"])
    r = froc_ponderado(gt, fp, np.ones(len(gt)), np.ones(len(fp)), float(len(img)), tuple(float(x) for x in malla))
    return np.array([r["sens"][float(x)] for x in malla])


def figura_froc(ruta: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = json.loads((SAML / "tabla.json").read_text())
    col = {"campeon": "#7a7a7a", "ev10": "#d17a00"}
    et = {"campeon": "Campeón", "ev10": "Candidato (E_V10)"}
    carp = {"campeon": SAML / "campeon_propio", "ev10": SAML / "ev10_propio"}
    malla = np.round(np.arange(0, 4.0001, 0.01), 2)
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, (base, b) in zip(axs, t["bases"].items()):
        for k, det in enumerate(("campeon", "ev10")):
            s_ = curva_froc(carp[det] / f"dice_por_masa_{base}.npz", "iou10", malla)
            fi_c = b["detector"][det]["froc_ic"]["iou10"]
            pts = [float(p) for p in PUNTOS]
            v = np.array([fi_c["sens"][p]["valor"] for p in PUNTOS])
            if np.abs(np.interp(pts, malla, s_) - v).max() > 1e-9:  # la curva dibujada es la de las cifras de la tabla
                raise RuntimeError(f"{base}/{det}: la curva del npz no coincide con la tabla en los puntos")
            ax.step(malla, s_, where="post", color=col[det], lw=1.6, label=et[det])
            lo = np.array([fi_c["sens"][p]["ic95"][0] for p in PUNTOS])
            hi = np.array([fi_c["sens"][p]["ic95"][1] for p in PUNTOS])
            x = np.array(pts) * (1 + (k - 0.5) * 0.04)
            ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="o", ms=4, color=col[det], capsize=2.5, lw=1)
        ax.axvspan(0, 1, color="#1f4e79", alpha=0.05)
        for xv in (0.75, 1.0):
            ax.axvline(xv, color="k", ls=":", lw=1)
        ax.text(0.75, 0.04, "0,75", ha="right", fontsize=8)
        ax.text(1.03, 0.04, "1", ha="left", fontsize=8)
        ax.set_xscale("symlog", linthresh=1.0, linscale=1.0)
        ax.set_xlim(0, 4)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1, 2, 4], ["0", "0,25", "0,5", "0,75", "1", "2", "4"], fontsize=8)
        ax.set_title(f"{base} ({b['n_masas']} masas, {b['n_pacientes']} pac.)", fontsize=9)
        ax.set_xlabel("FP por imagen")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("Sensibilidad (acierto: IoU de cajas ≥ 0,1)")
    axs[0].legend(fontsize=8, loc="center right")
    fig.suptitle("FROC en validación, campeón frente a candidato; puntos con IC 95 % por paciente; zona sombreada = ventana del AUC [0, 1]", fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)


# --- (3) H4 -----------------------------------------------------------------------------------------
E41, E48, E47 = EXP / "exp041_factores_digital", EXP / "exp048_ultra_digital", EXP / "exp047_cdd_cesm"
REP = 5000


def _boot_dif(a: np.ndarray, b: np.ndarray, rng) -> tuple[float, float, float]:
    """Diferencia de medias a - b con IC 95 % por bootstrap percentil remuestreando detectores de cada grupo por separado."""
    d = np.array([rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(REP)])
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def _ols(d, y: str) -> np.ndarray:
    """Coeficientes de [VinDr con aspecto digital, VinDr en estilo película] ajustando por arquitectura (EfficientNet Mammo-CLIP, ResNet-50)."""
    import pandas as pd

    X = pd.get_dummies(d.arch, drop_first=True).astype(float)
    X["dig"], X["film"] = ((d.vindr == 1) & (d.vindr_transf != "film")).astype(float), (d.vindr_transf == "film").astype(float)
    X.insert(0, "c", 1.0)
    return np.linalg.lstsq(X.values, d[y].values, rcond=None)[0][-2:]


def detectores_60() -> tuple[list[str], dict]:
    import pandas as pd

    t = pd.read_csv(E41 / "tabla.csv")
    d = t[~t.nombre.str.startswith("exp042")].reset_index(drop=True)  # los 60 de antes de la réplica
    n42 = t[t.nombre.str.startswith("exp042")]
    rng = np.random.default_rng(0)
    L = ["", "### 3a. Efecto de añadir VinDr al entrenamiento: 60 Faster R-CNN ya entrenados (sin entrenar nada nuevo)", "",
         f"Origen: `exp041_factores_digital/tabla.csv` ({len(t)} filas: {len(d)} anteriores a la réplica + {len(n42)} detectores `exp042_*`, que se tratan aparte). "
         "Sensibilidad a 1 FP/img (criterio de centro, umbral propio de cada base). IC 95 % por **bootstrap sobre detectores** (5.000 réplicas, cada grupo remuestreado por separado; "
         "no es variación entre pacientes: los detectores comparten datos y a veces semilla, `docs/historico/diseno_detector_digital.md`).", "",
         "| Grupo | n | Sens. 1 FP/img CBIS val (media ± DE) | TOMPEI val_ext (media ± DE) |", "|---|---|---|---|"]
    sin, dig = d[d.vindr == 0], d[(d.vindr == 1) & (d.vindr_transf != "film")]
    film, con = d[d.vindr_transf == "film"], d[d.vindr == 1]
    grupos = [("Sin VinDr", sin), ("Con VinDr, aspecto digital (sin transformar, ISS o FDA)", dig), ("Con VinDr transformado a estilo película", film), ("Con VinDr (los dos anteriores)", con)]
    for nombre, g in grupos:
        L.append(f"| {nombre} | {len(g)} | {f3(g.cbis_1.mean())} ± {f3(g.cbis_1.std())} | {f3(g.tompei_1.mean())} ± {f3(g.tompei_1.std())} |")
    L += ["", "| Contraste (sensibilidad a 1 FP/img) | CBIS val | TOMPEI val_ext |", "|---|---|---|"]
    res = {}
    for nombre, a in (("`vindr`=1 − `vindr`=0 (18 − 42)", con), ("VinDr aspecto digital − sin VinDr (15 − 42)", dig), ("VinDr estilo película − sin VinDr (3 − 42)", film)):
        c = {y: _boot_dif(a[y].values, sin[y].values, rng) for y in ("cbis_1", "tompei_1")}
        res[nombre] = c
        L.append(f"| {nombre} | {fi(c['cbis_1'][0], c['cbis_1'][1:])} | {fi(c['tompei_1'][0], c['tompei_1'][1:])} |")
    beta = {y: _ols(d, y) for y in ("cbis_1", "tompei_1")}
    boot = {y: np.array([_ols(d.sample(len(d), replace=True, random_state=int(rng.integers(1 << 31))), y) for _ in range(2000)]) for y in beta}
    for k, nombre in enumerate(("Modelo lineal ajustado por arquitectura: VinDr aspecto digital", "Ídem: VinDr estilo película")):
        c = {y: (float(beta[y][k]), *np.nanpercentile(boot[y][:, k], [2.5, 97.5])) for y in beta}
        res[nombre] = c
        L.append(f"| {nombre} (bootstrap de detectores, 2.000 réplicas) | {fi(c['cbis_1'][0], c['cbis_1'][1:])} | {fi(c['tompei_1'][0], c['tompei_1'][1:])} |")
    sx = n42.tompei_1
    L += ["", f"- Réplica con detectores nuevos (los {len(n42)} `exp042_*`, con VinDr, entrenados después de registrar la predicción): sensibilidad a 1 FP/img en TOMPEI val_ext "
          f"{f3(sx.mean())} ± {f3(sx.std())} (mín. {f3(sx.min())}; máx. {f3(sx.max())}), en CBIS val {f3(n42.cbis_1.mean())} (misma tabla).",
          "- Para comparar: el modelo lineal con más factores (Cutout, tasa de aprendizaje, EMA, etc.) de la ronda del 13/11 dio **+0,202 [+0,182; +0,224]** en TOMPEI y +0,017 [+0,005; +0,028] en CBIS; "
          "con VinDr en estilo película +0,088 [+0,000; +0,109] (cifras copiadas de `diario/2026-11-13.md`, línea 31, y `docs/historico/diseno_detector_digital.md`, sección Resultados; ese modelo no está en un archivo; el contraste simple (15 − 42) y el modelo ajustado por arquitectura de arriba son de este guion y dan +0,191 y +0,192, "
          "unas 0,01 menos que +0,202). Cinco pares emparejados exactos (misma arquitectura, tasa y EMA; solo cambia VinDr): TOMPEI +0,196, CBIS +0,012 (mismo diario).",
          "- Control \"VinDr con estilo película\": a igual número de lesiones digitales, convertirlas a aspecto de película reduce el efecto a menos de la mitad (el contraste de arriba con 3 detectores; IC muy ancho por n = 3). "
          "Lo que protege es el aspecto digital de las cajas, no tener más lesiones."]
    return L, res


def _fila_conj(base: str, nombre: str, j: dict, reglas=("cbis", "propio")) -> str:
    r = j["resultados"][base]
    c = [f"{f3(r[f'{nombre}|{x}']['dice_top'])} ({fi(r[f'{nombre}|{x}']['dif_top']['dif'], r[f'{nombre}|{x}']['dif_top']['ic95'])})" for x in reglas]
    return f"| {base} | {nombre} | " + " | ".join(c) + " |"


def conjuntos_h4() -> list[str]:
    fuentes = {"v10": json.loads((E41 / "conjuntos_v10.json").read_text()), "u": json.loads((E48 / "conjuntos.json").read_text()),
               "cesm_v": json.loads((E47 / "conjuntos.json").read_text()), "cesm_u": json.loads((E48 / "cesm" / "conjuntos.json").read_text())}
    L = ["", "### 3b. Conjuntos con VinDr frente al campeón y réplicas con otras familias de detectores", "",
         "Dice de cascada con la detección de mayor puntuación (emparejada por centro con la anotación) y diferencia pareada con el campeón (12 detectores heterogéneos, 2 de ellos con cajas de VinDr en el entrenamiento y el resto solo con película, + U-Net ConvNeXt-T), IC 95 % por paciente. "
         "Regla (a): umbral de 1 FP/img de CBIS val trasladado; regla (b): 1 FP/img en la validación de cada base. Mismo segmentador (el del campeón) en todas las filas: solo cambia el detector.", "",
         "Orígenes: `exp041_factores_digital/conjuntos_v10.json` (E_V10, E_V6n, E_V), `exp048_ultra_digital/conjuntos.json` (CBIS, TOMPEI) y `exp048_ultra_digital/cesm/conjuntos.json` (CDD-CESM) para "
         "H14, U4V, U4P; `exp047_cdd_cesm/conjuntos.json` (CDD-CESM de E_V10, E_V6n, E_V).", "",
         "| Base | Conjunto | Dice (a) (dif. con el campeón) | Dice (b) (dif. con el campeón) |", "|---|---|---|---|"]
    desc = {"E_V10": "E_V10: 10 Faster R-CNN con VinDr", "E_V6n": "E_V6n: réplica, 6 detectores nuevos con VinDr", "E_V": "E_V: 4 con VinDr (los del hallazgo original)",
            "U4V": "U4V: réplica, 4 Ultralytics (YOLO11-L/X, RT-DETR-X) con VinDr", "U4P": "U4P: 4 Ultralytics iguales sin VinDr", "H14": "H14: E_V10 + U4V (heterogéneo)"}
    plan = [("cbis_val", [("E_V10", "v10"), ("E_V6n", "v10"), ("E_V", "v10"), ("H14", "u"), ("U4V", "u"), ("U4P", "u")]),
            ("tompei_val_ext", [("E_V10", "v10"), ("E_V6n", "v10"), ("E_V", "v10"), ("H14", "u"), ("U4V", "u"), ("U4P", "u")]),
            ("cesm_val_ext", [("E_V10", "cesm_v"), ("E_V6n", "cesm_v"), ("E_V", "cesm_v"), ("H14", "cesm_u"), ("U4V", "cesm_u"), ("U4P", "cesm_u")])]
    for base, filas in plan:
        for nombre, fuente in filas:
            f = _fila_conj(base, nombre, fuentes[fuente]).replace(f"| {nombre} |", f"| {desc[nombre]} |", 1)
            L.append(f)
        camp = fuentes["v10"]["resultados"][base]["campeon|propio"] if base != "cesm_val_ext" else fuentes["cesm_v"]["resultados"][base]["campeon|propio"]
        campa = fuentes["v10"]["resultados"][base]["campeon|cbis"] if base != "cesm_val_ext" else fuentes["cesm_v"]["resultados"][base]["campeon|cbis"]
        L.append(f"| {base} | Campeón (referencia) | {f3(campa['dice_top'])} | {f3(camp['dice_top'])} |")
    # efecto de VinDr en las otras familias (sensibilidad por detector)
    u = json.loads((E48 / "tabla_ultra.json").read_text())
    L += ["", "Réplica en otras familias, por detector (`exp048_ultra_digital/tabla_ultra.json`; sensibilidad a 1 FP/img, criterio de centro, umbral propio de cada base):", "",
          "| Detector | CBIS val | TOMPEI val_ext | CDD-CESM val_ext |", "|---|---|---|---|"]
    for x in u:
        L.append(f"| {x['nombre']} | {f3(x['cbis_1'])} | {f3(x['tompei_1'])} | {f3(x['cesm_1'])} |")
    rng = np.random.default_rng(1)
    con, sin = [x for x in u if "_vd_" in x["nombre"]], [x for x in u if "_vd_" not in x["nombre"]]
    L += ["", "| Con VinDr (4) − sin VinDr (4), mismas arquitecturas | Diferencia de medias [IC 95 % bootstrap sobre los 4 detectores] |", "|---|---|"]
    for base, k in (("CBIS val", "cbis_1"), ("TOMPEI val_ext", "tompei_1"), ("CDD-CESM val_ext", "cesm_1")):
        c = _boot_dif(np.array([x[k] for x in con]), np.array([x[k] for x in sin]), rng)
        L.append(f"| {base} | {fi(c[0], c[1:])} |")
    r48 = {b: json.loads((E48 / ("cesm" if b == "cesm_val_ext" else ".") / "conjuntos.json").read_text())["resultados"][b] for b in ("tompei_val_ext", "cesm_val_ext")}
    L += ["", "Efecto de VinDr en el conjunto de 4 Ultralytics (U4V − U4P, regla b, Dice de cascada; diferencia de dos conjuntos, sin IC pareado aquí): " + "; ".join(
        f"{b} {fi_(r48[b]['U4V|propio']['dice_top'] - r48[b]['U4P|propio']['dice_top'])} (mayor puntuación), {fi_(r48[b]['U4V|propio']['dice'] - r48[b]['U4P|propio']['dice'])} (mejor detección)" for b in r48) + "."]
    L += ["", "Con n = 4 por brazo el IC es indicativo (los detectores no son independientes: hay pares con la misma arquitectura y semilla). El efecto de VinDr se repite en las tres familias (Faster R-CNN, YOLO11, RT-DETR); "
          "el conjunto heterogéneo H14 no mejora a E_V10 en CBIS val ni en TOMPEI (comparar las filas H14 y E_V10 de arriba)."]
    return L


def p4() -> tuple[list[str], dict]:
    txt = (E48 / "p4_resumen.txt").read_text()
    rx = re.compile(r"^(\w+)\s+umbral (cbis|propio)\s+k=\s*(\d+) \(n=\s*(\d+)\).*?dice_top ([\d.]+) ± ([\d.]+) \[([\d.]+); ([\d.]+)\]", re.M)
    d: dict = {}
    for base, regla, k, n, m, sd, lo, hi in rx.findall(txt):
        d.setdefault((regla, base), {})[int(k)] = (int(n), float(m), float(sd))
    nom = {"cbis_val": "CBIS val", "tompei_val_ext": "TOMPEI val_ext", "cesm_val_ext": "CDD-CESM val_ext"}
    L = ["", "### 3c. P4: ¿cuántos detectores hacen falta? (subconjuntos de los 10 de E_V10; Dice de cascada con la detección de mayor puntuación)", "",
         "Origen: `exp048_ultra_digital/p4_resumen.txt` (de `p4_subconjuntos.json` y `cesm/p4_subconjuntos.json`; sin entrenar nada). Media ± DE sobre los subconjuntos de cada tamaño "
         "(n = nº de subconjuntos evaluados; el tamaño 10 es el conjunto completo, un solo subconjunto en TOMPEI y CDD-CESM y dos en CBIS val: DE no informativa). Mismo segmentador del campeón."]
    brecha = {}
    for regla, titulo in (("propio", "Regla (b): 1 FP/img en la validación de cada base"), ("cbis", "Regla (a): umbral de 1 FP/img de CBIS val trasladado")):
        L += ["", f"{titulo}:", "", "| Detectores | " + " | ".join(nom.values()) + " |", "|---|---|---|---|"]
        for k in (1, 2, 4, 6, 10):
            L.append(f"| {k} | " + " | ".join(f"{f3(d[(regla, b)][k][1])} ± {f3(d[(regla, b)][k][2])} (n={d[(regla, b)][k][0]})" for b in nom) + " |")
        brecha[regla] = {b: d[(regla, b)][10][1] - d[(regla, b)][4][1] for b in nom}
    mb, ma = max(abs(v) for v in brecha["propio"].values()), max(abs(v) for v in brecha["cbis"].values())
    L += ["", f"**Con 4 detectores el Dice queda a ≤ {f3(round(mb + 5e-4, 3))} de los 10 con la regla (b) en las tres bases** (|10 − 4|: " +
          "; ".join(f"{nom[b]} {f3(abs(v))}" for b, v in brecha["propio"].items()) + "). " +
          f"Con la regla (a) la brecha máxima es {f3(ma)} ({', '.join(nom[b] for b, v in brecha['cbis'].items() if abs(v) == ma)}), es decir, mayor que 0,003; "
          f"la frase \"≤ 0,003\" vale solo para la regla (b). Un solo detector queda a {f3(d[('propio', 'tompei_val_ext')][4][1] - d[('propio', 'tompei_val_ext')][1][1])} por debajo de 4 en TOMPEI (regla b), "
          f"y de 4 a 10 el Dice casi no cambia."]
    return L, d


def h4() -> tuple[list[str], dict]:
    L = ["", "## 3. H4: cajas digitales (VinDr, sin máscaras) en el entrenamiento del detector", "",
         "Todo en validación. Cada subsección dice su origen. La base de partida es película (CBIS-DDSM, con máscaras); VinDr-Mammo aporta solo cajas de masa digitales."]
    a, res = detectores_60()
    b = conjuntos_h4()
    c, d = p4()
    return L + a + b + c, {"60": res, "p4": d}


# --- (5) resultados negativos ------------------------------------------------------------------------
# (id, idea, resultado con IC [validación, IC 95 % por paciente salvo que se diga], origen, ¿releído en el archivo al escribir el guion?, mecanismo / lectura)
NEG = [
    ("T1", "Motor evolutivo de la cascada, sin entrenar", "Dice de cascada, CBIS val (202 masas): `motor_exp026` − campeón −0,006 [−0,021; +0,009]; `motor_exp025` −0,011 [−0,036; +0,013]. El +0,003 [−0,001; +0,007] que el mapa (§3) atribuía a exp025-027 no es del motor: es el barrido de segmentación de exp027 (800 configuraciones, CV anidada, Dice de cascada de la configuración elegida − la por defecto): +0,0028 [−0,0014; +0,0070]", "`exp026_motorA2/dice_reservado.log`; `exp027_seg_barrido/resumen.json` (`diferencia_procedimiento_menos_defecto`, `ic95_diferencia_bootstrap_paciente`)", "sí (las tres cifras; exp025 solo vía `dice_reservado.log`)", "La cascada ya estaba cerca de su techo con los mismos datos: la reserva está en las masas no halladas (`mapa_tesis.md` §4), no en reajustar parámetros."),
    ("H1", "Fluctuación de escala al entrenar el segmentador (2 semillas)", "Frente al control, mayor puntuación: CBIS +0,003 [−0,002; +0,007]; TOMPEI +0,007 [+0,002; +0,012]. Con la métrica \"mejor detección\": CBIS −0,001 [−0,007; +0,004]; TOMPEI +0,001 [−0,004; +0,006]",
     "`exp034_seg_escala_hd/eval_2semillas.log`", "sí", "Mejora la robustez a la ventana (caja anotada con 3,6×: +0,057 [+0,049; +0,066] en TOMPEI, mismo log) pero no el Dice a la ventana operativa. Con la métrica de mayor puntuación el efecto en TOMPEI es pequeño y no se replicó con más semillas."),
    ("H2", "Cajas de VinDr como supervisión de proyección (PS) y como máscara (S) en el segmentador", "TOMPEI, mayor puntuación: PS − control −0,009 [−0,014; −0,003]; PS − campeón −0,004 [−0,011; +0,004]; S − campeón −0,011 [−0,019; −0,003]. CBIS: PS − campeón +0,001 [−0,005; +0,007]",
     "`exp036_caja_digital/eval.log`", "sí", "Lectura: una caja no enseña el contorno de la masa (el segmentador aprende el rectángulo). Cuando el contorno lo dibuja un maestro (SAM, A16) sí hay efecto, y la elipse inscrita como máscara empeora (sección 4)."),
    ("H3", "Atenuación del contraste de la masa en el entrenamiento (4 semillas)", "TOMPEI, mayor puntuación: `con` − campeón −0,002 [−0,006; +0,002]; `con` − control +0,005 [+0,001; +0,008]; CBIS `con` − control −0,005 [−0,008; −0,003]",
     "`exp038_contraste/eval_4semillas.log`", "sí", "Con 2 semillas parecía +0,009 frente al control; con 4 desaparece frente al campeón y cuesta en película."),
    ("A1", "Estilo de anotación: dilatar o erosionar la máscara (radio fijo elegido por validación cruzada)", "TOMPEI, caja anotada: 0,780 → 0,783, +0,003 [+0,001; +0,005]; con el radio ideal por masa (oráculo) solo 0,807", "`exp035_estilo_anotacion/estilo_anotacion.json` (`tompei_val_ext`: `dice_base` 0,7802, `dice_cv` 0,7834, `dif_cv` +0,0032, `ic95_dif_cv` [+0,0011; +0,0054], `dice_oraculo_por_masa_ideal` 0,8065); cuartiles de contraste de `exp031_diagnostico_digital/masas_oraculo.csv` (TOMPEI 0,715 → 0,830)", "sí", "La brecha película → digital no es una convención uniforme de contorno: está en masas de bajo contraste (Dice por cuartil de contraste 0,715 → 0,830)."),
    ("A5", "AdaBN: re-estimar las estadísticas de BatchNorm en digital, sin entrenar", "Sens. a 1 FP/img, TOMPEI: detectores de solo película +0,088 [+0,049; +0,130]; detectores con VinDr (E_V) +0,006 [−0,024; +0,029]",
     "`exp043_apuestas_dominio/tabla.log`", "sí", "No es un negativo para el diagnóstico: parte de la brecha del detector de película son estadísticas de activación, y las cajas digitales ya la absorben (no mejora a E_V)."),
    ("A6", "Curva tonal en S (película) o gamma aplicada a la imagen digital, sin entrenar", "Sens. a 1 FP/img, TOMPEI, curva (1,6; 0,35): solo película +0,053 [+0,015; +0,093]; con VinDr (E_V) −0,025 [−0,048; +0,006]; igualar histograma: E_V −0,056 [−0,096; −0,022]",
     "`exp043_apuestas_dominio/tabla.log`", "sí", "La curva tonal explica otra parte de la brecha del detector de solo película y no añade a uno entrenado con cajas digitales."),
    ("A7", "FDA: intercambio de amplitud de baja frecuencia", "Sens. a 1 FP/img, TOMPEI, E_V: β = 0,005 −0,103 [−0,148; −0,064]; β = 0,02 −0,259 [−0,311; −0,208]; solo película β = 0,005 −0,025 [−0,075; +0,023]",
     "`exp043_apuestas_dominio/tabla.log`", "sí", "Lectura: cambia la anatomía visible además del estilo; solo empeora. No se midió un mecanismo."),
    ("A8", "Umbral por imagen (regla relativa a la puntuación máxima), sin entrenar", "Regla `rel_0.25`, mayor puntuación, a 1 FP/img propio: TOMPEI +0,007 [−0,002; +0,016]; CBIS val +0,012 [−0,003; +0,030]. Con el umbral trasladado de CBIS sube los FP de TOMPEI a 2,46/img",
     "`exp044_umbral_imagen/dice.log`", "sí", "Dice de cascada ≈ sensibilidad × Dice de halladas: aceptar más o menos candidatos por imagen no recupera las masas no halladas."),
    ("A9", "Segmentador como detector de las masas no halladas (ventanas deslizantes)", "Sens. a 1 FP/img del segmentador solo: CBIS 0,104; TOMPEI 0,156. Re-puntuar con logit(p) + 0,25·logit(seg): TOMPEI −0,031 [−0,053; −0,003] (campeón), −0,019 [−0,041; 0,000] (E_V)",
     "`exp045_seg_detector/analizar.log`", "sí", "El segmentador responde (> 0,5) en 55 de las 57 masas que el campeón pierde en TOMPEI, pero también en casi cualquier tejido denso centrado: no discrimina."),
    ("A10a", "Trasplante de masas de película a tejido digital (4 semillas)", "TOMPEI, cascada (mayor puntuación): aditivo (`traa`) − base +0,002 [−0,004; +0,007]; pegado ingenuo (`trai`) − base −0,026 [−0,031; −0,021]. Caja anotada 3×, aditivo −0,004 [−0,014; +0,005] y CDD-CESM cascada +0,011 [+0,003; +0,019] (mapa §3)",
     "`exp046_trasplante/eval_4semillas.log`; `mapa_tesis.md` §3", "sí (cascada)", "El pegado ingenuo deja una costura que el segmentador aprende; el armonizado no aporta frente a la base."),
    ("A10b", "Negativos digitales de VinDr con objetivo vacío (A10 parte 2)", "TOMPEI, cascada (mayor puntuación): −0,500 [−0,531; −0,469] (sin trasplante); con trasplante −0,017 [−0,031; −0,004]; caja anotada 3× con trasplante −0,086 [−0,110; −0,062]",
     "`exp046_trasplante/eval_negativos.log`", "sí", "Atajo de dominio: \"digital = sin masa\" (el segmentador separa los dominios sin esfuerzo y cualquier señal ligada al dominio se vuelve atajo; `mapa_tesis.md` §6)."),
    ("A11", "Recortar la máscara a la caja detectada (margen 0,3 elegido en CBIS val)", "Mayor puntuación, frente al flujo actual: CBIS +0,002 [0,000; +0,003]; TOMPEI −0,000 [−0,007; +0,006]; CDD-CESM +0,004 [+0,000; +0,008]. Con la caja **anotada** (cota superior) +0,026 / +0,031 / +0,029 (mapa §3)",
     "`exp049_recorte_caja/cascada.log`; `mapa_tesis.md` §3", "sí (cascada)", "La extensión exacta de la masa vale ~0,03 de Dice, pero solo con la caja exacta; la caja del detector no lo es."),
    ("H-3", "Ventana de segmentación (2,2-3,3× la caja detectada), sin entrenar", "Recalculado de las series por masa (`cascada_top_<ventana>x__c_sam` − `cascada_top__c_sam`, IC 95 % por paciente, 2.000 réplicas): TOMPEI, la mejor es 2,75× con +0,002 [−0,001; +0,005] (3,3× −0,003 [−0,006; +0,001]; 2,5× −0,001 [−0,007; +0,005]); CBIS: 2,75× −0,002 [−0,005; 0,000] y 3,3× −0,001 [−0,005; +0,003], gana 3× (la actual). El diario del 14/11 daba el extremo superior de TOMPEI como +0,006 (misma media)", "`exp054_pseudo_sam/eval4_ev10/dice_por_masa_{tompei_val_ext,cbis_val}.npz`; `diario/2026-11-14.md` línea 282", "sí (recalculado; diferencia de +0,001 en un extremo)", "El segmentador nuevo es más robusto a la ventana que el del campeón (−0,009 frente a −0,042 en CBIS a 2,5×; mapa §9): no hay ventana mejor que explotar."),
    ("H-8", "Reordenar candidatos por tamaño de caja, sobre E_V10", "Sens. a 1 FP/img (reordenado − sin reordenar): CBIS 0,000 [−0,010; +0,015]; TOMPEI −0,006 [−0,020; +0,009]; CDD-CESM 0,000 [0,000; 0,000]",
     "`exp053_tamano_ev10/tamano_conjunto.json`", "sí", "El +0,032 que daba al campeón era un síntoma de la calibración en digital del detector de solo película; E_V10 ya no lo tiene."),
    ("H14", "Conjunto heterogéneo E_V10 + 4 Ultralytics con VinDr", "CBIS val, mayor puntuación, frente al campeón: −0,009 [−0,021; −0,000]; TOMPEI (regla b) +0,088 [+0,063; +0,116], no supera a E_V10 (+0,091)",
     "`exp048_ultra_digital/conjuntos.json`", "sí", "Los miembros Ultralytics tienen peor sensibilidad en CBIS (0,71-0,80 a 1 FP/img, `tabla_ultra.json`) y no suman a diez Faster R-CNN."),
    ("A16-M", "MedSAM como maestro de las pseudo-máscaras (en lugar de SAM 2.1 o SAM ViT-L)", "__MEDSAM__",
     "`exp054_pseudo_sam/eval6b_ev10/`; sección 4 de este documento", "sí (en vivo)", "Con MedSAM no se observa ganancia; SAM ViT-L (+0,009, 6 semillas) y SAM 2.1 (+0,013, 6 semillas) dan una ganancia pequeña. No se afirma una relación suave entre calidad del maestro y del alumno (cuatro puntos)."),
    ("X1", "Normalizar la intensidad en inferencia (gamma, igualar histograma, desenfoque)", "Es caja anotada (diagnóstico del segmentador, 3×), no cascada, y no es siempre ≤ 0. Diferencia con la base, CBIS / TOMPEI: gamma 1,5 −0,001 [−0,004; +0,002] / +0,001 [−0,001; +0,003]; gamma 0,5 −0,005 [−0,009; −0,001] / −0,004 [−0,007; −0,001]; igualar histograma a CBIS −0,015 [−0,026; −0,006] / −0,023 [−0,029; −0,016]; desenfoque σ = 2 +0,000 [−0,001; +0,001] / −0,013 [−0,016; −0,010]. Ninguna normalización tiene el IC por encima de 0", "`exp031_diagnostico_digital/diagnostico.json` (`variantes`)", "sí (el mapa decía \"≤ 0 de Dice de cascada\": corregido)", "La brecha no es de intensidad global sino de masas de bajo contraste."),
    ("X2", "Re-ventaneo con la máscara (campeón y modelo robusto)", "Dice de cascada (mejor detección), una iteración con α = 1: campeón CBIS −0,006 [−0,009; −0,004], TOMPEI −0,005 [−0,007; −0,003]; modelo robusto (exp037) CBIS −0,006 [−0,009; −0,003], TOMPEI −0,007 [−0,011; −0,004]. Con α = 0,5 la mitad (−0,003); más iteraciones empeoran (4 iteraciones del campeón: −0,023 CBIS, −0,020 TOMPEI)", "`exp032_reventana/reventana.json` y `exp037_reventana_esc/reventana.json`", "sí", "Cambiar la ventana de entrada tras una primera máscara no mejora al segmentador."),
    ("X3", "Promedio de 5 segmentadores", "Cascada (mejor detección), 5 segmentadores (campeón + 2 `basehd` + 2 `eschd`, según las filas del log) − campeón: CBIS +0,003 [+0,000; +0,006]; TOMPEI +0,002 [−0,001; +0,005]. Con la detección de mayor puntuación sube a CBIS +0,004 [+0,001; +0,006] y TOMPEI +0,004 [+0,002; +0,007]", "`exp034_seg_escala_hd/eval_conjuntos.log` (`todos_menos_campeon`)", "sí", "El error no es de varianza entre modelos: el segmentador está cerca de su techo con estos datos."),
    ("X4", "Fusión de máscaras duplicadas", "Fusión de duplicados − mayor puntuación (Dice de cascada, IoU de agrupación 0,3): CBIS +0,000 [−0,002; +0,003]; TOMPEI +0,002 [−0,004; +0,008] (con 0,1 y 0,5: +0,000 a +0,001). Mejor detección − fusión en TOMPEI: 0,044", "`exp039_fusion_mascaras/log.txt`", "sí", "Los duplicados cuestan 0,046 entre \"mejor detección\" y \"mayor puntuación\" en TOMPEI, pero fusionarlos no lo recupera."),
]


def negativos(datos: list[tuple]) -> list[str]:
    med = next(r for n, r in datos if n.startswith("Maestro MedSAM"))
    medsam = (f"TOMPEI, cascada (mayor puntuación), `medsam` − `ev4` (4 semillas): {fi(med['dif'], med['ic95_pacientes'])} con solo pacientes; "
              f"[{med['ic95_analitico'][0]:+.3f}; {med['ic95_analitico'][1]:+.3f}] incluyendo semillas".replace(".", ","))
    L = ["", "## 5. Lo que se probó y no funcionó", "",
         f"{len(NEG)} filas, una por experimento. Todo en validación; el IC es por paciente salvo que se indique. La columna \"releído\" dice si la cifra se comprobó contra el archivo al escribir este guion (las demás se copian del documento citado; "
         "si el archivo existe, verificarlas es una línea de código). \"Mecanismo\" es lectura, no prueba, salvo donde cita una cifra.", "",
         "| ID | Idea | Resultado | Origen | ¿Releído? | Mecanismo / lectura |", "|---|---|---|---|---|---|"]
    for i, idea, r, o, v, m in NEG:
        L.append(f"| {i} | {idea} | {r.replace('__MEDSAM__', medsam)} | {o} | {v} | {m} |")
    return L


# --- (6) por tamano de masa -----------------------------------------------------------------------
TAM = ["pequeñas", "medianas", "grandes"]


def _ic_por_paciente(series: list[np.ndarray], grupos: np.ndarray, mascara: np.ndarray, n: int = REP, semilla: int = 0) -> list[tuple[float, float, float]]:
    """Media de cada serie en `mascara` con IC 95 % (percentil) remuestreando pacientes; devuelve [(media, lo, hi)] en el mismo orden. Réplicas compartidas, así que las diferencias son pareadas."""
    _, inv = np.unique(grupos.astype(str), return_inverse=True)
    k = inv.max() + 1
    cuenta = np.bincount(inv[mascara], minlength=k).astype(np.float64)
    idx = np.random.default_rng(semilla).integers(0, k, size=(n, k))
    den = cuenta[idx].sum(1)
    out = []
    for x in series:
        suma = np.bincount(inv[mascara], np.asarray(x, np.float64)[mascara], k)
        r = suma[idx].sum(1) / den
        out.append((float(np.asarray(x, np.float64)[mascara].mean()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))))
    return out


def tamanos_masa() -> dict:
    """Lado de cada masa anotada (raíz del área de la caja / escala = píxeles originales) alineado con los `.npz` por masa; verifica el alineamiento."""
    from pseudomass.evaluacion import auditoria as A

    res = {}
    for base, cargar, carpeta in (("CBIS val", A.cargar_cbis, "cbis_val"), ("TOMPEI val_ext", A.cargar_tompei, "tompei_val_ext")):
        cv, _, gts, pac = cargar("cpu")
        esc = np.asarray(cv.datos["escala"], np.float64)
        lado = np.array([np.sqrt((b[2] - b[0]) * (b[3] - b[1])) / esc[i] for i, g in enumerate(gts) for b in g])
        pacientes = np.array([str(pac[i]) for i, g in enumerate(gts) for _ in g])
        nombres = {"campeon": (SAMD / "campeon_propio", "cascada_top__campeon"),
                   "c_sam": (SAMD / "ev10_propio", "cascada_top__c_sam"),
                   "c_saml": (SAML / "ev10_propio", "cascada_top__c_saml")}
        z = {k: np.load(c / f"dice_por_masa_{carpeta}.npz") for k, (c, _) in nombres.items()}
        # alineamiento: mismo nº de masas y mismo paciente en cada posición, en las tres corridas
        for k, v in z.items():
            if len(v["hallada"]) != len(lado):
                raise RuntimeError(f"{base}: {k} tiene {len(v['hallada'])} masas y las cajas anotadas {len(lado)}")
            if not np.array_equal(v["grupos_cascada"].astype(str), pacientes):
                raise RuntimeError(f"{base}: los pacientes de {k} no coinciden con los de las cajas anotadas")
        if not np.array_equal(z["campeon"]["hallada"], np.load(SAML / "campeon_propio" / f"dice_por_masa_{carpeta}.npz")["hallada"]):
            raise RuntimeError(f"{base}: el campeón de las dos carpetas difiere")
        # comprobación independiente de la geometría (TOMPEI trae el área anotada en el índice): correlación lado vs raíz(mass_area_px)
        verificacion = {"n_masas": int(len(lado)), "n_pacientes": int(len(set(pacientes))), "pacientes_iguales_en_cada_posicion": True}
        val = cv.datos["val"]
        if "mass_area_px" in val.columns:
            area = np.array([a for a, g in zip(val.mass_area_px, gts) for _ in g], np.float64)
            ok = np.isfinite(area) & (area > 0)
            verificacion["corr_lado_vs_raiz_mass_area_px"] = float(np.corrcoef(lado[ok], np.sqrt(area[ok]))[0, 1]) if ok.sum() > 3 else None
            verificacion["n_con_area"] = int(ok.sum())
        corte = np.quantile(lado, [1 / 3, 2 / 3])
        terc = np.digitize(lado, corte)
        series = {k: np.asarray(z[k][col], np.float64) for k, (_, col) in nombres.items()}
        hallada = {"campeon": z["campeon"]["hallada"].astype(bool), "c_sam": z["c_sam"]["hallada"].astype(bool), "c_saml": z["c_saml"]["hallada"].astype(bool)}
        # "intermedio" = E_V10 + segmentador del campeón: las detecciones de `ev10_propio` con la columna `cascada_top__campeon` (la misma serie por masa que usa prueba_unica)
        zi = np.load(nombres["c_sam"][0] / f"dice_por_masa_{carpeta}.npz")
        zil = np.load(nombres["c_saml"][0] / f"dice_por_masa_{carpeta}.npz")
        if not (np.array_equal(zi["hallada"], zil["hallada"]) and np.array_equal(zi["cascada_top__campeon"], zil["cascada_top__campeon"])):
            raise RuntimeError(f"{base}: el intermedio (E_V10 + segmentador del campeón) difiere entre las dos carpetas de ev10_propio")
        series["intermedio"] = np.asarray(zi["cascada_top__campeon"], np.float64)
        filas = []
        for t in range(3):
            m = terc == t
            r = _ic_por_paciente([series["campeon"], series["c_sam"], series["c_saml"], series["c_sam"] - series["campeon"], series["c_saml"] - series["campeon"],
                                  series["intermedio"], series["intermedio"] - series["campeon"], series["c_saml"] - series["intermedio"]], pacientes, m)
            # tasa de masa hallada (hay una detección que acierta) y Dice solo de las halladas; el campeón y E_V10 tienen detecciones distintas, por eso máscaras distintas
            hc, he = hallada["campeon"], hallada["c_saml"]
            tasa = _ic_por_paciente([hc.astype(np.float64), he.astype(np.float64), he.astype(np.float64) - hc.astype(np.float64)], pacientes, m)
            dh_c = _ic_por_paciente([series["campeon"]], pacientes, m & hc)[0]
            dh_e = _ic_por_paciente([series["intermedio"], series["c_saml"]], pacientes, m & he)
            filas.append({"tercil": TAM[t], "n_masas": int(m.sum()), "n_pacientes": int(len(set(pacientes[m]))), "lado_min": float(lado[m].min()), "lado_max": float(lado[m].max()),
                          "lado_mediana": float(np.median(lado[m])), "dice": dict(zip(("campeon", "c_sam", "c_saml"), r[:3])), "dif": {"c_sam": r[3], "c_saml": r[4]},
                          "sens": {k: float(v[m].mean()) for k, v in hallada.items()},
                          "intermedio": r[5], "detector": r[6], "segmentador": r[7],
                          "tasa": {"campeon": tasa[0], "ev10": tasa[1], "dif": tasa[2]}, "n_halladas": {"campeon": int((m & hc).sum()), "ev10": int((m & he).sum())},
                          "dice_halladas": {"campeon": dh_c, "intermedio": dh_e[0], "c_saml": dh_e[1]}})
        res[base] = {"cortes_px": [float(c) for c in corte], "filas": filas, "verificacion": verificacion}
    return res


def tamano_md(res: dict) -> list[str]:
    L = ["", "## 6. Dice por tamaño de masa (terciles del lado de la caja anotada)", "",
         "Dice de cascada con la detección de mayor puntuación (masa no hallada = 0), regla (b): 1 FP/img en la validación de cada base. Lado = raíz del área de la caja anotada dividida por la escala de la imagen "
         "(píxeles originales); los terciles se calculan en cada base. Campeón = `campeon_propio`; candidato `c_sam` y `c_saml` = `ev10_propio` (E_V10 + segmentador de 4 semillas con maestro SAM 2.1-L o SAM ViT-L). "
         "IC 95 % remuestreando pacientes (5.000 réplicas, las mismas para las tres series: las diferencias son pareadas). \"Sens.\" = fracción de masas con una detección al umbral de la regla.", "",
         "Origen: `exp057_prueba_unica_sam/val/{campeon,ev10}_propio/dice_por_masa_<base>.npz` y `exp057_prueba_unica_saml/val/ev10_propio/...` (series por masa; idénticas columna a columna a las de `exp055_*`, que se usaron hasta el 15/11), cajas de `auditoria.cargar_cbis` y `cargar_tompei`. "
         "Alineamiento: el nº de masas de las cajas anotadas coincide con el de los `.npz` y el paciente de cada masa (`grupos_cascada`) coincide posición por posición en las tres corridas; el campeón de las dos carpetas es idéntico (`hallada`). "
         "Todo se comprueba en cada ejecución (si falla, el guion se detiene). Densidad mamaria: no analizada en esta versión.", ""]
    for base, r in res.items():
        v = r["verificacion"]
        L += [f"**{base}** ({v['n_masas']} masas, {v['n_pacientes']} pacientes; cortes del lado: {r['cortes_px'][0]:.0f} y {r['cortes_px'][1]:.0f} px"
              + (f"; correlación del lado con la raíz del área anotada del índice: {fi_(v['corr_lado_vs_raiz_mass_area_px'])[1:]}, n = {v['n_con_area']}" if v.get("corr_lado_vs_raiz_mass_area_px") is not None else "") + ")", "",
              "| Tercil (lado, px) | Masas / pacientes | Campeón | `c_sam` | `c_saml` | `c_sam` − campeón | `c_saml` − campeón | Sens. campeón / `c_sam` / `c_saml` |", "|---|---|---|---|---|---|---|---|"]
        ic = lambda t: f"{f3(t[0])} [{f3(t[1])}; {f3(t[2])}]"  # noqa: E731
        for f in r["filas"]:
            L.append(f"| {f['tercil']} ({f['lado_min']:.0f}-{f['lado_max']:.0f}) | {f['n_masas']} / {f['n_pacientes']} | {ic(f['dice']['campeon'])} | {ic(f['dice']['c_sam'])} | {ic(f['dice']['c_saml'])} | "
                     f"{fi(f['dif']['c_sam'][0], f['dif']['c_sam'][1:])} | {fi(f['dif']['c_saml'][0], f['dif']['c_saml'][1:])} | {f3(f['sens']['campeon'])} / {f3(f['sens']['c_sam'])} / {f3(f['sens']['c_saml'])} |")
        L.append("")
    L += ["### 6b. Descomposición por tercil: detector frente a segmentador", "",
          "La misma descomposición que `prueba_unica` hace a nivel global, por tercil de tamaño, con la regla (b) y el candidato oficial `c_saml`: (i) detector = (E_V10 + segmentador del campeón) − campeón; "
          "(ii) segmentador = `c_saml` − (E_V10 + segmentador del campeón); (i) + (ii) = `c_saml` − campeón. \"E_V10 + seg. campeón\" sale de la columna `cascada_top__campeon` de `exp057_prueba_unica_sam/val/ev10_propio/dice_por_masa_<base>.npz` "
          "(serie por masa, mismas masas y mismos pacientes; igual en la carpeta `_saml`, se comprueba). IC 95 % por paciente con las mismas 5.000 réplicas.", ""]
    ic = lambda t: f"{f3(t[0])} [{f3(t[1])}; {f3(t[2])}]"  # noqa: E731
    for base, r in res.items():
        L += [f"**{base}**", "", "| Tercil | Campeón | E_V10 + seg. campeón | `c_saml` | (i) detector | (ii) segmentador | total (i) + (ii) |", "|---|---|---|---|---|---|---|"]
        for f in r["filas"]:
            L.append(f"| {f['tercil']} | {ic(f['dice']['campeon'])} | {ic(f['intermedio'])} | {ic(f['dice']['c_saml'])} | {fi(f['detector'][0], f['detector'][1:])} | "
                     f"{fi(f['segmentador'][0], f['segmentador'][1:])} | {fi(f['dif']['c_saml'][0], f['dif']['c_saml'][1:])} |")
        L += ["", "Tasa de masa hallada (una detección por encima del umbral acierta la masa; la detección de mayor puntuación entre las que aciertan es la que se segmenta) y Dice solo de las halladas. "
              "E_V10 tiene las mismas halladas con cualquiera de los dos segmentadores. Dice de cascada = tasa × Dice de halladas.", "",
              "| Tercil | Halladas campeón / E_V10 | Tasa campeón | Tasa E_V10 | E_V10 − campeón | Dice halladas campeón | Dice halladas E_V10 + seg. campeón | Dice halladas `c_saml` |", "|---|---|---|---|---|---|---|---|"]
        for f in r["filas"]:
            L.append(f"| {f['tercil']} | {f['n_halladas']['campeon']} / {f['n_halladas']['ev10']} de {f['n_masas']} | {ic(f['tasa']['campeon'])} | {ic(f['tasa']['ev10'])} | {fi(f['tasa']['dif'][0], f['tasa']['dif'][1:])} | "
                     f"{ic(f['dice_halladas']['campeon'])} | {ic(f['dice_halladas']['intermedio'])} | {ic(f['dice_halladas']['c_saml'])} |")
        L.append("")
    return L


def figura_tamano(res: dict, ruta: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"campeon": "#7a7a7a", "c_sam": "#1f4e79", "c_saml": "#d17a00"}
    et = {"campeon": "Campeón", "c_sam": "Candidato c_sam", "c_saml": "Candidato c_saml"}
    fig, axs = plt.subplots(1, len(res), figsize=(11, 4.2), sharey=True)
    for ax, (base, r) in zip(axs, res.items()):
        for j, k in enumerate(("campeon", "c_sam", "c_saml")):
            x = np.arange(3) + (j - 1) * 0.22
            m = np.array([f["dice"][k][0] for f in r["filas"]])
            lo = np.array([f["dice"][k][1] for f in r["filas"]])
            hi = np.array([f["dice"][k][2] for f in r["filas"]])
            ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt="o", color=col[k], capsize=3, label=et[k])
        ax.set_xticks(range(3), [f"{f['tercil']}\n({f['lado_min']:.0f}-{f['lado_max']:.0f} px; n={f['n_masas']})" for f in r["filas"]], fontsize=8)
        ax.set_title(base, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axs[0].set_ylabel("Dice de cascada (mayor puntuación; no hallada = 0)")
    axs[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Dice por tercil de tamaño de masa, regla (b), IC 95 % por paciente (validación)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)


def figura_h4(res: dict, ruta: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    t = pd.read_csv(E41 / "tabla.csv")
    t = t[~t.nombre.str.startswith("exp042")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    grupos = [("sin VinDr", t[t.vindr == 0]), ("VinDr, estilo película", t[t.vindr_transf == "film"]), ("VinDr, aspecto digital", t[(t.vindr == 1) & (t.vindr_transf != "film")])]
    rng = np.random.default_rng(0)
    for i, (n, g) in enumerate(grupos):
        a.plot(i + rng.uniform(-0.12, 0.12, len(g)), g.tompei_1, "o", alpha=0.6, color=["#7a7a7a", "#d17a00", "#1f4e79"][i])
        a.plot([i - 0.25, i + 0.25], [g.tompei_1.mean()] * 2, "k-", lw=2)
    a.set_xticks(range(3), [f"{n}\n(n={len(g)})" for n, g in grupos], fontsize=8)
    a.set_ylabel("Sensibilidad a 1 FP/img, TOMPEI val_ext")
    a.set_title("60 detectores: el efecto es del aspecto digital de las cajas", fontsize=9)
    a.grid(axis="y", alpha=0.3)
    ks = [1, 2, 4, 6, 10]
    for base, c, nom in (("cbis_val", "#7a7a7a", "CBIS val"), ("tompei_val_ext", "#1f4e79", "TOMPEI val_ext"), ("cesm_val_ext", "#d17a00", "CDD-CESM val_ext")):
        m = np.array([res["p4"][("propio", base)][k][1] for k in ks])
        sd = np.array([res["p4"][("propio", base)][k][2] for k in ks])
        b.errorbar(range(len(ks)), m, yerr=sd, fmt="o-", color=c, capsize=3, label=nom)
    b.set_xticks(range(len(ks)), [str(k) for k in ks])
    b.set_xlabel("Detectores en el conjunto (subconjuntos de E_V10)")
    b.set_ylabel("Dice de cascada (mayor puntuación), regla (b)")
    b.set_title("P4: con 4 detectores se alcanza el de 10 (media ± DE)", fontsize=9)
    b.legend(fontsize=8)
    b.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)


def figura(datos: list[tuple], ruta: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 0.5 * len(datos) + 1.5))
    for y, (nombre, r) in enumerate(reversed(datos)):
        ax.plot(r["ic95_analitico"], [y, y], color="#b0b0b0", lw=6, solid_capstyle="butt", label="IC 95 % con semillas" if y == 0 else None)
        ax.plot(r["ic95_pacientes"], [y, y], color="#1f4e79", lw=2.5, label="IC 95 % solo pacientes" if y == 0 else None)
        ax.plot(r["dif"], y, "o", color="#1f4e79")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(datos)), [n for n, _ in reversed(datos)], fontsize=8)
    ax.set_xlabel("Diferencia de Dice de cascada en TOMPEI val_ext (detección de mayor puntuación)")
    ax.set_title("Efectos de entrenamiento del segmentador: el IC cambia al incluir las semillas", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)


# --- (7) INbreast, validacion externa (D4) -----------------------------------------------------------
INB = EXP / "exp059_inbreast" / "val"  # la clave `cesm_val_ext` de estas salidas ES INbreast `val_ext` (ver scripts/sistema/inbreast_evaluar_seg.py)
MARCA_INB = "[INbreast: permiso en trámite]"


def inbreast() -> list[str]:
    t = json.loads((INB / "tabla.json").read_text())
    b = t["bases"]["cesm_val_ext"]
    S, d, D = b["sistemas"], b["diferencias"], b["detector"]
    dif = lambda k: fi(d[k]["dif"], d[k]["ic95"])  # noqa: E731
    L = ["", f"## 7. INbreast (validación externa) {MARCA_INB}", "",
         f"Origen: `exp059_inbreast/val/tabla.json` y `tabla.md` (git {t['git_head'][:8]}; en esas salidas la clave `cesm_val_ext` es INbreast `val_ext`). Solo `val_ext` "
         f"({b['n_masas']} masas, {b['n_pacientes']} pacientes con masa; {D['campeon']['punto_operativo']['n_imagenes']} imágenes); la parte `test_ext` sigue bloqueada. Sin datos de INbreast en el entrenamiento ni en la elección del candidato. "
         "Campeón = 12 detectores + U-Net ConvNeXt-T; candidato = E_V10 + `c_saml`. Regla (b): umbral de 1 FP/img de la validación de la base; IC 95 % por paciente (5.000 réplicas en Dice, 2.000 en FROC). "
         f"Con 15 pacientes los IC son anchos. {MARCA_INB}", "",
         "**Segmentación en cascada (masa no hallada = 0).**", "",
         "| Sistema | Dice, mayor puntuación (regla b) | Dice, mejor detección | Dice de halladas | Sens. al umbral | IoU de halladas [IC 95 %] | HD95 de halladas, px [IC 95 %] |", "|---|---|---|---|---|---|---|"]
    for etq, k in (("Campeón", "campeon"), ("Intermedio (E_V10 + segmentador del campeón)", "intermedio"), ("Candidato `c_saml`", "candidato")):
        f = S[f"{k}|propio"]
        L.append(f"| {etq} | {f3(f['dice_top'])} | {f3(f['dice_mejor'])} | {f3(f['dice_halladas'])} | {f3(f['sens_umbral'])} | {ic3(f['iou_halladas']['media'], *f['iou_halladas']['ic95'])} | {ic1(f['hd95_halladas'])} |")
    sa = b["semillas_sam_propio"]
    L += ["", "| Contraste (Dice de mayor puntuación, regla b) | Diferencia [IC 95 % por paciente] |", "|---|---|",
          f"| Candidato − campeón | {dif('igual regla (propio): candidato - campeon')} |",
          f"| (i) detector: intermedio − campeón | {dif('(i) detector (propio): intermedio - campeon')} |",
          f"| (ii) segmentador: candidato − intermedio | {dif('(ii) segmentador (propio): candidato - intermedio')} |", "",
          f"Semillas sueltas de `saml` (E_V10, regla b): media {f3(sa['media'])}, de {f3(sa['min'])} a {f3(sa['max'])}. Los IC de esta sección no incluyen la varianza entre semillas (solo la de pacientes). {MARCA_INB}", "",
          "**Detección (FROC).** Sensibilidad a 0,75 y 1 FP/img con acierto IoU de cajas ≥ 0,1 y AUC de la FROC en [0, 1] FP/img.", "",
          "| Detector | TPR a 0,75 FP/img (IoU ≥ 0,1) | TPR a 1 FP/img (IoU ≥ 0,1) | AUC FROC [0, 1] (IoU ≥ 0,1) | TPR a 1 FP/img (IoU ≥ 0,5) | FP/img de la regla (a) |", "|---|---|---|---|---|---|"]
    for det in ("campeon", "ev10"):
        c10, c50 = D[det]["froc_ic"]["iou10"], D[det]["froc_ic"]["iou50"]
        L.append(f"| {NOM_DET[det].split(' (')[0]} | {ic3(c10['sens']['0.75']['valor'], *c10['sens']['0.75']['ic95'])} | {ic3(c10['sens']['1.0']['valor'], *c10['sens']['1.0']['ic95'])} | "
                 f"{ic3(c10['auc01']['valor'], *c10['auc01']['ic95'])} | {ic3(c50['sens']['1.0']['valor'], *c50['sens']['1.0']['ic95'])} | {f3(D[det]['fp_img_regla_cbis'])} |")
    return L + ["", f"Comparación con la literatura y qué es comparable: `docs/comparacion_literatura.md`. {MARCA_INB}", ""]

# --- (8) R2: Dice de cascada segun el criterio de acierto y Tabla 2 completa ----------------------------
R2D = EXP / "exp063_r2_dice_iou"  # `r2.json` (src/pseudomass/descartados/autonomo/r2_dice_iou.py, lanzado por archivo/scripts/r2_dice_iou.sh) y `tabla2.json` (archivo/scripts/r2_tabla2.py); los guiones, en la etiqueta v2.0-final
BASES_R2 = (("cbis", "CBIS val"), ("tompei", "TOMPEI val_ext"), ("cesm", "CDD-CESM val_ext"), ("inbreast", f"INbreast val_ext {MARCA_INB}"))
CRIT_R2 = (("centro", "Centro (vigente)"), ("estricto_0.1", "IoU ≥ 0,1 (estricto)"), ("estricto_0.5", "IoU ≥ 0,5 (estricto)"))
COTA_R2 = (("entre_0.1", "IoU ≥ 0,1 (cota: elige con la anotación)"), ("entre_0.5", "IoU ≥ 0,5 (cota: elige con la anotación)"))
COL_T2 = ("Centro 0,25 FP/img", "Centro 1 FP/img", "Centro 4 FP/img", "IoU ≥ 0,5 a 1 FP/img", "IoU ≥ 0,5 a 4 FP/img", "TPR 0,75 FP/img (IoU ≥ 0,1)", "AUC FROC [0, 1] (IoU ≥ 0,1)")


def _r2_fila(r: dict, base: str, nombre: str, combo: str, crit: str, etq: str, con_hallazgo: bool = True) -> str:
    c = r[base][combo][crit]
    cam, can, d = c["campeon"], c["candidato"], c["dif"]
    cel = lambda m: ic3(m["media_masa"], *m["ic95_masa"])  # noqa: E731
    hall = ""
    if con_hallazgo:
        k = {"centro": "hallazgo_centro", "estricto_0.1": "hallazgo_0.1", "estricto_0.5": "hallazgo_0.5"}[crit]
        h = r[base][combo][k]
        hall = f" | {f3(h['campeon'])} / {f3(h['candidato'])}"
    else:
        hall = " | —"
    return (f"| {nombre} | {etq} | {cel(cam)} | {cel(can)} | {fi(d['media_masa'], d['ic95_masa'])} | {fi(d['media_pac'], d['ic95_pac'])}{hall} |")


def r2() -> list[str]:
    r = json.loads((R2D / "r2.json").read_text())
    t2 = json.loads((R2D / "tabla2.json").read_text())
    cab = ["| Base | Criterio de acierto | Campeón [IC 95 %] | Candidato [IC 95 %] | Dif. por masa [IC 95 %] | Dif. por paciente [IC 95 %] | Masas con acierto, campeón / candidato |",
           "|---|---|---|---|---|---|---|"]
    L = ["", "## 8. Dice de cascada según el criterio de acierto (R2)", "",
         "Origen: `exp063_r2_dice_iou/r2.json` y `tabla2.json` (`src/pseudomass/descartados/autonomo/r2_dice_iou.py`; los guiones `archivo/scripts/r2_dice_iou.sh` y `archivo/scripts/r2_tabla2.py`, en la etiqueta `v2.0-final`; análisis en `docs/historico/r2_dice_iou_tabla2.md`). "
         "Solo validación (CBIS `val`, `val_ext` de las externas); descriptivo, no elige nada. Se mantiene la detección de mayor puntuación entre las que aciertan por centro (la que se segmenta) y la masa cuenta 0 si su IoU de caja "
         "con la anotada es menor que t (0,1 o 0,5); la fila «Centro» es el criterio vigente y reproduce `exp057` con diferencia 0. Las falsas alarmas no se penalizan. IC 95 % por bootstrap de pacientes † "
         "(10.000 réplicas, semilla 0); la diferencia candidato − campeón es pareada por masa y por paciente (media de las medias por paciente). Campeón con su segmentador y candidato = E_V10 + `c_saml`. "
         f"La última columna es la fracción de masas cuya detección de mayor puntuación de centro cumple el criterio. Las filas de INbreast llevan la marca {MARCA_INB}.", "",
         "### 8.1 Regla (b) en ambos sistemas (umbral de 1 FP/img de la validación de cada base)", ""] + cab
    for b, nom in BASES_R2:
        for crit, etq in CRIT_R2:
            L.append(_r2_fila(r, b, nom, "igual_b", crit, etq))
    L += ["", "### 8.2 Cota: elegir con la anotación entre las detecciones de IoU ≥ t (regla (b))", "",
          "Solo cota superior del estricto: la detección se elige mirando la anotación, igual que el criterio de centro elige entre las que aciertan.", ""] + cab
    for b, nom in BASES_R2:
        for crit, etq in COTA_R2:
            L.append(_r2_fila(r, b, nom, "igual_b", crit, etq, con_hallazgo=False))
    L += ["", "### 8.3 TOMPEI `val_ext` con las otras combinaciones de regla", "",
          "Registrada: campeón con la regla (a) (umbral de CBIS val trasladado; 1,38 FP/img) y candidato con la (b). Después, regla (a) en ambos.", "",
          "| Combinación | " + cab[0].split("| ", 2)[2], cab[1]]
    for combo, nomc in (("registrada", "Registrada (campeón (a), candidato (b))"), ("igual_a", "Regla (a) en ambos")):
        for crit, etq in CRIT_R2:
            L.append(_r2_fila(r, "tompei", nomc, combo, crit, etq))
    ok = all(v for *_, v in t2["comprobacion_vs_capitulo"])
    L += ["", "### 8.4 Tabla 2 con IC 95 % por paciente † en todas las celdas", "",
          f"Origen: `exp057_prueba_unica_saml/val/tabla.json`, `bases.<base>.detector.<sistema>.froc_ic` (2.000 réplicas); se comprobó que los valores puntuales de las 6 filas × 8 columnas coinciden con la Tabla 2 del capítulo "
          f"({'todas coinciden' if ok else 'HAY DIFERENCIAS'}). Sensibilidad por criterio de centro a 0,25 / 1 / 4 FP/img; con IoU ≥ 0,5 a 1 / 4 FP/img; TPR a 0,75 FP/img con IoU ≥ 0,1 (convención de Garrucho) y AUC de la FROC en [0, 1] con IoU ≥ 0,1. "
          "El mAP50-95 es una media sobre umbrales de IoU y no tiene IC en `tabla.json`: va sin IC. **† IC 95 % por paciente** (bootstrap que remuestrea pacientes con todas sus imágenes y masas; no incluye la varianza entre entrenamientos).", "",
          "| Base | Detector | " + " | ".join(c + " †" for c in COL_T2) + " | mAP50-95 |", "|---|---|" + "---|" * (len(COL_T2) + 1)]
    for b, nom in BASES_R2[:3]:
        base_json = {"cbis": "cbis_val", "tompei": "tompei_val_ext", "cesm": "cesm_val_ext"}[b]
        for det, nd in (("campeon", "campeón"), ("ev10", "E_V10")):
            c = t2["celdas"][f"{base_json}|{det}"]
            L.append(f"| {nom} | {nd} | " + " | ".join(ic3(c[k]["valor"], *c[k]["ic95"]) for k in COL_T2) + f" | {f3(c['mAP50_95'])} |")
    return L + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figuras", type=Path)
    a = ap.parse_args()
    t = json.loads((SAMD / "tabla.json").read_text())
    L = ["# Resultados para la tesis (generado por `scripts/documento/tablas_tesis.py`; no editar a mano)", "",
         "Todo en **validación** (CBIS `val`, TOMPEI-CMMD y CDD-CESM `val_ext`). Ninguna cifra de prueba. Campeón = 12 detectores + U-Net ConvNeXt-T; "
         "intermedio = E_V10 + segmentador del campeón; candidato = E_V10 + `c_sam` (SAM 2.1-L) y, desde el 15/11, el candidato oficial `c_saml` (SAM ViT-L, sección 2b).", ""] + sistema(t)
    Lc, datos = contrastes()
    sec3, h4res = h4()
    L += sistema_saml() + metricas_estandar() + sec3 + Lc + negativos(datos)
    tam = tamanos_masa()
    L += tamano_md(tam)
    L += inbreast()
    L += r2()
    (Path(__file__).resolve().parents[2] / "docs" / "resultados_tesis.md").write_text("\n".join(L) + "\n")
    if a.figuras:
        a.figuras.mkdir(parents=True, exist_ok=True)
        figura(datos, a.figuras / "ic_con_semillas.png")
        figura_tamano(tam, a.figuras / "dice_por_tamano.png")
        figura_h4(h4res, a.figuras / "h4_efecto_vindr_y_p4.png")
        figura_froc(a.figuras / "froc_validacion.png")
    print("\n".join(Lc))


if __name__ == "__main__":
    main()
