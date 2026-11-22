"""Entregable 3, segunda tanda de figuras (ingles, SOLO validacion; sistema propuesto = E_4 + `c_saml`, exp064_e4_saml).

  crossdataset.png  protocolo de validacion cruzada entre bases: miniaturas reales de las 5 bases con su papel (entrenamiento / validacion)
                    y, abajo, Dice de extremo a extremo de la linea base y del propuesto en cada base con IC 95 % por paciente.
  workflow.png      flujo por fases: Fase 1 deteccion (EfficientNet-B5 Mammo-CLIP + FPN + RPN + cabeza RoI, x4, Platt, WBF, umbral a
                    1 FP/img con la FROC), Fase 2 segmentacion (2a pseudo-etiquetado con SAM ViT-L sobre cajas de VinDr; 2b U-Net).
  baselines.png     casos base: (a) sensibilidad a 1 FP/img de todos los detectores entrenados (66 Faster R-CNN + 8 YOLO11/RT-DETR) en CBIS
                    val y TOMPEI val_ext, por familia y uso de VinDr; (b) Dice condicionado a la deteccion y (c) HD95, en las masas que
                    hallan los dos sistemas.
  differences.png   casos donde difieren: 3 masas de TOMPEI que solo halla el propuesto (al azar, semilla 0) y, en CBIS, TOMPEI y CDD-CESM,
                    la masa hallada por los dos con la diferencia de Dice mas cercana a la mediana de la base.

Fuentes: exp064_e4_saml (npz por masa, tabla.json, dice_condicionado.json), exp041_factores_digital/tabla.csv,
exp048_ultra_digital/tabla_ultra.json, exp054_pseudo_sam/saml/extra_sam.npz. Nunca lee filas `test` ni `test_ext`.

    PYTHONPATH=src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src .venv/bin/python scripts/e3_figuras2.py --out <carpeta> [--gpu N]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import e3_figuras as F3  # noqa: E402

EXP = F3.EXP
E4 = F3.E4
MIEMBROS = F3.MIEMBROS
GRIS, NARANJA, AZUL, VERDE = "#7a7a7a", "#d17a00", "#1f4e79", "#2e7d32"
DICE_JSON = "dice_condicionado.json"  # dice_condicionado_test.json para las figuras de la prueba
BASES4 = {"CBIS-DDSM": (E4 / "val", "cbis_val"), "TOMPEI-CMMD": (E4 / "val", "tompei_val_ext"),
          "CDD-CESM": (E4 / "val", "cesm_val_ext"), "INbreast": (E4 / "inbreast" / "val", "cesm_val_ext")}


# ------------------------------------------------------------------------------------------------ utilidades
def boot_media(v, g, n=5000, semilla=0):
    rng = np.random.default_rng(semilla)
    pac = np.unique(g)
    idx = {p: np.flatnonzero(g == p) for p in pac}
    m = [v[np.concatenate([idx[p] for p in rng.choice(pac, len(pac))])].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def series_e2e():
    """Dice de extremo a extremo por masa de cada sistema y base, con IC por paciente."""
    out = {}
    for nombre, (carpeta, clave) in BASES4.items():
        b = np.load(carpeta / "campeon_propio" / f"dice_por_masa_{clave}.npz")
        p = np.load(carpeta / "ev10_propio" / f"dice_por_masa_{clave}.npz")
        g = np.asarray(b["grupos_cascada"]).astype(str)
        vb, vp = b["cascada_top__campeon"].astype(float), p["cascada_top__c_saml"].astype(float)
        out[nombre] = {"base": (vb.mean(), *boot_media(vb, g)), "prop": (vp.mean(), *boot_media(vp, g))}
    return out


def caja(ax, x, y, w, h, color, alfa=0.07, lw=1.4, ls="-", radio=0.10):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={radio}", fc=color, ec="none", alpha=alfa))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={radio}", fc="none", ec=color, lw=lw, ls=ls))


def bloque(ax, x, y, w, h, texto, color, fs=8.3, fc="white", peso="normal"):
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=color, lw=1.1))
    ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center", fontsize=fs, weight=peso)


def flecha(ax, x0, y0, x1, y1, color="k", ls="-", lw=1.4):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, ls=ls))


def mostrar(fig, W, H, x, y, w, h, img, rec=None, cmap="gray"):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    a.imshow(img, cmap=cmap, interpolation="bilinear")
    if rec is not None:
        a.set_xlim(rec[0], rec[1])
        a.set_ylim(rec[3], rec[2])
    a.set_xticks([])
    a.set_yticks([])
    return a


# ------------------------------------------------------------------------------------------------ (1) validacion cruzada
def figura_cross(miniaturas: dict, ruta: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    W, H = 16.0, 9.0
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    # entrenamiento
    caja(ax, 0.2, 4.15, 5.3, 4.65, VERDE)
    ax.text(2.85, 8.5, "Training databases", ha="center", fontsize=12.5, weight="bold", color=VERDE)
    info = {"CBIS-DDSM": "USA, digitised film\n1,116 masses (train)\nboxes + expert contours",
            "VinDr-Mammo": "Vietnam, full-field digital\n2,394 images, 989 mass boxes\nboxes only (no contours)",
            "TOMPEI-CMMD": "China, full-field digital\nMLO view, 2 hospitals\n320 val. / 745 test masses",
            "CDD-CESM": "Egypt, low-energy CESM\nGE and Hologic units\n42 val. / 176 test masses",
            "INbreast": "Portugal, full-field digital\nSiemens unit\n32 val. / 83 test masses"}
    for k, (nombre, x) in enumerate((("CBIS-DDSM", 0.45), ("VinDr-Mammo", 3.0))):
        im, cj = miniaturas[nombre]
        a = mostrar(fig, W, H, x, 5.5, 2.2, 2.75, im)
        a.add_patch(Rectangle((cj[0], cj[1]), cj[2] - cj[0], cj[3] - cj[1], fc="none", ec="#ffd000" if k else "#00ff00", lw=1.4))
        ax.text(x + 1.1, 5.35, f"{nombre}\n" + info[nombre], ha="center", va="top", fontsize=8.6)
    # modelo
    bloque(ax, 6.25, 5.85, 2.3, 1.6, "Proposed framework\n(Phase 1 detection +\nPhase 2 segmentation)\n\ntrained once, then frozen", AZUL, fs=9)
    flecha(ax, 5.55, 6.65, 6.2, 6.65, VERDE, lw=2)
    # validacion
    caja(ax, 9.25, 4.15, 6.55, 4.65, AZUL)
    ax.text(12.5, 8.5, "Cross-dataset validation (never used for training)", ha="center", fontsize=12.5, weight="bold", color=AZUL)
    for nombre, x in (("TOMPEI-CMMD", 9.45), ("CDD-CESM", 11.6), ("INbreast", 13.75)):
        im, cj = miniaturas[nombre]
        a = mostrar(fig, W, H, x, 5.5, 1.85, 2.75, im)
        a.add_patch(Rectangle((cj[0], cj[1]), cj[2] - cj[0], cj[3] - cj[1], fc="none", ec="#00ff00", lw=1.4))
        ax.text(x + 0.92, 5.35, f"{nombre}\n" + info[nombre], ha="center", va="top", fontsize=8.6)
    flecha(ax, 8.6, 6.65, 9.2, 6.65, AZUL, lw=2)
    ax.text(7.4, 5.55, "same-domain check:\nCBIS-DDSM validation and test\n(202 / 378 masses, film)", ha="center", va="top", fontsize=8.4, color=GRIS)
    # panel inferior: Dice e2e
    s = series_e2e()
    b_ = fig.add_axes([0.08, 0.07, 0.86, 0.33])
    xs = np.arange(4)
    for d, (clave, col, et) in enumerate((("base", GRIS, "Baseline: film-only cascade"), ("prop", NARANJA, "Proposed framework"))):
        v = np.array([s[n][clave] for n in BASES4])
        b_.errorbar(xs + (d - 0.5) * 0.18, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", ms=8, color=col, capsize=4, lw=1.6, label=et)
        for x, y in zip(xs + (d - 0.5) * 0.18, v[:, 0]):
            b_.text(x + (0.06 if d else -0.06), y, f"{y:.3f}", ha="left" if d else "right", va="center", fontsize=9, color=col)
    b_.axvspan(-0.5, 0.5, color=VERDE, alpha=0.06)
    b_.axvspan(0.5, 3.5, color=AZUL, alpha=0.05)
    b_.text(0, 0.462, "training domain (film)", ha="center", fontsize=9, color=VERDE)
    b_.text(2.5, 0.462, "unseen digital databases", ha="center", fontsize=9, color=AZUL)
    b_.set_xticks(xs, list(BASES4), fontsize=10)
    b_.set_xlim(-0.5, 3.5)
    b_.set_ylim(0.45, 0.9)
    b_.set_ylabel("End-to-end Dice\n(missed mass = 0)", fontsize=10)
    b_.grid(axis="y", alpha=0.3)
    b_.legend(loc="upper left", fontsize=9.5, frameon=False)
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ (2) flujo por fases
def figura_flujo(it: dict, cands, umbral: float, vindr, P, froc_xy, ruta: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    W, H = 17.0, 11.4
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    img = P._vista(it["imagen"])
    s = it["candidato"]
    x0, x1, y0, y1 = it["rec"]
    azul_m = "#1565c0"

    # ===== FASE 1
    caja(ax, 0.15, 5.95, 16.7, 5.3, AZUL)
    ax.text(0.4, 10.95, "PHASE 1 - DETECTION", fontsize=13, weight="bold", color=AZUL, va="center")
    ax.text(16.6, 10.95, "metrics: FROC sensitivity at 0.75 and 1 FP/img, FROC area, mAP50, mAP50-95", fontsize=9.5, color=azul_m,
            style="italic", ha="right", va="center")
    # 1 entrada
    ax.text(1.25, 10.45, "1  Input", ha="center", fontsize=11, weight="bold")
    mostrar(fig, W, H, 0.35, 7.2, 1.8, 3.0, img)
    ax.text(1.25, 7.05, "full mammogram\nlong side 1,536 px\nintensity in [0, 1]", ha="center", va="top", fontsize=8.3)
    flecha(ax, 2.25, 8.7, 2.6, 8.7)
    # 1.1 detector Faster R-CNN
    caja(ax, 2.65, 6.3, 6.75, 4.35, AZUL, alfa=0.0, lw=1.1, ls="--", radio=0.05)
    ax.text(6.02, 10.38, "1.1  Faster R-CNN detector (one of four)", ha="center", fontsize=10.5, weight="bold", color=AZUL)
    # backbone: etapas decrecientes
    alturas = [2.6, 2.1, 1.65, 1.25, 0.9]
    for k, h in enumerate(alturas):
        ax.add_patch(Rectangle((2.85 + k * 0.38, 8.6 - h / 2), 0.3, h, fc="#dbe7f3", ec=AZUL, lw=0.9))
    ax.text(3.75, 9.95, "EfficientNet-B5 backbone", ha="center", fontsize=8.8, weight="bold")
    ax.text(3.75, 7.15, "weights: image encoder of Mammo-CLIP\n(pretrained on mammograms + reports)", ha="center",
            va="top", fontsize=7.8)
    flecha(ax, 4.75, 8.6, 5.0, 8.6, AZUL)
    for k, h in enumerate((1.7, 1.35, 1.0, 0.7)):
        ax.add_patch(Rectangle((5.05 + k * 0.27, 8.6 - h / 2), 0.2, h, fc="#fbe3c4", ec=NARANJA, lw=0.9))
    ax.text(5.5, 9.65, "FPN", ha="center", fontsize=8.8, weight="bold")
    ax.text(5.5, 7.6, "multi-scale\nfeature maps", ha="center", va="top", fontsize=7.8)
    flecha(ax, 6.2, 8.6, 6.45, 8.6, AZUL)
    bloque(ax, 6.5, 8.95, 1.25, 0.8, "RPN\nanchors ->\nproposals", AZUL, fs=7.8)
    bloque(ax, 6.5, 7.6, 1.25, 1.05, "RoI Align\n7x7 -> box head\nmass score +\nbox refinement", AZUL, fs=7.6)
    flecha(ax, 7.12, 8.95, 7.12, 8.67, AZUL)
    ax.text(8.6, 9.35, "x 4 detectors\nseeds, learning rate\nand Cutout differ", ha="center", fontsize=8.2, weight="bold", color=AZUL)
    ax.text(8.6, 8.1, "trained on\nCBIS-DDSM (film)\n+ VinDr-Mammo\n(digital boxes), 1:1", ha="center", va="center", fontsize=7.8, color=VERDE)
    ax.text(6.02, 6.42, "each detector also sees the horizontally flipped image (test-time augmentation)", ha="center", fontsize=7.8,
            color=GRIS)
    flecha(ax, 9.45, 8.6, 9.75, 8.6)
    # 1.2 calibracion y fusion
    ax.text(10.85, 10.38, "1.2  Calibration and fusion", ha="center", fontsize=10.5, weight="bold", color=AZUL)
    bloque(ax, 9.8, 8.95, 2.1, 1.05, "Platt calibration\n$p = \\sigma(a\\,s + b)$ per detector\n(fitted on CBIS-DDSM val.)", AZUL, fs=7.8)
    bloque(ax, 9.8, 7.35, 2.1, 1.1, "Weighted boxes fusion\noverlapping boxes ->\none box at their\nscore-weighted mean", AZUL, fs=7.8)
    flecha(ax, 10.85, 8.95, 10.85, 8.5, AZUL)
    flecha(ax, 11.95, 7.9, 12.25, 7.9)
    # 1.3 umbral con la FROC
    ax.text(13.6, 10.38, "1.3  Threshold at 1 FP/image", ha="center", fontsize=10.5, weight="bold", color=AZUL)
    f_ = fig.add_axes([12.55 / W, 7.55 / H, 2.15 / W, 2.45 / H])
    xs, ys = froc_xy
    f_.step(xs, ys, where="post", color=NARANJA, lw=1.5)
    f_.axvline(1.0, color="k", ls=":", lw=1)
    j = int(np.argmin(np.abs(xs - 1.0)))
    f_.plot([1.0], [ys[j]], "o", color="#c62828", ms=6)
    f_.set_xlim(0, 2)
    f_.set_ylim(0, 1)
    f_.set_xticks([0, 1, 2])
    f_.set_yticks([0, 0.5, 1])
    f_.tick_params(labelsize=7)
    f_.set_xlabel("FP / image", fontsize=7.5)
    f_.set_ylabel("sensitivity", fontsize=7.5)
    f_.set_title("validation FROC", fontsize=8)
    ax.text(13.62, 7.0, f"score threshold = value that gives\n1 false positive per image on the\nvalidation set of each database\n(here {umbral:.2f})",
            ha="center", va="top", fontsize=7.8)
    flecha(ax, 14.75, 8.7, 15.0, 8.7)
    # deteccion sobre la imagen
    a = mostrar(fig, W, H, 15.05, 7.25, 1.7, 2.95, img)
    for bx, sc in cands:
        a.add_patch(Rectangle((bx[0], bx[1]), bx[2] - bx[0], bx[3] - bx[1], fc="none", ec="#bdbdbd", lw=0.8, ls="--"))
    a.add_patch(Rectangle((s["caja"][0], s["caja"][1]), s["caja"][2] - s["caja"][0], s["caja"][3] - s["caja"][1], fc="none", ec="#ff1010", lw=1.6))
    ax.text(15.9, 7.1, f"kept box (red), score {s['score']:.2f}\ndiscarded below\nthreshold (grey)", ha="center", va="top", fontsize=7.8)

    # ===== FASE 2
    caja(ax, 0.15, 0.15, 16.7, 5.55, NARANJA)
    ax.text(0.4, 5.4, "PHASE 2 - SEGMENTATION", fontsize=13, weight="bold", color=NARANJA, va="center")
    ax.text(16.6, 5.4, "metrics: Dice conditioned on detection, HD95   |   whole system: end-to-end Dice (missed mass = 0)", fontsize=9.5,
            color=azul_m, style="italic", ha="right", va="center")
    # 2a pseudo-etiquetado con SAM
    caja(ax, 0.35, 0.35, 7.7, 4.7, VERDE, alfa=0.05, lw=1.1, ls="--", radio=0.05)
    ax.text(4.2, 4.78, "2a  Pseudo-labelling with SAM (training only)", ha="center", fontsize=10.5, weight="bold", color=VERDE)
    vim, vcaja, vmask, vrec = vindr
    a = mostrar(fig, W, H, 0.5, 1.75, 1.7, 2.6, vim, vrec)
    a.add_patch(Rectangle((vcaja[1], vcaja[0]), vcaja[3] - vcaja[1], vcaja[2] - vcaja[0], fc="none", ec="#ffd000", lw=1.6))
    ax.text(1.35, 1.6, "VinDr-Mammo image\nannotated box\n(radiologist)", ha="center", va="top", fontsize=7.8)
    flecha(ax, 2.25, 3.05, 2.55, 3.05, VERDE)
    ax.add_patch(Rectangle((2.6, 1.55), 2.45, 2.95, fc="white", ec=VERDE, lw=1.1))
    ax.text(3.82, 4.25, "SAM ViT-L", ha="center", fontsize=9, weight="bold")
    bloque(ax, 2.75, 3.35, 1.0, 0.6, "image\nencoder", VERDE, fs=7.4)
    bloque(ax, 3.9, 3.35, 1.0, 0.6, "prompt\nencoder", VERDE, fs=7.4)
    ax.text(4.4, 3.08, "(box = prompt)", ha="center", fontsize=6.8, color=GRIS)
    bloque(ax, 3.1, 1.95, 1.45, 0.65, "mask decoder", VERDE, fs=7.6)
    flecha(ax, 3.25, 3.35, 3.55, 2.62, VERDE)
    flecha(ax, 4.4, 2.95, 4.1, 2.62, VERDE)
    ax.text(3.82, 1.72, "1,024 px crop, 3x box", ha="center", fontsize=7, color=GRIS)
    flecha(ax, 5.1, 3.05, 5.35, 3.05, VERDE)
    bloque(ax, 5.4, 2.15, 1.25, 1.8, "post-processing\n\n- clip to the box\n- largest region\n- fill holes\n- drop if < 35%\n  of the box", VERDE, fs=7.3)
    flecha(ax, 6.7, 3.05, 6.9, 3.05, VERDE)
    a = mostrar(fig, W, H, 6.95, 1.75, 1.0, 2.6, vim, vrec)
    a.contour(vmask.astype(float), levels=[0.5], colors=["#00e5ff"], linewidths=1.5)
    ax.text(7.45, 1.6, "pseudo-mask\n945 of 989\nkept", ha="center", va="top", fontsize=7.8)
    ax.text(4.2, 0.55, "+ 1,116 expert contours of CBIS-DDSM (film)  ->  training set of the U-Net", ha="center", fontsize=8.4, color=VERDE,
            weight="bold")
    # 2b inferencia
    caja(ax, 8.3, 0.35, 8.35, 4.7, NARANJA, alfa=0.0, lw=1.1, ls="--", radio=0.05)
    ax.text(12.45, 4.78, "2b  Segmentation of each detected mass", ha="center", fontsize=10.5, weight="bold", color=NARANJA)
    a = mostrar(fig, W, H, 8.5, 1.75, 1.75, 2.6, img, (x0, x1, y0, y1))
    a.add_patch(Rectangle((s["caja"][0], s["caja"][1]), s["caja"][2] - s["caja"][0], s["caja"][3] - s["caja"][1], fc="none", ec="#ff1010", lw=1.4))
    ax.text(9.37, 1.6, "window = 3 x box side of each\nbox kept in Phase 1 (red),\nresized to 512 x 512 px", ha="center", va="top", fontsize=7.8)
    flecha(ax, 10.3, 3.05, 10.55, 3.05, NARANJA)
    # U-Net en forma de U
    for k, h in enumerate((1.9, 1.5, 1.1, 0.75)):
        ax.add_patch(Rectangle((10.65 + k * 0.33, 3.9 - k * 0.45 - h / 2 + 0.3), 0.26, h * 0.55, fc="#dbe7f3", ec=AZUL, lw=0.8))
        ax.add_patch(Rectangle((13.05 - k * 0.33, 3.9 - k * 0.45 - h / 2 + 0.3), 0.26, h * 0.55, fc="#fbe3c4", ec=NARANJA, lw=0.8))
        if k < 3:
            ax.annotate("", xy=(13.05 - k * 0.33, 3.95 - k * 0.45), xytext=(10.95 + k * 0.33, 3.95 - k * 0.45),
                        arrowprops=dict(arrowstyle="->", color=GRIS, lw=0.7, ls="--"))
    ax.text(11.2, 1.45, "encoder: EfficientNet-B5\nweights of one detector,\nstages 1-4 frozen", ha="center", va="top", fontsize=7.4, color=AZUL)
    ax.text(12.95, 1.45, "decoder with\nskip connections", ha="center", va="top", fontsize=7.4, color=NARANJA)
    ax.text(12.1, 4.45, "U-Net  (x 4 seeds, probabilities averaged, + flip)", ha="center", fontsize=8.4, weight="bold")
    flecha(ax, 13.45, 3.05, 13.7, 3.05, NARANJA)
    bloque(ax, 13.75, 2.45, 1.05, 1.2, "threshold 0.5\n+ central\nregion", NARANJA, fs=7.5)
    flecha(ax, 14.85, 3.05, 15.05, 3.05, NARANJA)
    a = mostrar(fig, W, H, 15.1, 1.75, 1.45, 2.6, img, (x0, x1, y0, y1))
    a.contourf(s["x"], s["y"], s["mascara"].astype(float), levels=[0.5, 1.5], colors=["#ffd000"], alpha=0.35)
    a.contour(s["x"], s["y"], s["mascara"].astype(float), levels=[0.5], colors=["#ffd000"], linewidths=1.4)
    if s["gt_mask"].any():
        a.contour(s["x"], s["y"], s["gt_mask"].astype(float), levels=[0.5], colors=["#00ff00"], linewidths=1.0, linestyles="--")
    ax.text(15.82, 1.6, f"3  Output: box,\nscore and contour\n(Dice {s['dice_guardado']:.2f} vs expert,\ngreen dashed)", ha="center",
            va="top", fontsize=7.8, weight="bold")
    # union entre fases
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ (3) casos base
def figura_baselines(ruta: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    d = pd.read_csv(EXP / "exp041_factores_digital" / "tabla.csv")
    u = json.load(open(EXP / "exp048_ultra_digital" / "tabla_ultra.json"))
    filas = []
    for _, r in d.iterrows():
        fam = {"r50": "Faster R-CNN\nResNet-50", "effb5_in": "Faster R-CNN\nEffNet-B5\nImageNet", "effb5_mc": "Faster R-CNN\nEffNet-B5\nMammo-CLIP"}[r.arch]
        filas.append((fam, bool(r.vindr), r.cbis_1, r.tompei_1, r.nombre in MIEMBROS))
    for r in u:
        fam = "RT-DETR-X" if "rtdetr" in r["nombre"] else "YOLOv11-L/X"
        filas.append((fam, "_vd_" in r["nombre"], r["cbis_1"], r["tompei_1"], False))
    fams = ["YOLOv11-L/X", "RT-DETR-X", "Faster R-CNN\nResNet-50", "Faster R-CNN\nEffNet-B5\nImageNet", "Faster R-CNN\nEffNet-B5\nMammo-CLIP"]
    c = json.load(open(E4 / DICE_JSON))
    fig = plt.figure(figsize=(15, 8.2))
    rng = np.random.default_rng(0)
    for k, (col, titulo) in enumerate(((2, "(a) CBIS-DDSM validation (film)"), (3, "(b) TOMPEI-CMMD validation (unseen digital)"))):
        a = fig.add_axes([0.06 + k * 0.48, 0.47, 0.42, 0.46])
        for i, fam in enumerate(fams):
            for f in filas:
                if f[0] != fam:
                    continue
                x = i + (0.17 if f[1] else -0.17) + rng.uniform(-0.07, 0.07)
                a.scatter(x, f[col], s=70 if f[4] else 26, marker="*" if f[4] else "o", color=NARANJA if f[1] else GRIS,
                          edgecolor="k" if f[4] else "none", lw=0.6, zorder=3 if f[4] else 2)
        a.set_xticks(range(len(fams)), fams, fontsize=8.3)
        a.set_ylim(0.3 if k else 0.68, 0.95)
        a.grid(axis="y", alpha=0.3)
        a.set_title(titulo, fontsize=10.5)
        a.set_ylabel("Sensitivity at 1 FP/img")
    h = [plt.Line2D([], [], marker="o", ls="", color=GRIS, label="trained on CBIS-DDSM only"),
         plt.Line2D([], [], marker="o", ls="", color=NARANJA, label="trained with VinDr-Mammo"),
         plt.Line2D([], [], marker="*", ls="", ms=11, color=NARANJA, mec="k", label="the four selected detectors")]
    fig.legend(handles=h, loc="upper center", ncol=3, fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, 0.995))
    # (c) y (d): Fase 2 como ente propio. Los dos segmentadores reciben las MISMAS cajas: (c) las de la Fase 1 propuesta, en las masas
    # que halla (Dice condicionado a la deteccion); (d) la caja anotada (no depende del detector).
    nombres = list(c)
    xs = np.arange(len(nombres))
    for k, (bloque, titulo, nlab) in enumerate((
            ("fase2_mismas_cajas", "(c) Phase 2 alone: Dice conditioned on detection, same Phase-1 boxes", True),
            ("caja_anotada", "(d) Phase 2 alone: Dice with the annotated box", False))):
        a = fig.add_axes([0.06 + k * 0.48, 0.07, 0.42, 0.3])
        vb = [c[n][bloque]["base"] for n in nombres]
        vp = [c[n][bloque]["prop"] for n in nombres]
        a.bar(xs - 0.18, vb, 0.34, color=GRIS, label="Baseline segmenter (film only)")
        a.bar(xs + 0.18, vp, 0.34, color=NARANJA, label="Proposed segmenter (+ SAM pseudo-masks)")
        for x, y0, y1, n in zip(xs, vb, vp, nombres):
            lo, hi = c[n][bloque]["ic_dif"]
            a.text(x, max(y0, y1) + 0.012, f"{y1 - y0:+.3f}", ha="center", va="bottom", fontsize=8.6)
            a.text(x, max(y0, y1) + 0.052, f"[{lo:+.3f}, {hi:+.3f}]", ha="center", va="bottom", fontsize=7.2, color=GRIS)
        a.set_xticks(xs, [f"{n}\n({c[n][bloque]['n']} masses)" for n in nombres], fontsize=8.5)
        a.set_ylim(0.5, 1.0)
        a.set_ylabel("Dice", fontsize=9.5)
        a.set_title(titulo, fontsize=10)
        a.grid(axis="y", alpha=0.3)
        if k == 0:
            a.legend(fontsize=8.2, loc="upper left", frameon=False)
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ (4) diferencias
def elegir_diferencias(bases) -> list[tuple[str, str, int]]:
    """[(base, tipo, k)]: 3 masas de TOMPEI que solo halla el propuesto (semilla 0) y la mediana de las halladas por ambos en 3 bases."""
    out = []
    for base, clave, carpeta in (("cbis", "cbis_val", E4 / "val"), ("tompei", "tompei_val_ext", E4 / "val"), ("cesm", "cesm_val_ext", E4 / "val")):
        b = np.load(carpeta / "campeon_propio" / f"dice_por_masa_{clave}.npz")
        p = np.load(carpeta / "ev10_propio" / f"dice_por_masa_{clave}.npz")
        hb, hp = b["hallada"].astype(bool), p["hallada"].astype(bool)
        n_img = np.array([len(x) for x in bases[base]["gts"]])
        img_de_masa = np.repeat(np.arange(len(n_img)), n_img)
        unica = n_img[img_de_masa] == 1
        if base == "tompei":
            cand = np.flatnonzero(hp & ~hb & unica)
            for k in np.random.default_rng(0).choice(cand, 3, replace=False):
                out.append((base, "rescued", int(k)))
        ambos = np.flatnonzero(hb & hp & unica)
        dif = p["cascada_top__c_saml"][ambos] - b["cascada_top__campeon"][ambos]
        out.append((base, "median", int(ambos[np.argmin(np.abs(dif - np.median(dif)))])))
    return out


def figura_diferencias(items, P, ruta: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    n = len(items)
    fig, axs = plt.subplots(2, n, figsize=(2.75 * n, 6.4))
    nombre = {"cbis": "CBIS-DDSM", "tompei": "TOMPEI-CMMD", "cesm": "CDD-CESM"}
    for col, it in enumerate(items):
        for fila, sis in enumerate(("campeon", "candidato")):
            a = axs[fila, col]
            s = it[sis]
            a.imshow(P._vista(it["imagen"]), cmap="gray", interpolation="bilinear")
            if s["caja"] is not None and s["acierta"]:
                a.contourf(s["x"], s["y"], s["mascara"].astype(float), levels=[0.5, 1.5], colors=["#ffd000"], alpha=0.35)
                a.contour(s["x"], s["y"], s["mascara"].astype(float), levels=[0.5], colors=["#ffd000"], linewidths=1.5)
                if s["gt_mask"].any():
                    a.contour(s["x"], s["y"], s["gt_mask"].astype(float), levels=[0.5], colors=["#00ff00"], linewidths=1.0, linestyles="--")
                P._caja(a, s["caja"], "#ff1010", lw=1.6)
            P._caja(a, it["gt"], "#00ff00", lw=1.6)
            a.set_xlim(it["rec"][0], it["rec"][1])
            a.set_ylim(it["rec"][3], it["rec"][2])
            a.set_xticks([])
            a.set_yticks([])
            hd = f", HD95 {s['hd95']:.0f} px" if s["acierta"] else ""
            a.set_xlabel(f"Dice {s['dice_guardado']:.2f}{hd}" if s["acierta"] else "missed (Dice 0)", fontsize=9.5)
            if fila == 0:
                tipo = "found only by proposed" if it["tipo"] == "rescued" else "found by both, median gain"
                a.set_title(f"({'abcdef'[col]}) {nombre[it['base']]}\n{tipo}", fontsize=9.5)
        if col == 0:
            axs[0, 0].set_ylabel("Baseline", fontsize=11)
            axs[1, 0].set_ylabel("Proposed", fontsize=11)
    fig.legend(handles=[Line2D([], [], color="#00ff00", lw=2.5, label="annotation"), Line2D([], [], color="#ff1010", lw=2.5, label="detected box"),
                        Line2D([], [], color="#ffd000", lw=5, alpha=0.6, label="predicted mask")], loc="lower center", ncol=3, fontsize=10, frameon=False)
    fig.subplots_adjust(left=0.035, right=0.995, top=0.9, bottom=0.11, wspace=0.06, hspace=0.25)
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ principal
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=None)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    figura_baselines(a.out / "baselines.png")
    print("baselines.png", flush=True)
    P = F3._modulo("p9_figuras")
    T = F3._modulo("tablas_tesis")
    P.VAL, P.MIEMBROS = E4 / "val", MIEMBROS
    gpu = a.gpu if a.gpu is not None else P.gpu_mas_libre()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    from massfeat.autonomo import cascada_val as C
    from massfeat.autonomo import evaluar_seg as S
    from massfeat.autonomo import factores_digital as FD
    from massfeat.autonomo.externas import evaluar_campeon as EC
    from massfeat.autonomo.externas import inbreast as IB
    from massfeat.detection import detector

    device = "cuda:0"
    bases = P.cargar_bases(device)
    F3.regla_propia(P, bases)
    campeon_seg = bases["cbis"]["cv"].modelo
    cand_seg = S.conjunto([S.cargar_modelo(P.SAML / f"saml_s{k}" / "best.pt", device) for k in (1, 2, 3, 4)])

    def imagen(base_, i):
        b = bases[base_]
        return detector.DetectionDataset(b["cache"], b["filas"].iloc[[i]].to_dict("records"), train=False)[0][0][0].numpy()

    # miniaturas para la validacion cruzada: primera imagen de validacion con una sola masa (regla fija)
    mini = {}
    for base_, nombre in (("cbis", "CBIS-DDSM"), ("tompei", "TOMPEI-CMMD"), ("cesm", "CDD-CESM")):
        b = bases[base_]
        i = next(i for i, g in enumerate(b["gts"]) if len(g) == 1)
        mini[nombre] = (P._vista(imagen(base_, i)), b["gts"][i][0])
    filas_ib = EC.cargar_filas(IB.SALIDA)
    filas_ib = filas_ib[filas_ib.role.astype(str).str.startswith("val")].reset_index(drop=True)
    for i in range(len(filas_ib)):
        im, t = detector.DetectionDataset(IB.SALIDA, filas_ib.iloc[[i]].to_dict("records"), train=False)[0]
        if len(t["boxes"]) == 1:
            mini["INbreast"] = (P._vista(im[0].numpy()), t["boxes"][0].numpy())
            break
    v = np.load(EXP / "exp054_pseudo_sam" / "saml" / "extra_sam.npz")
    vim, vmask, vcaja = v["images"][0].astype(np.float32), v["unions"][0], v["cajas"][0]
    vim = P._vista(vim)
    mini["VinDr-Mammo"] = (vim, np.array([vcaja[1], vcaja[0], vcaja[3], vcaja[2]]))
    figura_cross(mini, a.out / "crossdataset.png")
    print("crossdataset.png", flush=True)

    # detecciones del propuesto y del campeon
    full = {}
    for base_ in P.BASES:
        b = bases[base_]
        full[base_] = C.reajustar(FD.fundir_conjunto(MIEMBROS, b["carpeta"], b["rol"], None, platt=b["platt"]), b["cv"], 0.5, 1.0,
                                  C.CONTEXTO_REPORTE, True, 0.5)

    def preparar(base_, tipo, k):
        b = bases[base_]
        n_img = np.array([len(x) for x in b["gts"]])
        i = int(np.repeat(np.arange(len(n_img)), n_img)[k])
        g = P.dice_guardado(base_, b["rol"])
        carpeta, clave = E4 / "val", {"cbis": "cbis_val", "tompei": "tompei_val_ext", "cesm": "cesm_val_ext"}[base_]
        hdb = np.load(carpeta / "campeon_propio" / f"dice_por_masa_{clave}.npz")["hd95_top__campeon"]
        hdp = np.load(carpeta / "ev10_propio" / f"dice_por_masa_{clave}.npz")["hd95_top__c_saml"]
        im = imagen(base_, i)
        gt = b["gts"][i][0].copy()
        it = {"base": base_, "tipo": tipo, "i": i, "k": k, "id": b["ids"][i], "gt": gt, "imagen": im, "rec": P._recorte(gt, im.shape)}
        for sis, preds, umbral, modelo, d, hd in (("campeon", b["pred_campeon"], b["umbral_campeon"], campeon_seg, g["campeon"][k], hdb[k]),
                                                  ("candidato", full[base_], b["umbral_ev10"], cand_seg, g["candidato"][k], hdp[k])):
            cj, sc, ac = P.deteccion_mayor(preds[i], b["gts"][i], umbral)
            s = {"caja": cj, "score": sc, "acierta": ac, "dice_guardado": float(d), "hd95": float(hd)}
            if cj is not None:
                m = P.mascara_de_caja(b["cv"], i, cj, modelo, device)
                s |= {"mascara": m["mascara"], "gt_mask": m["gt"], "x": m["x"], "y": m["y"]}
            it[sis] = s
        print(f"{base_} {tipo} {it['id']} Dice base {it['campeon']['dice_guardado']:.3f} prop {it['candidato']['dice_guardado']:.3f}", flush=True)
        return it

    items = [preparar(*t) for t in elegir_diferencias(bases)]
    orden = {"rescued": 0, "median": 1}
    items.sort(key=lambda x: (orden[x["tipo"]], ["tompei", "cbis", "cesm"].index(x["base"])))
    figura_diferencias(items, P, a.out / "differences.png")
    print("differences.png", flush=True)

    # flujo: la masa de TOMPEI del flujo anterior (hallada, regla de p9) con sus candidatas
    b = bases["tompei"]
    g = P.dice_guardado("tompei", b["rol"])
    i, j, k = P.elegir(b["roles"], [len(x) for x in b["gts"]], g["hallada"])["hallada"]
    it = preparar("tompei", "flujo", k)
    pr = full["tompei"][i]
    orden_sc = np.argsort(-np.asarray(pr["scores"]))
    cands = [(np.asarray(pr["boxes"])[q], float(pr["scores"][q])) for q in orden_sc[1:7]]
    malla = np.round(np.arange(0, 2.0001, 0.01), 2)
    fy = T.curva_froc(E4 / "val" / "ev10_propio" / "dice_por_masa_tompei_val_ext.npz", "iou10", malla)
    vrec = (vcaja[1] - (vcaja[3] - vcaja[1]) * 1.2, vcaja[3] + (vcaja[3] - vcaja[1]) * 1.2,
            vcaja[0] - (vcaja[2] - vcaja[0]) * 1.2, vcaja[2] + (vcaja[2] - vcaja[0]) * 1.2)
    figura_flujo(it, cands, float(b["umbral_ev10"]), (vim, vcaja, vmask, vrec), P, (malla, fy), a.out / "workflow.png")
    print("workflow.png", flush=True)
    (a.out / "e3_figuras2.json").write_text(json.dumps([{q: x[q] for q in ("base", "tipo", "id", "k")} for x in items], indent=1))
    print("TERMINADO", flush=True)


if __name__ == "__main__":
    main()
