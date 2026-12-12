"""Video de la demo (<= 3 min, sin audio: se narra en vivo) a partir de demo.pkl de `demo_sistema.py`.

    $PY scripts/demo/video_demo.py --entrada <carpeta con demo.pkl> --salida <carpeta>
Escribe demo_sistema.mp4 (H.264, 1920x1080) y poster.png. Necesita `imageio-ffmpeg` (trae su propio ffmpeg).
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

FPS = 25
GRIS, NARANJA, AZUL, VERDE, ROJO = "#53585f", "#d17a00", "#1f4e79", "#2e7d32", "#d62728"
COLORES_DET = ["#1f77b4", "#9467bd", "#17becf", "#e377c2"]
NOMBRE = {"tompei": "TOMPEI-CMMD (digital, nunca usada para entrenar)", "cbis": "CBIS-DDSM (película, dominio de entrenamiento)",
          "cesm": "CDD-CESM (digital, nunca usada para entrenar)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})


def coma(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def vista(im):
    lo, hi = np.percentile(im[im > 0], [1, 99.5]) if (im > 0).any() else (0, 1)
    return np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1)


def caja(ax, b, color, ls="-", lw=2.5, alpha=1.0):
    ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=color, lw=lw, ls=ls, alpha=alpha))


def recorte(gt, forma, factor=3.2, minimo=260.0, extra=None):
    x0, y0, x1, y1 = gt
    if extra is not None:
        x0, y0, x1, y1 = min(x0, extra[0]), min(y0, extra[1]), max(x1, extra[2]), max(y1, extra[3])
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    lado = max(max(x1 - x0, y1 - y0) * factor, minimo)
    h, w = forma
    a, b = np.clip(cx - lado / 2, 0, max(w - lado, 0)), np.clip(cy - lado / 2, 0, max(h - lado, 0))
    return a, a + lado, b + lado, b


def lienzo(titulo, paso, subt=""):
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    fig.patch.set_facecolor("white")
    fig.text(0.035, 0.935, titulo, fontsize=34, color=GRIS)
    if paso:
        fig.text(0.965, 0.935, paso, fontsize=24, color=NARANJA, ha="right", weight="bold")
    if subt:
        fig.text(0.035, 0.885, subt, fontsize=19, color=GRIS)
    return fig


def a_rgb(fig):
    fig.canvas.draw()
    a = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return a


def contorno(ax, seg, color, ls="-", lw=2.5, relleno=True):
    if seg is None:
        return
    x, y = seg["x"], seg["y"]
    ext = (x[0], x[-1], y[-1], y[0])
    m = seg["mascara"].astype(float)
    if relleno:
        ax.imshow(np.ma.masked_where(m < 0.5, m), cmap=matplotlib.colors.ListedColormap(["#ffe066"]), alpha=0.45, extent=ext,
                  interpolation="nearest")
    ax.contour(x, y, m, levels=[0.5], colors=[color], linewidths=lw, linestyles=ls)


def contorno_gt(ax, seg):
    if seg is None:
        return
    ax.contour(seg["x"], seg["y"], seg["gt"].astype(float), levels=[0.5], colors=[VERDE], linewidths=2.5, linestyles="--")


def panel(fig, rect, im, rec=None, titulo=None):
    ax = fig.add_axes(rect)
    ax.imshow(vista(im), cmap="gray", interpolation="lanczos")
    if rec is not None:
        ax.set_xlim(rec[0], rec[1])
        ax.set_ylim(rec[2], rec[3])
    ax.set_xticks([])
    ax.set_yticks([])
    if titulo:
        ax.set_title(titulo, fontsize=18, color=GRIS)
    return ax


def leyenda(fig, items, y=0.06):
    x = 0.035
    for color, ls, txt in items:
        fig.lines.append(matplotlib.lines.Line2D([x, x + 0.025], [y + 0.008] * 2, color=color, ls=ls, lw=3, transform=fig.transFigure))
        fig.text(x + 0.032, y, txt, fontsize=17, color=GRIS)
        x += 0.034 + 0.0085 * len(txt)


# --------------------------------------------------------------------------------------------- escenas
def portada(info):
    fig = lienzo("Demostración: el marco propuesto, congelado", "")
    lineas = ["Se ejecuta en una GPU NVIDIA H200 el mismo sistema evaluado en el documento:",
              "   Fase 1: 4 Faster R-CNN (EfficientNet-B5, Mammo-CLIP) → Platt → WBF → umbral a 1 FP/img",
              "   Fase 2: U-Net × 4 semillas, entrenada con contornos de película + pseudo-máscaras de SAM",
              "",
              "Casos: los de la Fig. 6 del documento, imágenes de VALIDACIÓN elegidas por una regla fija",
              "(la prueba ya se abrió una vez y no se vuelve a usar)."]
    for k, l in enumerate(lineas):
        fig.text(0.06, 0.74 - k * 0.07, l, fontsize=25, color=GRIS)
    return a_rgb(fig)


def escena_entrada(r):
    fig = lienzo("Paso 1 · Entrada", "1", NOMBRE[r["base"]] + f" · imagen {r['id']}")
    panel(fig, [0.03, 0.1, 0.45, 0.76], r["imagen"])
    fig.text(0.52, 0.7, "Mamografía completa", fontsize=30, color=AZUL, weight="bold")
    fig.text(0.52, 0.62, f"lado largo de 1 536 px  ({r['imagen'].shape[1]} × {r['imagen'].shape[0]})", fontsize=24, color=GRIS)
    fig.text(0.52, 0.56, "intensidades escaladas a [0, 1] entre los", fontsize=24, color=GRIS)
    fig.text(0.52, 0.51, "percentiles 1 y 99,5 de la mama", fontsize=24, color=GRIS)
    return a_rgb(fig)


def escena_detectores(r):
    fig = lienzo("Paso 1.1 · Cuatro detectores Faster R-CNN", "1.1", "Cada detector ve la imagen y su espejo; se dibujan sus cajas crudas con puntuación ≥ 0,05")
    rec = recorte(r["gt"], r["imagen"].shape, factor=5.0, minimo=420)
    for k, (n, vistas) in enumerate(r["crudas"].items()):
        ax = panel(fig, [0.03 + k * 0.24, 0.14, 0.225, 0.66], r["imagen"], rec, f"detector {k + 1}")
        nb = 0
        for v in vistas:
            for b, s in zip(v["boxes"], v["scores"]):
                if s >= 0.05:
                    caja(ax, b, COLORES_DET[k], lw=1.8, alpha=float(np.clip(0.35 + s, 0, 1)))
                    nb += 1
        ax.text(0.02, 0.02, f"{nb} cajas", transform=ax.transAxes, color="white", fontsize=17, va="bottom",
                bbox=dict(fc="black", alpha=0.5, ec="none"))
    return a_rgb(fig)


def escena_fusion(r):
    fig = lienzo("Paso 1.2 · Calibración de Platt y fusión WBF", "1.2", "Las puntuaciones se calibran por detector y las cajas que se solapan se funden en una")
    rec = recorte(r["gt"], r["imagen"].shape, factor=5.0, minimo=420)
    ax = panel(fig, [0.03, 0.1, 0.5, 0.76], r["imagen"], rec)
    p = r["vivo"]
    orden = np.argsort(-p["scores"])[:8]
    for q in orden:
        b, s = p["boxes"][q], p["scores"][q]
        if not (rec[0] - 50 < (b[0] + b[2]) / 2 < rec[1] + 50 and rec[3] - 50 < (b[1] + b[3]) / 2 < rec[2] + 50):
            continue
        caja(ax, b, NARANJA, lw=2.5)
        ax.text(b[0], b[1] - 4, f"{coma(s)}", color=NARANJA, fontsize=16, weight="bold", va="bottom")
    fig.text(0.57, 0.72, "Cajas fundidas de mayor puntuación", fontsize=27, color=AZUL, weight="bold")
    fig.text(0.57, 0.64, f"{len(p['scores'])} cajas fundidas en toda la imagen", fontsize=23, color=GRIS)
    fig.text(0.57, 0.58, "Platt: p = σ(a·s + b), ajustado en la validación", fontsize=23, color=GRIS)
    fig.text(0.57, 0.53, "de CBIS-DDSM; WBF: posición media ponderada", fontsize=23, color=GRIS)
    fig.text(0.57, 0.48, "por la puntuación", fontsize=23, color=GRIS)
    return a_rgb(fig)


def escena_umbral(r):
    fig = lienzo("Paso 1.3 · Umbral a un falso positivo por imagen", "1.3",
                 f"Umbral fijado en la validación de la base: {coma(r['umbral'], 3)}")
    ax = panel(fig, [0.03, 0.1, 0.45, 0.76], r["imagen"])
    p = r["vivo"]
    for b, s in zip(p["boxes"], p["scores"]):
        if s >= r["umbral"]:
            caja(ax, b, ROJO, lw=3)
            ax.text(b[0], b[1] - 6, f"{coma(s)}", color=ROJO, fontsize=16, weight="bold", va="bottom")
        elif s >= 0.03:
            caja(ax, b, "#bbbbbb", ls="--", lw=1.2)
    n = int((p["scores"] >= r["umbral"]).sum())
    fig.text(0.52, 0.7, f"{n} caja(s) por encima del umbral", fontsize=30, color=ROJO, weight="bold")
    fig.text(0.52, 0.62, "en gris, candidatas descartadas", fontsize=24, color=GRIS)
    if r["acierta"]:
        fig.text(0.52, 0.52, f"La masa se halla (puntuación {coma(r['score'])})", fontsize=26, color=VERDE, weight="bold")
    else:
        fig.text(0.52, 0.52, "La masa no se halla", fontsize=26, color=ROJO, weight="bold")
    return a_rgb(fig)


def escena_segmentacion(r):
    fig = lienzo("Paso 2b · U-Net en una ventana de 3 veces la caja", "2b",
                 "Ventana de 512 × 512 px; 4 U-Net (semillas) con volteos, probabilidades promediadas, umbral 0,5 y región central")
    s = r["seg"]
    for k, (img, tit, cmap) in enumerate(((s["ventana"], "ventana de entrada", "gray"), (s["prob"], "probabilidad de masa", "magma"),
                                         (s["mascara"].astype(float), "máscara (región central)", "gray"))):
        ax = fig.add_axes([0.03 + k * 0.32, 0.12, 0.29, 0.68])
        ax.imshow(vista(np.asarray(img, np.float32)) if k == 0 else img, cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(tit, fontsize=20, color=GRIS)
    return a_rgb(fig)


def escena_salida(r):
    fig = lienzo("Paso 3 · Salida: caja, puntuación y contorno", "3", "Contorno del sistema (amarillo) frente al contorno del experto (verde, discontinuo)")
    rec = recorte(r["gt"], r["imagen"].shape, extra=r["caja"])
    ax = panel(fig, [0.03, 0.1, 0.5, 0.76], r["imagen"], rec)
    caja(ax, r["caja"], ROJO)
    contorno(ax, r["seg"], "#f2c200")
    contorno_gt(ax, r["seg"])
    fig.text(0.57, 0.7, f"Dice = {coma(r['seg']['dice'])}", fontsize=40, color=NARANJA, weight="bold")
    fig.text(0.57, 0.62, f"(guardado en la evaluación del documento: {coma(r['dice_guardado'])})", fontsize=22, color=GRIS)
    fig.text(0.57, 0.52, f"puntuación de la caja: {coma(r['score'])}", fontsize=24, color=GRIS)
    leyenda(fig, [(ROJO, "-", "caja detectada"), ("#f2c200", "-", "contorno predicho"), (VERDE, "--", "contorno del experto")])
    return a_rgb(fig)


def escena_comparacion(r, titulo=None):
    fig = lienzo(titulo or "Línea base frente a propuesto", "", NOMBRE[r["base"]] + f" · imagen {r['id']}")
    rec = recorte(r["gt"], r["imagen"].shape, extra=r["caja"] if r["acierta"] else None)
    for k, (nom, cj, ac, seg, col) in enumerate((("Línea base (solo película)", r["base_caja"], r["base_acierta"], r["base_seg"], GRIS),
                                                 ("Propuesto (cajas digitales + SAM)", r["caja"], r["acierta"], r["seg"], NARANJA))):
        ax = panel(fig, [0.03 + k * 0.48, 0.14, 0.44, 0.66], r["imagen"], rec)
        ax.set_title(nom, fontsize=24, color=col, weight="bold")
        if ac:
            caja(ax, cj, ROJO)
            contorno(ax, seg, "#f2c200")
            contorno_gt(ax, seg)
            txt = f"Dice {coma(seg['dice'])}"
        else:
            if seg is not None:
                contorno_gt(ax, seg)
            else:
                g = r["gt"]
                caja(ax, g, VERDE, ls="--")
            txt = "masa no hallada (Dice 0)"
        ax.text(0.5, -0.06, txt, transform=ax.transAxes, ha="center", va="top", fontsize=26, color=col, weight="bold")
    leyenda(fig, [(ROJO, "-", "caja detectada"), ("#f2c200", "-", "contorno predicho"), (VERDE, "--", "experto")], y=0.03)
    return a_rgb(fig)


def cierre(info):
    fig = lienzo("Comprobación: lo ejecutado en vivo es lo que se evaluó", "")
    filas = [("Caso", "Base", "Dif. caja (px)", "Dice en vivo", "Dice guardado", "Línea base")]
    for c in info:
        filas.append((c["id"], {"tompei": "TOMPEI-CMMD", "cbis": "CBIS-DDSM", "cesm": "CDD-CESM"}[c["base"]], "—" if c["max_dif_caja_px"] is None else f"{coma(c['max_dif_caja_px'])}",
                      f"{coma(c['dice_vivo'])}", f"{coma(c['dice_guardado'])}", f"{coma(c['dice_base_guardado'])}"))
    xs = [0.04, 0.23, 0.39, 0.57, 0.71, 0.86]
    for i, f in enumerate(filas):
        for x, v in zip(xs, f):
            fig.text(x, 0.78 - i * 0.075, v, fontsize=23, color=AZUL if i == 0 else GRIS, weight="bold" if i == 0 else "normal")
    fig.text(0.04, 0.17, "Dice guardado: el de la evaluación de validación del documento (exp064). "
             "La línea base se muestra con sus predicciones guardadas.", fontsize=19, color=GRIS)
    fig.text(0.04, 0.12, "Las diferencias pequeñas vienen del redondeo en bf16: aquí se procesa una imagen sola y no en lotes de 32 "
             "(docs/reproducir.md).", fontsize=19, color=GRIS)
    return a_rgb(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args(argv)
    import imageio_ffmpeg

    res = pickle.load(open(a.entrada / "demo.pkl", "rb"))
    info = json.loads((a.entrada / "demo.json").read_text())
    escenas = [(portada(info), 10)]
    principal = res[0]
    escenas += [(escena_entrada(principal), 7), (escena_detectores(principal), 11), (escena_fusion(principal), 11),
                (escena_umbral(principal), 11), (escena_segmentacion(principal), 11), (escena_salida(principal), 11),
                (escena_comparacion(principal, "La línea base no halla esta masa; el propuesto sí"), 11)]
    for r in res[1:]:
        escenas.append((escena_comparacion(r), 13))
    escenas.append((cierre(info), 12))
    a.salida.mkdir(parents=True, exist_ok=True)
    h, w = escenas[0][0].shape[:2]
    gen = imageio_ffmpeg.write_frames(str(a.salida / "demo_sistema.mp4"), (w, h), fps=FPS, codec="libx264", pix_fmt_out="yuv420p",
                                      quality=8, macro_block_size=8)
    gen.send(None)
    for img, seg in escenas:
        for _ in range(int(seg * FPS)):
            gen.send(np.ascontiguousarray(img))
    gen.close()
    plt.imsave(a.salida / "poster.png", escenas[0][0])
    print("duracion", sum(s for _, s in escenas), "s;", len(escenas), "escenas")


if __name__ == "__main__":
    main()
