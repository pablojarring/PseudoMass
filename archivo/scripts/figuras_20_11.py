"""Figuras del diario del 2026-11-20: N5 (FP/img reservado y optimismo), N6 (recorte de la
verdad terreno), N7 (E_V10 frente a 30 conjuntos sin VinDr) y N8 (Dice por imagen y falsas alarmas).
Todo se lee de los JSON de exp068 a exp071; no hay cifras escritas a mano.

Uso: .venv/bin/python scripts/figuras_20_11.py [--salida DIR]
"""
import argparse
import json

import numpy as np
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

EXP = Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments")
N5 = EXP / "exp068_n5_cv_regla_b" / "n5.json"
N6 = EXP / "exp069_n6_recorte_gt" / "n6.json"
N7 = EXP / "exp070_n7_sin_vindr_cascada" / "n7.json"
N8 = EXP / "exp071_n8_dice_imagen" / "n8.json"
SALIDA = Path("/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/diario/2026-11-20")

SISTEMAS = ["campeon", "intermedio", "candidato"]
NOMBRE = {"campeon": "campeón", "intermedio": "intermedio", "candidato": "candidato"}
COLOR = {"campeon": "#8c8c8c", "intermedio": "#8fbfe8", "candidato": "#1b4f8a"}
# Regla de umbral registrada de cada sistema en N6 (la de la tabla principal de n6_tablas.md)
REGLA_N6 = {"campeon": "cbis", "intermedio": "propio", "candidato": "propio"}

BASES_N5 = [
    ("TOMPEI val_ext", "TOMPEI\n(regla b)"),
    ("CDD-CESM val_ext", "CDD-CESM\n(regla b)"),
    ("INbreast val_ext", "INbreast [permiso\nen trámite] (regla b)"),
    ("CBIS val (regla a)", "CBIS\n(regla a)"),
]
BASES_N6 = [
    ("tompei", "TOMPEI"),
    ("cesm", "CDD-CESM"),
    ("inbreast", "INbreast\n[permiso en trámite]"),
    ("cbis", "CBIS"),
]

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
})


def coma(decimales):
    return FuncFormatter(lambda v, _: f"{v:.{decimales}f}".replace(".", ","))


def num(v, dec=3, signo=False):
    s = f"{v:+.{dec}f}" if signo else f"{v:.{dec}f}"
    return s.replace(".", ",").replace("-", "−")


def figura_n5(salida):
    bases = json.load(open(N5))["bases"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1, 1.5]})

    # Panel A: FP/img reales en los pliegues reservados (candidato). El JSON guarda solo media/min/max.
    for i, (clave, rot) in enumerate(BASES_N5):
        f = bases[clave]["sistemas"]["candidato"]["fp_img_reservado"]
        ax1.vlines(i, f["min"], f["max"], color=COLOR["candidato"], lw=6, alpha=0.45)
        ax1.plot(i, f["media"], "o", color=COLOR["candidato"], ms=9, zorder=3)
        ax1.text(i + 0.1, f["media"] - 0.12, "media " + num(f["media"], 2), va="center", fontsize=10,
                 bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
        ax1.text(i, f["max"] + 0.05, num(f["max"], 2), ha="center", fontsize=9, color="#444")
        ax1.text(i, f["min"] - 0.05, num(f["min"], 2), ha="center", va="top", fontsize=9, color="#444")
    ax1.axhline(1.0, color="#c0392b", ls="--", lw=1.5)
    ax1.text(-0.68, 1.0, "1 FP/img", color="#c0392b", fontsize=10, va="bottom", ha="left")
    ax1.set_xticks(range(len(BASES_N5)), [r for _, r in BASES_N5])
    ax1.set_xlim(-0.7, len(BASES_N5) - 0.3)
    ax1.set_ylim(0, 3.0)
    ax1.set_ylabel("FP por imagen en el pliegue reservado")
    ax1.yaxis.set_major_formatter(coma(1))
    ax1.set_title("Candidato: FP/img reales fuera de pliegue")
    ax1.legend(handles=[Line2D([], [], marker="o", ls="", color=COLOR["candidato"], label="media"),
                        Line2D([], [], color=COLOR["candidato"], lw=6, alpha=0.45, label="mínimo a máximo")],
               loc="upper center", ncol=2, frameon=False)

    # Panel B: Dice de mayor puntuación en muestra frente a fuera de pliegue
    ancho = 0.26
    for i, (clave, _) in enumerate(BASES_N5):
        for j, s in enumerate(SISTEMAS):
            x = i + (j - 1) * ancho
            r = bases[clave]["sistemas"][s]
            ins = r["en_muestra"]["dice_top"]
            fo = r["fuera_de_pliegue"]["dice_top"]
            ax2.plot([x, x], [ins, fo["media"]], color=COLOR[s], lw=1.5, zorder=2)
            ax2.vlines(x, fo["min"], fo["max"], color=COLOR[s], lw=3, alpha=0.5, zorder=2)
            ax2.plot(x, ins, "o", mfc="white", mec=COLOR[s], mew=2, ms=10, zorder=3)
            ax2.plot(x, fo["media"], "o", color=COLOR[s], ms=6, zorder=4)
    ax2.set_xticks(range(len(BASES_N5)), [r for _, r in BASES_N5])
    ax2.set_ylabel("Dice de mayor puntuación")
    ax2.yaxis.set_major_formatter(coma(2))
    ax2.set_title("Dice en muestra frente a fuera de pliegue")
    h = [Patch(color=COLOR[s], label=NOMBRE[s]) for s in SISTEMAS]
    h += [Line2D([], [], marker="o", ls="", mfc="white", mec="#333", mew=2, ms=10, label="en muestra"),
          Line2D([], [], marker="o", ls="", color="#333", ms=6, label="fuera de pliegue (media)"),
          Line2D([], [], color="#333", lw=3, alpha=0.5, label="mín. a máx. entre repeticiones")]
    ax2.legend(handles=h, loc="upper left", ncol=2, frameon=True, framealpha=0.9, fontsize=9.5)
    ax2.set_ylim(0.5, 0.93)

    fig.suptitle("N5: validación cruzada anidada de la regla de umbral (reservado sin tocar)", fontsize=13)
    fig.tight_layout()
    fig.savefig(salida / "n5_fp_reservado.png", dpi=150)
    plt.close(fig)


def figura_n6(salida):
    bases = json.load(open(N6))["bases"]
    fig = plt.figure(figsize=(15, 7.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1], height_ratios=[2.2, 1.1], hspace=0.12, wspace=0.18)
    axa = fig.add_subplot(gs[0, 0])
    axd = fig.add_subplot(gs[1, 0], sharex=axa)
    axb = fig.add_subplot(gs[:, 1])

    ancho = 0.12
    for i, (clave, _) in enumerate(BASES_N6):
        for j, s in enumerate(SISTEMAS):
            r = bases[clave]["sistemas"][f"{s}|{REGLA_N6[s]}"]
            xc = i + (j - 1) * 0.30
            axa.bar(xc - ancho / 1.0 * 0.5, r["dice_recortado_oficial"], ancho, color=COLOR[s],
                    edgecolor=COLOR[s], zorder=3)
            axa.bar(xc + ancho / 1.0 * 0.5, r["dice_masa_sin"], ancho, color="white", edgecolor=COLOR[s],
                    hatch="///", lw=1.5, zorder=3)
            d = r["dif_masa_sin_menos_oficial"]
            axd.errorbar(xc, d["dif"], yerr=[[d["dif"] - d["ic95"][0]], [d["ic95"][1] - d["dif"]]],
                         fmt="o", color=COLOR[s], capsize=4, ms=6, lw=2, zorder=3)
    axa.set_ylim(0.3, 0.9)
    axa.set_ylabel("Dice")
    axa.yaxis.set_major_formatter(coma(1))
    axa.set_title("Dice oficial (recortado) y sin recortar, por sistema")
    plt.setp(axa.get_xticklabels(), visible=False)
    h = [Patch(color=COLOR[s], label=NOMBRE[s]) for s in SISTEMAS]
    h += [Patch(facecolor="#555", edgecolor="#555", label="oficial (recortado)"),
          Patch(facecolor="white", edgecolor="#555", hatch="///", label="sin recortar (masa)")]
    axa.legend(handles=h, ncol=5, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=9.5)
    axa.set_ylim(0.3, 0.97)
    axd.axhline(0, color="#333", lw=1)
    axd.set_ylabel("sin recortar − oficial\n(IC 95 % de la dif.)")
    axd.yaxis.set_major_formatter(coma(2))
    axd.set_xticks(range(len(BASES_N6)), [r for _, r in BASES_N6])
    axd.set_xlim(-0.55, len(BASES_N6) - 0.45)

    # Panel B: candidato - campeon (registrada), oficial frente a sin recortar (masa)
    anc = 0.17
    for i, (clave, _) in enumerate(BASES_N6):
        c = bases[clave]["contrastes"]["registrada: candidato(propio) - campeon(cbis)"]
        for k, (llave, hatch, fc) in enumerate([("oficial", None, COLOR["candidato"]),
                                                ("masa_sin", "///", "white")]):
            d = c[llave]
            x = i + (k - 0.5) * (anc + 0.03)
            axb.bar(x, d["dif"], anc, color=fc, edgecolor=COLOR["candidato"], hatch=hatch, lw=1.5, zorder=3,
                    yerr=[[d["dif"] - d["ic95"][0]], [d["ic95"][1] - d["dif"]]],
                    error_kw=dict(ecolor="#222", capsize=3, lw=1.5, zorder=4))
    axb.axhline(0, color="#333", lw=1)
    axb.set_xticks(range(len(BASES_N6)), [r for _, r in BASES_N6])
    axb.set_ylabel("Dice del candidato − Dice del campeón")
    axb.yaxis.set_major_locator(MultipleLocator(0.02))
    axb.yaxis.set_major_formatter(coma(2))
    axb.set_title("Ventaja del candidato sobre el campeón")
    axb.legend(handles=[Patch(facecolor=COLOR["candidato"], edgecolor=COLOR["candidato"], label="oficial (recortado)"),
                        Patch(facecolor="white", edgecolor=COLOR["candidato"], hatch="///",
                              label="sin recortar (masa)")],
               loc="upper right", frameon=False)
    axb.set_ylim(top=axb.get_ylim()[1] * 1.15)

    fig.suptitle("N6: efecto del recorte de la verdad terreno en el Dice (solo validación)", fontsize=13)
    fig.subplots_adjust(top=0.9, bottom=0.12, left=0.07, right=0.98)
    fig.savefig(salida / "n6_recorte.png", dpi=150)
    plt.close(fig)


def figura_n7(salida):
    bases = json.load(open(N7))["bases"]
    orden = [("cbis", "CBIS val"), ("tompei", "TOMPEI val_ext"), ("cesm", "CDD-CESM val_ext")]
    rng = np.random.default_rng(20)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for i, (clave, _) in enumerate(orden):
        b = bases[clave]
        v = np.array(list(b["por_conjunto"].values()))
        ax.plot(i + rng.uniform(-0.17, 0.17, len(v)), v, "o", color=COLOR["candidato"], alpha=0.55, ms=6,
                mec="white", mew=0.5, zorder=3)
        for y, c in ((b["E_V10"]["E_V10"], COLOR["intermedio"]), (b["campeon_propio"], COLOR["campeon"])):
            ax.hlines(y, i - 0.33, i + 0.33, color=c, lw=3.5, zorder=4)
        ax.text(i + 0.36, b["E_V10"]["E_V10"], num(b["E_V10"]["E_V10"]), va="center", fontsize=9.5)
        ax.text(i - 0.36, b["campeon_propio"], num(b["campeon_propio"]), va="center", ha="right", fontsize=9.5)
        ax.text(i, v.min() - 0.012, f"{b['E_V10']['supera']} de {b['E_V10']['de_n']} por debajo de E_V10",
                ha="center", va="top", fontsize=9, color="#444")
    ax.set_xticks(range(len(orden)), [f"{r}\n({bases[c]['n_masas']} masas)" for c, r in orden])
    ax.set_xlim(-0.65, len(orden) - 0.35)
    ax.set_ylim(0.46, 0.74)
    ax.set_ylabel("Dice de mayor puntuación")
    ax.yaxis.set_major_formatter(coma(2))
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=COLOR["candidato"], alpha=0.55, ms=7,
                              label="conjunto sin VinDr (n = 30)"),
                       Line2D([], [], color=COLOR["intermedio"], lw=3.5, label="E_V10 (intermedio)"),
                       Line2D([], [], color=COLOR["campeon"], lw=3.5, label="campeón")],
              loc="upper right", frameon=True, framealpha=0.9)
    ax.set_title("N7: E_V10 frente a 30 conjuntos de 10 Faster R-CNN sin VinDr (validación)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(salida / "n7_sin_vindr.png", dpi=150)
    plt.close(fig)


def figura_n8(salida):
    bases = json.load(open(N8))["bases"]
    claves = [("cbis", "CBIS"), ("tompei", "TOMPEI"), ("cesm", "CDD-CESM"),
              ("inbreast", "INbreast [permiso en trámite]")]
    sis = [("campeon", "campeon (a)"), ("intermedio", "intermedio (b)"), ("candidato", "candidato (b)")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [2.1, 1]})
    ancho, sep = 0.085, 0.29
    metricas = [("oficial", None, "Dice oficial por masa"),
                ("dice_todas", "///", "Dice por imagen, todas las detecciones"),
                ("dice_top", "xxx", "Dice por imagen, solo la de mayor puntuación")]
    for i, (bk, _) in enumerate(claves):
        for j, (s, k) in enumerate(sis):
            r = bases[bk]["sistemas"][k]
            xc = i + (j - 1) * sep
            for m, (clave_m, hatch, _) in enumerate(metricas):
                x = xc + (m - 1) * ancho
                if clave_m == "oficial":
                    ax1.bar(x, r["dice_oficial_top"], ancho, color=COLOR[s], edgecolor=COLOR[s], zorder=3)
                else:
                    d = r[clave_m]
                    ax1.bar(x, d["media"], ancho, color="white", edgecolor=COLOR[s], hatch=hatch, lw=1.3,
                            zorder=3, yerr=[[d["media"] - d["ic95"][0]], [d["ic95"][1] - d["media"]]],
                            error_kw=dict(ecolor="#222", capsize=2, lw=1, zorder=4))
    ax1.set_xticks(range(len(claves)), [f"{r}\n({bases[b]['sistemas']['campeon (a)']['n_imagenes_con_masa']} imágenes con masa)"
                                         for b, r in claves])
    ax1.set_ylim(0.3, 0.95)
    ax1.set_ylabel("Dice")
    ax1.yaxis.set_major_formatter(coma(1))
    ax1.set_title("Dice por masa y por imagen (imágenes con masa; barras de error: IC 95 %)")
    h = [Patch(color=COLOR[s], label=NOMBRE[s] + (" (a)" if s == "campeon" else " (b)")) for s, _ in sis]
    h += [Patch(facecolor="#555", edgecolor="#555", label="oficial por masa"),
          Patch(facecolor="white", edgecolor="#555", hatch="///", label="por imagen, todas"),
          Patch(facecolor="white", edgecolor="#555", hatch="xxx", label="por imagen, solo la mayor")]
    ax1.legend(handles=h, ncol=3, loc="upper center", frameon=True, framealpha=0.9, fontsize=9)
    ax1.set_ylim(0.3, 1.05)

    con = [(bk, r) for bk, r in claves if bases[bk]["sistemas"]["campeon (a)"]["sin_masa"]]
    anc = 0.25
    for i, (bk, _) in enumerate(con):
        for j, (s, k) in enumerate(sis):
            f = bases[bk]["sistemas"][k]["sin_masa"]["todas"]["frac_con_fp"]
            x = i + (j - 1) * anc
            ax2.bar(x, f["media"], anc * 0.92, color=COLOR[s], zorder=3,
                    yerr=[[f["media"] - f["ic95"][0]], [f["ic95"][1] - f["media"]]],
                    error_kw=dict(ecolor="#222", capsize=3, lw=1.2, zorder=4))
            ax2.text(x, f["ic95"][1] + 0.015, num(100 * f["media"], 0), ha="center", fontsize=8)
    ax2.set_xticks(range(len(con)), [f"{r.replace(' [', chr(10) + '[')}\n({bases[b]['sistemas']['campeon (a)']['n_imagenes_sin_masa']} imágenes)"
                                      for b, r in con])
    ax2.set_ylim(0, 1.0)
    ax2.yaxis.set_major_formatter(coma(1))
    ax2.set_ylabel("Fracción de imágenes sin masa con alguna falsa alarma")
    ax2.set_title("Imágenes sin masa (etiquetas: %)")
    ax2.set_xlim(-0.6, len(con) - 0.4)
    fig.suptitle("N8: Dice oficial por masa frente a Dice por imagen, y falsas alarmas en imágenes sin masa "
                 "(validación)", fontsize=13)
    fig.tight_layout()
    fig.savefig(salida / "n8_dice_imagen.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, default=SALIDA)
    a = ap.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)
    figura_n5(a.salida)
    figura_n6(a.salida)
    figura_n7(a.salida)
    figura_n8(a.salida)
    print("figuras escritas en", a.salida)
