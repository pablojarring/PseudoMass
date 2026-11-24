"""Figuras del cierre de la etapa 2 de T1 (motor genetico fase A + barrido de segmentacion exp027).

(a) barrido_seg_efectos.png: Dice de cascada (188 imagenes, en muestra) segun contexto, umbral, TTA, origen de
    cajas y segmentador, a partir de `exp027_seg_barrido/configuraciones.csv`.
(b) t1_resumen_reservado.png: Dice en pliegues reservados con IC 95 % por paciente (motor exp025/exp026,
    campeon aproximado y real de `exp026_motorA2/dice_reservado*.{json,csv}`; procedimiento y linea base de
    `exp027_seg_barrido/resumen.json`). Solo validacion.

Uso: python scripts/figuras_t1_etapa2.py --exp DIR_EXPERIMENTS --out DIR_FIGURAS
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from massfeat.autonomo.barrido_seg import bootstrap_pacientes, pliegues_pool

C_EXP005, C_UNETPP, GRIS = "#2a78d6", "#eb6834", "#6b6b6b"
SEGS = (("exp005", C_EXP005, "U-Net ConvNeXt-T (exp005)"), ("unetpp", C_UNETPP, "U-Net++ ResNet34 (exp023)"))


def _coma(ax, eje="y"):
    f = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    (ax.yaxis if eje == "y" else ax.xaxis).set_major_formatter(f)


def _estilo(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color="#e5e4df", lw=0.6)
    ax.set_axisbelow(True)


def figura_efectos(e027: Path, ruta: Path) -> None:
    df = pd.read_csv(e027 / "configuraciones.csv")
    res = json.loads((e027 / "resumen.json").read_text())
    base = res["defecto_dice_full"]
    df["origen"] = np.where(df.fuente == "campeon", "campeón",
                            "α" + df.alfa.astype(str).str.replace(".", ",") + " β" + df.beta.astype(str).str.replace(".", ","))
    fig, axs = plt.subplots(2, 3, figsize=(16, 9), dpi=140)
    y = "dice_full_todas"

    def lineas(ax, g, titulo, xlabel):
        for seg, col, et in SEGS:
            m = df[df.seg == seg].groupby(g)[y]
            ax.plot(m.mean().index, m.mean().values, "o-", color=col, label=f"{et}: media")
            ax.plot(m.max().index, m.max().values, "s--", color=col, alpha=0.6, label=f"{et}: mejor")
        ax.axhline(base, color=GRIS, ls=":", lw=1)
        ax.text(ax.get_xlim()[0], base + 0.002, f"línea base {base:.4f}".replace(".", ","), color=GRIS, fontsize=8)
        ax.set_title(titulo, fontsize=10, loc="left")
        ax.set_xlabel(xlabel)

    def barras(ax, g, orden, etiquetas, titulo, xlabel):
        x = np.arange(len(orden))
        for j, (seg, col, et) in enumerate(SEGS):
            m = df[df.seg == seg].groupby(g)[y]
            med, mx = m.mean().reindex(orden), m.max().reindex(orden)
            ax.bar(x + (j - 0.5) * 0.38, med, 0.36, color=col, label=f"{et}: media")
            ax.plot(x + (j - 0.5) * 0.38, mx, "_", color="k", ms=10, mew=1.5, label="mejor" if j == 0 else None)
        ax.axhline(base, color=GRIS, ls=":", lw=1)
        ax.set_xticks(x, etiquetas, fontsize=8, rotation=0 if len(orden) < 4 else 60)
        ax.set_title(titulo, fontsize=10, loc="left")
        ax.set_xlabel(xlabel)

    lineas(axs[0, 0], "contexto", "Contexto de la ventana", "contexto (× lado de la caja)")
    lineas(axs[0, 1], "umbral_bin", "Umbral de binarización", "umbral de binarización")
    barras(axs[0, 2], "tta", [True, False], ["con TTA", "sin TTA"], "TTA (espejo)", "")
    barras(axs[1, 0], "fuente", ["campeon", "fused"], ["campeón (cajas ya reajustadas)", "reajuste desde fused"],
           "Origen de las cajas (todas las α, β)", "")
    orden = ["campeón"] + [f"α{a} β{b}".replace(".", ",") for a in (0.3, 0.5, 0.7) for b in (0.5, 1.0, 1.5)]
    barras(axs[1, 1], "origen", orden, orden, "Origen de las cajas, detalle (reajuste α, β)", "")
    ax = axs[1, 2]
    for j, (seg, col, et) in enumerate(SEGS):
        m = df[df.seg == seg][y]
        ax.bar(j, m.mean(), 0.5, color=col, label="media" if j == 0 else None)
        ax.plot(j, m.max(), "_", color="k", ms=14, mew=1.5, label="mejor configuración" if j == 0 else None)
    ax.axhline(base, color=GRIS, ls=":", lw=1)
    ax.set_xticks([0, 1], [s[2] for s in SEGS], fontsize=8)
    ax.set_title("Segmentador", fontsize=10, loc="left")
    for ax in axs.ravel():
        _estilo(ax)
        ax.set_ylabel("Dice medio de cascada (todas las masas)")
    for ax in (axs[0, 2], axs[1, 0], axs[1, 1], axs[1, 2]):
        ax.set_ylim(0.50, 0.72)
    axs[0, 0].legend(fontsize=7, frameon=False, loc="lower right")
    axs[0, 2].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.62), ncol=3)
    axs[1, 2].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.80))
    for ax in axs.ravel():
        _coma(ax)
    _coma(axs[0, 0], "x"); _coma(axs[0, 1], "x")
    fig.suptitle("exp027: efecto de cada gen de segmentación sobre el Dice de la cascada "
                 f"(800 configuraciones, 188 imágenes de validación, en muestra)\n"
                 "barras/círculos = media sobre el resto de genes; marcas/cuadrados = mejor configuración; "
                 "punteado = línea base (campeón, contexto 3, umbral 0,5, TTA)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta)
    plt.close(fig)


def figura_resumen(e026: Path, e027: Path, ruta: Path) -> None:
    dr = json.loads((e026 / "dice_reservado.json").read_text())["resultados"]
    masas = pd.read_csv(e026 / "dice_reservado_masas.csv")
    _, studies, _ = pliegues_pool()
    studies = np.asarray(studies)
    res = json.loads((e027 / "resumen.json").read_text())
    etiq = {"motor_exp025": "Motor exp025\n(fase A)", "motor_exp026": "Motor exp026\n(fase A2)",
            "campeon_aprox": "Campeón\naproximado", "campeon_real": "Campeón real\n(exp027, línea base)"}
    filas = []
    for m, et in etiq.items():
        t = masas[masas.metodo == m]
        pac = studies[t.i.to_numpy()] if "i" in t else None
        lo, hi, _ = bootstrap_pacientes(t.dice.to_numpy(), pac)
        filas.append((et, float(t.dice.mean()), lo, hi, int(len(t))))
        assert abs(t.dice.mean() - dr[m]["dice_todas"]) < 1e-9, m
    filas.append(("Procedimiento exp027\n(elegido por pliegue)", res["dice_todas_reservado_procedimiento"],
                  *res["ic95_procedimiento"], res["protocolo"]["n_masas"]))
    cols = [C_EXP005, C_UNETPP, "#1baf7a", GRIS, "#eda100"]
    cols = [C_EXP005, "#6250d6", "#1baf7a", GRIS, C_UNETPP]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=140, gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(filas))
    for xi, (et, v, lo, hi, n), c in zip(x, filas, cols):
        a1.bar(xi, v, 0.6, color=c)
        a1.errorbar(xi, v, yerr=[[v - lo], [hi - v]], color="k", capsize=4, lw=1.3)
    a1.set_xticks(x, [f"{f[0]}\n{f[1]:.4f} [{f[2]:.3f}; {f[3]:.3f}]".replace(".", ",") for f in filas], fontsize=8)
    a1.set_ylim(0.60, 0.76)
    a1.set_ylabel("Dice de cascada, todas las masas (202), pliegues reservados")
    a1.set_title("Dice en pliegues reservados con IC 95 % (bootstrap por paciente)", fontsize=10, loc="left")
    # diferencias pareadas
    dif = [("Motor exp025\nvs campeón real", dr["motor_exp025"]["vs_campeon_real"]["dif"], *dr["motor_exp025"]["vs_campeon_real"]["ic95"]),
           ("Motor exp026\nvs campeón real", dr["motor_exp026"]["vs_campeon_real"]["dif"], *dr["motor_exp026"]["vs_campeon_real"]["ic95"]),
           ("Campeón aprox.\nvs campeón real", dr["campeon_aprox"]["vs_campeon_real"]["dif"], *dr["campeon_aprox"]["vs_campeon_real"]["ic95"]),
           ("Procedimiento exp027\nvs línea base", res["diferencia_procedimiento_menos_defecto"], *res["ic95_diferencia_bootstrap_paciente"])]
    yy = np.arange(len(dif))[::-1]
    for yi, (et, d, lo, hi) in zip(yy, dif):
        a2.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt="o", color="k", capsize=4)
        a2.text(hi + 0.002, yi, f"{d:+.4f} [{lo:+.3f}; {hi:+.3f}]".replace(".", ","), va="center", fontsize=8)
    a2.axvline(0, color=GRIS, lw=1, ls="--")
    a2.set_yticks(yy, [d[0] for d in dif], fontsize=8)
    a2.set_xlim(-0.045, 0.06)
    a2.set_xlabel("Diferencia de Dice (pareada por masa)")
    a2.set_title("Diferencia pareada con IC 95 %", fontsize=10, loc="left")
    for ax in (a1, a2):
        _estilo(ax)
    _coma(a1); _coma(a2, "x")
    a2.yaxis.grid(False)
    a2.xaxis.grid(True, color="#e5e4df", lw=0.6)
    fig.suptitle("T1, etapa 2: Dice de la cascada en validación cruzada anidada por paciente (solo validación, 1 FP/img)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exp", required=True, help="directorio outputs/experiments")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    e, out = Path(a.exp), Path(a.out)
    figura_efectos(e / "exp027_seg_barrido", out / "barrido_seg_efectos.png")
    figura_resumen(e / "exp026_motorA2", e / "exp027_seg_barrido", out / "t1_resumen_reservado.png")


if __name__ == "__main__":
    main()
