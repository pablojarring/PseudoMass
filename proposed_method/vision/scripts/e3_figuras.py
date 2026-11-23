"""Entregable 3: figuras del paper (ingles), SOLO con validacion, sistema propuesto = E_4 + `c_saml` (exp064_e4_saml).

  workflow.png     flujo numerado (1 entrada, 2.1 deteccion, 2.2 segmentacion, 3 salida) con una mamografia real de TOMPEI val_ext
                   y el entrenamiento con cajas de VinDr y pseudo-mascaras de SAM ViT-L.
  froc.png         FROC (acierto IoU >= 0,1) campeon frente a propuesto en CBIS val, TOMPEI-CMMD, CDD-CESM e INbreast val_ext.
  qualitative.png  campeon frente a propuesto en 6 imagenes elegidas con la regla fija de `p9_figuras.elegir` (hallada y no hallada por base).

Reutiliza `p9_figuras` (carga de bases, deteccion de mayor puntuacion, mascara en la ventana de 3x la caja) cambiando la carpeta de
validacion y los miembros, y `tablas_tesis.curva_froc`. Nunca lee filas `test` ni `test_ext`.

    PYTHONPATH=src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src .venv/bin/python scripts/e3_figuras.py --out <carpeta> [--gpu N]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
EXP = Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments")
E4 = EXP / "exp064_e4_saml"
MIEMBROS = ["exp042_vd_cut_s11", "exp042_vd_cut_s13", "exp042_vd_cut_s12", "exp042_vd_top3_s4"]
BASE_EN = {"cbis": "CBIS-DDSM (film)", "tompei": "TOMPEI-CMMD (digital)", "cesm": "CDD-CESM (digital)", "inbreast": "INbreast (digital)"}
GRIS, NARANJA = "#7a7a7a", "#d17a00"


def _modulo(nombre: str):
    spec = importlib.util.spec_from_file_location(nombre, AQUI / f"{nombre}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = m
    spec.loader.exec_module(m)
    return m


def regla_propia(P, bases=None):
    """La linea base de `p9_figuras` usa el umbral de CBIS trasladado (regla a). El paper compara con la regla b (umbral de 1 FP/img
    en la validacion de cada base) en los dos sistemas: se cambian el Dice guardado y el umbral del campeon a `campeon_propio`."""
    def dice_guardado(base, rol):
        b = np.load(P.VAL / "campeon_propio" / f"dice_por_masa_{base}_{rol}.npz", allow_pickle=True)
        p = np.load(P.VAL / "ev10_propio" / f"dice_por_masa_{base}_{rol}.npz", allow_pickle=True)
        return {"hallada": p["hallada"], "campeon": b["cascada_top__campeon"], "candidato": p["cascada_top__c_saml"]}
    P.dice_guardado = dice_guardado
    if bases is not None:
        j = json.loads((P.VAL / "campeon_propio" / "evaluar_seg.json").read_text())
        for base, b in bases.items():
            b["umbral_campeon"] = j[f"umbral_{base}_{b['rol']}"]


def figura_froc(ruta: Path, rol: str = "val") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = _modulo("tablas_tesis")
    malla = np.round(np.arange(0, 4.0001, 0.01), 2)
    ext = "val_ext" if rol == "val" else "test_ext"
    paneles = [(E4 / rol, f"cbis_{rol}", "cbis"), (E4 / rol, f"tompei_{ext}", "tompei"), (E4 / rol, f"cesm_{ext}", "cesm"),
               (E4 / "inbreast" / rol, f"cesm_{ext}", "inbreast")]  # en las salidas de INbreast la clave cesm_* es INbreast
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, (carpeta, clave, base) in zip(axs, paneles):
        b = json.loads((carpeta / "tabla.json").read_text())["bases"][clave]
        for det, col, et in (("campeon", GRIS, "Baseline (film only)"), ("ev10", NARANJA, "Proposed (4 detectors)")):
            s_ = T.curva_froc(carpeta / f"{det}_propio" / f"dice_por_masa_{clave}.npz", "iou10", malla)
            ax.step(malla, s_, where="post", color=col, lw=1.7, label=et)
        ax.axvspan(0, 1, color="#1f4e79", alpha=0.05)
        ax.axvline(1.0, color="k", ls=":", lw=0.9)
        ax.set_xscale("symlog", linthresh=1.0, linscale=1.0)
        ax.set_xlim(0, 4)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1, 2, 4], ["0", "0.25", "0.5", "0.75", "1", "2", "4"], fontsize=9)
        ax.set_title(f"{BASE_EN[base]}, {b['n_masas']} masses", fontsize=10)
        ax.set_xlabel("False positives per image")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("Sensitivity (IoU $\\geq$ 0.1)")
    axs[0].legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def figura_cualitativa(items: list[dict], P, ruta: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    orden = [(b, t) for t in ("hallada", "no_hallada") for b in P.BASES]
    fig, axs = plt.subplots(2, 6, figsize=(16, 6.4))
    letras = "abcdef"
    for col, (b, t) in enumerate(orden):
        it = next(x for x in items if x["base"] == b and x["tipo"] == t)
        for fila, sis in enumerate(("campeon", "candidato")):
            ax = axs[fila, col]
            s = it[sis]
            ax.imshow(P._vista(it["imagen"]), cmap="gray", interpolation="bilinear")
            if s["caja"] is not None and s["acierta"]:
                if s["mascara"].any():
                    ax.contourf(s["x"], s["y"], s["mascara"].astype(float), levels=[0.5, 1.5], colors=["#ffd000"], alpha=0.35)
                    ax.contour(s["x"], s["y"], s["mascara"].astype(float), levels=[0.5], colors=["#ffd000"], linewidths=1.6)
                if s["gt_mask"].any():
                    ax.contour(s["x"], s["y"], s["gt_mask"].astype(float), levels=[0.5], colors=["#00ff00"], linewidths=1.1, linestyles="--")
                P._caja(ax, s["caja"], "#ff1010", lw=1.8)
            P._caja(ax, it["gt"], "#00ff00", lw=1.8)
            ax.set_xlim(it["rec"][0], it["rec"][1])
            ax.set_ylim(it["rec"][3], it["rec"][2])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(f"Dice {s['dice_guardado']:.2f}" if s["acierta"] else "missed (Dice 0)", fontsize=10)
            if fila == 0:
                ax.set_title(f"({letras[col]}) {BASE_EN[b].split(' (')[0]}", fontsize=11)
        if col == 0:
            axs[0, 0].set_ylabel("Baseline", fontsize=11)
            axs[1, 0].set_ylabel("Proposed", fontsize=11)
    fig.legend(handles=[Line2D([], [], color="#00ff00", lw=2.5, label="annotation"),
                        Line2D([], [], color="#ff1010", lw=2.5, label="detected box"),
                        Line2D([], [], color="#ffd000", lw=5, alpha=0.6, label="predicted mask")],
               loc="lower center", ncol=3, fontsize=10.5, frameon=False)
    fig.subplots_adjust(left=0.03, right=0.995, top=0.94, bottom=0.10, wspace=0.06, hspace=0.18)
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def figura_flujo(it: dict, P, ruta: Path) -> None:
    """Flujo numerado como el ejemplo de Noel: 1 Input, 2.1 Detection, 2.2 Segmentation, 3 Output; abajo, el entrenamiento."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

    s = it["candidato"]
    img = P._vista(it["imagen"])
    fig = plt.figure(figsize=(16, 6.2))
    W, H = 16.0, 6.2
    base = fig.add_axes([0, 0, 1, 1])
    base.set_xlim(0, W)
    base.set_ylim(0, H)
    base.axis("off")

    def caja(x, y, w, h, color, alfa=0.08):
        base.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=color, ec=color, alpha=alfa, lw=0))
        base.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc="none", ec=color, lw=1.4))

    def flecha(x0, y0, x1, y1, color="k", ls="-"):
        base.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16, color=color, lw=1.5, ls=ls))

    def imagen(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    azul, gris, verde = "#1f4e79", "#555555", "#2e7d32"
    # bandas
    caja(0.15, 1.95, 2.7, 4.05, gris)
    caja(3.05, 1.95, 9.75, 4.05, azul)
    caja(13.0, 1.95, 2.85, 4.05, gris)
    base.text(1.5, 5.7, "1  Input", ha="center", fontsize=13, weight="bold")
    base.text(7.9, 5.7, "2  Proposed method", ha="center", fontsize=13, weight="bold", color=azul)
    base.text(14.42, 5.7, "3  Output", ha="center", fontsize=13, weight="bold")
    # 1 entrada
    a = imagen(0.45, 2.35, 2.1, 3.1)
    a.imshow(img, cmap="gray")
    a.axis("off")
    base.text(1.5, 2.12, "full mammogram\nlong side 1,536 px", ha="center", va="top", fontsize=9.5)
    # 2.1 deteccion
    caja(3.3, 2.15, 4.6, 3.3, azul, 0.0)
    base.text(5.6, 5.12, "2.1  Detection", ha="center", fontsize=11.5, weight="bold", color=azul)
    for k in range(4):
        y = 4.55 - k * 0.5
        base.add_patch(Rectangle((3.5, y), 1.9, 0.38, fc="white", ec=azul, lw=1))
        base.text(4.45, y + 0.19, f"Faster R-CNN #{k + 1}", ha="center", va="center", fontsize=8.5)
    base.text(4.45, 2.6, "EfficientNet-B5\n(Mammo-CLIP)", ha="center", va="center", fontsize=8.5, color=gris)
    for k in range(4):
        flecha(5.45, 4.74 - k * 0.5, 5.85, 3.7, azul)
    base.add_patch(Rectangle((5.9, 3.2), 1.85, 1.0, fc="white", ec=azul, lw=1))
    base.text(6.82, 3.7, "Platt + WBF\nthreshold at\n1 FP/image", ha="center", va="center", fontsize=8.5)
    base.text(5.6, 2.32, "sensitivity at 0.75 and 1 FP/img, FROC AUC", ha="center", fontsize=8.5, color="#1565c0", style="italic")
    # 2.2 segmentacion
    caja(8.1, 2.15, 4.5, 3.3, azul, 0.0)
    base.text(10.35, 5.12, "2.2  Segmentation", ha="center", fontsize=11.5, weight="bold", color=azul)
    x0, x1, y0, y1 = it["rec"]
    b_ = imagen(8.3, 2.65, 1.75, 2.2)
    b_.imshow(img, cmap="gray")
    P._caja(b_, s["caja"], "#ff1010", lw=1.6)
    b_.set_xlim(x0, x1)
    b_.set_ylim(y1, y0)
    b_.axis("off")
    base.text(9.17, 2.5, "window 3$\\times$box\n512$\\times$512 px", ha="center", va="top", fontsize=8.5)
    flecha(10.1, 3.75, 10.45, 3.75, azul)
    base.add_patch(Rectangle((10.5, 3.15), 1.95, 1.2, fc="white", ec=azul, lw=1))
    base.text(11.47, 3.75, "U-Net\nEfficientNet-B5\n4 seeds, averaged", ha="center", va="center", fontsize=8.5)
    base.text(10.35, 2.32, "Dice, HD95", ha="center", fontsize=8.5, color="#1565c0", style="italic")
    flecha(2.75, 3.9, 3.3, 3.9)
    flecha(7.9, 3.7, 8.1, 3.7)
    flecha(12.6, 3.75, 13.0, 3.75)
    # 3 salida
    c_ = imagen(13.25, 2.65, 2.35, 2.75)
    c_.imshow(img, cmap="gray")
    c_.contourf(s["x"], s["y"], s["mascara"].astype(float), levels=[0.5, 1.5], colors=["#ffd000"], alpha=0.35)
    c_.contour(s["x"], s["y"], s["mascara"].astype(float), levels=[0.5], colors=["#ffd000"], linewidths=1.5)
    P._caja(c_, s["caja"], "#ff1010", lw=1.4)
    c_.set_xlim(x0, x1)
    c_.set_ylim(y1, y0)
    c_.axis("off")
    base.text(14.42, 2.5, f"box, score {s['score']:.2f}\nand contour", ha="center", va="top", fontsize=9)
    # entrenamiento
    caja(3.05, 0.15, 9.75, 1.55, verde)
    base.text(3.25, 1.45, "Training data", fontsize=10.5, weight="bold", color=verde, va="center")
    base.text(3.25, 0.85, "CBIS-DDSM (film): boxes + expert contours", fontsize=9, va="center")
    base.text(3.25, 0.45, "VinDr-Mammo (digital): 989 mass boxes only", fontsize=9, va="center")
    base.add_patch(Rectangle((8.35, 0.35), 1.6, 0.7, fc="white", ec=verde, lw=1))
    base.text(9.15, 0.7, "SAM ViT-L\n(box prompt)", ha="center", va="center", fontsize=8.5)
    base.text(10.1, 0.7, "pseudo-masks\n(945 kept)", ha="left", va="center", fontsize=8.5)
    flecha(7.6, 0.55, 8.35, 0.65, verde)
    flecha(5.0, 1.0, 5.0, 2.15, verde, "--")
    flecha(10.6, 1.05, 11.2, 3.15, verde, "--")
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=None)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    figura_froc(a.out / "froc.png")
    print("froc.png", flush=True)
    P = _modulo("p9_figuras")
    P.VAL, P.MIEMBROS = E4 / "val", MIEMBROS
    gpu = a.gpu if a.gpu is not None else P.gpu_mas_libre()
    if gpu not in (0, 1, 2, 3):
        raise SystemExit("solo las GPU 0-3")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    from massfeat.autonomo import cascada_val as C
    from massfeat.autonomo import evaluar_seg as S
    from massfeat.autonomo import factores_digital as F
    from massfeat.detection import detector

    device = "cuda:0"
    bases = P.cargar_bases(device)
    regla_propia(P, bases)
    campeon_seg = bases["cbis"]["cv"].modelo
    cand_seg = S.conjunto([S.cargar_modelo(P.SAML / f"saml_s{k}" / "best.pt", device) for k in (1, 2, 3, 4)])
    items = []
    for base in P.BASES:
        b = bases[base]
        g = P.dice_guardado(base, b["rol"])
        for tipo, (i, j, k) in P.elegir(b["roles"], [len(x) for x in b["gts"]], g["hallada"]).items():
            ds = detector.DetectionDataset(b["cache"], b["filas"].iloc[[i]].to_dict("records"), train=False)
            gt = b["gts"][i][j].copy()
            imagen = ds[0][0][0].numpy()
            items.append({"base": base, "tipo": tipo, "i": i, "id": b["ids"][i], "gt": gt, "imagen": imagen, "rec": P._recorte(gt, imagen.shape),
                          "dice_campeon": float(g["campeon"][k]), "dice_candidato": float(g["candidato"][k])})
            print(f"elegida {base} {tipo} {b['ids'][i]} Dice campeon {g['campeon'][k]:.3f} propuesto {g['candidato'][k]:.3f}", flush=True)
    for base in P.BASES:
        b = bases[base]
        full = F.fundir_conjunto(MIEMBROS, b["carpeta"], b["rol"], None, platt=b["platt"])
        full = C.reajustar(full, b["cv"], 0.5, 1.0, C.CONTEXTO_REPORTE, True, 0.5)
        for it in (x for x in items if x["base"] == base):
            for sis, preds, umbral, modelo, guardado in (("campeon", b["pred_campeon"], b["umbral_campeon"], campeon_seg, it["dice_campeon"]),
                                                          ("candidato", full, b["umbral_ev10"], cand_seg, it["dice_candidato"])):
                caja, score, acierta = P.deteccion_mayor(preds[it["i"]], b["gts"][it["i"]], umbral)
                s = {"caja": caja, "score": score, "acierta": acierta, "dice_guardado": guardado}
                if caja is not None:
                    m = P.mascara_de_caja(b["cv"], it["i"], caja, modelo, device)
                    s |= {"mascara": m["mascara"], "gt_mask": m["gt"], "x": m["x"], "y": m["y"]}
                    print(f"{sis} {base} {it['tipo']} acierta {acierta} Dice guardado {guardado:.4f} recalculado {m['dice'] if acierta else 0:.4f}", flush=True)
                it[sis] = s
    figura_cualitativa(items, P, a.out / "qualitative.png")
    flujo = next(x for x in items if x["base"] == "tompei" and x["tipo"] == "hallada")
    figura_flujo(flujo, P, a.out / "workflow_simple.png")  # el flujo del paper lo dibuja e3_figuras2.py
    (a.out / "e3_figuras.json").write_text(json.dumps([{k: it[k] for k in ("base", "tipo", "id", "dice_campeon", "dice_candidato")} for it in items], indent=1))
    print("TERMINADO", flush=True)


if __name__ == "__main__":
    main()
