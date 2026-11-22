"""Entregable 3 v2: figura general del metodo con el formato de referencia que dio el tutor (1 Input, 2 Proposed Method con 2.1 Detection y
2.2 Segmentation evaluadas por separado, 3 Output; fila de desarrollo arriba y fila de validacion externa con el modelo congelado abajo).
Tambien regenera baselines.png. Solo validacion (CBIS val, TOMPEI/CDD-CESM/INbreast val_ext); nunca lee test.

    PYTHONPATH=src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src .venv/bin/python scripts/e3_figura_resumen.py --out <carpeta> [--gpu N]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import e3_figuras as F3  # noqa: E402
import e3_figuras2 as F2  # noqa: E402

GRIS, NARANJA, AZUL, VERDE = F2.GRIS, F2.NARANJA, F2.AZUL, F2.VERDE
ROSA = "#f4c7d0"


def figura(it_cbis, it_tom, it_cesm, ib, vindr, P, ruta: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    W, H = 17.0, 10.6
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fondo = "#e3efe0"

    def img_caja(x, y, w, h, it, con_mascara=False, recorte=True, sis="candidato"):
        s = it[sis]
        a = F2.mostrar(fig, W, H, x, y, w, h, P._vista(it["imagen"]), it["rec"] if recorte else None)
        if con_mascara and s["caja"] is not None and s["acierta"]:
            a.contourf(s["x"], s["y"], s["mascara"].astype(float), levels=[0.5, 1.5], colors=["#ffd000"], alpha=0.4)
            a.contour(s["x"], s["y"], s["mascara"].astype(float), levels=[0.5], colors=["#ffd000"], linewidths=1.3)
        if s["caja"] is not None and s["acierta"]:
            cj = s["caja"]
            a.add_patch(Rectangle((cj[0], cj[1]), cj[2] - cj[0], cj[3] - cj[1], fc="none", ec="#ff1010", lw=1.2))
        return a

    # cabecera
    ax.add_patch(Rectangle((0.55, 10.0), 16.3, 0.45, fc="#cfd8ea", ec="#8fa1c7", lw=0.8))
    for x, t in ((0.75, "① Input"), (4.05, "② Proposed method"), (13.55, "③ Output")):
        ax.text(x, 10.22, t, fontsize=13, va="center")
    ax.text(0.28, 7.7, "Development (training / validation)", rotation=90, ha="center", va="center", fontsize=11)
    ax.text(0.28, 2.6, "Cross-dataset validation", rotation=90, ha="center", va="center", fontsize=11)

    # ---- fila 1: entrada
    ax.add_patch(Rectangle((0.6, 5.35), 3.2, 4.5, fc="white", ec="k", lw=0.9))
    ax.text(2.2, 9.55, "Development sets", ha="center", fontsize=10.5)
    img_caja(0.8, 7.05, 1.35, 2.2, it_cbis, recorte=False, sis="candidato")
    vim, vcaja, vmask, vrec = vindr
    a = F2.mostrar(fig, W, H, 2.3, 7.05, 1.35, 2.2, vim, vrec)
    a.add_patch(Rectangle((vcaja[1], vcaja[0]), vcaja[3] - vcaja[1], vcaja[2] - vcaja[0], fc="none", ec="#ffd000", lw=1.4))
    ax.text(1.47, 6.95, "CBIS-DDSM\n(film)\n1,116 train +\n202 val. masses\nboxes + contours", ha="center", va="top", fontsize=8.2)
    ax.text(2.97, 6.95, "VinDr-Mammo\n(digital)\n2,394 images\n989 mass boxes\nboxes only", ha="center", va="top", fontsize=8.2)

    # ---- fila 1: metodo
    ax.add_patch(Rectangle((3.95, 5.35), 9.35, 4.5, fc=fondo, ec="#9bbf95", lw=0.9))
    # 2.1
    ax.text(4.15, 9.55, "2.1. Detection (FROC sensitivity, mAP)", fontsize=10.5)
    F2.caja(ax, 4.15, 5.55, 4.75, 3.75, GRIS, alfa=0.0, lw=1.0, ls="--", radio=0.15)
    ax.text(6.52, 9.02, "Detector evaluation (CBIS-DDSM validation)", ha="center", fontsize=9)
    for k, (t, c) in enumerate((("YOLOv11-L/X", "#bcd0f0"), ("RT-DETR-X", "#bcd0f0"), ("Faster R-CNN\n(3 backbones)", "#bcd0f0"))):
        F2.bloque(ax, 4.35, 8.1 - k * 0.72, 1.6, 0.58, t, AZUL, fs=8, fc=c)
    ax.text(5.15, 5.95, "74 detectors\ntrained", ha="center", fontsize=8, color=GRIS)
    F2.flecha(ax, 6.0, 7.65, 6.35, 7.65, AZUL)
    F2.bloque(ax, 6.4, 7.05, 2.3, 1.2, "Ensemble of 10\nFaster R-CNN\n(EfficientNet-B5,\nMammo-CLIP)", AZUL, fs=8, fc="#bcd0f0")
    F2.flecha(ax, 7.55, 7.0, 7.55, 6.75, AZUL)
    F2.bloque(ax, 6.4, 5.75, 2.3, 0.95, "4 detectors kept\n(same accuracy,\n2.4x faster)", AZUL, fs=8, fc="#bcd0f0", peso="bold")
    ax.text(4.3, 5.42, "- Model selection completed before the external evaluation", fontsize=7.6, color=GRIS)
    # 2.2
    ax.text(9.1, 9.55, "2.2. Segmentation (Dice, HD95)", fontsize=10.5)
    F2.caja(ax, 9.1, 5.55, 4.0, 3.75, GRIS, alfa=0.0, lw=1.0, ls="--", radio=0.15)
    ax.text(11.1, 8.85, "Detection-conditioned\nsegmentation", ha="center", fontsize=9.2, va="center")
    ax.add_patch(Polygon([[10.0, 8.25], [12.2, 7.95], [12.2, 6.75], [10.0, 6.45]], closed=True, fc=ROSA, ec="#c97b8b", lw=1))
    ax.text(11.1, 7.35, "U-Net x 4\n(EfficientNet-B5)", ha="center", va="center", fontsize=8.6)
    F2.bloque(ax, 9.35, 5.75, 3.5, 0.55, "trained with film contours + 945 SAM ViT-L\npseudo-masks from the VinDr-Mammo boxes", VERDE, fs=7.6)
    F2.flecha(ax, 11.1, 6.32, 11.1, 6.48, VERDE)
    ax.text(11.1, 6.36, "", fontsize=1)
    F2.flecha(ax, 8.92, 7.4, 9.08, 7.4)
    # salida fila 1
    ax.add_patch(Rectangle((13.45, 5.35), 3.4, 4.5, fc="white", ec="k", lw=0.9))
    ax.text(15.15, 9.55, "Detected and segmented masses", ha="center", fontsize=10)
    img_caja(13.6, 6.2, 1.55, 3.05, it_cbis, con_mascara=True)
    img_caja(15.2, 6.2, 1.55, 3.05, it_cesm, con_mascara=True)
    ax.text(15.15, 5.85, "CBIS-DDSM val. (left), CDD-CESM (right)\nred: detected box; yellow: predicted mask", ha="center", va="center", fontsize=7.6)
    # flecha al modelo congelado
    F2.flecha(ax, 8.6, 5.35, 8.6, 4.75, "k", lw=1.6)
    ax.text(8.75, 5.0, "Frozen framework", fontsize=10, style="italic", va="center")

    # ---- fila 2: entrada externa
    ax.add_patch(Rectangle((0.6, 0.2), 4.1, 4.4, fc="white", ec="k", lw=0.9))
    ax.text(2.65, 4.3, "Independent external validation sets\n(never used for training)", ha="center", va="center", fontsize=9.6)
    img_caja(0.75, 1.15, 1.2, 2.6, it_tom, recorte=False)
    F2.mostrar(fig, W, H, 2.05, 1.15, 1.2, 2.6, ib[0])
    img_caja(3.35, 1.15, 1.2, 2.6, it_cesm, recorte=False)
    ax.text(1.35, 1.0, "TOMPEI-CMMD\n320 masses", ha="center", va="top", fontsize=8)
    ax.text(2.65, 1.0, "INbreast\n32 masses", ha="center", va="top", fontsize=8)
    ax.text(3.95, 1.0, "CDD-CESM\n42 masses", ha="center", va="top", fontsize=8)
    F2.flecha(ax, 4.72, 2.4, 5.0, 2.4)
    # metodo congelado
    ax.add_patch(Rectangle((5.05, 0.2), 7.6, 4.4, fc=fondo, ec="#9bbf95", lw=0.9))
    ax.text(8.85, 4.3, "4 x Faster R-CNN [threshold = 1 FP/image, Platt + WBF]\n+ U-Net (SAM pseudo-masks)", ha="center", va="center", fontsize=9.6)
    img_caja(5.3, 0.55, 3.4, 3.2, it_tom, recorte=False)
    a = img_caja(9.05, 0.55, 3.4, 3.2, it_tom, con_mascara=True)
    ax.text(7.0, 0.38, "2.1: detected box (1,536 px image)", ha="center", fontsize=8)
    ax.text(10.75, 0.38, "2.2: contour in a window of 3x the box", ha="center", fontsize=8)
    F2.flecha(ax, 8.72, 2.2, 9.02, 2.2)
    F2.flecha(ax, 12.67, 2.4, 12.95, 2.4)
    # salida
    ax.add_patch(Rectangle((13.0, 0.2), 3.85, 4.4, fc="white", ec="k", lw=0.9))
    ax.text(14.92, 4.3, "Segmented masses", ha="center", va="center", fontsize=10)
    img_caja(13.25, 1.25, 3.35, 2.75, it_tom, con_mascara=True)
    ax.text(14.92, 0.8, "evaluated separately: Phase 1 (FROC),\nPhase 2 (Dice, HD95) and whole system\n(end-to-end Dice, missed mass = 0)",
            ha="center", va="center", fontsize=7.8)
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=None)
    a = ap.parse_args(argv)
    F2.figura_baselines(a.out / "baselines.png")
    print("baselines.png", flush=True)
    P = F3._modulo("p9_figuras")
    P.VAL, P.MIEMBROS = F2.E4 / "val", F2.MIEMBROS
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu if a.gpu is not None else P.gpu_mas_libre())
    from massfeat.autonomo import cascada_val as C
    from massfeat.autonomo import evaluar_seg as S
    from massfeat.autonomo import factores_digital as FD
    from massfeat.autonomo.externas import evaluar_campeon as EC
    from massfeat.autonomo.externas import inbreast as IB
    from massfeat.detection import detector

    device = "cuda:0"
    bases = P.cargar_bases(device)
    F3.regla_propia(P, bases)
    cand_seg = S.conjunto([S.cargar_modelo(P.SAML / f"saml_s{k}" / "best.pt", device) for k in (1, 2, 3, 4)])
    items = {}
    for base in P.BASES:
        b = bases[base]
        full = C.reajustar(FD.fundir_conjunto(F2.MIEMBROS, b["carpeta"], b["rol"], None, platt=b["platt"]), b["cv"], 0.5, 1.0,
                           C.CONTEXTO_REPORTE, True, 0.5)
        g = P.dice_guardado(base, b["rol"])
        i, j, k = P.elegir(b["roles"], [len(x) for x in b["gts"]], g["hallada"])["hallada"]
        im = detector.DetectionDataset(b["cache"], b["filas"].iloc[[i]].to_dict("records"), train=False)[0][0][0].numpy()
        gt = b["gts"][i][0].copy()
        cj, sc, ac = P.deteccion_mayor(full[i], b["gts"][i], b["umbral_ev10"])
        s = {"caja": cj, "score": sc, "acierta": ac}
        if cj is not None:
            m = P.mascara_de_caja(b["cv"], i, cj, cand_seg, device)
            s |= {"mascara": m["mascara"], "x": m["x"], "y": m["y"]}
        items[base] = {"imagen": im, "gt": gt, "rec": P._recorte(gt, im.shape), "candidato": s}
        print(base, b["ids"][i], "acierta", ac, flush=True)
    filas_ib = EC.cargar_filas(IB.SALIDA)
    filas_ib = filas_ib[filas_ib.role.astype(str).str.startswith("val")].reset_index(drop=True)
    ib = None
    for i in range(len(filas_ib)):
        im, t = detector.DetectionDataset(IB.SALIDA, filas_ib.iloc[[i]].to_dict("records"), train=False)[0]
        if len(t["boxes"]) == 1:
            ib = (P._vista(im[0].numpy()), t["boxes"][0].numpy())
            break
    v = np.load(F2.EXP / "exp054_pseudo_sam" / "saml" / "extra_sam.npz")
    vim, vmask, vcaja = P._vista(v["images"][0].astype(np.float32)), v["unions"][0], v["cajas"][0]
    vrec = (vcaja[1] - (vcaja[3] - vcaja[1]) * 1.2, vcaja[3] + (vcaja[3] - vcaja[1]) * 1.2,
            vcaja[0] - (vcaja[2] - vcaja[0]) * 1.2, vcaja[2] + (vcaja[2] - vcaja[0]) * 1.2)
    figura(items["cbis"], items["tompei"], items["cesm"], ib, (vim, vcaja, vmask, vrec), P, a.out / "overview.png")
    print("TERMINADO", flush=True)


if __name__ == "__main__":
    main()
