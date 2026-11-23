"""Figuras del documento: flujo numerado (Fig. 1), AP por umbral de IoU y FROC (Fig. 2).

Uso (desde BreastMassFeatureExtraction):
    PYTHONPATH=../TESIS/DETECTOR/src .venv/bin/python ../TESIS/DETECTOR/scripts/make_figuras.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from detmax import data, fuse as F, metrics as M
from detmax.cascade import load_final
from massfeat.detection import detector, ensemble

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "latex" / "images"
plt.rcParams.update({"font.size": 8, "font.family": "serif"})


def workflow():
    fig, ax = plt.subplots(figsize=(7.16, 2.0))
    ax.set_xlim(0, 102), ax.set_ylim(0, 30), ax.axis("off")
    boxes = [
        ("1. Input", "Mammogram\nlong side\n1,536 px"),
        ("2.1 Members", "8 Faster R-CNN\nEfficientNet-B5\n(Mammo-CLIP)\n3 YOLOv11-L/X\n1 RT-DETR-X"),
        ("2.2 Mirror TTA", "image +\nhorizontal flip\n= 24 box sets"),
        ("2.3 Calibration", "Platt scaling\nper member\n(validation)"),
        ("2.4 WBF", "IoU 0.55\nweight 1 R-CNN\n0.5 YOLO/DETR"),
        ("2.5 Refinement", "U-Net ConvNeXt-T\n512 px window\nbox = mean of\nmask and det."),
    ]
    w, step = 14.6, 17.3
    for k, (title, body) in enumerate(boxes):
        x = 0.5 + k * step
        ax.add_patch(FancyBboxPatch((x, 5), w, 21, boxstyle="round,pad=0.3", fc="#eef3fb", ec="#2b5aa8", lw=0.8))
        ax.text(x + w / 2, 23.4, title, ha="center", va="center", weight="bold", fontsize=6.8)
        ax.text(x + w / 2, 13.5, body, ha="center", va="center", fontsize=6.2, linespacing=1.15)
        if k < len(boxes) - 1:
            ax.annotate("", xy=(x + step - 0.5, 15.5), xytext=(x + w + 0.5, 15.5), arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.text(51, 1.2, "3. Output: mass boxes with calibrated scores  ->  mAP50-95, mAP50, FROC; boxes feed the segmenter (Dice)",
            ha="center", fontsize=6.8, style="italic")
    fig.savefig(OUT / "workflow.pdf", bbox_inches="tight")
    fig.savefig(OUT / "workflow.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def curves():
    g = data.gts("test")
    old = ensemble.load_fused("exp020_conjunto_final")["test"]
    raw = F.load_members()
    single = F.fuse(raw, ["frcnn:exp022_top2_s3"], {}, "test", 0.55)
    final = load_final("conjunto_heterogeneo")["test"]
    runs = [("Best single detector (Faster R-CNN, Mammo-CLIP)", single, "#999999", "--"),
            ("Previous ensemble (3 Faster R-CNN, WBF)", old, "#e08a2c", "-."),
            ("Proposed heterogeneous ensemble + mask refinement", final, "#2b5aa8", "-")]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3))
    for name, p, c, ls in runs:
        aps = [M.ap_coco(p, g, t) for t in M.IOUS]
        axes[0].plot(M.IOUS, aps, ls, color=c, marker="o", ms=2.5, lw=1.1, label=name)
        gt_best, fp_scores = detector.froc_inputs(p, g, "center")
        fp_scores = np.concatenate(fp_scores)
        fps = np.logspace(np.log10(0.05), np.log10(4), 60)
        axes[1].plot(fps, [detector.sensitivity_at(gt_best, fp_scores, len(p), f) for f in fps], ls, color=c, lw=1.1)
    axes[0].set_xlabel("IoU threshold"), axes[0].set_ylabel("AP (test)"), axes[0].grid(alpha=0.3)
    axes[0].set_title("(a) AP per IoU threshold", fontsize=8)
    axes[1].set_xscale("log"), axes[1].set_xlabel("False positives per image"), axes[1].set_ylabel("Sensitivity (test)")
    axes[1].set_title("(b) FROC", fontsize=8), axes[1].grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=5.8, loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "results.pdf", bbox_inches="tight")
    fig.savefig(OUT / "results.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    workflow()
    curves()
    print("figuras en", OUT)
