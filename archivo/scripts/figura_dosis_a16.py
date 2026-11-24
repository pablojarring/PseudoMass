"""Figura de la curva de dosis de A16 (exp054, eval5): ganancia de Dice de cascada frente a `ev4` segun el numero de pseudo-mascaras.

uso: python scripts/figura_dosis_a16.py <carpeta eval5_ev10> <salida.png>
Solo lee Dice por masa de validacion (cbis_val, tompei_val_ext, cesm_val_ext). IC 95 % con bootstrap pareado por paciente.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BRAZOS = [("octavo", 120), ("cuarto", 239), ("mitad", 478), ("mitadB", 478), ("sam", 956)]
BASES = [("cbis_val", "CBIS-DDSM val (película)"), ("tompei_val_ext", "TOMPEI-CMMD val. externa (digital)"), ("cesm_val_ext", "CDD-CESM val. externa (digital)")]


def media(d, serie: str, brazo: str) -> np.ndarray:
    claves = [k for k in d.files if k.startswith(f"{serie}__{brazo}_s")]
    return np.mean([d[k] for k in claves], 0)


def ic(dif: np.ndarray, grupos: np.ndarray, reps: int = 2000, semilla: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(semilla)
    u, inv = np.unique(grupos, return_inverse=True)
    idx = [np.flatnonzero(inv == k) for k in range(len(u))]
    bs = [dif[np.concatenate([idx[k] for k in rng.integers(0, len(u), len(u))])].mean() for _ in range(reps)]
    return float(dif.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main(carpeta: Path, salida: Path) -> None:
    fig, ejes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (base, titulo) in zip(ejes, BASES):
        d = np.load(carpeta / f"dice_por_masa_{base}.npz", allow_pickle=True)
        for serie, grupos, color, etiqueta, dx in [("cascada_top", "grupos_cascada", "#1f5fa8", "Cascada (detección de mayor puntuación)", -6),
                                                   ("oraculo_3", "grupos_oraculo", "#c2571a", "Caja anotada (ventana 3×)", 6)]:
            ref = media(d, serie, "ev4")
            xs, ys, lo, hi = [0], [0.0], [0.0], [0.0]
            for brazo, n in BRAZOS:
                m, a, b = ic(media(d, serie, brazo) - ref, d[grupos])
                xs.append(n + dx + (14 if brazo == "mitadB" else 0)), ys.append(m), lo.append(m - a), hi.append(b - m)
                print(base, serie, brazo, n, f"{m:+.4f} [{a:+.4f}; {b:+.4f}]")
            orden = np.argsort(xs)
            ax.errorbar(np.array(xs)[orden], np.array(ys)[orden], yerr=[np.array(lo)[orden], np.array(hi)[orden]], fmt="o-", color=color, capsize=3, label=etiqueta)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_title(f"{titulo}\n{len(d['hallada'])} masas", fontsize=11)
        ax.set_xlabel("Cajas digitales de VinDr convertidas en pseudo-máscara (SAM 2.1)")
        ax.set_xticks([0, 120, 239, 478, 956])
        ax.grid(alpha=0.3)
    ejes[0].set_ylabel("Ganancia de Dice frente a 0 pseudo-máscaras\n(4 semillas por punto; IC 95 % por paciente)")
    ejes[0].legend(fontsize=9, loc="upper left")
    fig.suptitle("A16: ¿cuántas cajas digitales hacen falta? La ganancia en digital aparece ya con 120 cajas y no crece de forma distinguible con más (validación; dos mitades disjuntas en 478)", fontsize=12)
    fig.tight_layout()
    salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, dpi=130)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
