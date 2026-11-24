"""A16: pseudo-mascaras digitales de SAM 2.1 con la caja ANOTADA de VinDr como indicacion.

Motivo (14/11): A15 mostro que la brecha del segmentador en digital se cierra con mascaras digitales (+0,041 con caja
anotada en TOMPEI, validacion cruzada), y A14 que SAM 2.1 con la caja exacta segmenta lo digital mejor que el
segmentador de pelicula (0,852 frente a 0,780), aunque no sirve en la cascada porque la caja detectada es imprecisa.
VinDr trae cajas anotadas por radiologos y ninguna mascara: aqui SAM 2.1 convierte esas cajas en mascaras, que entran
al entrenamiento del segmentador con `entrenar_seg --extra`. No se usa ninguna imagen de las bases de evaluacion.

Sale, en la carpeta `--out`:
- `extra_sam.npz`: parches `hd` (1.536 px, contexto 4,5) de VinDr con la pseudo-mascara de SAM recortada a la caja;
- `extra_elipse.npz`: los MISMOS parches con la elipse inscrita en la caja (control: geometria de la caja sin SAM);
- `pseudo_sam.json` y `ejemplos.png`.

Se corre con `.venv-yolo` (Ultralytics).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pseudomass.segmentacion.sam_control import MODELOS, elipse
from pseudomass import rutas

PARCHES_VINDR = rutas.derivados("vindr_parches_1536_c45")
LADO_SAM = 1024  # recorte central del parche de 1.536 px: contexto 3x, como en A14


def limpiar(mascara: np.ndarray, caja) -> np.ndarray:
    """Recorta la mascara a la caja (r0, c0, r1, c1), deja la componente mayor y rellena huecos."""
    from scipy import ndimage

    r0, c0, r1, c1 = (int(np.clip(v, 0, mascara.shape[0])) for v in caja)
    m = np.zeros_like(mascara, bool)
    m[r0:r1, c0:c1] = mascara[r0:r1, c0:c1]
    etiquetas, n = ndimage.label(m)
    if n == 0:
        return m
    m = etiquetas == (int(np.bincount(etiquetas.ravel())[1:].argmax()) + 1)
    return ndimage.binary_fill_holes(m)


def llenado(mascara: np.ndarray, caja) -> float:
    """Area de la mascara / area de la caja (la elipse inscrita da 0,785)."""
    r0, c0, r1, c1 = (float(v) for v in caja)
    return float(mascara.sum() / max((r1 - r0) * (c1 - c0), 1.0))


def aceptar(ll: np.ndarray, minimo: float = 0.35) -> np.ndarray:
    """Se descartan las pseudo-mascaras que llenan poco la caja anotada (SAM segmento otra cosa o casi nada)."""
    return np.asarray(ll) >= minimo


def mascara_en_parche(sam, img: np.ndarray, caja, lado: int = LADO_SAM) -> np.ndarray:
    """Mascara de SAM sobre el recorte central de `lado` px, devuelta en las coordenadas del parche completo."""
    h = img.shape[0]
    o = (h - lado) // 2
    cj = [float(np.clip(v - o, 0, lado)) for v in caja]
    out = np.zeros(img.shape, bool)
    out[o:o + lado, o:o + lado] = sam.mascara(np.ascontiguousarray(img[o:o + lado, o:o + lado]), cj)
    return out


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))


def preparar(out: Path, modelo: str = "sam21_l", device: str = "cuda:0", minimo: float = 0.35, limite: int | None = None) -> dict:
    from pseudomass.segmentacion.sam_control import SamCaja

    out.mkdir(parents=True, exist_ok=True)
    with np.load(PARCHES_VINDR / "parches.npz") as d:
        images, cajas = d["images"][:limite], d["cajas"][:limite]
    sam = SamCaja(MODELOS[modelo], device, medsam=modelo == "medsam", lado=LADO_SAM)
    pseudo = np.zeros(images.shape, bool)
    for i, (im, cj) in enumerate(zip(images, cajas)):
        pseudo[i] = limpiar(mascara_en_parche(sam, im, cj), cj)
        if i % 100 == 0:
            print(f"[pseudo_sam] {i}/{len(images)}", flush=True)
    ll = np.array([llenado(p, c) for p, c in zip(pseudo, cajas)])
    ok = aceptar(ll, minimo)
    eli = np.stack([elipse(c, images.shape[1:]) for c in cajas[ok]])
    np.savez_compressed(out / "extra_sam.npz", images=images[ok], unions=pseudo[ok].astype(np.uint8), cajas=cajas[ok], indices=np.nonzero(ok)[0])
    np.savez_compressed(out / "extra_elipse.npz", images=images[ok], unions=eli.astype(np.uint8), cajas=cajas[ok], indices=np.nonzero(ok)[0])
    res = {"modelo": modelo, "n": int(len(images)), "aceptadas": int(ok.sum()), "minimo_llenado": minimo,
           "llenado_cuartiles": [float(q) for q in np.percentile(ll, [5, 25, 50, 75, 95])],
           "dice_sam_vs_elipse_mediana": float(np.median([_dice(p, e) for p, e in zip(pseudo[ok], eli)]))}
    propio = PARCHES_VINDR / "pseudo.npz"  # pseudo-mascaras del segmentador de pelicula (H2), solo para describir el acuerdo
    if propio.exists() and limite is None:
        with np.load(propio) as z:
            res["dice_sam_vs_segmentador_pelicula_mediana"] = float(np.median([_dice(p, q) for p, q in zip(pseudo[ok], z["pseudo"][ok])]))
    (out / "pseudo_sam.json").write_text(json.dumps(res, indent=1))
    try:
        _figura(images[ok], pseudo[ok], cajas[ok], out / "ejemplos.png")
    except Exception as e:  # la figura no debe tumbar la preparacion
        print("[pseudo_sam] sin figura:", e, flush=True)
    print("TERMINADO preparar", json.dumps(res), flush=True)
    return res


def submuestra(n: int, fraccion: float, semilla: int = 0) -> np.ndarray:
    """Indices (ordenados) de una fraccion fija de los parches: para la curva de dosis."""
    k = int(round(n * fraccion))
    return np.sort(np.random.default_rng(semilla).permutation(n)[:k])


def a_768(images: np.ndarray, unions: np.ndarray, lado_sam: int = LADO_SAM, lado: int = 768) -> tuple[np.ndarray, np.ndarray]:
    """Recorte central (contexto 3x) reducido a `lado` px: formato de `cbis_ddsm_patches` (receta del campeon)."""
    import cv2

    o = (images.shape[1] - lado_sam) // 2
    im = np.stack([cv2.resize(x[o:o + lado_sam, o:o + lado_sam], (lado, lado), interpolation=cv2.INTER_AREA) for x in images])
    un = np.stack([cv2.resize(u[o:o + lado_sam, o:o + lado_sam], (lado, lado), interpolation=cv2.INTER_NEAREST) for u in unions])
    return im, un


def derivar(out: Path, fraccion: float = 0.5) -> dict:
    """De `extra_sam.npz`: `extra_sam_mitad.npz` (dosis) y `extra_sam_768.npz` (otra receta de segmentador)."""
    with np.load(out / "extra_sam.npz") as z:
        images, unions = z["images"], z["unions"]
    sel = submuestra(len(images), fraccion)
    np.savez_compressed(out / "extra_sam_mitad.npz", images=images[sel], unions=unions[sel], indices=sel)
    im, un = a_768(images, unions)
    np.savez_compressed(out / "extra_sam_768.npz", images=im, unions=un)
    res = {"mitad": int(len(sel)), "n_768": int(len(im)), "forma_768": list(im.shape[1:])}
    print("TERMINADO derivar", json.dumps(res), flush=True)
    return res


def dosis(out: Path) -> dict:
    """Curva de dosis anidada sobre la misma permutacion de `submuestra`: octavo < cuarto < mitad, y `mitadB` (el complemento de mitad)."""
    with np.load(out / "extra_sam.npz") as z:
        images, unions = z["images"], z["unions"]
    n = len(images)
    partes = {"octavo": submuestra(n, 0.125), "cuarto": submuestra(n, 0.25), "mitadB": np.setdiff1d(np.arange(n), submuestra(n, 0.5))}
    for nombre, sel in partes.items():
        np.savez_compressed(out / f"extra_sam_{nombre}.npz", images=images[sel], unions=unions[sel], indices=sel)
    res = {k: int(len(v)) for k, v in partes.items()}
    print("TERMINADO dosis", json.dumps(res), flush=True)
    return res


def _figura(images, pseudo, cajas, ruta: Path, n: int = 12) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sel = np.linspace(0, len(images) - 1, n).astype(int)
    fig, ejes = plt.subplots(2, n // 2, figsize=(3 * n // 2, 6))
    for ax, i in zip(ejes.ravel(), sel):
        o = (images.shape[1] - LADO_SAM) // 2
        ax.imshow(images[i][o:-o:2, o:-o:2], cmap="gray")
        ax.contour(pseudo[i][o:-o:2, o:-o:2], levels=[0.5], colors="cyan", linewidths=1)
        r0, c0, r1, c1 = (cajas[i] - o) / 2
        ax.add_patch(plt.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, edgecolor="yellow", linewidth=0.8))
        ax.axis("off")
    fig.suptitle("VinDr: caja anotada (amarillo) y pseudo-mascara de SAM 2.1 (cian)")
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--modelo", default="sam21_l", choices=sorted(MODELOS))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--minimo", type=float, default=0.35)
    ap.add_argument("--limite", type=int)
    ap.add_argument("--dosis", action="store_true", help="solo genera extra_sam_{octavo,cuarto,mitadB}.npz a partir de extra_sam.npz")
    ap.add_argument("--derivar", action="store_true", help="solo genera extra_sam_mitad.npz y extra_sam_768.npz a partir de extra_sam.npz")
    a = ap.parse_args(argv)
    if a.dosis:
        dosis(a.out)
        return
    if a.derivar:
        derivar(a.out)
        return
    preparar(a.out, a.modelo, f"cuda:{a.gpu}", a.minimo, a.limite)


if __name__ == "__main__":
    main()
