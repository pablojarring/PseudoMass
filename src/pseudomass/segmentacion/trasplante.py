"""Apuesta A10: trasplante de masas de pelicula (CBIS, con mascara) a tejido digital normal (VinDr) para el segmentador.

El segmentador solo ha visto fondo de pelicula. En digital externa (TOMPEI) su error con caja anotada es sobre-segmentar
(precision 0,74) en masas de poco contraste. No hay mascaras digitales para entrenar, pero si mamografias digitales
normales (VinDr, BI-RADS 1-2, sin masas). Modelo aditivo de la lesion: la masa anade atenuacion sobre el tejido, asi que

    exceso = w * (LP_sigma(parche) - fondo_sin_masa(parche))        (w: mascara dilatada con borde suave)
    trasplante = fondo_digital + gamma * exceso                     (misma mascara como objetivo)

`LP_sigma` quita el grano de la pelicula (la textura fina la pone el fondo digital) y `gamma` < 1 imita el menor
contraste de las masas en digital. Control del atajo: `ingenuo` (pegar los pixeles de la mascara tal cual).

    python -m pseudomass.segmentacion.trasplante preparar --n 800
    python -m pseudomass.segmentacion.entrenar_seg --nombre trahd_s1 --fuente hd --aug base --p-trasplante 0.5 ...

Solo usa `official_split == training` de VinDr y `train` de CBIS.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pseudomass.segmentacion import entrenar_seg as T
from pseudomass import rutas

FONDOS = rutas.derivados("vindr_fondos_1536_c45")


# --- banco de fondos digitales normales -----------------------------------------------------------
def _fondo(job):
    """Ventana (como las de las masas: `size` px, `context` veces la caja) centrada en tejido de una mamografia normal."""
    import cv2
    import pydicom
    from pydicom.pixels import apply_voi_lut

    from pseudomass.datos.patches import _crop, _normalise

    path, (alto, ancho), size, context, semilla = job
    ds = pydicom.dcmread(path)
    image = apply_voi_lut(ds.pixel_array, ds).astype(np.float32)
    if ds.PhotometricInterpretation == "MONOCHROME1":
        image = image.max() - image
    norm = _normalise(image)
    rng = np.random.default_rng(semilla)
    ys, xs = np.nonzero(norm[::8, ::8] > 0.05)
    if len(ys) < 50:
        return None
    side = max(int(round(max(alto, ancho) * context)), 64)
    mejor, frac = None, -1.0
    for _ in range(6):  # el centro con mas mama dentro de la ventana
        k = int(rng.integers(len(ys)))
        cy, cx = int(ys[k]) * 8, int(xs[k]) * 8
        p = _crop(norm, cy - side // 2, cx - side // 2, side)
        f = float((p[::8, ::8] > 0.05).mean())
        if f > frac:
            mejor, frac = p, f
        if f >= 0.8:
            break
    if frac < 0.5:
        return None
    return (cv2.resize(mejor, (size, size), interpolation=cv2.INTER_AREA) * 65535.0).astype(np.uint16)


def preparar(n: int = 800, semilla: int = 0, workers: int = 24, salida: Path = FONDOS) -> dict:
    """`salida/fondos.npz` con `n` ventanas de mamografias normales (BI-RADS 1-2, sin masas) de VinDr training."""
    import pandas as pd

    from pseudomass.config import Paths

    paths = Paths.load()
    idx = pd.read_csv(paths.datasets["vindr_detection_1280"] / "index.csv", keep_default_na=False)
    if not (idx[idx.role.isin(["train", "val"])].official_split == "training").all():
        raise RuntimeError("roles train/val de VinDr fuera de `training`")
    ent = idx[idx.official_split == "training"]
    normales = ent[(ent.n_masses == 0) & ent.breast_birads.isin(["BI-RADS 1", "BI-RADS 2"]) & (ent.role == "train")]
    # tamanos de caja: los de las masas reales de VinDr training (px originales del mismo equipo)
    cajas = [(m["box"][3] - m["box"][1], m["box"][2] - m["box"][0]) for ms in ent[ent.n_masses > 0].masses for m in json.loads(ms)]
    rng = np.random.default_rng(semilla)
    filas = normales.sample(n=min(int(n * 1.15), len(normales)), random_state=semilla)
    raiz = paths.datasets["vindr_mammo"] / "images"
    jobs = [(str(raiz / r.study_id / f"{r.image_id}.dicom"), cajas[int(rng.integers(len(cajas)))], T.HD_SIZE, T.HD_CONTEXT, int(rng.integers(2**31)))
            for r in filas.itertuples()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(_fondo, jobs, chunksize=4))
    ok = [i for i, r in enumerate(res) if r is not None][:n]
    salida.mkdir(parents=True, exist_ok=True)
    np.savez(salida / "fondos.npz", images=np.stack([res[i] for i in ok]))
    filas.iloc[ok][["study_id", "image_id", "breast_birads", "breast_density"]].to_csv(salida / "index.csv", index=False)
    resumen = {"n": len(ok), "pedidos": len(jobs), "descartados": len(jobs) - sum(r is not None for r in res), "cajas_vindr": len(cajas),
               "densidad": filas.iloc[ok].breast_density.value_counts().to_dict()}
    (salida / "preparar.json").write_text(json.dumps(resumen, indent=1))
    print("TERMINADO preparar", json.dumps(resumen), flush=True)
    return resumen


def cargar_fondos(carpeta: Path = FONDOS) -> np.ndarray:
    with np.load(carpeta / "fondos.npz") as d:
        return d["images"]


# --- composicion ----------------------------------------------------------------------------------
def fondo_sin_masa(im: np.ndarray, tg: np.ndarray, dilatar: int = 8, lado: int = 64, iteraciones: int = 400) -> np.ndarray:
    """Tejido que habria sin la masa: interpolacion armonica (membrana, ecuacion de Laplace) de la mascara dilatada desde su
    contorno, a baja resolucion. Es la solucion de Poisson con gradiente guia nulo; el relleno de Telea oscilaba +-0,13."""
    import cv2

    h, w = im.shape
    m = cv2.dilate((tg > 0).astype(np.uint8), np.ones((2 * dilatar + 1, 2 * dilatar + 1), np.uint8))
    peq = cv2.resize(im, (lado, lado), interpolation=cv2.INTER_AREA).astype(np.float32)
    mp = cv2.resize(m, (lado, lado), interpolation=cv2.INTER_AREA) > 0
    if mp.all():
        return np.full_like(im, float(im.mean()))
    f = peq.copy()
    f[mp] = float(peq[cv2.dilate(mp.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~mp].mean())  # anillo
    for _ in range(iteraciones):  # Jacobi; borde de la imagen con condicion de Neumann
        p = np.pad(f, 1, mode="edge")
        f[mp] = (0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]))[mp]
    return cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)


def peso_suave(tg: np.ndarray, dilatar: int = 6, sigma: float = 4.0) -> np.ndarray:
    import cv2

    m = cv2.dilate((tg > 0).astype(np.float32), np.ones((2 * dilatar + 1, 2 * dilatar + 1), np.uint8))
    return cv2.GaussianBlur(m, (0, 0), sigma)


def trasplantar(im: np.ndarray, tg: np.ndarray, fondo: np.ndarray, gamma: float = 1.0, sigma_lp: float = 1.0, modo: str = "aditivo") -> np.ndarray:
    """Masa de `im` (mascara `tg`) sobre el tejido `fondo` (todo float32 en [0, 1], mismo tamano)."""
    import cv2

    if not tg.any():
        return fondo.astype(np.float32)
    if modo == "ingenuo":
        return np.where(tg > 0, im, fondo).astype(np.float32)
    base = cv2.GaussianBlur(im, (0, 0), sigma_lp) if sigma_lp > 0 else im
    exceso = peso_suave(tg) * (base - fondo_sin_masa(im, tg))
    return np.clip(fondo + gamma * exceso, 0.0, 1.0).astype(np.float32)


def gamma_visible(im: np.ndarray, tg: np.ndarray, fondo: np.ndarray, u: float, cnr_min: float = 1.0, cnr: tuple[float, float] = (1.5, 4.0)):
    """Ganancia del exceso para que la masa sea tan visible sobre el tejido digital como lo era en pelicula.

    CNR = exceso medio dentro de la mascara / desviacion del tejido alrededor. Se pide CNR_digital = u * CNR_pelicula,
    acotado a `cnr`, luego gamma = CNR_digital * sigma(fondo digital) / exceso. Devuelve None (no trasplantar) si la masa apenas destaca
    en pelicula (CNR < `cnr_min`: el trasplante seria una mascara sin masa, ruido de etiqueta) o si toca el borde de la placa.
    """
    import cv2

    m = tg > 0
    if not m.any() or m.all():
        return None
    ys, xs = np.nonzero(m)
    r = max(int(0.25 * max(np.ptp(ys), np.ptp(xs))), 8)
    zona = cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)
    anillo = zona & ~m
    if anillo.sum() < 50 or float((im[zona] < 0.02).mean()) > 0.02:
        return None
    if float((fondo[zona] < 0.05).mean()) > 0.05:  # el recorte del fondo cae fuera de la mama
        return None
    s_pel, s_dig = float(im[anillo].std()), float(fondo[zona].std())
    senal = float((im - fondo_sin_masa(im, tg))[m].mean())
    if s_pel < 1e-4 or senal / s_pel < cnr_min:
        return None
    return min(float(np.clip(u * senal / s_pel, *cnr)) * s_dig / senal, 4.0)  # CNR acotado; ganancia <= 4 (no amplificar el grano)


class DatasetTrasplante(T.DatasetEscala):
    """`DatasetEscala` que, con probabilidad `p`, pone la masa sobre un fondo digital normal del banco."""

    def __init__(self, images, targets, fondos: np.ndarray, p: float = 0.5, modo: str = "aditivo", gamma: tuple[float, float] = (0.6, 1.2),
                 sigma_lp: tuple[float, float] = (0.5, 1.5), p_negativo: float = 0.0, **kw):
        super().__init__(images, targets, **kw)
        self.fondos, self.p, self.modo, self.gamma, self.sigma_lp, self.hechos = fondos, p, modo, gamma, sigma_lp, 0
        self.p_negativo = p_negativo  # contrafactual digital: tejido normal de VinDr con objetivo vacio

    def muestra(self, i: int, epoch: int):
        rng = np.random.default_rng([self.seed, epoch, i])
        k = float(np.exp(rng.uniform(np.log(self.k_min), np.log(self.k_max)))) if self.aug == "escala" else 1.0
        total = self.images[i].shape[0]
        lado = min(int(round(T.CROP * k * self.f)), total)
        lo, hi = T.limites_desplazamiento(lado, total, T.caja_central(total, self.f))
        top, left = (int(v) for v in rng.integers(lo, hi + 1, size=2))
        im, tg = T.recortar(self.images[i], self.targets[i], top, left, lado)
        r = int(rng.integers(0, 4))
        im, tg = np.rot90(im, r), np.rot90(tg, r)
        if rng.random() < 0.5:
            im, tg = im[:, ::-1], tg[:, ::-1]
        im, tg = np.ascontiguousarray(im, np.float32), np.ascontiguousarray(tg, np.float32)
        rt = np.random.default_rng([self.seed, epoch, i, 7])  # flujo aparte: no altera el resto del aumento
        if self.p_negativo > 0 and rt.random() < self.p_negativo:
            for _ in range(4):
                fb = self.fondos[int(rt.integers(len(self.fondos)))]
                ft, fl = (int(v) for v in rt.integers(0, fb.shape[0] - lado + 1, size=2))
                fondo, _ = T.recortar(fb, np.zeros(fb.shape, np.uint8), ft, fl, lado)
                if float((fondo < 0.05).mean()) < 0.05:  # recorte dentro de la mama
                    fondo = np.clip(fondo ** rng.uniform(0.7, 1.4) * rng.uniform(0.9, 1.1), 0, 1)
                    return np.ascontiguousarray(np.rot90(fondo, int(rt.integers(0, 4))), np.float32), np.zeros_like(tg), k
        elif self.p > 0 and rt.random() < self.p:
            u, s_lp = float(rt.uniform(*self.gamma)), float(rt.uniform(*self.sigma_lp))
            for _ in range(4):  # hasta 4 fondos: el recorte debe caer en tejido
                fb = self.fondos[int(rt.integers(len(self.fondos)))]
                ft, fl = (int(v) for v in rt.integers(0, fb.shape[0] - lado + 1, size=2))
                fondo, _ = T.recortar(fb, np.zeros(fb.shape, np.uint8), ft, fl, lado)
                fondo = np.rot90(fondo, int(rt.integers(0, 4)))
                fondo = np.ascontiguousarray(fondo[:, ::-1] if rt.random() < 0.5 else fondo, np.float32)
                g = gamma_visible(im, tg, fondo, u)  # tambien decide el control ingenuo: mismas muestras en los dos modos
                if g is not None:
                    im = trasplantar(im, tg, fondo, g, s_lp, self.modo)
                    self.hechos += 1
                    break
        im = np.clip(im ** rng.uniform(0.7, 1.4) * rng.uniform(0.9, 1.1), 0, 1).astype(np.float32)
        return im, tg, k


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("orden", choices=["preparar", "muestras"])
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.orden == "preparar":
        preparar(a.n)
        return
    # figura de control visual: original / trasplante aditivo / ingenuo / fondo
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    split, images, unions, f = T.cargar_train_val("hd")
    tr = (split.split == "train").to_numpy()
    fondos = cargar_fondos()
    fig, ax = plt.subplots(4, 6, figsize=(18, 12))
    for c in range(6):
        fila = []
        for modo, p in (("aditivo", 0.0), ("aditivo", 1.0), ("ingenuo", 1.0)):
            ds = DatasetTrasplante(images[tr], unions[tr], fondos, p=p, modo=modo, aug="base", seed=1, f=f)
            fila.append(ds.muestra(c * 37 + 5, 1))
        for r, (im, tg, _) in enumerate(fila):
            ax[r, c].imshow(im, cmap="gray", vmin=0, vmax=1)
            ax[r, c].contour(tg, [0.5], colors="r", linewidths=0.5)
        ax[3, c].imshow(fila[1][0], cmap="gray", vmin=0, vmax=1)
        for r, t in enumerate(("original (pelicula)", "trasplante aditivo", "pegado ingenuo", "trasplante sin contorno")):
            ax[r, c].set_title(t, fontsize=9), ax[r, c].axis("off")
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print("figura", a.out)


if __name__ == "__main__":
    main()
