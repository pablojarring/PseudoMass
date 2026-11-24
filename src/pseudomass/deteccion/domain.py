"""Acercar VinDr-Mammo (digital) a CBIS-DDSM (pelicula digitalizada) - bucle 3, exp016.

exp013 mostro que sumar VinDr al entrenamiento del detector apenas ayuda (~+0,01
de sensibilidad media) cuando la curva de aprendizaje de CBIS predice ~+0,065
para la misma cantidad de datos del mismo tipo. La hipotesis es que la diferencia
de adquisicion se come el beneficio. Medido sobre la cache del detector (150
imagenes de entrenamiento de cada base, VinDr llevada a la escala del modelo):

*   **Tono.** CBIS concentra el tejido en 0,5-0,65; VinDr en 0,3-0,4.
*   **Espectro.** VinDr tiene mas energia en todas las frecuencias, sobre todo en
    las medias (bordes y estructura fina mas nitidos); CBIS es mas suave, con un
    piso de ruido de grano en las altas.

Tres transformaciones de VinDr, de menos a mas fisicas, aplicadas al vuelo en el
entrenamiento:

*   ``iss``: estandarizacion de la escala de intensidad por puntos de referencia
    del histograma (Nyul-Udupa), la tecnica que mas mejoro la generalizacion entre
    equipos en Garrucho et al. (2022). Se aprende la referencia en CBIS.
*   ``film``: ``iss`` + compresion del contraste local (latitud de la pelicula) +
    desenfoque gaussiano (respuesta del digitalizador) + grano proporcional a la
    raiz de la senal + cuantizacion a 12 bits. Los tres parametros se ajustan para
    que el espectro de potencia de VinDr transformado se parezca al de CBIS.
*   ``fda``: Fourier Domain Adaptation (Yang y Soatto, 2020): se cambia la
    amplitud de las bajas frecuencias de VinDr por la de una mamografia de CBIS al
    azar, sin entrenar nada.

Cuanto se cierra la brecha se mide con un clasificador de dominio (CBIS frente a
VinDr) sobre recortes de tejido: AUC 0,5 = indistinguibles.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

LANDMARKS = np.array([1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 98, 99], float)
BREAST = 0.02  # por debajo es fondo en las dos caches (normalizadas por percentiles de la mama)
STATE_FILE = "domain_reference.json"


# --- piezas --------------------------------------------------------------------
def breast_quantiles(image: np.ndarray) -> np.ndarray:
    sample = image[::4, ::4]
    tissue = sample[sample > BREAST]
    if tissue.size < 100:
        tissue = sample.ravel()
    return np.percentile(tissue, LANDMARKS)


def standardise(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Mapa lineal a trozos de los puntos de referencia de la imagen a los de la referencia."""
    source = np.maximum.accumulate(breast_quantiles(image) + np.arange(len(LANDMARKS)) * 1e-6)
    xs = np.concatenate([[0.0], source, [1.0]])
    ys = np.concatenate([[0.0], reference, [1.0]])
    out = np.interp(image, xs, ys).astype(np.float32)
    out[image <= BREAST] = image[image <= BREAST]
    return out


def film(image: np.ndarray, reference: np.ndarray, rng, sigma: float, grain: float,
         detail: float = 1.0, base_sigma: float = 32.0) -> np.ndarray:
    """Pelicula digitalizada simulada: tono de CBIS, menos contraste local, desenfoque, grano y 12 bits.

    `detail` < 1 comprime el detalle alrededor de un fondo suavizado (sigma `base_sigma`):
    la latitud de la pelicula aplana el contraste local sin cambiar el tono global.
    """
    import cv2

    out = standardise(image, reference)
    if detail != 1.0:
        base = cv2.GaussianBlur(out, (0, 0), base_sigma)
        out = base + detail * rng.uniform(0.9, 1.1) * (out - base)
    if sigma > 0:
        out = cv2.GaussianBlur(out, (0, 0), max(0.05, sigma * rng.uniform(0.8, 1.2)))
    if grain > 0:
        noise = rng.standard_normal(out.shape).astype(np.float32) * grain * rng.uniform(0.8, 1.2)
        out = out + noise * np.sqrt(np.clip(out, 0, 1))
    out = np.round(np.clip(out, 0, 1) * 4095.0) / 4095.0
    out[image <= BREAST] = 0.0
    return out.astype(np.float32)


def fda(image: np.ndarray, target: np.ndarray, beta: float) -> np.ndarray:
    """Cambia la amplitud de las bajas frecuencias de `image` por la de `target` (Yang y Soatto, 2020)."""
    import cv2

    h, w = image.shape
    target = cv2.resize(target, (w, h), interpolation=cv2.INTER_AREA)
    fs, ft = np.fft.fft2(image), np.fft.fft2(target)
    amp_s, pha_s = np.abs(fs), np.angle(fs)
    amp_t = np.abs(ft)
    amp_s, amp_t = np.fft.fftshift(amp_s), np.fft.fftshift(amp_t)
    b = max(1, int(np.floor(min(h, w) * beta)))
    cy, cx = h // 2, w // 2
    amp_s[cy - b : cy + b, cx - b : cx + b] = amp_t[cy - b : cy + b, cx - b : cx + b]
    amp_s = np.fft.ifftshift(amp_s)
    out = np.real(np.fft.ifft2(amp_s * np.exp(1j * pha_s))).astype(np.float32)
    out = np.clip(out, 0, 1)
    out[image <= BREAST] = 0.0
    return out


# --- referencia aprendida en CBIS ---------------------------------------------------
def _load(cache: Path, image_id: str) -> np.ndarray:
    return np.load(Path(cache) / f"{image_id}.npy").astype(np.float32) / 65535.0


def _crop_tissue(image: np.ndarray, size: int = 256):
    ys, xs = np.nonzero(image > BREAST)
    if len(ys) == 0:
        return None
    cy, cx = int(ys.mean()), int(xs.mean())
    crop = image[max(0, cy - size // 2) : cy + size // 2, max(0, cx - size // 2) : cx + size // 2]
    return crop if crop.shape == (size, size) else None


def radial_log_power(crop: np.ndarray) -> np.ndarray:
    f = np.abs(np.fft.fftshift(np.fft.fft2(crop - crop.mean()))) ** 2
    n = crop.shape[0]
    yy, xx = np.indices(f.shape)
    r = np.hypot(yy - n // 2, xx - n // 2).astype(int)
    radial = np.bincount(r.ravel(), f.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    return np.log10(radial[1 : n // 2] + 1e-12)


def fit_reference(cbis_cache: Path, vindr_cache: Path, n: int = 120, seed: int = 0,
                  vindr_scale: float = 1536 / 1280) -> dict:
    """Puntos de referencia del histograma de CBIS y sigma/grano que igualan el espectro.

    Solo usa imagenes de entrenamiento de las dos bases. VinDr se compara a la escala
    a la que la ve el detector (su cache de 1.280 se amplia a 1.536), pero la
    transformacion se aplica a la cache: sigma se expresa en pixeles de la cache de VinDr.
    """
    import cv2
    import pandas as pd

    rng = np.random.default_rng(seed)
    cb = pd.read_csv(Path(cbis_cache) / "index.csv", keep_default_na=False)
    vd = pd.read_csv(Path(vindr_cache) / "index.csv", keep_default_na=False)
    cb_ids = rng.choice(cb[cb.role == "train"].image_id, n, replace=False)
    vd_ids = rng.choice(vd[vd.role == "train"].image_id, n, replace=False)
    reference = np.mean([breast_quantiles(_load(cbis_cache, i)) for i in cb_ids], axis=0)

    def spectrum(images, scale=1.0):
        out = []
        for im in images:
            if scale != 1.0:
                im = cv2.resize(im, (int(im.shape[1] * scale), int(im.shape[0] * scale)), interpolation=cv2.INTER_LINEAR)
            c = _crop_tissue(im)
            if c is not None:
                out.append(radial_log_power(c))
        return np.mean(out, axis=0)

    cb_spec = spectrum([_load(cbis_cache, i) for i in cb_ids])
    vd_imgs = [_load(vindr_cache, i) for i in vd_ids]
    grid = []
    for detail in (0.4, 0.5, 0.6, 0.7, 0.85, 1.0):
        for sigma in (0.0, 0.6, 1.0, 1.5, 2.2):
            for grain in (0.0, 0.004, 0.008, 0.015):
                r = np.random.default_rng(1)
                imgs = [film(im, reference, r, sigma, grain, detail) for im in vd_imgs[:60]]
                err = float(np.sqrt(np.mean((spectrum(imgs, vindr_scale) - cb_spec) ** 2)))
                grid.append({"detail": detail, "sigma": sigma, "grain": grain, "rmse_logpower": round(err, 4)})
    best = min(grid, key=lambda g: g["rmse_logpower"])
    raw_err = float(np.sqrt(np.mean((spectrum(vd_imgs[:60], vindr_scale) - cb_spec) ** 2)))
    iss_err = float(np.sqrt(np.mean((spectrum([standardise(im, reference) for im in vd_imgs[:60]], vindr_scale)
                                     - cb_spec) ** 2)))
    return {"landmarks": LANDMARKS.tolist(), "reference": reference.round(5).tolist(),
            "sigma": best["sigma"], "grain": best["grain"], "detail": best["detail"], "fda_beta": 0.01,
            "rmse_logpower": {"raw": round(raw_err, 4), "iss": round(iss_err, 4), "film": best["rmse_logpower"]},
            "grid": grid, "n_images": n, "seed": seed}


# --- transformacion al vuelo -----------------------------------------------------
class DomainTransform:
    """Transformacion de una imagen de VinDr hacia CBIS; elige al azar el objetivo de FDA."""

    def __init__(self, kind: str, state: dict, cbis_cache: Path | None = None, cbis_ids=None):
        self.kind, self.state = kind, state
        self.reference = np.array(state["reference"], np.float32)
        self.cbis_cache, self.cbis_ids = cbis_cache, list(cbis_ids) if cbis_ids is not None else []

    def __call__(self, image: np.ndarray, rng) -> np.ndarray:
        if self.kind == "none":
            return image
        if self.kind == "iss":
            return standardise(image, self.reference)
        if self.kind == "film":
            return film(image, self.reference, rng, float(self.state["sigma"]), float(self.state["grain"]),
                        float(self.state.get("detail", 1.0)))
        if self.kind == "fda":
            target = _load(self.cbis_cache, self.cbis_ids[int(rng.integers(len(self.cbis_ids)))])
            return fda(image, target, float(self.state.get("fda_beta", 0.01)) * rng.uniform(0.5, 1.5))
        raise ValueError(f"Transformacion de dominio desconocida: {self.kind}")


def load_state(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --- brecha de dominio -----------------------------------------------------------
def domain_gap(cbis_cache: Path, vindr_cache: Path, state: dict, n: int = 300, seed: int = 7,
               device: str = "cuda", vindr_scale: float = 1536 / 1280) -> dict:
    """AUC de un clasificador CBIS-frente-a-VinDr sobre recortes de tejido, por transformacion.

    Recortes de 224 px (a la escala del detector) dentro de la mama, rasgos DINOv2
    ViT-B/14 congelados (token CLS) y regresion logistica con validacion cruzada
    de 5 pliegues agrupada por imagen. Imagenes de entrenamiento distintas de las del
    ajuste de `fit_reference`.
    """
    import cv2
    import pandas as pd
    import timm
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)
    cb = pd.read_csv(Path(cbis_cache) / "index.csv", keep_default_na=False)
    vd = pd.read_csv(Path(vindr_cache) / "index.csv", keep_default_na=False)
    cb_ids = rng.choice(cb[cb.role == "train"].image_id, n, replace=False)
    vd_ids = rng.choice(vd[vd.role == "train"].image_id, n, replace=False)
    transform = {k: DomainTransform(k, state, cbis_cache, cb[cb.role == "train"].image_id) for k in ("none", "iss", "film", "fda")}

    def crops(image, k=2, size=224):
        ys, xs = np.nonzero(image > 0.1)
        out = []
        for _ in range(20):
            if len(out) == k or len(ys) == 0:
                break
            j = rng.integers(len(ys))
            y, x = ys[j] - size // 2, xs[j] - size // 2
            c = image[max(0, y) : y + size, max(0, x) : x + size]
            if c.shape == (size, size) and (c > BREAST).mean() > 0.9:
                out.append(c)
        return out

    model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]

    def features(patches):
        out = []
        with torch.no_grad():
            for i in range(0, len(patches), 64):
                x = torch.from_numpy(np.stack(patches[i : i + 64])).to(device)[:, None].expand(-1, 3, -1, -1)
                out.append(model((x - mean) / std).float().cpu().numpy())
        return np.concatenate(out)

    cb_patches, cb_groups = [], []
    for g, i in enumerate(cb_ids):
        for c in crops(_load(cbis_cache, i)):
            cb_patches.append(c)
            cb_groups.append(g)
    cb_feat = features(cb_patches)
    results = {}
    for kind, tf in transform.items():
        vd_patches, vd_groups = [], []
        trng = np.random.default_rng(seed + 1)
        for g, i in enumerate(vd_ids):
            im = tf(_load(vindr_cache, i), trng)
            im = cv2.resize(im, (int(im.shape[1] * vindr_scale), int(im.shape[0] * vindr_scale)), interpolation=cv2.INTER_LINEAR)
            for c in crops(im):
                vd_patches.append(c)
                vd_groups.append(n + g)
        x = np.concatenate([cb_feat, features(vd_patches)])
        y = np.r_[np.zeros(len(cb_feat)), np.ones(len(vd_patches))]
        groups = np.r_[cb_groups, vd_groups]
        scores = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(x, y, groups):
            sc = StandardScaler().fit(x[tr])
            clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(x[tr]), y[tr])
            scores[te] = clf.predict_proba(sc.transform(x[te]))[:, 1]
        results[kind] = {"auc": round(float(roc_auc_score(y, scores)), 4), "n_cbis": int(len(cb_feat)),
                         "n_vindr": int(len(vd_patches))}
    return results


def figure(cbis_cache: Path, vindr_cache: Path, state: dict, path: Path, seed: int = 3) -> None:
    """Una mamografia de VinDr con cada transformacion, junto a una de CBIS."""
    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    cb = pd.read_csv(Path(cbis_cache) / "index.csv", keep_default_na=False)
    vd = pd.read_csv(Path(vindr_cache) / "index.csv", keep_default_na=False)
    vid = rng.choice(vd[(vd.role == "train") & vd.is_positive.astype(str).eq("True")].image_id)
    cid = rng.choice(cb[cb.role == "train"].image_id)
    image = _load(vindr_cache, vid)
    panels = [("CBIS-DDSM", _load(cbis_cache, cid))]
    for kind in ("none", "iss", "film", "fda"):
        tf = DomainTransform(kind, state, cbis_cache, cb[cb.role == "train"].image_id)
        panels.append(({"none": "VinDr", "iss": "VinDr + ISS", "film": "VinDr + film", "fda": "VinDr + FDA"}[kind],
                       tf(image, np.random.default_rng(0))))
    fig, axes = plt.subplots(2, len(panels), figsize=(3 * len(panels), 7))
    for ax, (title, im) in zip(axes[0], panels):
        ax.imshow(im, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")
    for ax, (title, im) in zip(axes[1], panels):
        c = _crop_tissue(im, 256)
        if c is not None:
            ax.imshow(c, cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
