"""Apuestas A5-A7: adaptar SIN entrenar la entrada digital (o las BatchNorm) a detectores entrenados en pelicula.

Cada variante cambia solo lo que el detector ve de TOMPEI `val_ext` (CBIS val no se toca: Platt y umbral siguen
fijados alli) y se mide en dos grupos de cuatro Faster R-CNN EfficientNet-B5 Mammo-CLIP: `EV` (entrenados con cajas
de VinDr, H4) y `SV` (sin VinDr ni Cutout: el detector "solo pelicula").

    A5 `adabn`      BatchNorm re-estimadas con las imagenes de val_ext, sin etiquetas (transductivo; Li et al. 2018)
    A6 `s_k_m`      curva en S (pelicula, H&D) o S inversa; `igualar`: histograma de mama igualado a CBIS train
    A7 `fda_b`      amplitud de baja frecuencia de una imagen de CBIS train (Yang y Soatto 2020)
    diagnostico     desenfoque, ruido y submuestreo (por que Cutout protege en digital)

    python -m pseudomass.estudios.apuestas_dominio predecir --out DIR --gpu 2 --parte 0 --de 2
    python -m pseudomass.estudios.apuestas_dominio tabla --out DIR
    python -m pseudomass.estudios.apuestas_dominio dice --out DIR --gpu 2 --variantes adabn fda_0.01

Solo validacion (guardas de `cascada_val` y `evaluar_campeon`).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from pseudomass import rutas
from pseudomass.deteccion import factores_digital as F

BASE = rutas.experimento("exp041_factores_digital")
GRUPOS = {
    "EV": ["exp017_g2_05_5a29ab1d", "exp017_g3_07_db1f1c00", "exp022_top3_s2", "exp022_top3_s3"],
    "SV": ["exp017_g3_04_2a2206b5", "exp022_top2_s2", "exp022_top2_s3", "exp012_det_effb5_mammoclip"],
}


# --- transformaciones de la imagen (float32 en [0, 1], fondo 0) -----------------------------------
def curva_s(x: np.ndarray, k: float, m: float = 0.5) -> np.ndarray:
    """Curva sigmoide en escala logit: `m` va a 0,5; k > 1 da forma de S (pelicula), k < 1 la inversa. 0 -> 0, 1 -> 1."""
    x = np.clip(x, 0.0, 1.0).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = ((1.0 - x) / x * (m / (1.0 - m))) ** k
    return np.where(x <= 0, 0.0, 1.0 / (1.0 + r)).astype(np.float32)


def cuantiles_mama(x: np.ndarray, n: int = 512) -> np.ndarray:
    v = x[::4, ::4]
    v = v[v > 0]
    return np.quantile(v, np.linspace(0, 1, n)).astype(np.float32) if v.size > 100 else np.linspace(0, 1, n, dtype=np.float32)


def igualar(x: np.ndarray, ref_q: np.ndarray) -> np.ndarray:
    """Lleva el histograma de la mama (x > 0) al de referencia; el fondo queda en 0."""
    q = cuantiles_mama(x, len(ref_q))
    q = np.maximum.accumulate(q + np.arange(len(q), dtype=np.float32) * 1e-7)
    return np.where(x > 0, np.interp(x, q, ref_q), 0.0).astype(np.float32)


def _lado(x: np.ndarray) -> int:
    cols = x[::8, ::8].sum(0)
    return 0 if (cols * np.arange(len(cols))).sum() / max(cols.sum(), 1e-6) < len(cols) / 2 else 1


def fda(x: np.ndarray, fuente: np.ndarray, beta: float) -> np.ndarray:
    """Sustituye la amplitud de las frecuencias bajas de `x` por la de `fuente` (reescalada y con la mama al mismo lado)."""
    import cv2

    h, w = x.shape
    s = cv2.resize(np.ascontiguousarray(fuente, dtype=np.float32), (w, h), interpolation=cv2.INTER_AREA)
    if _lado(s) != _lado(x):
        s = s[:, ::-1]
    fx, fs = np.fft.fft2(x), np.fft.fft2(s)
    ax, a_s = np.fft.fftshift(np.abs(fx)), np.fft.fftshift(np.abs(fs))
    b, ch, cw = max(1, int(round(beta * min(h, w)))), h // 2, w // 2
    ax[ch - b:ch + b + 1, cw - b:cw + b + 1] = a_s[ch - b:ch + b + 1, cw - b:cw + b + 1]
    y = np.real(np.fft.ifft2(np.fft.ifftshift(ax) * np.exp(1j * np.angle(fx))))
    return np.clip(y, 0.0, 1.0).astype(np.float32)


def desenfocar(x: np.ndarray, sigma: float) -> np.ndarray:
    import cv2

    return cv2.GaussianBlur(np.ascontiguousarray(x, dtype=np.float32), (0, 0), sigma)


def ruido(x: np.ndarray, sigma: float) -> np.ndarray:
    rng = np.random.default_rng(int(float(x[::16, ::16].sum()) * 1000) % (2**31))
    return np.clip(x + rng.normal(0, sigma, x.shape).astype(np.float32) * (x > 0), 0, 1).astype(np.float32)


def submuestrear(x: np.ndarray, f: float) -> np.ndarray:
    import cv2

    h, w = x.shape
    p = cv2.resize(np.ascontiguousarray(x, dtype=np.float32), (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    return cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)


def referencia_cbis(n: int = 200, n_fuentes: int = 16, semilla: int = 0) -> tuple[np.ndarray, list[np.ndarray]]:
    """(cuantiles medios de mama, imagenes fuente para FDA) de imagenes de ENTRENAMIENTO de CBIS."""
    import pandas as pd

    from pseudomass.config import Paths

    cache = Path(Paths.load().datasets["cbis_detection_1536"])
    idx = pd.read_csv(cache / "index.csv", keep_default_na=False)
    ids = idx[idx.role == "train"].image_id.sample(n=n, random_state=semilla).tolist()
    carga = lambda i: np.load(cache / f"{i}.npy").astype(np.float32) / 65535.0  # noqa: E731
    q = np.mean([cuantiles_mama(carga(i)) for i in ids], axis=0).astype(np.float32)
    return q, [carga(i) for i in ids[:n_fuentes]]


def variantes(ref_q: np.ndarray | None = None, fuentes: list[np.ndarray] | None = None) -> dict:
    """nombre -> funcion(imagen) -> imagen. `adabn` no es una transformacion de imagen: se trata aparte."""
    v: dict = {"adabn": None, "adabn_0.5": None}
    for k, m in ((0.6, 0.5), (1.6, 0.5), (2.5, 0.5), (1.6, 0.35), (1.6, 0.65)):
        v[f"s_{k:g}_{m:g}"] = lambda x, k=k, m=m: curva_s(x, k, m)
    for g in (0.67, 1.5):
        v[f"gamma_{g:g}"] = lambda x, g=g: np.clip(x, 0, 1) ** g
    if ref_q is not None:
        v["igualar"] = lambda x: igualar(x, ref_q)
    if fuentes:
        for b in (0.005, 0.01, 0.02):
            v[f"fda_{b:g}"] = lambda x, b=b: fda(x, fuentes[int(float(x[::16, ::16].sum()) * 10) % len(fuentes)], b)
    for s in (1.0, 2.0):
        v[f"desenfoque_{s:g}"] = lambda x, s=s: desenfocar(x, s)
    v["ruido_0.02"] = lambda x: ruido(x, 0.02)
    v["sub_0.5"] = lambda x: submuestrear(x, 0.5)
    return v


# --- A5: BatchNorm re-estimadas en el dominio destino -----------------------------------------------
def adabn(modelo, lotes, mezcla: float = 1.0) -> int:
    """Re-estima media y varianza de todas las `BatchNorm2d` con los `lotes` (sin etiquetas). Devuelve cuantas capas.

    `lotes`: iterable de entradas ya listas para `modelo(entrada)`. `mezcla` < 1 interpola con las estadisticas viejas.
    """
    import torch
    from torch import nn

    bns = [m for m in modelo.modules() if isinstance(m, nn.BatchNorm2d)]
    viejas = [(m.running_mean.clone(), m.running_var.clone(), m.momentum) for m in bns]
    modelo.eval()
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # media acumulada sobre todos los lotes
        m.train()
    with torch.no_grad():
        for entrada in lotes:
            modelo(entrada)
    for m, (mu, var, mom) in zip(bns, viejas):
        m.eval()
        m.momentum = mom
        if mezcla < 1.0:
            m.running_mean.copy_(mezcla * m.running_mean + (1 - mezcla) * mu)
            m.running_var.copy_(mezcla * m.running_var + (1 - mezcla) * var)
    return len(bns)


def _lotes_detector(ds, device: str):
    import torch

    from pseudomass.deteccion.detector import _collate

    for images, _ in torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False, num_workers=8, collate_fn=_collate):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yield [im.to(device) for im in images]


def predecir(out: Path, device: str, nombres_var: list[str] | None, parte: int = 0, de: int = 1) -> None:
    """`out/pred/<detector>@<variante>.npz`: `val` copiado de la base (CBIS intacto) y `val_ext` con la variante."""
    import copy

    from pseudomass.evaluacion import campeon as E
    from pseudomass.deteccion import detector
    from pseudomass.deteccion import ensemble

    filas = E.cargar_filas()
    E.exigir_val_ext(filas)
    reg = [r | {"domain_transform": "apuesta"} for r in E._registros(filas)]
    ref_q, fuentes = referencia_cbis()
    todas = variantes(ref_q, fuentes)
    elegidas = [v for v in todas if not nombres_var or v in nombres_var]
    (out / "pred").mkdir(parents=True, exist_ok=True)
    en_disco = {d["nombre"]: d for d in F.detectores_en_disco()}
    for nombre in [n for g in GRUPOS.values() for n in g][parte::de]:
        base = ensemble._load(BASE / "pred" / f"{nombre}.npz")
        if not (out / "pred" / f"{nombre}.npz").exists():
            ensemble._save(out / "pred" / f"{nombre}.npz", base)
        modelo = F._modelo(en_disco[nombre], device)
        original = copy.deepcopy(modelo.state_dict())
        for v in elegidas:
            f = out / "pred" / f"{nombre}@{v}.npz"
            if f.exists():
                continue
            t0 = time.time()
            if todas[v] is None:
                limpio = detector.DetectionDataset(Path(E.CACHE), E._registros(filas), train=False)
                capas = adabn(modelo, _lotes_detector(limpio, device), float(v.split("_")[1]) if "_" in v else 1.0)
                ds = limpio
            else:
                capas, ds = 0, detector.DetectionDataset(Path(E.CACHE), reg, train=False, transforms={"apuesta": lambda im, rng, fn=todas[v]: fn(im)})
            ensemble._save(f, {"val": base["val"], "val_ext": ensemble.predict_tta(modelo, ds, device, True)})
            if capas:
                modelo.load_state_dict(original)
            print(f"[{nombre}@{v}] {time.time() - t0:.0f} s" + (f" ({capas} BN)" if capas else ""), flush=True)
    print("TERMINADO", flush=True)


def tabla(out: Path, reps: int = 2000) -> dict:
    """Sensibilidad en TOMPEI val_ext por variante: media de los miembros y conjunto del grupo, pareado con la base."""
    from pseudomass.evaluacion import auditoria as A
    from pseudomass.evaluacion import verificador as V
    from pseudomass.deteccion import ensemble

    _, _, gts_val, _ = A.cargar_cbis("cpu")
    _, _, gts, pac = A.cargar_tompei("cpu")
    n = [len(g) for g in gts]
    pac = np.asarray(pac).astype(str)

    def pi_conjunto(miembros):
        c = V.candidatos(F.fundir_conjunto(miembros, out, "val_ext", gts_val), gts, 20)
        return V.por_imagen(c, c["score"], n)

    res: dict = {}
    for grupo, miembros in GRUPOS.items():
        base = pi_conjunto(miembros)
        ind_base = np.mean([F.sens_fp(F.fundir_vistas(ensemble._load(out / "pred" / f"{m}.npz")["val_ext"]), gts)[1.0] for m in miembros])
        print(f"{grupo} base: miembros {ind_base:.3f}  conjunto " + " ".join(f"{f:g}:{s:.3f}" for f, s in zip(V.FP_REPORTE, V.sens_a_fp(base))), flush=True)
        for v in variantes(np.zeros(2), [np.zeros((2, 2))]):
            if not all((out / "pred" / f"{m}@{v}.npz").exists() for m in miembros):
                continue
            ind = np.mean([F.sens_fp(F.fundir_vistas(ensemble._load(out / "pred" / f"{m}@{v}.npz")["val_ext"]), gts)[1.0] for m in miembros])
            cmp = V.comparar_froc(pi_conjunto([f"{m}@{v}" for m in miembros]), base, pac, reps)
            res[f"{grupo}|{v}"] = {"miembros_1fp": float(ind), "miembros_base_1fp": float(ind_base), "conjunto": cmp}
            print(f"{grupo} {v:16s} miembros {ind:.3f} ({ind - ind_base:+.3f})  conjunto " +
                  "  ".join(f"{f}: {c['a']:.3f} ({c['dif']:+.3f} [{c['ic95'][0]:+.3f}; {c['ic95'][1]:+.3f}])" for f, c in cmp.items()), flush=True)
    (out / "tabla.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("orden", choices=["predecir", "tabla", "dice"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--parte", type=int, default=0)
    ap.add_argument("--de", type=int, default=1)
    ap.add_argument("--variantes", nargs="*", default=[])
    a = ap.parse_args(argv)
    if a.orden == "predecir":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
        predecir(a.out, "cuda:0", a.variantes, a.parte, a.de)
    elif a.orden == "tabla":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        tabla(a.out)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
        conj = {g: m for g, m in GRUPOS.items()} | {f"{g}@{v}": [f"{m}@{v}" for m in GRUPOS[g]] for g in GRUPOS for v in a.variantes}
        F.evaluar_conjuntos(a.out, conj, "cuda:0", referencias=tuple(GRUPOS), salida="dice.json")
    print("TERMINADO", flush=True)


if __name__ == "__main__":
    main()
