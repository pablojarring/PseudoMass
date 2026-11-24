"""Diagnostico del salto pelicula -> digital del SEGMENTADOR, con la caja anotada (oraculo), sin entrenar.

Separa el error del segmentador del error del detector: cada masa anotada se recorta con su propia caja
(misma ventana que la cascada: 768 px con `contexto` veces el lado, centro de 512) y se mide el Dice de la
U-Net campeona. Se hace en la validacion de CBIS-DDSM (pelicula) y en `val_ext` de TOMPEI-CMMD (digital).

1.  `ventanas_oraculo`: ventanas (uint16 512x512) y mascaras de referencia de todas las masas.
2.  `descriptores`: por masa, lado de la caja, intensidad media dentro, fraccion saturada, contraste con el
    anillo exterior, y -tras predecir- precision y exhaustividad de pixeles y cociente de areas.
3.  `VARIANTES`: transformaciones de la ventana en tiempo de inferencia (gamma, igualacion del histograma a
    los parches de ENTRENAMIENTO de CBIS, desenfoque, estirado por ventana) y de la geometria (contexto,
    umbral de binarizacion, promedio multiescala).
4.  `comparar`: diferencia pareada de Dice frente a la configuracion base con IC95 por remuestreo de pacientes.

Todo es exploratorio y se mide en particiones de validacion (`val` de CBIS, `val_ext` de TOMPEI): las guardas
de `cascada_val` y `evaluar_campeon` impiden leer `test` / `test_ext`. Elegir una variante aqui y reportar su
Dice aqui mismo es optimista: la confirmacion va en `test_ext` cuando Pablo la desbloquee.

Uso:  python -m pseudomass.deteccion.diagnostico_digital --gpu 2 --out <carpeta>
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pseudomass.evaluacion import cascada_val as C

CROP = 512


# --- piezas puras ---------------------------------------------------------------------------------
def gamma(x: np.ndarray, g: float) -> np.ndarray:
    """`x` en [0, 1] elevado a `g` (g < 1 aclara, g > 1 oscurece)."""
    return np.clip(x, 0.0, 1.0) ** g


def cuantiles_referencia(ventanas: np.ndarray, n: int = 1024) -> np.ndarray:
    """Funcion cuantil media (n puntos) de un grupo de ventanas en [0, 1]: referencia para `igualar`."""
    q = np.linspace(0.0, 1.0, n)
    return np.mean([np.quantile(v.ravel(), q) for v in ventanas], axis=0)


def igualar(x: np.ndarray, ref_q: np.ndarray) -> np.ndarray:
    """Igualacion de histograma: cada pixel pasa al valor de `ref_q` que ocupa su mismo rango en `x`."""
    plano = x.ravel()
    orden = np.argsort(plano, kind="stable")
    rango = np.empty(plano.size, np.float64)
    # rango medio para empates (el fondo negro debe ir todo al mismo valor)
    valores, inversa, cuenta = np.unique(plano, return_inverse=True, return_counts=True)
    fin = np.cumsum(cuenta)
    medio = (fin - (cuenta - 1) / 2.0 - 1) / max(plano.size - 1, 1)
    rango = medio[inversa]
    del orden
    return np.interp(rango, np.linspace(0.0, 1.0, len(ref_q)), ref_q).reshape(x.shape).astype(np.float32)


def estirar(x: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    """Estirado lineal por ventana entre dos percentiles de los pixeles no nulos."""
    v = x[x > 0]
    if v.size < 100:
        return x
    a, b = np.percentile(v, [lo, hi])
    return np.clip((x - a) / max(b - a, 1e-6), 0.0, 1.0).astype(np.float32)


def desenfocar(x: np.ndarray, sigma: float) -> np.ndarray:
    import cv2

    return cv2.GaussianBlur(np.ascontiguousarray(x, np.float32), (0, 0), sigma)


def reescalar_prob(prob: np.ndarray, factor: float) -> np.ndarray:
    """Lleva una probabilidad calculada con contexto `c` al marco del contexto `c0` (factor = c / c0), mismo centro."""
    import cv2

    n = prob.shape[0]
    m = np.array([[factor, 0.0, (1 - factor) * n / 2.0], [0.0, factor, (1 - factor) * n / 2.0]], np.float32)
    return cv2.warpAffine(prob.astype(np.float32), m, (n, n), flags=cv2.INTER_LINEAR, borderValue=0.0)


def pixeles(pred: np.ndarray, tgt: np.ndarray) -> dict:
    """Dice, precision y exhaustividad de pixeles y cociente de areas (prediccion / referencia)."""
    inter = float(np.logical_and(pred, tgt).sum())
    p, t = float(pred.sum()), float(tgt.sum())
    return {"dice": 1.0 if p + t == 0 else 2 * inter / (p + t), "precision": inter / p if p else 0.0,
            "exhaustividad": inter / t if t else 0.0, "cociente_area": p / t if t else float("nan")}


def descriptores(img: np.ndarray, tgt: np.ndarray) -> dict:
    """Intensidad de la masa en la ventana (img en [0, 1]): media, fraccion saturada y contraste con un anillo."""
    import cv2

    if not tgt.any():
        return {"media_dentro": float("nan"), "saturado": float("nan"), "contraste": float("nan"), "frac_ventana": 0.0}
    r = max(int(round(np.sqrt(tgt.sum()) * 0.25)), 3)
    anillo = cv2.dilate(tgt.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    anillo &= ~tgt
    fuera = float(img[anillo].mean()) if anillo.any() else float("nan")
    dentro = float(img[tgt].mean())
    return {"media_dentro": dentro, "saturado": float((img[tgt] >= 0.98).mean()), "contraste": dentro - fuera,
            "frac_ventana": float(tgt.mean())}


def ic_pareado(dif: np.ndarray, grupos: np.ndarray, n: int = 2000, semilla: int = 0) -> tuple[float, float, float]:
    """Media de `dif` (una por masa) e IC95 remuestreando grupos (pacientes) con reemplazo."""
    dif, grupos = np.asarray(dif, np.float64), np.asarray(grupos)
    _, inv = np.unique(grupos, return_inverse=True)
    k = inv.max() + 1
    suma, cuenta = np.bincount(inv, dif, k), np.bincount(inv, minlength=k).astype(np.float64)
    rng = np.random.default_rng(semilla)
    idx = rng.integers(0, k, size=(n, k))
    medias = suma[idx].sum(1) / cuenta[idx].sum(1)
    return float(dif.mean()), float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))


# --- ventanas del oraculo -------------------------------------------------------------------------
def ventanas_oraculo(cv: C.CascadaVal, contexto: float, workers: int = 16):
    """(imgs uint16 [N,512,512], tgts bool, meta [(i, j, lado_px_original)]) con la caja anotada de cada masa."""
    d = cv.datos
    cv.exigir(d["val"].to_dict("records"))
    por_img, meta = {}, []
    for i, g in enumerate(d["gts"]):
        for j, b in enumerate(g):
            k = cv._clave(i, b, contexto)
            por_img.setdefault(i, []).append(k)
            meta.append((i, j, float(max(k[1][2] - k[1][0], k[1][3] - k[1][1]))))
    jobs = [cv._trabajo(i, ks, contexto) for i, ks in por_img.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(cv._funcion_ventanas, jobs, chunksize=2))
    v = [w for ws in res for w in ws]
    return np.stack([w[0] for w in v]), np.stack([w[1] for w in v]), meta


def predecir(modelo, imgs01: np.ndarray, device: str, tta: bool = True) -> np.ndarray:
    from pseudomass.segmentacion import seg_lab

    return seg_lab.predict(modelo, np.round(np.clip(imgs01, 0, 1) * 65535).astype(np.uint16), device, tta=tta)


def dices(probs: np.ndarray, tgts: np.ndarray, umbral_bin: float = 0.5) -> np.ndarray:
    from pseudomass.evaluacion.analysis import _central_component

    return np.array([C.dice_binario(_central_component(p > umbral_bin), t) for p, t in zip(probs, tgts)])


def referencia_cbis_train(n: int = 300, semilla: int = 0) -> np.ndarray:
    """Cuantiles de referencia con parches de ENTRENAMIENTO de CBIS (centro 512 de los 768), nunca de prueba."""
    import pandas as pd

    from pseudomass.config import Paths

    carpeta = Paths.load().datasets["cbis_ddsm_patches"]
    idx = pd.read_csv(carpeta / "index.csv", dtype=str, keep_default_na=False)
    idx = idx[(idx.official_split == "train") & (idx.usable == "True")]
    ids = idx.lesion_id.sample(n=min(n, len(idx)), random_state=semilla).tolist()
    out = []
    for lid in ids:
        f = carpeta / f"{lid}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        im = z["image"] if "image" in z.files else z[z.files[0]]
        c = (im.shape[0] - CROP) // 2
        out.append(im[c:c + CROP, c:c + CROP].astype(np.float32) / 65535.0)
    return cuantiles_referencia(np.stack(out))


def variantes_intensidad(ref_q: np.ndarray) -> dict:
    v = {"base": lambda x: x}
    for g in (0.5, 0.67, 0.8, 1.25, 1.5, 2.0, 3.0):
        v[f"gamma_{g:g}"] = lambda x, g=g: gamma(x, g)
    v["igualar_cbis"] = lambda x: igualar(x, ref_q)
    v["estirar_1_99"] = estirar
    for s in (1.0, 2.0, 3.0):
        v[f"desenfoque_{s:g}"] = lambda x, s=s: desenfocar(x, s)
    v["gamma_1.5+desenfoque_2"] = lambda x: desenfocar(gamma(x, 1.5), 2.0)
    v["gamma_2+desenfoque_2"] = lambda x: desenfocar(gamma(x, 2.0), 2.0)
    v["igualar+desenfoque_2"] = lambda x: desenfocar(igualar(x, ref_q), 2.0)
    return v


def evaluar_base(nombre: str, cv: C.CascadaVal, pacientes, ref_q, device: str, workers: int) -> dict:
    """Todas las variantes sobre una base. `pacientes[i]` = paciente de la imagen i."""
    modelo = cv.modelo
    res = {"variantes": {}}
    por_ctx = {}
    for ctx in (2.0, 2.5, 3.0, 3.6, 4.5):
        imgs, tgts, meta = ventanas_oraculo(cv, ctx, workers)
        por_ctx[ctx] = (imgs.astype(np.float32) / 65535.0, tgts, meta)
    x0, t0, meta = por_ctx[3.0]
    grupos = np.array([pacientes[i] for i, _, _ in meta])
    p0 = predecir(modelo, x0, device)
    base = dices(p0, t0)
    res["n_masas"], res["n_pacientes"] = len(base), int(len(set(grupos)))
    m, lo, hi = ic_pareado(base, grupos)
    res["dice_oraculo_base"] = {"media": m, "ic95": [lo, hi], "mediana": float(np.median(base)),
                                "frac_bajo_0.5": float((base < 0.5).mean())}

    def anota(clave, d):
        dm, dlo, dhi = ic_pareado(d - base, grupos)
        res["variantes"][clave] = {"dice": float(d.mean()), "dif": dm, "ic95_dif": [dlo, dhi]}

    probs_var = {}
    for clave, f in variantes_intensidad(ref_q).items():
        probs_var[clave] = p0 if clave == "base" else predecir(modelo, np.stack([f(x) for x in x0]), device)
        anota(clave, dices(probs_var[clave], t0))
    for u in (0.3, 0.4, 0.6, 0.7):
        anota(f"umbral_bin_{u:g}", dices(p0, t0, u))
    probs_ctx = {}
    for ctx, (x, t, _) in por_ctx.items():
        probs_ctx[ctx] = p0 if ctx == 3.0 else predecir(modelo, x, device)
        if ctx != 3.0:
            anota(f"contexto_{ctx:g}", dices(probs_ctx[ctx], t))  # Dice en su propio marco (misma referencia, otra rejilla)
    for nombre_ms, cs in (("multiescala_2.5_3_3.6", (2.5, 3.0, 3.6)), ("multiescala_2_3_4.5", (2.0, 3.0, 4.5)),
                          ("multiescala_5", (2.0, 2.5, 3.0, 3.6, 4.5))):
        pm = np.mean([[reescalar_prob(p, c / 3.0) for p in probs_ctx[c]] for c in cs], axis=0)
        anota(nombre_ms, dices(pm, t0))
    # descriptores por masa con la configuracion base
    from pseudomass.evaluacion.analysis import _central_component

    filas = []
    for (i, j, lado), x, t, p, d in zip(meta, x0, t0, p0, base):
        px = pixeles(_central_component(p > 0.5), t)
        filas.append({"base": nombre, "i": i, "masa": j, "paciente": pacientes[i], "lado_px": lado,
                      "dice_oraculo": float(d)} | descriptores(x, t) | {k: v for k, v in px.items() if k != "dice"}
                     | {"prob_media_dentro": float(p[t].mean()) if t.any() else float("nan")})
    res["filas"] = filas
    res["_probs"] = {"base": p0, "tgts": t0, "x": x0}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import pandas as pd

    from pseudomass.evaluacion import campeon as E

    a.out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    ref_q = referencia_cbis_train()
    cbis = C.CascadaVal(device, workers=a.workers)
    pac_cbis = ["_".join(s.split("_")[:2]) for s in cbis.datos["val"].image_id]
    filas = E.cargar_filas()
    rutas = json.loads((E.SALIDA / "rutas_dicom.json").read_text())
    tompei = E.CascadaExterna(filas, E.CACHE, rutas, device=device, workers=a.workers)
    tompei._modelo = cbis.modelo
    salida, tablas = {}, []
    for nombre, cv, pac in (("cbis_val", cbis, pac_cbis), ("tompei_val_ext", tompei, filas.study_id.tolist())):
        r = evaluar_base(nombre, cv, pac, ref_q, device, a.workers)
        tablas.append(pd.DataFrame(r.pop("filas")))
        extra = r.pop("_probs")
        np.savez_compressed(a.out / f"oraculo_{nombre}.npz", prob=extra["base"].astype(np.float16), tgt=extra["tgts"],
                            x=np.round(extra["x"] * 255).astype(np.uint8))
        salida[nombre] = r
        print(nombre, json.dumps(r["dice_oraculo_base"]), flush=True)
        for k, v in sorted(r["variantes"].items(), key=lambda kv: -kv[1]["dif"]):
            print(f"  {k:28s} dice {v['dice']:.4f}  dif {v['dif']:+.4f} [{v['ic95_dif'][0]:+.4f}; {v['ic95_dif'][1]:+.4f}]", flush=True)
    pd.concat(tablas).to_csv(a.out / "masas_oraculo.csv", index=False)
    (a.out / "diagnostico.json").write_text(json.dumps(salida, indent=1))
    print("TERMINADO", a.out, flush=True)


if __name__ == "__main__":
    main()
