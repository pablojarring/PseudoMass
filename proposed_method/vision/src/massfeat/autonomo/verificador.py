"""Verificador de candidatos: reordena las cajas del detector con senales que el detector no usa.

Motivo (13/11/2026, exp040): todas las masas de validacion tienen un candidato en la fusion, pero a 1 FP/img
se pierde el 13 % (CBIS) y el 18 % (TOMPEI) solo por el ORDEN de las puntuaciones. Este modulo:

1. extrae los `k` candidatos de mayor puntuacion por imagen (`candidatos`),
2. calcula rasgos por candidato: puntuacion, posicion relativa dentro de su imagen, geometria y
   "segmentabilidad" (como responde el segmentador en la ventana del candidato) (`rasgos_*`),
3. ajusta una regresion logistica con validacion cruzada por paciente (`puntuar_cv`) o la aplica a otra base
   (`ajustar` / `aplicar`),
4. mide sensibilidad a FP/img fijos con diferencia pareada e IC por paciente (`comparar_froc`).

Solo se usa validacion (CBIS val, TOMPEI val_ext): las guardas estan en los cargadores de `auditoria`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

FP_REPORTE = (0.25, 0.5, 1.0, 2.0)
VENTANA = 768  # lado de la ventana del segmentador (la probabilidad devuelta es su zona central)


# --- candidatos -------------------------------------------------------------------------------
def candidatos(preds: list[dict], gts: list[np.ndarray], k: int = 12, criterio: str = "center") -> dict:
    """Los `k` candidatos de mayor puntuacion de cada imagen, con su etiqueta (acierta alguna masa) y su masa."""
    from massfeat.detection import detector

    img, idx, score, rango, masa, caja = [], [], [], [], [], []
    for i, (p, g) in enumerate(zip(preds, gts)):
        orden = np.argsort(-p["scores"], kind="stable")[:k]
        b = p["boxes"][orden]
        h = detector.hit_matrix(b, g, criterio) if len(b) and len(g) else np.zeros((len(b), len(g)), bool)
        for r, j in enumerate(orden):
            img.append(i), idx.append(int(j)), score.append(float(p["scores"][j])), rango.append(r)
            masa.append(int(np.argmax(h[r])) if h[r].any() else -1), caja.append(b[r])
    c = {"img": np.array(img), "idx": np.array(idx), "score": np.array(score, np.float64), "rango": np.array(rango),
         "masa": np.array(masa), "caja": np.array(caja, np.float32).reshape(-1, 4)}
    c["y"] = (c["masa"] >= 0).astype(np.int8)
    return c


def logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), eps, 1 - eps)
    return np.log(p / (1 - p))


def rasgos_puntuacion(c: dict) -> dict[str, np.ndarray]:
    """Puntuacion y su posicion relativa dentro de la imagen (no miran la anotacion)."""
    l = logit(c["score"])
    n_img = int(c["img"].max()) + 1
    lmax = np.full(n_img, -np.inf)
    np.maximum.at(lmax, c["img"], l)
    suma, cuenta = np.zeros(n_img), np.zeros(n_img)
    np.add.at(suma, c["img"], l), np.add.at(cuenta, c["img"], 1)
    # segunda mayor puntuacion de la imagen: cuanto destaca el primero
    l2 = np.full(n_img, np.nan)
    for i in range(n_img):
        v = np.sort(l[c["img"] == i])[::-1]
        l2[i] = v[1] if len(v) > 1 else v[0] if len(v) else 0.0
    return {"l": l, "l_menos_max": l - lmax[c["img"]], "l_max_img": lmax[c["img"]], "l_menos_media": l - (suma / np.maximum(cuenta, 1))[c["img"]],
            "margen_img": (lmax - l2)[c["img"]], "rango": np.log1p(c["rango"].astype(np.float64))}


def rasgos_geometria(c: dict, formas: list[tuple[int, int]]) -> dict[str, np.ndarray]:
    """Tamano, aspecto y posicion de la caja en la imagen (cache px). `formas[i]` = (alto, ancho) de la imagen i."""
    b = c["caja"].astype(np.float64)
    w, h = np.maximum(b[:, 2] - b[:, 0], 1), np.maximum(b[:, 3] - b[:, 1], 1)
    hw = np.array([formas[i] for i in c["img"]], np.float64).reshape(-1, 2)
    return {"log_area": np.log(w * h), "aspecto": np.abs(np.log(w / h)), "cy": (b[:, 1] + b[:, 3]) / 2 / hw[:, 0],
            "area_rel": np.log(w * h / (hw[:, 0] * hw[:, 1]))}


def rasgos_de_prob(prob: np.ndarray, contexto: float, umbral_bin: float = 0.5) -> dict[str, float]:
    """Segmentabilidad de UNA ventana: como es la mascara que el segmentador pone sobre el candidato.

    La ventana mide `contexto` veces el lado mayor de la caja, asi que la caja ocupa ~1/contexto del lado.
    """
    from scipy import ndimage

    n = prob.shape[0]
    fg = prob > umbral_bin
    lado_caja = n / contexto
    c0, c1 = int(round(n / 2 - lado_caja / 2)), int(round(n / 2 + lado_caja / 2))
    dentro = prob[c0:c1, c0:c1]
    fuera = prob.sum() - dentro.sum()
    r = {"seg_max": float(prob.max()), "seg_media_caja": float(dentro.mean()),
         "seg_fuera": float(fuera / max(prob.size - dentro.size, 1)),
         "seg_incierto": float(((prob > 0.2) & (prob < 0.8)).mean() * contexto ** 2)}
    if not fg.any():
        return r | {"seg_conf": 0.0, "seg_area": 0.0, "seg_centro": 0.0, "seg_iou_caja": 0.0, "seg_comp": 0.0}
    lab, k = ndimage.label(fg)
    central = lab[n // 2, n // 2]
    r["seg_centro"] = float(central > 0)
    if central == 0:
        central = int(np.argmax(ndimage.sum(fg, lab, range(1, k + 1)))) + 1
    m = lab == central
    ys, xs = np.nonzero(m)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    ix, iy = max(0, min(x1, c1) - max(x0, c0)), max(0, min(y1, c1) - max(y0, c0))
    union = (x1 - x0) * (y1 - y0) + (c1 - c0) ** 2 - ix * iy
    return r | {"seg_conf": float(prob[m].mean()), "seg_area": float(m.sum() / lado_caja ** 2),
                "seg_iou_caja": float(ix * iy / union), "seg_comp": float(np.log(k))}


def rasgos_segmentador(c: dict, cv, contextos: tuple[float, ...] = (3.0, 2.0), tta: bool = True, lote: int = 3000) -> dict[str, np.ndarray]:
    """Rasgos de segmentabilidad en el contexto principal y estabilidad de la mascara al cambiar de contexto."""
    from skimage.transform import resize

    out: dict[str, list] = {}
    masks: dict[float, list] = {ct: [] for ct in contextos}
    n = len(c["img"])
    for ct in contextos:
        for a in range(0, n, lote):
            probs, _ = cv.probabilidades([(int(i), b) for i, b in zip(c["img"][a:a + lote], c["caja"][a:a + lote])], ct, tta)
            for p in probs:
                if ct == contextos[0]:
                    for nombre, v in rasgos_de_prob(p, ct * p.shape[0] / VENTANA).items():  # prob = zona central de la ventana
                        out.setdefault(nombre, []).append(v)
                # mascara en el marco comun de la caja (zona central de lado 2/contexto), 64 px, para comparar contextos
                m = p.shape[0]
                lado = m * min(contextos) / ct
                c0, c1 = int(round(m / 2 - lado / 2)), int(round(m / 2 + lado / 2))
                masks[ct].append(resize(p[c0:c1, c0:c1], (64, 64), order=1, anti_aliasing=False) > 0.5)
    res = {k: np.array(v, np.float64) for k, v in out.items()}
    if len(contextos) > 1:
        a, b = np.array(masks[contextos[0]]), np.array(masks[contextos[1]])
        inter, union = (a & b).sum((1, 2)), (a | b).sum((1, 2))
        res["seg_estable"] = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    return res


# --- modelo -------------------------------------------------------------------------------------
def matriz(rasgos: dict[str, np.ndarray], nombres: list[str]) -> np.ndarray:
    return np.stack([rasgos[n] for n in nombres], 1)


def ajustar(x: np.ndarray, y: np.ndarray, c_reg: float = 1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=c_reg, max_iter=2000)).fit(x, y)


def aplicar(modelo, x: np.ndarray) -> np.ndarray:
    return modelo.predict_proba(x)[:, 1]


def puntuar_cv(x: np.ndarray, y: np.ndarray, grupos: np.ndarray, k: int = 5, reps: int = 5, semilla: int = 0, c_reg: float = 1.0) -> np.ndarray:
    """Puntuacion fuera de pliegue (media de `reps` particiones por grupo = paciente). Ningun candidato se puntua con
    un modelo que haya visto a su paciente."""
    from massfeat.autonomo.auditoria import pliegues_por_paciente

    total = np.zeros(len(y))
    for r in range(reps):
        f = pliegues_por_paciente(grupos, k, semilla + r)
        for j in range(k):
            te = f == j
            total[te] += logit(aplicar(ajustar(x[~te], y[~te], c_reg), x[te]), 1e-6)
    return 1 / (1 + np.exp(-total / reps))


def con_puntuacion(c: dict, nueva: np.ndarray) -> list[dict]:
    """Predicciones por imagen solo con los candidatos de `c` y la puntuacion `nueva`."""
    n_img = int(c["img"].max()) + 1
    return [{"boxes": c["caja"][c["img"] == i], "scores": np.asarray(nueva, np.float32)[c["img"] == i]} for i in range(n_img)]


# --- medida -------------------------------------------------------------------------------------
def por_imagen(c: dict, puntuacion: np.ndarray, n_masas: list[int]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Por imagen: (mejor puntuacion de cada masa, -inf si nadie la toca; puntuaciones de las falsas alarmas)."""
    out = []
    for i, nm in enumerate(n_masas):
        s = c["img"] == i
        p, m = puntuacion[s], c["masa"][s]
        mejor = np.full(nm, -np.inf)
        for j in range(nm):
            if (m == j).any():
                mejor[j] = p[m == j].max()
        out.append((mejor, p[m < 0]))
    return out


def sens_a_fp(pi: list[tuple[np.ndarray, np.ndarray]], fps=FP_REPORTE) -> np.ndarray:
    """Sensibilidad a `fps` FP/img con la misma regla que `cascada_val.umbral_a_fp` (FP numero floor(fp * N))."""
    gt = np.concatenate([a for a, _ in pi]) if pi else np.zeros(0)
    fp = np.sort(np.concatenate([b for _, b in pi]))[::-1]
    out = []
    for f in fps:
        k = int(np.floor(f * len(pi)))
        u = fp[k] if k < len(fp) else -np.inf
        out.append(float((gt > u).mean()) if len(gt) else float("nan"))
    return np.array(out)


def comparar_froc(pi_a, pi_b, grupos: np.ndarray, reps: int = 2000, semilla: int = 0, fps=FP_REPORTE) -> dict:
    """Sensibilidad de A y de B a cada FP/img y diferencia A - B con IC 95 % remuestreando pacientes (umbral recalculado)."""
    rng = np.random.default_rng(semilla)
    g = np.asarray(grupos)
    unicos = np.unique(g)
    de = {u: np.flatnonzero(g == u) for u in unicos}
    difs = np.empty((reps, len(fps)))
    for r in range(reps):
        idx = np.concatenate([de[u] for u in rng.choice(unicos, len(unicos))])
        difs[r] = sens_a_fp([pi_a[i] for i in idx], fps) - sens_a_fp([pi_b[i] for i in idx], fps)
    a, b = sens_a_fp(pi_a, fps), sens_a_fp(pi_b, fps)
    lo, hi = np.nanpercentile(difs, [2.5, 97.5], axis=0)
    return {f"{f:g}": {"a": float(a[k]), "b": float(b[k]), "dif": float(a[k] - b[k]), "ic95": [float(lo[k]), float(hi[k])]}
            for k, f in enumerate(fps)}


# --- experimento --------------------------------------------------------------------------------
CONJUNTOS = {
    "solo_puntuacion": ["l"],
    "relativa": ["l", "l_menos_max", "l_max_img", "l_menos_media", "margen_img", "rango"],
    "geometria": ["l", "log_area", "aspecto", "cy", "area_rel"],
    "segmentador": ["l", "seg_conf", "seg_max", "seg_media_caja", "seg_fuera", "seg_incierto", "seg_area", "seg_centro",
                    "seg_iou_caja", "seg_comp", "seg_estable"],
    "todo": None,  # se rellena con todos los rasgos
}


def extraer(base: str, device: str, k: int, salida: Path) -> dict:
    """Candidatos y rasgos de una base de validacion; se guardan en `salida/rasgos_<base>.npz`."""
    from massfeat.autonomo import auditoria as A

    cv, preds, gts, pac = (A.cargar_cbis if base == "cbis_val" else A.cargar_tompei)(device)
    c = candidatos(preds, gts, k)
    formas = [tuple(np.asarray(f)[:2]) for f in cv.datos["formas"]] if "formas" in cv.datos else None
    r = rasgos_puntuacion(c)
    if formas is not None:
        r |= rasgos_geometria(c, formas)
    else:  # sin tamano de imagen: solo geometria absoluta
        b = c["caja"].astype(np.float64)
        w, h = np.maximum(b[:, 2] - b[:, 0], 1), np.maximum(b[:, 3] - b[:, 1], 1)
        r |= {"log_area": np.log(w * h), "aspecto": np.abs(np.log(w / h))}
    r |= rasgos_segmentador(c, cv)
    np.savez_compressed(salida / f"rasgos_{base}.npz", pacientes=np.asarray(pac).astype(str), n_masas=np.array([len(g) for g in gts]),
                        **{f"c__{n}": v for n, v in c.items()}, **{f"r__{n}": v for n, v in r.items()})
    return {"c": c, "r": r, "pac": np.asarray(pac).astype(str), "n_masas": [len(g) for g in gts]}


def cargar(salida: Path, base: str) -> dict:
    z = np.load(salida / f"rasgos_{base}.npz")
    return {"c": {n[3:]: z[n] for n in z.files if n.startswith("c__")}, "r": {n[3:]: z[n] for n in z.files if n.startswith("r__")},
            "pac": z["pacientes"], "n_masas": z["n_masas"].tolist()}


def analizar(d_cbis: dict, d_ext: dict, reps_boot: int = 2000) -> dict:
    """CBIS: puntuacion fuera de pliegue. TOMPEI: (a) modelo ajustado con TODO CBIS val (transferencia) y (b) CV propia."""
    res: dict = {}
    todos = sorted(set(d_cbis["r"]) & set(d_ext["r"]))
    for nombre, cols in CONJUNTOS.items():
        cols = todos if cols is None else [x for x in cols if x in todos]
        fila = {"rasgos": cols}
        for base, d in (("cbis_val", d_cbis), ("tompei_val_ext", d_ext)):
            x, y, pac_c = matriz(d["r"], cols), d["c"]["y"], d["pac"][d["c"]["img"]]
            ref = por_imagen(d["c"], d["c"]["score"], d["n_masas"])
            variantes = {"cv": puntuar_cv(x, y, pac_c)}
            if base == "tompei_val_ext":
                variantes["desde_cbis"] = aplicar(ajustar(matriz(d_cbis["r"], cols), d_cbis["c"]["y"]), x)
            for v, s in variantes.items():
                fila[f"{base}:{v}"] = comparar_froc(por_imagen(d["c"], s, d["n_masas"]), ref, d["pac"], reps_boot)
        res[nombre] = fila
    return res


# --- Dice de cascada con la puntuacion reordenada ------------------------------------------------
def umbral_fp_img(c: dict, puntuacion: np.ndarray, n_img: int, fp_img: float = 1.0) -> float:
    """Umbral que deja `fp_img` falsas alarmas por imagen (FA numero floor(fp_img * N), como `cascada_val.umbral_a_fp`)."""
    fa = np.sort(puntuacion[c["masa"] < 0])[::-1]
    k = int(np.floor(fp_img * n_img))
    return float(fa[k]) if k < len(fa) else -np.inf


def dice_cascada(cv, c: dict, puntuacion: np.ndarray, umbral: float, n_masas: list[int]) -> dict:
    """Dice por masa (0 si no hallada) aceptando `puntuacion > umbral`: con la mejor deteccion y con la de mayor puntuacion."""
    from massfeat.autonomo.cascada_val import dice_binario
    from massfeat.detection.analysis import _central_component

    ac = np.flatnonzero((puntuacion > umbral) & (c["masa"] >= 0))
    probs, tgts = cv.probabilidades([(int(c["img"][a]), c["caja"][a]) for a in ac], 3.0, True) if len(ac) else ([], [])
    mejor: dict[tuple[int, int], float] = {}
    top: dict[tuple[int, int], tuple[float, float]] = {}
    for a, p, t in zip(ac, probs, tgts):
        k, d = (int(c["img"][a]), int(c["masa"][a])), dice_binario(_central_component(p > 0.5), t)
        mejor[k] = max(mejor.get(k, 0.0), d)
        if k not in top or puntuacion[a] > top[k][0]:
            top[k] = (float(puntuacion[a]), d)
    claves = [(i, j) for i, n in enumerate(n_masas) for j in range(n)]
    return {"mejor": np.array([mejor.get(k, 0.0) for k in claves]), "top": np.array([top.get(k, (0, 0.0))[1] for k in claves]),
            "img": np.array([k[0] for k in claves])}


def evaluar_dice(salida: Path, device: str, variantes: dict[str, list[str]]) -> dict:
    """Dice de cascada del campeon con y sin reordenar. El modelo se ajusta SOLO con CBIS val; en CBIS se puntua fuera de
    pliegue. Umbrales: `cbis` = 1 FP/img en CBIS val (protocolo del reporte, se traslada a TOMPEI) y `propio` = 1 FP/img
    en la propia base."""
    from massfeat.autonomo import auditoria as A
    from massfeat.autonomo.diagnostico_digital import ic_pareado

    d_cbis = cargar(salida, "cbis_val")
    res: dict = {}
    for base, carga in (("cbis_val", A.cargar_cbis), ("tompei_val_ext", A.cargar_tompei)):
        cv = carga(device)[0]
        d = cargar(salida, base)
        c, n = d["c"], d["n_masas"]
        punt = {"referencia": (c["score"], d_cbis["c"]["score"])}
        for nombre, cols in variantes.items():
            xc, yc = matriz(d_cbis["r"], cols), d_cbis["c"]["y"]
            fuera = puntuar_cv(xc, yc, d_cbis["pac"][d_cbis["c"]["img"]])
            punt[nombre] = (fuera if base == "cbis_val" else aplicar(ajustar(xc, yc), matriz(d["r"], cols)),
                            fuera if base == "cbis_val" else aplicar(ajustar(xc, yc), xc))
        fila = {}
        for nombre, (s, s_cbis) in punt.items():
            for regla, u in (("cbis", umbral_fp_img(d_cbis["c"], s_cbis, len(d_cbis["n_masas"]))), ("propio", umbral_fp_img(c, s, len(n)))):
                t = dice_cascada(cv, c, s, u, n)
                fila[f"{nombre}|{regla}"] = t | {"fp_img": float(((s > u) & (c["masa"] < 0)).sum() / len(n)), "pac": d["pac"][t["img"]]}
        res[base] = {}
        for clave, t in fila.items():
            nombre, regla = clave.split("|")
            ref = fila[f"referencia|{regla}"]
            r = {"fp_img": t["fp_img"], "sens": float((t["mejor"] > 0).mean()), "dice": float(t["mejor"].mean()), "dice_top": float(t["top"].mean())}
            if nombre != "referencia":
                for m in ("mejor", "top"):
                    dif, lo, hi = ic_pareado(t[m] - ref[m], t["pac"])
                    r[f"dif_{m}"] = {"dif": float(dif), "ic95": [float(lo), float(hi)]}
            res[base][clave] = r
            print(base, f"{clave:28s} FP/img {r['fp_img']:.2f} sens {r['sens']:.3f} Dice {r['dice']:.4f} top {r['dice_top']:.4f} " + " ".join(
                f"dif_{m} {r[f'dif_{m}']['dif']:+.4f} [{r[f'dif_{m}']['ic95'][0]:+.4f}; {r[f'dif_{m}']['ic95'][1]:+.4f}]" for m in ("mejor", "top") if f"dif_{m}" in r), flush=True)
    (salida / "verificador_dice.json").write_text(json.dumps(res, indent=1))
    return res


def tamano_conjunto(pred: Path, miembros: list[str], cesm: Path, device: str = "cpu", k: int = 20) -> dict:
    """H-8: reordenar por tamano (logit de la puntuacion + log del area) las cajas fundidas de un conjunto.

    El modelo de 2 parametros se ajusta SOLO en CBIS val (alli se reporta fuera de pliegue por paciente) y se aplica
    tal cual a las bases digitales. Solo sensibilidad (FROC, criterio de centro): no necesita el segmentador ni GPU.
    """
    from massfeat.autonomo import auditoria as A
    from massfeat.autonomo import factores_digital as F
    from massfeat.autonomo.externas import cdd_cesm as K

    bases = {"cbis_val": ("val", pred, A.cargar_cbis(device)), "tompei_val_ext": ("val_ext", pred, A.cargar_tompei(device)),
             "cesm_val_ext": ("val_ext", pred / "cesm", K.cargar(cesm, device))}
    gts_val = bases["cbis_val"][2][2]
    datos = {}
    for base, (rol, carpeta, (_, _, gts, pac)) in bases.items():
        c = candidatos(F.fundir_conjunto(miembros, carpeta, rol, gts_val), gts, k)
        b = c["caja"].astype(np.float64)
        r = {"l": logit(c["score"]), "log_area": np.log(np.maximum(b[:, 2] - b[:, 0], 1) * np.maximum(b[:, 3] - b[:, 1], 1))}
        datos[base] = (c, matriz(r, ["l", "log_area"]), (c["masa"] >= 0).astype(int), np.asarray(pac).astype(str), [len(g) for g in gts])
    c0, x0, y0, p0, _ = datos["cbis_val"]
    modelo, res = ajustar(x0, y0), {}
    for base, (c, x, y, pac, n) in datos.items():
        nueva = puntuar_cv(x0, y0, p0[c0["img"]]) if base == "cbis_val" else aplicar(modelo, x)
        res[base] = comparar_froc(por_imagen(c, nueva, n), por_imagen(c, logit(c["score"]), n), pac)
        print(f"{base:15s} " + " | ".join(f"{f} FP/img: {v['b']:.3f} -> {v['a']:.3f} ({v['dif']:+.3f} [{v['ic95'][0]:+.3f}; {v['ic95'][1]:+.3f}])"
                                          for f, v in res[base].items()), flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=3)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--solo-analizar", action="store_true")
    ap.add_argument("--tamano-conjunto", nargs="*", default=None, help="H-8: miembros del conjunto (con --pred); solo FROC, sin GPU")
    ap.add_argument("--pred", type=Path)
    ap.add_argument("--cesm", type=Path, default=Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments/exp047_cdd_cesm"))
    ap.add_argument("--dice", nargs="*", default=None, help="nombre=rasgo1,rasgo2: Dice de cascada con esas variantes (usa los rasgos ya extraidos)")
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.tamano_conjunto is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        (a.out / "tamano_conjunto.json").write_text(json.dumps({"miembros": a.tamano_conjunto, "froc": tamano_conjunto(a.pred, a.tamano_conjunto, a.cesm)}, indent=1))
        print("TERMINADO", flush=True)
        return
    if a.dice is not None:
        evaluar_dice(a.out, "cuda:0", {v.split("=")[0]: v.split("=")[1].split(",") for v in a.dice})
        print("TERMINADO", flush=True)
        return
    datos = {}
    for base in ("cbis_val", "tompei_val_ext"):
        datos[base] = cargar(a.out, base) if a.solo_analizar else extraer(base, "cuda:0", a.k, a.out)
        d = datos[base]
        print(base, "candidatos", len(d["c"]["y"]), "positivos", int(d["c"]["y"].sum()), "rasgos", len(d["r"]), flush=True)
    res = analizar(datos["cbis_val"], datos["tompei_val_ext"])
    (a.out / "verificador.json").write_text(json.dumps(res, indent=1))
    for nombre, fila in res.items():
        for clave, t in fila.items():
            if clave == "rasgos":
                continue
            print(f"{nombre:16s} {clave:26s} " + " | ".join(
                f"{f} FP: {v['a']:.3f} vs {v['b']:.3f} ({v['dif']:+.3f} [{v['ic95'][0]:+.3f}; {v['ic95'][1]:+.3f}])" for f, v in t.items()), flush=True)
    print("TERMINADO", flush=True)


if __name__ == "__main__":
    main()
