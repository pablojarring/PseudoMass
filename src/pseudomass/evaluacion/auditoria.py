"""Auditoria adversarial de las cifras de la cascada (solo VALIDACION de CBIS y `val_ext` de TOMPEI).

Mide cuanto cambian las cifras cuando se quitan las ayudas de la metrica oficial (`cascada_val`):

*   `metrica`  Dice por masa con la deteccion de MAYOR PUNTUACION en vez del maximo; criterio de acierto
               IoU >= 0,5 en vez de "centro dentro"; Dice POR IMAGEN entre la union de TODAS las mascaras
               predichas por encima del umbral (falsas alarmas incluidas) y la union anotada, en la resolucion
               original; y el oraculo (caja anotada). IC 95 % remuestreando pacientes.
*   `anidada`  validacion cruzada anidada por paciente (k pliegues x r repeticiones): Platt por miembro, (opcional)
               familias/pesos/IoU de WBF y alfa/beta del reajuste, y el umbral a 1 FP/img se ajustan en k-1
               pliegues y el Dice se mide en el reservado, frente al valor "en muestra".
*   `geometria` desplazamiento del centro, cociente de areas e IoU de las cajas que aciertan.
*   piezas puras: fugas por paciente, pliegues, bootstrap, pegado de mascaras, empates del umbral.

Pegado de una mascara de 512 px a la imagen (inverso exacto de `cascada_val.cortar_ventanas`): la mascara se
centra en un lienzo de 768 (el recorte central de 512 de la ventana de 768), se amplia con vecino mas cercano
al lado `side` de la ventana en pixeles originales y se pega en (top, left) recortando lo que cae fuera.

REGLA: nunca se lee `role == "test"` ni `test_ext`; todo pasa por las guardas de `CascadaVal`/`CascadaExterna`.

Uso:  python -m pseudomass.evaluacion.auditoria metrica --base cbis --out DIR --gpu 1
      python -m pseudomass.evaluacion.auditoria metrica --base tompei --out DIR --gpu 1
      python -m pseudomass.evaluacion.auditoria anidada --out DIR --gpu 1 [--reps 5] [--pliegues 5] [--seleccion]
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pseudomass import rutas

VENTANA = 768
EXP028 = rutas.experimento("exp028_tompei_campeon")


# --- piezas puras -------------------------------------------------------------------------------
def paciente_de(image_id: str) -> str:
    """`Mass-Training_P_00001_LEFT_CC` o `P_00001_LEFT_CC_1` -> `P_00001`."""
    m = re.search(r"P_\d{5}", str(image_id))
    if not m:
        raise ValueError(f"Sin identificador de paciente: {image_id}")
    return m.group(0)


def fugas(pacientes, roles) -> dict[str, list[str]]:
    """Pacientes que aparecen en mas de un rol: {paciente: [roles]}."""
    visto: dict[str, set] = {}
    for p, r in zip(pacientes, roles):
        visto.setdefault(str(p), set()).add(str(r))
    return {p: sorted(r) for p, r in visto.items() if len(r) > 1}


def pliegues_por_paciente(pacientes, k: int, semilla: int) -> np.ndarray:
    """Pliegue (0..k-1) de cada imagen; todas las imagenes de un paciente caen en el mismo."""
    unicos = sorted(set(map(str, pacientes)))
    rng = np.random.default_rng(semilla)
    rng.shuffle(unicos)
    de = {p: i % k for i, p in enumerate(unicos)}
    return np.array([de[str(p)] for p in pacientes])


def ic_razon(num, den, grupos, reps: int = 2000, semilla: int = 0, num2=None, den2=None) -> dict:
    """sum(num)/sum(den) con IC 95 % remuestreando grupos (pacientes). Con `num2`/`den2`: diferencia de razones."""
    ids, inv = np.unique(np.asarray(grupos).astype(str), return_inverse=True)
    P = len(ids)
    agr = lambda v: np.bincount(inv, weights=np.asarray(v, float), minlength=P)  # noqa: E731
    n1, d1 = agr(num), agr(den)
    sel = np.random.default_rng(semilla).integers(0, P, (reps, P))
    with np.errstate(invalid="ignore", divide="ignore"):
        valor = n1.sum() / d1.sum()
        dist = n1[sel].sum(1) / d1[sel].sum(1)
        if num2 is not None:
            n2, d2 = agr(num2), agr(den2)
            valor = valor - n2.sum() / d2.sum()
            dist = dist - n2[sel].sum(1) / d2[sel].sum(1)
    return {"valor": float(valor), "ic95": [float(np.nanpercentile(dist, 2.5)), float(np.nanpercentile(dist, 97.5))],
            "n_grupos": int(P)}


def geometria_ventana(caja, contexto: float) -> tuple[int, int, int]:
    """(top, left, side) de la ventana de una caja [x0, y0, x1, y1] en px originales (como `cortar_ventanas`)."""
    x0, y0, x1, y1 = caja
    side = max(int(round(max(y1 - y0, x1 - x0) * contexto)), 64)
    return int((y0 + y1) // 2 - side // 2), int((x0 + x1) // 2 - side // 2), side


def pegar_mascara(lienzo: np.ndarray, mascara: np.ndarray, top: int, left: int, side: int, ventana: int = VENTANA) -> None:
    """OR de `mascara` (recorte central de la ventana de `ventana` px) sobre `lienzo` (bool, resolucion original)."""
    import cv2

    if not mascara.any():
        return
    c = (ventana - mascara.shape[0]) // 2
    completa = np.zeros((ventana, ventana), np.uint8)
    completa[c:c + mascara.shape[0], c:c + mascara.shape[1]] = mascara
    grande = cv2.resize(completa, (side, side), interpolation=cv2.INTER_NEAREST) > 0
    r0, c0 = max(top, 0), max(left, 0)
    r1, c1 = min(top + side, lienzo.shape[0]), min(left + side, lienzo.shape[1])
    if r1 > r0 and c1 > c0:
        lienzo[r0:r1, c0:c1] |= grande[r0 - top:r1 - top, c0 - left:c1 - left]


def dice_de_sumas(inter: float, pred: float, gt: float, vacio: float = float("nan")) -> float:
    return vacio if pred + gt == 0 else 2.0 * inter / (pred + gt)


def umbral_fp(preds, gts, fp_img: float, criterio: str = "center") -> dict:
    """Umbral a `fp_img` FP/img con el criterio dado, y lo que de verdad deja pasar `score >= umbral`.

    `fp_aceptados` es floor(fp_img * N) + 1 (o mas si hay empates): la regla del reporte acepta el FP que da el umbral.
    """
    from pseudomass.deteccion import detector

    gt_best, fp = detector.froc_inputs(preds, gts, criterio)
    fp_all = np.sort(np.concatenate(fp))[::-1] if len(fp) else np.zeros(0)
    k = int(np.floor(fp_img * len(preds)))
    u = float(fp_all[k]) if k < len(fp_all) else 0.0
    return {"umbral": u, "fp_permitidos": k, "fp_aceptados": int((fp_all >= u).sum()),
            "fp_img_real": float((fp_all >= u).sum() / max(len(preds), 1)), "empates_en_umbral": int((fp_all == u).sum()),
            "sens_estricta": float(np.mean(gt_best > u)) if len(gt_best) else float("nan"),
            "sens_mayor_igual": float(np.mean(gt_best >= u)) if len(gt_best) else float("nan"), "n_masas": int(len(gt_best))}


def asignar(preds, gts, umbral: float, criterio: str = "center") -> list[dict]:
    """Detecciones aceptadas con TODAS las masas que aciertan (`masas`), no solo la primera."""
    from pseudomass.deteccion import detector

    out = []
    for i, (p, g) in enumerate(zip(preds, gts)):
        keep = np.where(p["scores"] >= umbral)[0]
        hits = detector.hit_matrix(p["boxes"][keep], g, criterio)
        for n, k in enumerate(keep):
            out.append({"i": i, "k": int(k), "box": p["boxes"][k], "score": float(p["scores"][k]),
                        "masas": np.where(hits[n])[0].tolist()})
    return out


def tabla_por_masa(gts, dets: list[dict], modo_asignacion: str = "primera"):
    """Por masa: Dice maximo, de la deteccion de mayor puntuacion y medio entre las detecciones que la aciertan.

    `modo_asignacion="primera"` reproduce `cascada_val` (cada deteccion cuenta solo para la primera masa que acierta);
    `"todas"` deja que cuente para todas las que acierta.
    """
    import pandas as pd

    por: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for d in dets:
        for j in (d["masas"][:1] if modo_asignacion == "primera" else d["masas"]):
            por.setdefault((d["i"], j), []).append((d["score"], d["dice"]))
    filas = []
    for i, g in enumerate(gts):
        for j in range(len(g)):
            v = sorted(por.get((i, j), []), key=lambda t: -t[0])
            filas.append({"i": i, "masa": j, "hallada": bool(v), "n_dets": len(v),
                          "dice_max": max((d for _, d in v), default=0.0), "dice_top": v[0][1] if v else 0.0,
                          "dice_media": float(np.mean([d for _, d in v])) if v else 0.0})
    return pd.DataFrame(filas, columns=["i", "masa", "hallada", "n_dets", "dice_max", "dice_top", "dice_media"])


def geometria_aciertos(preds, gts, umbral: float) -> "pd.DataFrame":  # noqa: F821
    """Por masa hallada (centro dentro): caja de mayor puntuacion -> desplazamiento del centro, cociente de areas, IoU."""
    import pandas as pd

    from pseudomass.deteccion import detector

    filas = []
    for i, (p, g) in enumerate(zip(preds, gts)):
        keep = p["scores"] >= umbral
        b, s = p["boxes"][keep], p["scores"][keep]
        hits = detector.hit_matrix(b, g, "center")
        iou = detector.box_iou(b, g)
        for j in range(len(g)):
            if not hits[:, j].any():
                continue
            k = int(np.argmax(np.where(hits[:, j], s, -np.inf)))
            gw, gh, pw, ph = g[j, 2] - g[j, 0], g[j, 3] - g[j, 1], b[k, 2] - b[k, 0], b[k, 3] - b[k, 1]
            dx = ((b[k, 0] + b[k, 2]) - (g[j, 0] + g[j, 2])) / 2
            dy = ((b[k, 1] + b[k, 3]) - (g[j, 1] + g[j, 3])) / 2
            filas.append({"i": i, "masa": j, "dx_rel": float(dx / gw), "dy_rel": float(dy / gh),
                          "desplazamiento_rel": float(np.hypot(dx, dy) / np.sqrt(gw * gh)),
                          "cociente_area": float(pw * ph / (gw * gh)), "cociente_ancho": float(pw / gw),
                          "cociente_alto": float(ph / gh), "iou": float(iou[k, j]), "iou_max": float(iou[hits[:, j], j].max()),
                          "lado_gt": float(max(gw, gh))})
    return pd.DataFrame(filas)


# --- cascada con mascaras (GPU) ---------------------------------------------------------------
def detecciones_con_mascara(cv, preds, gts, umbral: float, criterio: str = "center", contexto: float = 3.0,
                            tta: bool = True, umbral_bin: float = 0.5) -> list[dict]:
    """Todas las detecciones aceptadas (aciertos y falsas alarmas) con su mascara (bits) y su Dice de ventana."""
    from pseudomass.evaluacion.cascada_val import dice_binario
    from pseudomass.evaluacion.analysis import _central_component

    dets = asignar(preds, gts, umbral, criterio)
    if not dets:
        return dets
    probs, tgts = cv.probabilidades([(d["i"], d["box"]) for d in dets], contexto, tta)
    for d, p, t in zip(dets, probs, tgts):
        m = _central_component(p > umbral_bin)
        d["dice"] = dice_binario(m, t)
        d["bits"], d["forma"] = np.packbits(m), m.shape
        d["caja_orig"] = cv._clave(d["i"], d["box"], contexto)[1]
    return dets


def _union_cbis(image_path, mask_paths) -> np.ndarray:
    import cv2
    import pydicom

    h = pydicom.dcmread(image_path, stop_before_pixels=True)
    union = np.zeros((int(h.Rows), int(h.Columns)), bool)
    for path in mask_paths:
        m = pydicom.dcmread(path).pixel_array > 0
        if m.shape != union.shape:
            m = cv2.resize(m.astype(np.uint8), (union.shape[1], union.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        union |= m
    return union


def _union_tompei(dicom, ruta_json) -> np.ndarray:
    import pydicom

    from pseudomass.datos.externas import tompei_cmmd as T

    h = pydicom.dcmread(dicom, stop_before_pixels=True)
    forma = (int(h.Rows), int(h.Columns))
    if not ruta_json:
        return np.zeros(forma, bool)
    return T.rasterizar([p for e, p in T.leer_json(ruta_json)["poligonos"] if e == "mass"], forma)


def _dice_imagen(job) -> dict:
    """Sumas de pixeles (resolucion original) de una imagen: union anotada frente a la union de mascaras predichas."""
    base, origen, dets, contexto = job
    gt = (_union_cbis if base == "cbis" else _union_tompei)(*origen)
    todas, aciertos = np.zeros(gt.shape, bool), np.zeros(gt.shape, bool)
    for caja, bits, forma, es_acierto in dets:
        m = np.unpackbits(bits)[: forma[0] * forma[1]].reshape(forma).astype(bool)
        top, left, side = geometria_ventana(caja, contexto)
        pegar_mascara(todas, m, top, left, side)
        if es_acierto:
            pegar_mascara(aciertos, m, top, left, side)
    return {"gt": int(gt.sum()), "pred": int(todas.sum()), "inter": int((todas & gt).sum()),
            "pred_aciertos": int(aciertos.sum()), "inter_aciertos": int((aciertos & gt).sum()), "n_dets": len(dets)}


def dice_por_imagen(cv, dets: list[dict], base: str, contexto: float = 3.0, workers: int = 16):
    """DataFrame por imagen con las sumas de `_dice_imagen` (todas las imagenes del conjunto, con o sin detecciones)."""
    import pandas as pd

    n = len(cv.datos["val"])
    por: dict[int, list] = {i: [] for i in range(n)}
    for d in dets:
        por[d["i"]].append((d["caja_orig"], d["bits"], d["forma"], bool(d["masas"])))
    jobs = [(base, tuple(cv._trabajo(i, [], contexto)[:2]), por[i], contexto) for i in range(n)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        filas = list(pool.map(_dice_imagen, jobs, chunksize=2))
    t = pd.DataFrame(filas)
    t.insert(0, "i", range(n))
    return t


def resumen_imagen(t, pacientes, reps: int = 2000) -> dict:
    """Dice por imagen (media en imagenes con masa; media en todas con vacio-vacio = 1) y Dice global de pixeles."""
    out = {}
    for suf, etiqueta in (("", "todas_las_detecciones"), ("_aciertos", "solo_aciertos")):
        inter, pred, gt = t["inter" + suf].to_numpy(float), t["pred" + suf].to_numpy(float), t["gt"].to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            d = np.where(pred + gt > 0, 2 * inter / (pred + gt), 1.0)
        con = gt > 0
        out[etiqueta] = {
            "dice_medio_imagenes_con_masa": ic_razon(d * con, con, pacientes, reps),
            "dice_medio_todas_las_imagenes_vacio_1": ic_razon(d, np.ones(len(d)), pacientes, reps),
            "dice_global_pixeles": ic_razon(2 * inter, pred + gt, pacientes, reps),
            "imagenes_sin_masa_con_mascara_predicha": int(((~con) & (pred > 0)).sum()), "imagenes_sin_masa": int((~con).sum()),
            "fraccion_pixeles_predichos_fuera_de_masa": float(1 - inter.sum() / max(pred.sum(), 1))}
    return out


# --- conjuntos ------------------------------------------------------------------------------------
def cargar_cbis(device: str = "cuda", workers: int = 16):
    """(cv, preds del campeon, gts, pacientes por imagen) de la VALIDACION de CBIS."""
    from pseudomass.evaluacion import cascada_val as C

    cv = C.CascadaVal(device, workers=workers, max_entradas=20000)
    b, s = C.cargar_npz_val(rutas.campeon() / "outputs" / "conjunto_heterogeneo" / "final_predictions.npz")
    preds = [{"boxes": np.asarray(x, np.float32).reshape(-1, 4), "scores": np.asarray(y, np.float32).reshape(-1)} for x, y in zip(b, s)]
    d = cv.datos
    C.exigir_val(d["val"].to_dict("records"))
    assert len(preds) == len(d["val"])
    return cv, preds, d["gts"], d["val"].study_id.to_numpy()


def cargar_tompei(device: str = "cuda", workers: int = 16):
    """(cv, preds del campeon, gts, pacientes por imagen) de `val_ext` de TOMPEI-CMMD (predicciones de exp028)."""
    from pseudomass.evaluacion import campeon as E

    filas = E.cargar_filas()
    rutas = json.loads(E.ruta_rutas(EXP028).read_text())
    cv = E.CascadaExterna(filas, E.CACHE, rutas, device=device, workers=workers, max_entradas=20000)
    z = np.load(E.ruta_pred(EXP028))
    if list(z["ids"]) != filas.image_id.tolist():
        raise RuntimeError("pred_val_ext.npz no esta alineado con las filas val_ext del indice")
    preds = E.cargar_preds(E.ruta_pred(EXP028))
    return cv, preds, cv.datos["gts"], filas.study_id.to_numpy()


def auditar_metrica(base: str, out: Path, device: str = "cuda", workers: int = 16, reps: int = 2000) -> dict:
    """Variantes de la metrica (maximo / mayor puntuacion / IoU / por imagen / oraculo) con IC por paciente."""
    from pseudomass.evaluacion import cascada_val as C
    from pseudomass.evaluacion import campeon as E

    out.mkdir(parents=True, exist_ok=True)
    cv, preds, gts, pac = cargar_cbis(device, workers) if base == "cbis" else cargar_tompei(device, workers)
    u_cbis = E.umbral_cbis_val(1.0)["umbral"]
    umbrales = {"umbral_cbis_centro": u_cbis}
    if base == "cbis":
        umbrales["umbral_cbis_iou50"] = umbral_fp(preds, gts, 1.0, "iou50")["umbral"]
    else:
        _, pc, gc, _ = cargar_cbis(device, workers)
        umbrales["umbral_cbis_iou50"] = umbral_fp(pc, gc, 1.0, "iou50")["umbral"]
        umbrales["umbral_1fp_todas_centro"] = umbral_fp(preds, gts, 1.0, "center")["umbral"]
    res: dict = {"base": base, "n_imagenes": len(preds), "n_masas": int(sum(len(g) for g in gts)),
                 "n_pacientes": int(len(set(pac))), "umbrales": umbrales, "variantes": {}}
    res["regla_umbral"] = {c: umbral_fp(preds, gts, 1.0, c) for c in ("center", "iou50")}
    res["detecciones_que_aciertan_varias_masas"] = {}
    combos = [("centro", "center", "umbral_cbis_centro"), ("iou50_mismo_umbral", "iou50", "umbral_cbis_centro"),
              ("iou50_umbral_iou50", "iou50", "umbral_cbis_iou50")]
    if base == "tompei":
        combos.append(("centro_1fp_todas", "center", "umbral_1fp_todas_centro"))
    for nombre, criterio, clave_u in combos:
        u = umbrales[clave_u]
        dets = detecciones_con_mascara(cv, preds, gts, u, criterio)
        t = tabla_por_masa(gts, dets, "primera")
        t2 = tabla_por_masa(gts, dets, "todas")
        pm = pac[t.i.to_numpy(int)]
        uno, h = np.ones(len(t)), t.hallada.to_numpy(float)
        v = {"umbral": u, "criterio": criterio, "n_detecciones": len(dets), "n_falsas_alarmas": int(sum(not d["masas"] for d in dets)),
             "fp_img": float(sum(not d["masas"] for d in dets) / len(preds)), "n_halladas": int(h.sum()),
             "sens": ic_razon(h, uno, pm, reps),
             "dice_todas_max": ic_razon(t.dice_max, uno, pm, reps), "dice_halladas_max": ic_razon(t.dice_max, h, pm, reps),
             "dice_todas_top": ic_razon(t.dice_top, uno, pm, reps), "dice_halladas_top": ic_razon(t.dice_top, h, pm, reps),
             "dice_todas_media": ic_razon(t.dice_media, uno, pm, reps),
             "dif_top_menos_max": ic_razon(t.dice_top, uno, pm, reps, num2=t.dice_max, den2=uno),
             "dice_todas_max_asignando_a_todas": float(t2.dice_max.mean()),
             "masas_con_mas_de_una_deteccion": int((t.n_dets > 1).sum())}
        res["detecciones_que_aciertan_varias_masas"][nombre] = int(sum(len(d["masas"]) > 1 for d in dets))
        if nombre in ("centro", "centro_1fp_todas"):
            ti = dice_por_imagen(cv, dets, base, workers=workers)
            ti.to_csv(out / f"{base}_{nombre}_por_imagen.csv", index=False)
            v["por_imagen"] = resumen_imagen(ti, pac, reps)
        t.assign(paciente=pm).to_csv(out / f"{base}_{nombre}_por_masa.csv", index=False)
        res["variantes"][nombre] = v
        print(f"[{base}/{nombre}] u={u:.4f} FP/img {v['fp_img']:.3f} sens {v['sens']['valor']:.4f} | Dice todas max "
              f"{v['dice_todas_max']['valor']:.4f} top {v['dice_todas_top']['valor']:.4f} | halladas max "
              f"{v['dice_halladas_max']['valor']:.4f} top {v['dice_halladas_top']['valor']:.4f}", flush=True)
    # Oraculo: la caja anotada como deteccion (lo comparable con la literatura de segmentacion sobre ROI).
    orac = C.evaluar_cascada_val(gts, [np.ones(len(g), np.float32) for g in gts], cache=cv, umbral_fijo=0.5, reajuste=False)
    to = orac["tabla"]
    res["oraculo_caja_anotada"] = ic_razon(to.dice, np.ones(len(to)), pac[to.i.to_numpy(int)], reps)
    to.to_csv(out / f"{base}_oraculo_por_masa.csv", index=False)
    geo = geometria_aciertos(preds, gts, u_cbis)
    geo.to_csv(out / f"{base}_geometria_aciertos.csv", index=False)
    res["geometria_aciertos"] = {c: {"mediana": float(geo[c].median()), "p10": float(geo[c].quantile(0.1)),
                                     "p90": float(geo[c].quantile(0.9))} for c in geo.columns if c not in ("i", "masa")}
    res["geometria_aciertos"]["fraccion_iou_ge_50"] = float((geo.iou >= 0.5).mean())
    print(f"[{base}] oraculo {res['oraculo_caja_anotada']}", flush=True)
    (out / f"metrica_{base}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


# --- validacion cruzada anidada (CBIS val) ----------------------------------------------------
REJILLA_FAMILIAS = [(tag, w, iou) for tag in ("frcnn", "frcnn+yolo", "frcnn+yolo+rtdetr") for w in (0.25, 0.5, 1.0)
                    for iou in (0.45, 0.55, 0.65) if not (tag == "frcnn" and w != 1.0)]
FAMILIAS = {"frcnn": ["frcnn"], "frcnn+yolo": ["frcnn", "yolo11l", "yolo11x"], "frcnn+yolo+rtdetr": ["frcnn", "yolo11l", "yolo11x", "rtdetr"]}


def _familia(n: str) -> str:
    return n.split(":")[1].split("_")[0] if n.startswith("ultra") else "frcnn"


_G: dict = {}  # datos compartidos con los procesos hijos de la rejilla (fork)


def _miembros_de(nombres: list[str], tag: str, w: float):
    ns = [n for n in nombres if _familia(n) in FAMILIAS[tag]]
    return ns, {n: (1.0 if _familia(n) == "frcnn" else w) for n in ns}


def _aptitud_rejilla(cfg) -> float:
    """Aptitud (0,1 mAP50 + 0,9 mAP50-95) de una configuracion de familias en las imagenes de ajuste `_G["tr"]`."""
    from pseudomass.deteccion import wbf as fuse

    tag, w, iou = cfg
    ns, ps = _miembros_de(list(_G["crudos"]), tag, w)
    cal = {n: fuse.calibrate({"val": [_G["crudos"][n][i] for i in _G["tr"]]}, _G["ab"][n]) for n in ns}
    return fuse.fitness(fuse.fuse(cal, ns, ps, "val", iou), [_G["gts"][i] for i in _G["tr"]])


def _platt(vistas_por_img, gts, idx) -> tuple[float, float]:
    """Igual que `pseudomass.deteccion.wbf.platt` pero solo con las imagenes `idx`."""
    from pseudomass.deteccion import wbf as fuse

    return fuse.platt({"val": [vistas_por_img[i] for i in idx]}, [gts[i] for i in idx])


def anidada(out: Path, device: str = "cuda", workers: int = 16, reps: int = 5, k: int = 5, seleccion: bool = False,
            reps_boot: int = 2000) -> dict:
    """Platt (+ seleccion de familias/pesos/IoU y alfa/beta si `seleccion`) + umbral en k-1 pliegues; Dice en el reservado."""
    import pandas as pd

    from pseudomass.deteccion import wbf as fuse, reajuste as refine
    from pseudomass.evaluacion import cascada_val as C
    from pseudomass.evaluacion import pool as PL
    from pseudomass.evaluacion import campeon as E

    out.mkdir(parents=True, exist_ok=True)
    cv, finales, gts, pac = cargar_cbis(device, workers)
    par = E.parametros_campeon()
    archivos = PL.member_files()
    crudos = {n: PL.load_val(archivos[n], top_k=10**6) for n in par["members"]}  # solo claves `val|`
    N = len(gts)
    todo = list(range(N))
    # comprobacion: con todo ajustado en las 188 se reproduce el campeon
    ab_all = {n: _platt(crudos[n], gts, todo) for n in crudos}
    err_ab = max(abs(np.array(ab_all[n]) - np.array(par["calibration"][n])).max() for n in crudos)

    def fundir(ab, nombres, pesos, iou):
        cal = {n: fuse.calibrate({"val": crudos[n]}, ab[n]) for n in nombres}
        return fuse.fuse(cal, nombres, pesos, "val", iou)

    def con_mascaras(fund):
        return C.mascaras_de_cajas(fund, cv, C.CONTEXTO_REPORTE, True, 0.5, C.TOP_K_REAJUSTE)

    rep0 = refine.apply(con_mascaras(fundir(ab_all, par["members"], par["weights"], par["iou_thr"])), par["alpha"], par["beta"])
    err_cajas = max(float(np.abs(a["boxes"] - b["boxes"]).max()) if len(a["boxes"]) == len(b["boxes"]) and len(a["boxes"]) else
                    (0.0 if len(a["boxes"]) == len(b["boxes"]) else 1e9) for a, b in zip(rep0, finales))
    print(f"[comprobacion] Platt max dif {err_ab:.2e}; cajas reproducidas max dif {err_cajas:.3f} px", flush=True)
    u_all = C.umbral_a_fp(finales, gts, 1.0)[0]
    filas, elegidos = [], []
    for r in range(reps):
        pl = pliegues_por_paciente(pac, k, 1000 + r)
        for f in range(k):
            t0 = time.time()
            tr, te = [i for i in todo if pl[i] != f], [i for i in todo if pl[i] == f]
            sub = lambda p, idx: [p[i] for i in idx]  # noqa: E731
            metodos = {"en_muestra": (finales, u_all),
                       "solo_umbral": (finales, C.umbral_a_fp(sub(finales, tr), sub(gts, tr), 1.0)[0])}
            ab = {n: _platt(crudos[n], gts, tr) for n in crudos}
            nombres, pesos, iou, alfa, beta = par["members"], par["weights"], par["iou_thr"], par["alpha"], par["beta"]
            fijo = refine.apply(con_mascaras(fundir(ab, nombres, pesos, iou)), alfa, beta)
            metodos["platt_umbral"] = (fijo, C.umbral_a_fp(sub(fijo, tr), sub(gts, tr), 1.0)[0])
            if seleccion:  # como `pseudomass.deteccion.wbf.run`, pero mirando solo los pliegues de ajuste
                _G.update(crudos=crudos, gts=gts, ab=ab, tr=tr)
                with ProcessPoolExecutor(max_workers=min(workers, len(REJILLA_FAMILIAS))) as ex:  # fork: hereda _G
                    aptitudes = list(ex.map(_aptitud_rejilla, REJILLA_FAMILIAS))
                mejor = (-1.0, None)
                for (tag, w, i_thr), v in zip(REJILLA_FAMILIAS, aptitudes):  # misma regla de desempate que fuse.run
                    if v > mejor[0] + 1e-4:
                        ns, ps = _miembros_de(list(crudos), tag, w)
                        mejor = (v, (tag, w, i_thr, ns, ps))
                tag, w, i_thr, ns, ps = mejor[1]
                mb = con_mascaras(fundir(ab, ns, ps, i_thr))
                rej = {(a, b): fuse.fitness(sub(refine.apply(mb, a, b), tr), sub(gts, tr))
                       for a in (0.0, 0.25, 0.5, 0.75, 1.0) for b in (0.0, 0.5, 1.0)}
                a_, b_ = max(rej, key=rej.get)
                sel = refine.apply(mb, a_, b_)
                metodos["seleccion_completa"] = (sel, C.umbral_a_fp(sub(sel, tr), sub(gts, tr), 1.0)[0])
                elegidos.append({"rep": r, "pliegue": f, "familias": tag, "w_new": w, "iou": i_thr, "alfa": a_, "beta": b_})
            for m, (p, u) in metodos.items():
                res = C.evaluar_cascada_val([x["boxes"] for x in p], [x["scores"] for x in p], cache=cv, indices=te,
                                            umbral_fijo=u, reajuste=False)
                op = E.punto_operativo(p, gts, u, te)
                filas.append(res["tabla"].assign(metodo=m, rep=r, pliegue=f, umbral=u, fp_img_reservado=op["fp_img"]))
            print(f"[rep {r} pliegue {f}] {time.time() - t0:.0f} s  umbrales " +
                  " ".join(f"{m}={u:.4f}" for m, (_, u) in metodos.items()), flush=True)
    t = pd.concat(filas, ignore_index=True)
    t["paciente"] = pac[t.i.to_numpy(int)]
    t.to_csv(out / "anidada_masas.csv", index=False)
    res = resumir_anidada(t, reps_boot)
    res |= {"reps": reps, "pliegues": k, "seleccion": seleccion, "umbral_en_muestra": u_all, "elegidos": elegidos,
            "comprobacion": {"platt_max_dif": float(err_ab), "cajas_max_dif_px": err_cajas}}
    (out / "anidada.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({m: {c: v[c] for c in ("dice_todas", "optimismo_dice_todas", "sens", "fp_img_reservado")}
                      for m, v in res["metodos"].items()}, indent=1), flush=True)
    return res


def resumir_anidada(t, reps_boot: int = 2000) -> dict:
    """Dice reservado por metodo (media de repeticiones) y optimismo = en muestra - reservado, IC por paciente.

    Cada masa aparece una vez por repeticion; el bootstrap remuestrea pacientes con todas sus filas (todas las repeticiones).
    """
    ref = t[t.metodo == "en_muestra"].sort_values(["rep", "i", "masa"])
    out = {"metodos": {}}
    for m, g in t.groupby("metodo"):
        g = g.sort_values(["rep", "i", "masa"])
        uno, h = np.ones(len(g)), g.hallada.to_numpy(float)
        por_rep = g.groupby("rep").dice.mean()
        fp = g.drop_duplicates(["rep", "pliegue"]).fp_img_reservado
        d = {"dice_todas": ic_razon(g.dice, uno, g.paciente, reps_boot), "dice_halladas": ic_razon(g.dice, h, g.paciente, reps_boot),
             "sens": ic_razon(h, uno, g.paciente, reps_boot), "dice_todas_por_rep": [float(x) for x in por_rep],
             "fp_img_reservado": {"media": float(fp.mean()), "min": float(fp.min()), "max": float(fp.max())},
             "umbral": {"media": float(g.umbral.mean()), "min": float(g.umbral.min()), "max": float(g.umbral.max())}}
        if m != "en_muestra":
            assert (g.i.to_numpy() == ref.i.to_numpy()).all() and (g.masa.to_numpy() == ref.masa.to_numpy()).all()
        d["optimismo_dice_todas"] = ic_razon(ref.dice.to_numpy(), uno, ref.paciente, reps_boot, num2=g.dice.to_numpy(), den2=uno)
        d["optimismo_sens"] = ic_razon(ref.hallada.to_numpy(float), uno, ref.paciente, reps_boot, num2=h, den2=uno)
        out["metodos"][m] = d
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Auditoria de las cifras de la cascada (solo validacion).")
    ap.add_argument("modo", choices=("metrica", "anidada"))
    ap.add_argument("--base", choices=("cbis", "tompei"), default="cbis")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--pliegues", type=int, default=5)
    ap.add_argument("--seleccion", action="store_true")
    a = ap.parse_args(argv)
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)  # antes de importar torch
    if a.modo == "metrica":
        return auditar_metrica(a.base, a.out, "cuda", a.workers)
    return anidada(a.out, "cuda", a.workers, a.reps, a.pliegues, a.seleccion)


if __name__ == "__main__":
    main()
