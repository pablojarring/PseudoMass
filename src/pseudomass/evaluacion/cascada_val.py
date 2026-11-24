"""Dice de la cascada SOLO en validacion, reutilizable para barridos (etapa 2 del motor).

Reproduce la logica del reporte diario (`TESIS/AUTONOMO/reporte/make_reporte.py`, seccion 1):

1.  umbral del detector fijado en validacion a `fp_img` falsos positivos por imagen (criterio de
    acierto "centro de la caja dentro de la masa");
2.  cada deteccion aceptada (`puntuacion >= umbral`) que acierta una masa se lleva a una ventana de
    768 px con `contexto` veces su lado (como `cbis_cascade._cascade_window`), se recorta al centro de
    512 px y se segmenta con la U-Net ConvNeXt-T del laboratorio (con TTA de volteos);
3.  mascara = componente central de `prob > umbral_bin`; Dice contra la union de las mascaras anotadas
    de la ventana;
4.  Dice por masa = el mayor entre las detecciones que la tocan; masa no hallada = 0.
    "todas" promedia todas las masas; "halladas" solo las que alguna deteccion acierta.

Opcionalmente (`reajuste=True`) antes del umbral aplica el reajuste de cajas con la mascara
(`pseudomass.deteccion.reajuste`): caja = alfa * caja de mascara + (1 - alfa) * caja del detector y puntuacion *=
confianza ** beta, sobre las `top_k` cajas de mayor puntuacion de cada imagen. Las predicciones del
campeon (`final_predictions.npz`) YA vienen reajustadas (alfa 0.5, beta 1.0), por eso por defecto
`reajuste=False`.

Seguridad: solo se leen filas con `role == "val"`; si alguna fila de la lista es de prueba, o el numero
de imagenes no coincide con la validacion, se lanza `ErrorPrueba`. El CLI solo lee claves `val_*` del npz.

Uso:  python -m pseudomass.evaluacion.cascada_val --npz <final_predictions.npz> --gpu 0
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

VENTANA = 768
SEG_CAMPEON = {"config": "exp005_lab_segmentacion.yaml", "run": "r1_enc_convnext_t"}
CONTEXTO_REPORTE = 3.0
REDONDEO = 2  # decimales (px originales) de la caja en la clave de cache
TOP_K_REAJUSTE = 10


class ErrorPrueba(RuntimeError):
    """Se intento usar imagenes del conjunto de prueba (bloqueado por REGLAS.md)."""


def exigir_val(filas) -> None:
    """Lanza `ErrorPrueba` si alguna fila no es de validacion (en particular, de prueba)."""
    from pseudomass.evaluacion import roles as R

    roles, rol = {str(f["role"]) for f in filas}, R.cbis()  # "val" salvo roles.activar("test") con estado/PRUEBA_DESBLOQUEADA
    if roles - {rol}:
        raise ErrorPrueba(f"Solo se permite role == '{rol}'; recibido {sorted(roles)}. "
                          "La prueba oficial esta bloqueada (REGLAS.md).")


# --- piezas puras (sin GPU) ---------------------------------------------------------------------
def umbral_a_fp(preds: list[dict], gts: list[np.ndarray], fp_img: float = 1.0):
    """Umbral que deja `fp_img` FP por imagen (como el reporte) y sensibilidades a varios FP/img.

    Devuelve (umbral, sens {fp: sensibilidad}, n_masas). Misma regla que `cbis_cascade.evaluate`:
    puntuacion del FP numero floor(fp_img * N) (0-indexado) en orden descendente; 0.0 si hay menos.
    """
    from pseudomass.deteccion import detector

    gt_best, fp = detector.froc_inputs(preds, gts, "center")
    fp_all = np.sort(np.concatenate(fp))[::-1] if len(fp) else np.zeros(0)
    k = int(np.floor(fp_img * len(preds)))
    umbral = float(fp_all[k]) if k < len(fp_all) else 0.0
    sens = {f: detector.sensitivity_at(gt_best, fp_all, len(preds), f) for f in (0.25, 0.5, 1.0, 2.0, 4.0)}
    return umbral, sens, len(gt_best)


def asignar_detecciones(preds: list[dict], gts: list[np.ndarray], umbral: float) -> list[dict]:
    """Detecciones aceptadas (`score >= umbral`) con la masa que aciertan (la primera; -1 = falsa alarma)."""
    from pseudomass.deteccion import detector

    out = []
    for i, (p, g) in enumerate(zip(preds, gts)):
        keep = p["scores"] >= umbral
        boxes, scores = p["boxes"][keep], p["scores"][keep]
        hits = detector.hit_matrix(boxes, g, "center")
        for k, (b, s) in enumerate(zip(boxes, scores)):
            j = int(np.argmax(hits[k])) if hits[k].any() else -1
            out.append({"i": i, "box": b, "score": float(s), "masa": j})
    return out


def tabla_masas(gts: list[np.ndarray], dets: list[dict], image_ids=None):
    """Dice por masa = maximo entre las detecciones que la tocan; 0 si nadie. `dets` lleva `dice`."""
    import pandas as pd

    por_masa: dict[tuple[int, int], list[float]] = {}
    for d in dets:
        if d["masa"] >= 0:
            por_masa.setdefault((d["i"], d["masa"]), []).append(d["dice"])
    filas = []
    for i, g in enumerate(gts):
        for j in range(len(g)):
            v = por_masa.get((i, j), [])
            filas.append({"i": i, "image_id": image_ids[i] if image_ids is not None else None, "masa": j,
                          "hallada": len(v) > 0, "n_dets": len(v), "dice": float(max(v)) if v else 0.0,
                          "area": float((g[j, 2] - g[j, 0]) * (g[j, 3] - g[j, 1]))})
    return pd.DataFrame(filas, columns=["i", "image_id", "masa", "hallada", "n_dets", "dice", "area"])


def resumen_masas(tabla) -> tuple[float, float]:
    """(Dice de todas las masas, Dice de las halladas)."""
    todas = float(tabla.dice.mean()) if len(tabla) else float("nan")
    h = tabla[tabla.hallada]
    return todas, float(h.dice.mean()) if len(h) else float("nan")


def dice_binario(pred: np.ndarray, target: np.ndarray) -> float:
    """Dice de dos mascaras (igual que `seg_lab.contour_metrics(...)["dice"]`, sin las distancias de borde)."""
    total = float(pred.sum() + target.sum())
    return 1.0 if total == 0 else 2 * float(np.logical_and(pred, target).sum()) / total


# --- ventanas y segmentador (con cache) -------------------------------------------------------
def _ventanas_imagen(job):
    """Ventanas 512 (imagen uint16, mascara union bool) de varias cajas de una imagen; lee el DICOM una vez.

    Misma geometria y interpolacion que `cbis_cascade._cascade_window` (se verifica en la prueba).
    """
    import cv2
    import pydicom

    from pseudomass.datos.patches import _normalise

    image_path, mask_paths, boxes, size, context = job
    image = _normalise(pydicom.dcmread(image_path).pixel_array.astype(np.float32))
    union = np.zeros(image.shape, bool)
    for path in mask_paths:
        m = pydicom.dcmread(path).pixel_array > 0
        if m.shape != image.shape:
            m = cv2.resize(m.astype(np.uint8), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        union |= m
    return cortar_ventanas(image, union.astype(np.uint8), boxes, size, context)


def cortar_ventanas(image: np.ndarray, union: np.ndarray, boxes, size: int, context: float):
    """Ventanas 512 (imagen uint16, mascara bool) de cada caja `[x0, y0, x1, y1]` de la imagen original.

    `image` normalizada en [0, 1] y `union` uint8, ambas en la resolucion original. Reutilizable por otras bases.
    """
    import cv2

    from pseudomass.datos.patches import _crop
    from pseudomass.segmentacion.segmentation import CROP

    c0 = (size - CROP) // 2
    out = []
    for x0, y0, x1, y1 in boxes:
        side = max(int(round(max(y1 - y0, x1 - x0) * context)), 64)
        top, left = int((y0 + y1) // 2 - side // 2), int((x0 + x1) // 2 - side // 2)
        patch = cv2.resize(_crop(image, top, left, side), (size, size), interpolation=cv2.INTER_AREA)
        tgt = cv2.resize(_crop(union, top, left, side), (size, size), interpolation=cv2.INTER_NEAREST)
        out.append(((patch * 65535).astype(np.uint16)[c0:c0 + CROP, c0:c0 + CROP], tgt[c0:c0 + CROP, c0:c0 + CROP] > 0))
    return out


class CascadaVal:
    """Datos de validacion + segmentador + caches. Crear una vez y reutilizar en todo el barrido.

    Las subclases (p. ej. la base externa TOMPEI-CMMD) cambian `datos`, `exigir`, `_trabajo` y
    `_funcion_ventanas`; el resto (segmentador, TTA, caches) se reutiliza tal cual.
    """

    exigir = staticmethod(exigir_val)
    _funcion_ventanas = staticmethod(_ventanas_imagen)

    def __init__(self, device: str = "cuda", seg: dict | None = None, workers: int = 16, max_entradas: int = 4000):
        self.device, self.seg_cfg, self.workers = device, dict(seg or SEG_CAMPEON), workers
        self.max_entradas = max_entradas
        self._modelo = None
        self._datos = None
        self._tgt: dict = {}     # clave -> mascara anotada (bool 512x512)
        self._prob: dict = {}    # (clave, tta) -> probabilidad float32 512x512
        self.stats = {"ventanas": 0, "segmentaciones": 0, "aciertos_cache": 0}

    # datos -------------------------------------------------------------------------------------
    @property
    def datos(self) -> dict:
        if self._datos is None:
            import pandas as pd

            from pseudomass.config import Paths
            from pseudomass.deteccion import detector

            paths = Paths.load()
            cache = paths.datasets["cbis_detection_1536"]
            index = pd.read_csv(cache / "index.csv", keep_default_na=False)
            from pseudomass.evaluacion import roles as R

            val = index[index.role == R.cbis()].reset_index(drop=True)  # la clave sigue llamandose "val": filas del rol activo
            exigir_val(val.to_dict("records"))
            ds = detector.DetectionDataset(cache, val.to_dict("records"), train=False)
            parches = pd.read_csv(paths.datasets["cbis_ddsm_patches"] / "index.csv", dtype=str, keep_default_na=False)
            self._datos = {"val": val, "gts": [ds.boxes(i) for i in range(len(val))],
                           "por_imagen": parches.groupby("image_id"), "escala": val.scale.astype(float).to_numpy()}
        return self._datos

    @property
    def modelo(self):
        if self._modelo is None:
            import torch

            from pseudomass.config import REPO_ROOT, Paths, load_yaml
            from pseudomass.segmentacion import seg_lab

            cfg = load_yaml(REPO_ROOT / "configs" / "experiments" / self.seg_cfg["config"])
            spec = next(r for r in cfg["runs"] if r["name"] == self.seg_cfg["run"])
            seg = seg_lab.build(spec | {"weights": None}).to(self.device)
            seg.load_state_dict(torch.load(Paths.load().outputs / "experiments" / cfg["name"] / spec["name"] / "best.pt",
                                           map_location=self.device))
            self._modelo = seg.eval()
        return self._modelo

    def _trabajo(self, i: int, claves: list, contexto: float) -> tuple:
        """Argumentos de `_funcion_ventanas` para las cajas `claves` de la imagen `i` (CBIS: DICOM + mascaras)."""
        g = self.datos["por_imagen"].get_group(self.datos["val"].image_id[i])
        return (g.image_path.iloc[0], g.mask_path.tolist(), [k[1] for k in claves], VENTANA, contexto)

    # ventanas + probabilidades -----------------------------------------------------------------
    def _clave(self, i: int, box_cache, contexto: float):
        b = tuple(np.round(np.asarray(box_cache, np.float64) / self.datos["escala"][i], REDONDEO).tolist())
        return (i, b, float(contexto))

    def probabilidades(self, pedidos: list[tuple[int, np.ndarray]], contexto: float, tta: bool):
        """[(i, caja en px de cache)] -> (lista de prob 512x512, lista de mascara anotada bool)."""
        from pseudomass.segmentacion import seg_lab

        claves = [self._clave(i, b, contexto) for i, b in pedidos]
        faltan = [k for k in dict.fromkeys(claves) if (k, tta) not in self._prob]
        self.stats["aciertos_cache"] += len(claves) - len(faltan)
        if faltan:
            d = self.datos
            por_img: dict[int, list] = {}
            for k in faltan:
                por_img.setdefault(k[0], []).append(k)
            jobs = [self._trabajo(i, ks, contexto) for i, ks in por_img.items()]
            with ProcessPoolExecutor(max_workers=self.workers) as pool:
                resultado = list(pool.map(self._funcion_ventanas, jobs, chunksize=2))
            ordenadas = [k for ks in por_img.values() for k in ks]
            ventanas = [w for ws in resultado for w in ws]
            self.stats["ventanas"] += len(ventanas)
            probs = seg_lab.predict(self.modelo, np.stack([w[0] for w in ventanas]), self.device, tta=tta)
            self.stats["segmentaciones"] += len(ventanas)
            for k, (_, tgt), p in zip(ordenadas, ventanas, probs):
                self._tgt[k] = tgt
                self._prob[(k, tta)] = p
        # Se toma lo pedido ANTES de expulsar: una llamada con mas de `max_entradas` ventanas distintas
        # (p. ej. 614 imagenes x 10 cajas) no debe perder lo que acaba de calcular.
        salida = [self._prob[(k, tta)] for k in claves], [self._tgt[k] for k in claves]
        while len(self._prob) > self.max_entradas:  # expulsa lo mas antiguo
            viejo = next(iter(self._prob))
            del self._prob[viejo]
        return salida


_DEFECTO: dict[tuple, CascadaVal] = {}


def cache_defecto(device: str = "cuda", seg: dict | None = None) -> CascadaVal:
    clave = (device, json.dumps(seg or SEG_CAMPEON, sort_keys=True))
    if clave not in _DEFECTO:
        _DEFECTO[clave] = CascadaVal(device, seg)
    return _DEFECTO[clave]


# --- reajuste de cajas con la mascara (opcional) -----------------------------------------------
def mascaras_de_cajas(preds: list[dict], cv: CascadaVal, contexto: float, tta: bool, umbral_bin: float,
                      top_k: int = TOP_K_REAJUSTE) -> list[dict]:
    """Anade `mask_boxes` / `mask_conf` (cache px) a las `top_k` cajas de mayor puntuacion de cada imagen.

    No depende de alfa ni beta: se puede calcular una vez y aplicar `pseudomass.deteccion.reajuste.apply` muchas veces.
    """
    from pseudomass.deteccion import reajuste as refine

    pedidos, donde = [], []
    for i, p in enumerate(preds):
        for idx in np.argsort(-p["scores"])[:top_k]:
            pedidos.append((i, p["boxes"][idx]))
            donde.append((i, int(idx)))
    probs, _ = cv.probabilidades(pedidos, contexto, tta)
    nuevas = [p | {"mask_boxes": np.full((len(p["boxes"]), 4), np.nan, np.float32),
                   "mask_conf": np.full(len(p["boxes"]), np.nan, np.float32)} for p in preds]
    c = (VENTANA - probs[0].shape[0]) // 2 if len(probs) else 0
    for (i, idx), (_, b), prob in zip(donde, pedidos, probs):
        box, conf = refine.mask_box(prob, umbral_bin)
        nuevas[i]["mask_conf"][idx] = conf
        if box is None:
            continue
        # misma geometria que refine.segment_boxes, con la caja redondeada de la clave de cache
        x0, y0, x1, y1 = np.round(np.asarray(b, np.float64) / cv.datos["escala"][i], REDONDEO)
        side = max(int(round(max(y1 - y0, x1 - x0) * contexto)), 64)
        top, left = int((y0 + y1) // 2 - side // 2), int((x0 + x1) // 2 - side // 2)
        f = side / VENTANA
        orig = np.array([left + (box[0] + c) * f, top + (box[1] + c) * f, left + (box[2] + c) * f, top + (box[3] + c) * f])
        nuevas[i]["mask_boxes"][idx] = orig * cv.datos["escala"][i]
    return nuevas


def reajustar(preds: list[dict], cv: CascadaVal, alfa: float, beta: float, contexto: float, tta: bool,
              umbral_bin: float, top_k: int = TOP_K_REAJUSTE) -> list[dict]:
    """Aplica `pseudomass.deteccion.reajuste.apply` con las mascaras de las `top_k` cajas de cada imagen (cache compartida)."""
    from pseudomass.deteccion import reajuste as refine

    return refine.apply(mascaras_de_cajas(preds, cv, contexto, tta, umbral_bin, top_k), alfa, beta)


# --- API principal ------------------------------------------------------------------------------
def evaluar_cascada_val(boxes_por_img, scores_por_img, *, fp_img: float = 1.0, seg: dict | None = None,
                        tta: bool = True, umbral_bin: float = 0.5, contexto: float = CONTEXTO_REPORTE,
                        reajuste: bool = False, alfa: float = 0.5, beta: float = 1.0,
                        top_k_reajuste: int = TOP_K_REAJUSTE, cache: CascadaVal | None = None,
                        device: str = "cuda", indices=None, umbral_fijo: float | None = None) -> dict:
    """Dice de la cascada en validacion para unas predicciones de deteccion (cajas en px de la imagen reducida).

    `boxes_por_img[i]` (N,4) y `scores_por_img[i]` (N,) alineados con las 188 imagenes `role == "val"` de
    `cbis_detection_1536/index.csv`. Devuelve dice_todas, dice_halladas, sens_1fp, umbral, n_masas, tabla
    (DataFrame por masa), sens (FROC a 0.25-4 FP/img) y tiempos. `cache` reutiliza modelo y ventanas.

    `indices` (opcional): posiciones (0..187) de un subconjunto de imagenes de validacion. Entonces el umbral a
    `fp_img` FP/img se fija SOLO en ese subconjunto (FP del subconjunto / n.o de imagenes del subconjunto) y el
    Dice se mide solo en el; `boxes_por_img`/`scores_por_img` siguen alineados con las 188 imagenes. Las filas
    de `tabla` conservan `i` = posicion global. Con `indices=None` se exigen exactamente las 188 imagenes.

    `umbral_fijo` (opcional): usa ese umbral de puntuacion en vez de buscar el de `fp_img` FP/img (p. ej. el
    ajustado en CBIS para evaluar una base externa sin reajustar nada); `sens` sigue siendo el FROC del conjunto.
    """
    t0 = time.time()
    cv = cache or cache_defecto(device, seg)
    d = cv.datos
    cv.exigir(d["val"].to_dict("records"))
    if len(boxes_por_img) != len(d["val"]) or len(scores_por_img) != len(d["val"]):
        raise ErrorPrueba(f"Se esperaban {len(d['val'])} imagenes de validacion y llegaron "
                          f"{len(boxes_por_img)}/{len(scores_por_img)}: no se evalua otra particion.")
    preds = [{"boxes": np.asarray(b, np.float32).reshape(-1, 4), "scores": np.asarray(s, np.float32).reshape(-1)}
             for b, s in zip(boxes_por_img, scores_por_img)]
    if reajuste:  # por caja, independiente del umbral: se aplica sobre las 188 y luego se recorta
        preds = reajustar(preds, cv, alfa, beta, contexto, tta, umbral_bin, top_k_reajuste)
    gts = d["gts"]
    ids = d["val"].image_id.tolist()
    glob = np.arange(len(preds))
    if indices is not None:
        glob = np.asarray(indices, dtype=np.int64).reshape(-1)
        if glob.size == 0 or glob.min() < 0 or glob.max() >= len(preds) or len(np.unique(glob)) != glob.size:
            raise ValueError("`indices` debe ser un subconjunto no vacio y sin repetidos de 0..%d" % (len(preds) - 1))
        preds, gts, ids = [preds[i] for i in glob], [gts[i] for i in glob], [ids[i] for i in glob]
    umbral, sens, n_masas = umbral_a_fp(preds, gts, fp_img)
    if umbral_fijo is not None:
        umbral = float(umbral_fijo)
    dets = asignar_detecciones(preds, gts, umbral)
    golpes = [x for x in dets if x["masa"] >= 0]  # las falsas alarmas no entran en el Dice por masa
    if golpes:
        from pseudomass.evaluacion.analysis import _central_component

        probs, tgts = cv.probabilidades([(int(glob[x["i"]]), x["box"]) for x in golpes], contexto, tta)
        for x, p, t in zip(golpes, probs, tgts):
            x["dice"] = dice_binario(_central_component(p > umbral_bin), t)
    tabla = tabla_masas(gts, golpes, ids)
    tabla["i"] = glob[tabla["i"].to_numpy(dtype=int)] if len(tabla) else tabla["i"]
    todas, halladas = resumen_masas(tabla)
    return {"dice_todas": todas, "dice_halladas": halladas, "sens_1fp": sens[1.0], "sens": sens,
            "umbral": umbral, "n_masas": n_masas, "n_halladas": int(tabla.hallada.sum()),
            "n_imagenes": len(preds), "n_detecciones": len(dets), "n_aciertos": len(golpes),
            "tabla": tabla, "segundos": time.time() - t0, "cache": dict(cv.stats),
            "params": {"fp_img": fp_img, "tta": tta, "umbral_bin": umbral_bin, "contexto": contexto,
                       "reajuste": reajuste, "alfa": alfa, "beta": beta, "seg": cv.seg_cfg, "umbral_fijo": umbral_fijo,
                       "n_indices": None if indices is None else int(glob.size)}}


def cargar_npz_val(ruta) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Cajas y puntuaciones de las claves `val_{i}_boxes/scores` (las claves de prueba no se leen)."""
    from pseudomass.evaluacion import roles as R

    z, r = np.load(ruta), R.cbis()  # "val"; "test" solo con la prueba desbloqueada
    n = 0
    while f"{r}_{n}_boxes" in z.files:
        n += 1
    return [z[f"{r}_{i}_boxes"] for i in range(n)], [z[f"{r}_{i}_scores"] for i in range(n)]


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Dice de la cascada en VALIDACION (la prueba esta bloqueada).")
    ap.add_argument("--npz", required=True, help="npz con claves val_{i}_boxes / val_{i}_scores")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--fp", type=float, default=1.0)
    ap.add_argument("--contexto", type=float, default=CONTEXTO_REPORTE)
    ap.add_argument("--umbral-bin", type=float, default=0.5)
    ap.add_argument("--sin-tta", action="store_true")
    ap.add_argument("--reajuste", action="store_true", help="aplicar reajuste alfa/beta (el npz del campeon ya lo trae)")
    ap.add_argument("--alfa", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=1.0)
    a = ap.parse_args(argv)
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    boxes, scores = cargar_npz_val(a.npz)
    r = evaluar_cascada_val(boxes, scores, fp_img=a.fp, tta=not a.sin_tta, umbral_bin=a.umbral_bin,
                            contexto=a.contexto, reajuste=a.reajuste, alfa=a.alfa, beta=a.beta)
    print(f"Validacion: {r['n_imagenes']} imagenes, {r['n_masas']} masas, umbral a {a.fp:g} FP/img = {r['umbral']:.4f}")
    print(f"dice_val_todas    {r['dice_todas']:.4f}")
    print(f"dice_val_halladas {r['dice_halladas']:.4f}  ({r['n_halladas']}/{r['n_masas']} halladas)")
    print(f"sens_val_1fp      {r['sens_1fp']:.4f}")
    print("sens (FP/img):", {k: round(v, 4) for k, v in r["sens"].items()})
    print(f"tiempo {r['segundos']:.1f} s · cache {r['cache']}")
    return r


if __name__ == "__main__":
    main()
