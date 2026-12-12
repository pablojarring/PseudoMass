"""Campeon (12 detectores + Platt + WBF + reajuste por mascara + U-Net ConvNeXt-T) sobre TOMPEI-CMMD `val_ext`.

SIN reentrenar y SIN reajustar nada en TOMPEI: los 12 miembros, los parametros de Platt por miembro, los
pesos y el IoU del WBF y el (alfa, beta) del reajuste son los ya fijados en CBIS-DDSM
(`TESIS/DETECTOR/outputs/conjunto_heterogeneo/summary.json`, que reproduce `pseudomass.deteccion.wbf.run`). Lo unico que
se mide con TOMPEI es el umbral de puntuacion de la variante "1 FP/img de la propia base".

Pasos (todos sobre las imagenes `role == "val_ext"` de `tompei_cmmd_1536/index.csv`):

1.  Cada miembro predice la imagen y su espejo (volteo horizontal, como en CBIS). Faster R-CNN con
    `ensemble.predict_tta`; YOLOv11/RT-DETR con las mismas conversiones que `pseudomass.deteccion.predict_ultra`
    (PNG de 8 bits = `round(npy / 65535 * 255)` en tres canales, `imgsz=1536`, `conf=0.001`, `iou=0.6`).
2.  Platt por miembro y WBF ponderado (`pseudomass.deteccion.wbf`), cajas en pixeles de la cache de 1.536.
3.  Reajuste: ventana 3x de cada una de las 10 mejores cajas sobre el DICOM original, U-Net con TTA,
    caja = 0,5 * caja de la mascara + 0,5 * caja fundida, puntuacion *= confianza (`cascada_val.mascaras_de_cajas`
    + `pseudomass.deteccion.reajuste.apply`). Se guarda `pred_val_ext.npz`.
4.  Cascada: cada deteccion con `puntuacion >= umbral` que acierta una masa (centro de la caja dentro de la masa)
    se segmenta igual que en CBIS (`cascada_val.evaluar_cascada_val`); Dice por masa = el mayor entre las
    detecciones que la tocan; masa no hallada = 0 ("todas") o fuera ("halladas").

Tres umbrales: (a) el de 1 FP/img de la validacion CBIS (`umbral_cbis_fijo`, la evaluacion sin ajuste); (b) el que
da 1 FP/img en las imagenes `val_ext` CON masa (convencion de CBIS, que no tiene normales); (c) el que da 1 FP/img
en todas las imagenes `val_ext` (con negativas).

REGLA: la particion `test_ext` esta BLOQUEADA. `exigir_val_ext` lanza `ErrorPruebaExterna` si llega cualquier fila
que no sea `val_ext`; se llama al leer el indice, en cada prediccion y en la cascada. Tampoco se lee ninguna
clave de prueba de CBIS (solo `val_*` de `final_predictions.npz`).

Uso:  python -m pseudomass.evaluacion.campeon --gpu 3 [--limite N] [--cache DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pseudomass.evaluacion import cascada_val as C
from pseudomass.evaluacion import roles as R
from pseudomass.datos.externas import tompei_cmmd as T
from pseudomass import rutas

DETECTOR = rutas.campeon()
CACHE = T.SALIDA
SALIDA = rutas.experimento("exp028_tompei_campeon")
RESUMEN_CAMPEON = DETECTOR / "outputs" / "conjunto_heterogeneo" / "summary.json"
NPZ_CAMPEON = DETECTOR / "outputs" / "conjunto_heterogeneo" / "final_predictions.npz"
FP_PUNTOS = (0.25, 0.5, 1.0, 2.0, 4.0)


class ErrorPruebaExterna(RuntimeError):
    """Se intento usar imagenes que no son de `val_ext` (la prueba `test_ext` esta bloqueada)."""


def exigir_val_ext(filas) -> None:
    """Lanza `ErrorPruebaExterna` si alguna fila (dict con `role`) no es `val_ext`, o si no hay ninguna."""
    roles = {str(f["role"]) for f in _registros(filas)}
    if not roles:
        raise ErrorPruebaExterna("No hay filas: nada que evaluar.")
    if roles != {R.externo()}:
        raise ErrorPruebaExterna(f"Solo se permite role == '{R.externo()}'; recibido {sorted(roles)}. "
                                 "La particion test_ext esta bloqueada.")


def _registros(filas) -> list[dict]:
    return filas.to_dict("records") if hasattr(filas, "to_dict") else list(filas)


def cargar_filas(cache: Path = CACHE, limite: int | None = None):
    """Filas `val_ext` del indice (la guarda corre antes de abrir ninguna imagen).

    `limite` (prueba): N imagenes, la mitad con masa, en el orden del indice.
    """
    import pandas as pd

    indice = pd.read_csv(Path(cache) / "index.csv", keep_default_na=False)
    val = indice[indice.role == R.externo()]
    if limite:
        pos = val[val.n_masses.astype(int) > 0].head(limite // 2)
        neg = val[val.n_masses.astype(int) == 0].head(limite - len(pos))
        val = val.loc[sorted(set(pos.index) | set(neg.index))]
    val = val.reset_index(drop=True)
    exigir_val_ext(val)
    return val


def parametros_campeon() -> dict:
    """Miembros, Platt, pesos, IoU del WBF y (alfa, beta) del campeon, fijados en CBIS (solo estas claves)."""
    s = json.loads(RESUMEN_CAMPEON.read_text())
    return {k: s[k] for k in ("calibration", "members", "weights", "iou_thr", "alpha", "beta")}


# --- localizar DICOM y mascaras ---------------------------------------------------------------
def _cabeceras_de(arg):
    pid, n = arg
    completa, dcm = T.serie_completa(pid, n)
    return pid, (T._cabeceras_paciente(dcm) if completa else None)


def localizar_dicom(filas, trabajadores: int = 16) -> dict[str, dict]:
    """image_id -> {dicom, json}: mismo emparejamiento (vista MLO + lateralidad) que `tompei_cmmd`."""
    exigir_val_ext(filas)
    reg = _registros(filas)
    esperadas = T.esperadas_por_paciente()
    pacientes = sorted({r["study_id"] for r in reg})
    with ProcessPoolExecutor(max_workers=trabajadores) as pool:
        cabs = dict(pool.map(_cabeceras_de, [(p, esperadas.get(p)) for p in pacientes], chunksize=4))
    out = {}
    for r in reg:
        lado = "L" if r["laterality"] == "LEFT" else "R"
        hits = [c for c in (cabs[r["study_id"]] or []) if T.es_mlo(c["vista"]) and c["lado_ef"] == lado]
        if len(hits) != 1:
            raise RuntimeError(f"{r['image_id']}: {len(hits)} DICOM MLO emparejados (se esperaba 1)")
        if (hits[0]["alto"], hits[0]["ancho"]) != (int(r["height"]), int(r["width"])):
            raise RuntimeError(f"{r['image_id']}: el DICOM no tiene el tamano del indice")
        js = T._json_dir() / f"{r['study_id']}_MLO_{lado}_AnnotationFile.json"
        out[r["image_id"]] = {"dicom": hits[0]["ruta"], "json": str(js) if js.exists() else ""}
    return out


def _ventanas_externa(job):
    """Ventanas 512 (imagen, mascara de masas rasterizada del JSON) de varias cajas; lee el DICOM una vez."""
    from pseudomass.datos.patches import _normalise

    dicom, ruta_json, cajas, tam, contexto = job
    cruda = T._imagen_cruda(dicom)
    union = np.zeros(cruda.shape, np.uint8)
    if ruta_json:
        polis = [p for e, p in T.leer_json(ruta_json)["poligonos"] if e == "mass"]
        union = T.rasterizar(polis, cruda.shape).astype(np.uint8)
    return C.cortar_ventanas(_normalise(cruda), union, cajas, tam, contexto)


class CascadaExterna(C.CascadaVal):
    """`CascadaVal` sobre las imagenes `val_ext` de TOMPEI-CMMD (ventanas del DICOM y poligonos originales)."""

    exigir = staticmethod(exigir_val_ext)
    _funcion_ventanas = staticmethod(_ventanas_externa)

    def __init__(self, filas, cache: Path, rutas: dict, **kw):
        super().__init__(**kw)
        exigir_val_ext(filas)
        from pseudomass.deteccion import detector

        reg = _registros(filas)
        ds = detector.DetectionDataset(Path(cache), reg, train=False)
        self._datos = {"val": filas.reset_index(drop=True), "gts": [ds.boxes(i) for i in range(len(reg))],
                       "escala": filas.scale.astype(float).to_numpy(), "rutas": rutas}

    def _trabajo(self, i, claves, contexto):
        d = self.datos
        r = d["rutas"][d["val"].image_id[i]]
        return (r["dicom"], r["json"], [k[1] for k in claves], C.VENTANA, contexto)


# --- miembros -----------------------------------------------------------------------------------
def _ruta_miembro(out: Path, nombre: str) -> Path:
    return out / ("miembros_test_ext" if R.en_prueba() else "miembros") / (nombre.replace(":", "_") + "_tta.npz")


def ruta_pred(out: Path) -> Path:
    """Predicciones finales del campeon en la base externa: `pred_val_ext.npz` o `pred_test_ext.npz` segun el rol."""
    return Path(out) / f"pred_{R.externo()}.npz"


def ruta_rutas(out: Path) -> Path:
    """DICOM y poligonos localizados: `rutas_dicom.json` (validacion, el de siempre) o `rutas_dicom_test_ext.json`."""
    return Path(out) / ("rutas_dicom_test_ext.json" if R.en_prueba() else "rutas_dicom.json")


def _frcnn(nombre: str, reg: list[dict], cache: Path, device: str):
    import torch

    from pseudomass.config import load_yaml
    from pseudomass.deteccion import detector, ensemble

    cfg_path = next(rutas.configs_experimentos().glob(f"**/{nombre}.yaml"))
    modelo = detector.build_detector(load_yaml(cfg_path)["model"], 1536)
    modelo.load_state_dict(torch.load(rutas.experimento(nombre) / "faster_rcnn_r50_fpn" / "best.pt",
                                      map_location="cpu"))
    modelo = modelo.to(device).eval()
    return ensemble.predict_tta(modelo, detector.DetectionDataset(Path(cache), reg, train=False), device, True)


def _ultra(run: str, reg: list[dict], cache: Path, device: str):
    if "rtdetr" in run:
        from ultralytics import RTDETR as Modelo
    else:
        from ultralytics import YOLO as Modelo
    # `run`: nombre de un miembro del campeon o ruta completa a unos pesos `best.pt` (miembros nuevos, H-7)
    modelo = Modelo(run if run.endswith(".pt") else str(DETECTOR / "outputs" / "members" / run / "weights" / "best.pt"))
    dev = device.split(":")[-1]
    out = []
    for r in reg:
        gris = (np.load(Path(cache) / f"{r['image_id']}.npy").astype(np.float32) / 65535.0 * 255).round().astype(np.uint8)
        imagen = np.repeat(gris[:, :, None], 3, axis=2)  # igual que cv2.imread del PNG gris de CBIS
        vistas = []
        for espejo in (False, True):
            im = imagen[:, ::-1].copy() if espejo else imagen
            res = modelo.predict(im, imgsz=1536, conf=0.001, iou=0.6, max_det=100, device=dev, verbose=False)[0]
            cajas, punt = res.boxes.xyxy.float().cpu().numpy(), res.boxes.conf.float().cpu().numpy()
            if espejo:
                cajas = cajas.copy()
                cajas[:, [0, 2]] = imagen.shape[1] - cajas[:, [2, 0]]
            vistas.append({"boxes": cajas, "scores": punt})
        out.append(vistas)
    return out


def predecir_miembro(nombre: str, filas, cache: Path = CACHE, device: str = "cuda:0"):
    """Vistas (original + espejo) de un miembro en las imagenes `val_ext`. `nombre`: `frcnn:<exp>` o `ultra:<run>`."""
    exigir_val_ext(filas)
    reg = _registros(filas)
    tipo, _, id_ = nombre.partition(":")
    return (_frcnn if tipo == "frcnn" else _ultra)(id_, reg, cache, device)


def miembros_en_disco(nombres, filas, out: Path, cache: Path, device: str) -> dict:
    from pseudomass.deteccion.ensemble import _load, _save

    out_m = {}
    for n in nombres:
        f = _ruta_miembro(out, n)
        if f.exists():
            out_m[n] = _load(f)[R.externo()]
            if len(out_m[n]) == len(filas):
                continue
            print(f"[miembro] {n}: la cache de disco no cuadra ({len(out_m[n])} imagenes), se rehace", flush=True)
        t0 = time.time()
        out_m[n] = predecir_miembro(n, filas, cache, device)
        f.parent.mkdir(parents=True, exist_ok=True)
        _save(f, {R.externo(): out_m[n]})
        print(f"[miembro] {n}: {len(filas)} imagenes en {time.time() - t0:.0f} s", flush=True)
    return out_m


def fusionar(miembros: dict, par: dict) -> list[dict]:
    """Platt por miembro (parametros de CBIS) y WBF ponderado (pesos e IoU de CBIS)."""
    from pseudomass.deteccion import wbf as fuse

    cal = {n: fuse.calibrate({R.externo(): v}, tuple(par["calibration"][n])) for n, v in miembros.items()}
    return fuse.fuse(cal, par["members"], par["weights"], R.externo(), par["iou_thr"])


# --- metricas -----------------------------------------------------------------------------------
def guardar_preds(ruta: Path, preds: list[dict], ids) -> None:
    np.savez_compressed(ruta, ids=np.asarray(list(ids)),
                        **{f"{R.externo()}_{i}_{k}": v for i, p in enumerate(preds) for k, v in p.items() if k in ("boxes", "scores")})


def cargar_preds(ruta: Path) -> list[dict]:
    z = np.load(ruta)
    n = 0
    while f"{R.externo()}_{n}_boxes" in z.files:
        n += 1
    return [{"boxes": z[f"{R.externo()}_{i}_boxes"], "scores": z[f"{R.externo()}_{i}_scores"]} for i in range(n)]


def punto_operativo(preds, gts, umbral: float, idx) -> dict:
    """Sensibilidad (criterio de centro) y FP/imagen aceptando `puntuacion >= umbral`, sobre las imagenes `idx`."""
    from pseudomass.deteccion import detector

    gt_best, fp = detector.froc_inputs([preds[i] for i in idx], [gts[i] for i in idx], "center")
    return {"sens": float(np.mean(gt_best >= umbral)) if len(gt_best) else float("nan"),
            "fp_img": float(sum((f >= umbral).sum() for f in fp) / len(idx)), "n_imagenes": len(idx)}


def froc(preds, gts, idx, criterio: str = "center") -> dict:
    from pseudomass.deteccion import detector

    return {str(k): float(v) for k, v in detector.froc_table([preds[i] for i in idx], [gts[i] for i in idx], criterio,
                                                             FP_PUNTOS).items()}


def mapas(preds, gts, idx) -> dict:
    from pseudomass.evaluacion import metricas as M

    s = M.coco_summary([preds[i] for i in idx], [gts[i] for i in idx])
    return {k: float(s[k]) for k in ("mAP50", "mAP50_95", "mAP75")}


def bootstrap_pacientes(res: dict, preds, gts, filas, umbral: float, con_masa, n: int = 1000, semilla: int = 0) -> dict:
    """IC95 por pacientes (remuestreo de pacientes) de sens, Dice (todas / halladas) y FP/img con umbral fijo."""
    from pseudomass.deteccion import detector

    pac = filas.study_id.to_numpy()
    nombres, inv = np.unique(pac, return_inverse=True)
    P = len(nombres)
    tabla = res["tabla"]
    ip = inv[tabla["i"].to_numpy(dtype=int)]
    _, fp = detector.froc_inputs(preds, gts, "center")
    fp_img = np.array([(f >= umbral).sum() for f in fp], float)
    es_masa = np.zeros(len(filas), bool)
    es_masa[list(con_masa)] = True

    def agr(v, indices):
        return np.bincount(indices, weights=v, minlength=P)

    masas = agr(np.ones(len(tabla)), ip)
    halladas = agr(tabla.hallada.to_numpy(float), ip)
    suma_dice = agr(tabla.dice.to_numpy(float), ip)
    imgs, fp_t = agr(np.ones(len(filas)), inv), agr(fp_img, inv)
    imgs_m, fp_m = agr(es_masa.astype(float), inv), agr(fp_img * es_masa, inv)
    rng = np.random.default_rng(semilla)
    sel = rng.integers(0, P, (n, P))
    S = lambda a: a[sel].sum(1)  # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        dist = {"sens": S(halladas) / S(masas), "dice_todas": S(suma_dice) / S(masas),
                "dice_halladas": S(suma_dice) / S(halladas), "fp_img_todas": S(fp_t) / S(imgs),
                "fp_img_solo_con_masa": S(fp_m) / S(imgs_m)}
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in dist.items()}


def variante(nombre, preds, gts, filas, cv, *, fp_img=None, umbral_fijo=None, indices=None, con_masa, carpeta: Path,
            bootstrap: int = 1000) -> dict:
    res = C.evaluar_cascada_val([p["boxes"] for p in preds], [p["scores"] for p in preds], fp_img=fp_img or 1.0,
                                cache=cv, indices=indices, umbral_fijo=umbral_fijo, reajuste=False)
    u = res["umbral"]
    todas, masa = list(range(len(preds))), sorted(con_masa)
    out = {"umbral": u, "dice_todas": res["dice_todas"], "dice_halladas": res["dice_halladas"],
           "n_masas": res["n_masas"], "n_halladas": res["n_halladas"], "n_detecciones_aceptadas": res["n_detecciones"],
           "n_detecciones_que_aciertan": res["n_aciertos"],
           "operativo_todas_las_imagenes": punto_operativo(preds, gts, u, todas),
           "operativo_solo_con_masa": punto_operativo(preds, gts, u, masa)}
    out["sens"] = out["operativo_todas_las_imagenes"]["sens"]
    out["ic95_pacientes"] = bootstrap_pacientes(res, preds, gts, filas, u, masa, bootstrap)
    t = res["tabla"].copy()
    t["role"] = R.externo()
    t.to_csv(carpeta / f"tabla_masas_{nombre}.csv", index=False)
    print(f"[{nombre}] umbral {u:.4f} | Dice todas {res['dice_todas']:.4f} halladas {res['dice_halladas']:.4f} "
          f"({res['n_halladas']}/{res['n_masas']}) | FP/img {out['operativo_todas_las_imagenes']['fp_img']:.3f} "
          f"(solo con masa {out['operativo_solo_con_masa']['fp_img']:.3f})", flush=True)
    return out


def umbral_cbis_val(fp_img: float = 1.0) -> dict:
    """Umbral que da `fp_img` FP/img en la validacion de CBIS con las predicciones del campeon (solo claves `val_*`)."""
    from pseudomass.deteccion import datos_yolo as data

    boxes, scores = C.cargar_npz_val(NPZ_CAMPEON)
    preds = [{"boxes": np.asarray(b, np.float32).reshape(-1, 4), "scores": np.asarray(s, np.float32)} for b, s in zip(boxes, scores)]
    u, sens, n = C.umbral_a_fp(preds, data.gts("val"), fp_img)
    return {"umbral": u, "n_imagenes_val_cbis": len(preds), "n_masas_val_cbis": n,
            "sens_val_cbis": {str(k): v for k, v in sens.items()}}


def referencia_cbis_val(device: str) -> dict:
    boxes, scores = C.cargar_npz_val(NPZ_CAMPEON)
    r = C.evaluar_cascada_val(boxes, scores, fp_img=1.0, device=device, cache=C.CascadaVal(device))
    return {"umbral": r["umbral"], "dice_todas": r["dice_todas"], "dice_halladas": r["dice_halladas"],
            "n_masas": r["n_masas"], "n_halladas": r["n_halladas"], "sens": {str(k): v for k, v in r["sens"].items()}}


def evaluar(filas, preds: list[dict], cv, carpeta: Path, bootstrap: int = 1000) -> dict:
    """Todas las cifras de val_ext a partir de las predicciones finales (cajas reajustadas)."""
    exigir_val_ext(filas)
    gts = cv.datos["gts"]
    con_masa = [i for i, g in enumerate(gts) if len(g)]
    todas = list(range(len(preds)))
    cb = umbral_cbis_val(1.0)
    print(f"umbral CBIS-val a 1 FP/img: {cb['umbral']:.4f} (cascade.json: 0.1372)", flush=True)
    res = {"umbral_cbis": cb, "n_imagenes": len(preds), "n_con_masa": len(con_masa),
           "n_masas": int(sum(len(g) for g in gts)), "n_pacientes": int(filas.study_id.nunique()),
           "n_pacientes_con_masa": int(filas.study_id.iloc[con_masa].nunique())}
    res["variantes"] = {
        "umbral_cbis_fijo": variante("umbral_cbis_fijo", preds, gts, filas, cv, umbral_fijo=cb["umbral"],
                                     con_masa=con_masa, carpeta=carpeta, bootstrap=bootstrap),
        "1fp_img_solo_con_masa": variante("1fp_img_solo_con_masa", preds, gts, filas, cv, fp_img=1.0, indices=con_masa,
                                          con_masa=con_masa, carpeta=carpeta, bootstrap=bootstrap),
        "1fp_img_todas": variante("1fp_img_todas", preds, gts, filas, cv, fp_img=1.0, con_masa=con_masa,
                                  carpeta=carpeta, bootstrap=bootstrap)}
    res["froc_centro"] = {"todas_las_imagenes": froc(preds, gts, todas), "solo_con_masa": froc(preds, gts, con_masa)}
    res["froc_iou50"] = {"todas_las_imagenes": froc(preds, gts, todas, "iou50"),
                         "solo_con_masa": froc(preds, gts, con_masa, "iou50")}
    res["map"] = {"todas_las_imagenes": mapas(preds, gts, todas), "solo_con_masa": mapas(preds, gts, con_masa)}
    # Oraculo: la caja anotada como deteccion (puntuacion 1) -> Dice del segmentador solo, sin error del detector.
    orac = C.evaluar_cascada_val(gts, [np.ones(len(g), np.float32) for g in gts], cache=cv, umbral_fijo=0.5, reajuste=False)
    res["oraculo_caja_anotada"] = {"dice_todas": orac["dice_todas"], "n_masas": orac["n_masas"]}
    print(f"[oraculo] Dice con la caja anotada {orac['dice_todas']:.4f}", flush=True)
    res["cascada_cache"] = dict(cv.stats)
    return res


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Campeon en TOMPEI-CMMD val_ext (test_ext bloqueada).")
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--out", type=Path, default=SALIDA)
    ap.add_argument("--gpu", type=int, default=3)
    ap.add_argument("--limite", type=int, default=None, help="N imagenes val_ext (prueba)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--sin-referencia", action="store_true", help="no recalcular la cascada de la validacion CBIS")
    ap.add_argument("--rol", choices=["val", "test"], default="val", help="test: exige estado/PRUEBA_DESBLOQUEADA y solo guarda predicciones")
    a = ap.parse_args(argv)
    R.activar(a.rol)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)  # antes de importar torch
    device = "cuda:0"
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    filas = cargar_filas(a.cache, a.limite)
    par = parametros_campeon()
    conteo = {"imagenes": len(filas), "pacientes": int(filas.study_id.nunique()), "imagenes_con_masa": int((filas.n_masses.astype(int) > 0).sum()),
              "masas": int(filas.n_masses.astype(int).sum()), "limite": a.limite, "cache": str(a.cache)}
    print(f"{R.externo()}:", json.dumps(conteo), flush=True)
    filas[["image_id", "study_id", "n_masses", "neg_kind", "scale", "cache_h", "cache_w"]].to_csv(a.out / f"imagenes_{R.externo()}.csv", index=False)

    miembros = miembros_en_disco(par["members"], filas, a.out, a.cache, device)
    fusion = fusionar(miembros, par)
    guardar_preds(a.out / f"pred_{R.externo()}_fusion_sin_reajuste.npz", fusion, filas.image_id)
    print(f"[fusion] {len(par['members'])} miembros, {sum(len(p['scores']) for p in fusion)} cajas ({time.time() - t0:.0f} s)", flush=True)

    rutas_f = ruta_rutas(a.out)
    if rutas_f.exists() and set(json.loads(rutas_f.read_text())) == set(filas.image_id):
        rutas = json.loads(rutas_f.read_text())
    else:
        rutas = localizar_dicom(filas, a.workers)
        rutas_f.write_text(json.dumps(rutas, indent=0))
    cv = CascadaExterna(filas, a.cache, rutas, device=device, workers=a.workers)

    mb = C.mascaras_de_cajas(fusion, cv, C.CONTEXTO_REPORTE, True, 0.5, C.TOP_K_REAJUSTE)
    from pseudomass.deteccion import reajuste as refine

    refine.save(a.out / ("fusion_con_mascaras_test_ext.npz" if R.en_prueba() else "fusion_con_mascaras.npz"), mb)
    final = refine.apply(mb, par["alpha"], par["beta"])
    guardar_preds(ruta_pred(a.out), final, filas.image_id)
    print(f"[reajuste] alfa {par['alpha']} beta {par['beta']} ({time.time() - t0:.0f} s)", flush=True)
    if R.en_prueba():  # en prueba solo se predice; las cifras las calcula una vez `scripts/sistema/prueba_unica.sh` con umbrales congelados
        print(f"TERMINADO predicciones de {R.externo()} -> {ruta_pred(a.out)}", flush=True)
        return {}

    res = evaluar(filas, final, cv, a.out, a.bootstrap)
    res |= {"conteo": conteo, "parametros_campeon": {k: par[k] for k in ("members", "weights", "iou_thr", "alpha", "beta")},
            "segmentador": C.SEG_CAMPEON | {"tta": True, "contexto": C.CONTEXTO_REPORTE, "umbral_bin": 0.5},
            "aviso": "TOMPEI solo MLO, digital (Guangzhou; fabricante no documentado en el DICOM, ver docs/historico/r1_equipo_densidad.md); nada reajustado salvo el umbral de las variantes 1 FP/img propias.",
            "particion_bloqueada": "test_ext no se ha leido ni inferido"}
    if not a.sin_referencia:
        res["referencia_cbis_val"] = referencia_cbis_val(device)
        r = res["referencia_cbis_val"]
        print(f"[ref CBIS val] Dice todas {r['dice_todas']:.4f} halladas {r['dice_halladas']:.4f} umbral {r['umbral']:.4f}", flush=True)
    res["segundos"] = time.time() - t0
    (a.out / "resultados.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"TERMINADO en {res['segundos']:.0f} s -> {a.out / 'resultados.json'}", flush=True)
    return res


if __name__ == "__main__":
    main()
