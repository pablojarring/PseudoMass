"""N6: efecto del recorte de la verdad terreno en el Dice de la cascada. SOLO VALIDACION.

    python scripts/n6_recorte_gt.py generar --gpu 1     # GPU: reproduce detecciones y segmenta (guarda las predicciones binarias)
    python scripts/n6_recorte_gt.py medir               # CPU: pega cada prediccion en la imagen y la compara con la mascara anotada
    python scripts/n6_recorte_gt.py resumir             # CPU: reproduccion de la cifra oficial, tablas, IC, docs/n6_recorte_gt.md

Problema. En la cascada cada deteccion se lleva a una ventana de 3 veces el lado mayor de la caja (768 px); la red ve los 512 px
centrales (= 2 veces ese lado) y el Dice se calcula dentro de ese cuadro, con la verdad terreno = union de TODAS las mascaras de la
imagen recortada al mismo cuadro (`cascada_val.cortar_ventanas`). Si la caja es mucho menor que la masa, la mascara anotada queda
recortada y el Dice sale favorecido.

Medicion. Para la masa emparejada con la deteccion de MAYOR PUNTUACION (la que usa la metrica oficial, `evaluar_seg.dice_top`) se toma
la prediccion oficial (componente central de `prob > 0,5`), se pega de vuelta en coordenadas de la imagen ORIGINAL (de la que se
recorto la ventana; la ventana de 512 px se reparte por vecino mas cercano con la misma geometria que `cortar_ventanas`, fuera del
cuadro la prediccion vale 0) y se compara con
  * la mascara anotada COMPLETA de esa masa (`dice_masa_sin`),
  * la UNION de las mascaras de la imagen sin recortar (`dice_union_sin`),
y, como controles en el mismo pegado, con esas mascaras recortadas al cuadro (`dice_masa_rec`, `dice_union_rec`). `dice_union_rec` debe
reproducir el Dice oficial salvo el ruido de remuestreo (el oficial compara en la rejilla de la ventana, no en la original).
`frac_fuera_masa` = fraccion de los pixeles de la mascara de esa masa que queda fuera del cuadro de 512 px.
Masa = una mascara de lesion en CBIS; una componente conexa (8 vecinos) de la union en las demas bases (asi se definieron las cajas).

Solo se leen imagenes `role == "val"` (CBIS) o `val_ext` (externas); las guardas de `CascadaVal` y `CascadaExterna` lanzan error con
cualquier otro rol. No se ajusta nada: umbrales y Platt salen de la validacion como en `evaluar_seg`. INbreast: permiso en tramite.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

EXP = Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments")
SALIDA = EXP / "exp069_n6_recorte_gt"
REPO = Path(__file__).resolve().parents[1]
X054, DET, CESM, INB = EXP / "exp054_pseudo_sam", EXP / "exp048_ultra_digital", EXP / "exp047_cdd_cesm", EXP / "exp059_inbreast"
MIEMBROS = ["exp017_g2_05_5a29ab1d", "exp017_g3_07_db1f1c00", "exp022_top3_s2", "exp022_top3_s3", "exp042_vd_cut_s11", "exp042_vd_cut_s12",
            "exp042_vd_cut_s13", "exp042_vd_top3_s4", "exp042_vd_top3_s5", "exp042_vd_top3_s6"]
# base -> (carpeta de las corridas de referencia, clave en ellas, etiqueta)
BASES = {"cbis": (EXP / "exp057_prueba_unica_saml" / "val", "cbis_val", "CBIS val"),
         "tompei": (EXP / "exp057_prueba_unica_saml" / "val", "tompei_val_ext", "TOMPEI val_ext"),
         "cesm": (EXP / "exp057_prueba_unica_saml" / "val", "cesm_val_ext", "CDD-CESM val_ext"),
         "inbreast": (INB / "val", "cesm_val_ext", "INbreast val_ext [permiso en tramite]")}
CONTEXTO, VENTANA, CROP = 3.0, 768, 512
SEGS = ("campeon", "c_saml")
SISTEMAS = {"campeon": ("campeon", "campeon"), "intermedio": ("ev10", "campeon"), "candidato": ("ev10", "c_saml")}
REGISTRADA = {"campeon": "cbis", "intermedio": "propio", "candidato": "propio"}  # regla de cada sistema en la diferencia registrada
UMBRAL_FUERA = 0.05
REPLICAS = 10_000


# =============================== piezas puras (sin GPU) =========================================
def geometria(box, contexto: float = CONTEXTO) -> tuple[int, int, int]:
    """(top, left, lado) en px originales de la ventana de una caja `[x0, y0, x1, y1]`; igual que `cascada_val.cortar_ventanas`."""
    x0, y0, x1, y1 = box
    side = max(int(round(max(y1 - y0, x1 - x0) * contexto)), 64)
    return int((y0 + y1) // 2 - side // 2), int((x0 + x1) // 2 - side // 2), side


def lienzo(box, contexto: float = CONTEXTO) -> tuple[int, int, int, int]:
    """(y0, y1, x0, x1) en px originales que contiene el cuadro de 512 px de la ventana (con 1 px de margen)."""
    top, left, side = geometria(box, contexto)
    f, c0 = side / VENTANA, (VENTANA - CROP) // 2
    return (top + int(np.floor(c0 * f)) - 1, top + int(np.ceil((c0 + CROP) * f)) + 1,
            left + int(np.floor(c0 * f)) - 1, left + int(np.ceil((c0 + CROP) * f)) + 1)


def pegar(pred: np.ndarray, box, contexto: float = CONTEXTO) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Pega la prediccion binaria 512 x 512 en coordenadas originales (vecino mas cercano, misma geometria que `cortar_ventanas`).

    Devuelve (prediccion pegada bool, mascara bool de los pixeles que caen dentro del cuadro de 512, (y0, y1, x0, x1) del lienzo).
    El pixel original (y, x) toma el pixel de ventana floor((y - top) / f) - c0 con f = lado / 768; el resto del lienzo vale 0.
    """
    top, left, side = geometria(box, contexto)
    f, c0 = side / VENTANA, (VENTANA - CROP) // 2
    y0, y1, x0, x1 = lienzo(box, contexto)
    v = np.floor((np.arange(y0, y1) - top) / f).astype(np.int64) - c0
    u = np.floor((np.arange(x0, x1) - left) / f).astype(np.int64) - c0
    vy, ux = (v >= 0) & (v < CROP), (u >= 0) & (u < CROP)
    out = np.zeros((y1 - y0, x1 - x0), bool)
    out[np.ix_(vy, ux)] = np.asarray(pred, bool)[np.ix_(v[vy], u[ux])]
    return out, np.outer(vy, ux), (y0, y1, x0, x1)


def _en_lienzo(mascara: np.ndarray, caja: tuple) -> np.ndarray:
    """Recorte de `mascara` al lienzo (y0, y1, x0, x1), con ceros fuera de la imagen."""
    y0, y1, x0, x1 = caja
    out = np.zeros((y1 - y0, x1 - x0), bool)
    a0, a1, b0, b1 = max(y0, 0), min(y1, mascara.shape[0]), max(x0, 0), min(x1, mascara.shape[1])
    if a1 > a0 and b1 > b0:
        out[a0 - y0:a1 - y0, b0 - x0:b1 - x0] = mascara[a0:a1, b0:b1]
    return out


def _dice(inter: float, a: float, b: float) -> float:
    return 1.0 if a + b == 0 else 2.0 * inter / (a + b)


def medir_ventana(pred: np.ndarray, masa: np.ndarray, union: np.ndarray, box, contexto: float = CONTEXTO) -> dict:
    """Dice sin recortar y recortado de una prediccion 512 x 512 contra la mascara de su masa y contra la union (px originales)."""
    p, dentro, caja = pegar(pred, box, contexto)
    n_p, out = float(p.sum()), {}
    for nombre, g in (("masa", masa), ("union", union)):
        g_lienzo = _en_lienzo(g, caja)
        total, en_cuadro, inter = float(g.sum()), float((g_lienzo & dentro).sum()), float((g_lienzo & p).sum())
        out[f"dice_{nombre}_sin"] = _dice(inter, n_p, total)        # verdad terreno completa
        out[f"dice_{nombre}_rec"] = _dice(inter, n_p, en_cuadro)    # recortada al cuadro (control en el mismo pegado)
        out[f"fuera_{nombre}"] = float(1.0 - en_cuadro / total) if total > 0 else float("nan")
        out[f"area_{nombre}"] = total
    return out


def componentes(union: np.ndarray) -> list[np.ndarray]:
    """Mascaras de las componentes conexas (8 vecinos) de la union, en el orden de `tompei_cmmd.cajas_de_mascara` (por y0, x0)."""
    import cv2

    n, etiquetas = cv2.connectedComponents(union.astype(np.uint8), connectivity=8)
    piezas = []
    for k in range(1, n):
        filas, cols = np.nonzero(etiquetas == k)
        piezas.append(((float(filas.min()), float(cols.min())), etiquetas == k))
    return [m for _, m in sorted(piezas, key=lambda t: t[0])]


def caja_de(mascara: np.ndarray) -> list[float]:
    filas, cols = np.nonzero(mascara)
    return [float(cols.min()), float(filas.min()), float(cols.max() + 1), float(filas.max() + 1)]


def ic_boot(dif: np.ndarray, grupos: np.ndarray, n_boot: int = REPLICAS, semilla: int = 0) -> dict:
    """Media de `dif` (una por masa) e IC 95 % remuestreando pacientes: el mismo calculo que `r1_contrastes.contraste` (`ic95_masa`)."""
    r1 = _r1()
    dif = np.asarray(dif, np.float64)
    pac, suma, n = r1.por_paciente(dif, grupos)
    idx = np.random.default_rng(semilla).integers(0, len(pac), size=(n_boot, len(pac)))
    b = suma[idx].sum(1) / n[idx].sum(1)
    return {"dif": float(dif.mean()), "ic95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}


def _r1():
    spec = importlib.util.spec_from_file_location("r1_contrastes", Path(__file__).resolve().parent / "r1_contrastes.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# =============================== mascaras anotadas por masa (CPU) ===============================
def masas_imagen(kind: str, spec, forma: tuple[int, int]) -> tuple[list[np.ndarray], np.ndarray]:
    """([mascara de cada masa, en el orden del indice de cajas], union) a la resolucion original de la imagen."""
    import cv2

    if kind == "cbis":  # una mascara de lesion por masa (las vacias no tienen caja, como en `cbis_cascade._decode_cbis`)
        import pydicom

        masas = []
        for ruta in spec:
            m = pydicom.dcmread(ruta).pixel_array > 0
            if m.shape != forma:
                m = cv2.resize(m.astype(np.uint8), (forma[1], forma[0]), interpolation=cv2.INTER_NEAREST) > 0
            if m.any():
                masas.append(m)
        union = np.zeros(forma, bool)
        for m in masas:
            union |= m
        return masas, union
    from massfeat.autonomo.externas import tompei_cmmd as T

    if kind == "tompei":
        polis = [p for e, p in T.leer_json(spec)["poligonos"] if e == "mass"]
        union = T.rasterizar(polis, forma)
    elif kind == "cesm":
        from massfeat.autonomo.externas import cdd_cesm

        union = cdd_cesm.mascara_regiones(cdd_cesm.leer_regiones()[spec], forma)
    elif kind == "inbreast":
        from massfeat.autonomo.externas import inbreast

        union = T.rasterizar(inbreast.poligonos_masa(inbreast.leer_xml(spec)), forma)
    else:
        raise ValueError(kind)
    return componentes(union), union


def procesar_imagen(job):
    """Mide todas las ventanas de una imagen. job = (kind, spec, forma, [(ventana, masa, caja, caja_indice, {seg: pred empaquetada})])."""
    kind, spec, forma, items = job
    masas, union = masas_imagen(kind, spec, forma)
    out = []
    for w, j, caja, caja_indice, preds in items:
        if j >= len(masas) or not np.allclose(caja_de(masas[j]), caja_indice, atol=1e-6):
            raise RuntimeError(f"la masa {j} reconstruida no coincide con la caja del indice {caja_indice}")
        for seg, empaquetada in preds.items():
            pred = np.unpackbits(empaquetada)[:CROP * CROP].reshape(CROP, CROP).astype(bool)
            out.append((w, seg, medir_ventana(pred, masas[j], union, caja)))
    return out


# =============================== generar (GPU) ==================================================
def _bases(device: str):
    """{base: (cv, preds del campeon, carpeta de E_V10, rol de E_V10, pacientes)} de las cuatro bases; todo val / val_ext."""
    from massfeat.autonomo import cascada_val as C
    from massfeat.autonomo import roles as R
    from massfeat.autonomo.auditoria import paciente_de
    from massfeat.autonomo.externas import cdd_cesm, inbreast
    from massfeat.autonomo.externas import evaluar_campeon as E

    cbis = C.CascadaVal(device)
    boxes, scores = C.cargar_npz_val(E.NPZ_CAMPEON)
    preds_c = [{"boxes": np.asarray(b, np.float32).reshape(-1, 4), "scores": np.asarray(s, np.float32)} for b, s in zip(boxes, scores)]
    filas = E.cargar_filas()
    tompei = E.CascadaExterna(filas, E.CACHE, json.loads(E.ruta_rutas(E.SALIDA).read_text()), device=device)
    cv_c, p_c, _, pac_c = cdd_cesm.cargar(CESM, device)
    cv_i, p_i, _, pac_i = inbreast.cargar(INB, device)
    rc, rx = R.cbis(), R.externo()
    return {"cbis": (cbis, preds_c, DET, rc, [paciente_de(s) for s in cbis.datos["val"].image_id]),
            "tompei": (tompei, E.cargar_preds(E.ruta_pred(E.SALIDA)), DET, rx, filas.study_id.tolist()),
            "cesm": (cv_c, p_c, DET / "cesm", rx, [str(x) for x in pac_c]),
            "inbreast": (cv_i, p_i, INB / "ev10", rx, [str(x) for x in pac_i])}


def generar(gpu: int, salida: Path) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    from massfeat.autonomo import cascada_val as C
    from massfeat.autonomo import evaluar_seg as ES
    from massfeat.autonomo import factores_digital as F
    from massfeat.autonomo import roles as R
    from massfeat.detection import seg_lab
    from massfeat.detection.analysis import _central_component

    R.activar("val")
    device = "cuda:0"
    salida.mkdir(parents=True, exist_ok=True)
    bases = _bases(device)
    cbis = bases["cbis"][0]
    campeon = cbis.modelo
    modelos = {"campeon": campeon, "c_saml": ES.conjunto([ES.cargar_modelo(X054 / f"saml_s{i}" / "best.pt", device) for i in (1, 2, 3, 4)])}
    platt = {b: F.platt_miembros(MIEMBROS, carpeta, cbis.datos["gts"]) for b, (_, _, carpeta, _, _) in bases.items()}
    # detecciones de E_V10 por base (Platt de CBIS val, WBF, reajuste con el segmentador del campeon): igual que `evaluar_seg --detecciones`
    dets = {"campeon": {b: v[1] for b, v in bases.items()}, "ev10": {}}
    for b, (cv, _, carpeta, rol, _) in bases.items():
        t0 = time.time()
        dets["ev10"][b] = C.reajustar(F.fundir_conjunto(MIEMBROS, carpeta, rol, None, platt=platt[b]), cv, 0.5, 1.0, C.CONTEXTO_REPORTE, True, 0.5)
        print(f"[{b}] E_V10 fundido y reajustado: {time.time() - t0:.0f} s", flush=True)
    umbral_cbis = {d: C.umbral_a_fp(dets[d]["cbis"], cbis.datos["gts"], 1.0)[0] for d in dets}
    resumen = {}
    for b, (cv, _, _, _, pacientes) in bases.items():
        t0 = time.time()
        gts, d = cv.datos["gts"], cv.datos
        cv.exigir(d["val"].to_dict("records"))
        corridas, ventanas = {}, {}   # corrida -> {umbral, masas}; clave de ventana -> indice
        for det in dets:
            propio = float(C.umbral_a_fp(dets[det][b], gts, 1.0)[0]) if b != "cbis" else float(umbral_cbis[det])
            for regla, u in (("cbis", float(umbral_cbis[det])), ("propio", propio)):
                golpes = [x for x in C.asignar_detecciones(dets[det][b], gts, u) if x["masa"] >= 0]
                mejor = {}
                for x in golpes:   # misma regla que `evaluar_seg.dice_top`: la de mayor puntuacion (la primera si hay empate)
                    k = (x["i"], x["masa"])
                    if k not in mejor or x["score"] > mejor[k]["score"]:
                        mejor[k] = x
                masas = []
                for k, x in sorted(mejor.items()):
                    clave = cv._clave(x["i"], x["box"], C.CONTEXTO_REPORTE)
                    w = ventanas.setdefault(clave, len(ventanas))
                    masas.append([k[0], k[1], w, x["score"]])
                corridas[f"{det}_{regla}"] = {"umbral": u, "masas": masas}
        claves = list(ventanas)
        pedidos = [(k[0], np.asarray(k[1]) * float(d["escala"][k[0]])) for k in claves]   # caja de la clave (px originales) -> px de cache
        xg, tg = ES.ventanas(cv, pedidos, C.CONTEXTO_REPORTE)
        reg = {"i": np.array([k[0] for k in claves]), "caja": np.array([k[1] for k in claves], np.float64)}
        j_de = {}
        for run in corridas.values():
            for i, j, w, _ in run["masas"]:
                j_de[w] = j
        reg["masa"] = np.array([j_de[w] for w in range(len(claves))])
        reg["caja_indice"] = np.array([json.loads(d["val"].masses[i])[j_de[w]]["box"] for w, (i, *_r) in enumerate(claves)], np.float64)
        for nombre, m in modelos.items():
            pg = seg_lab.predict(m, xg, device, tta=True)
            binarias = [_central_component(p > 0.5) for p in pg]
            reg[f"pred_{nombre}"] = np.stack([np.packbits(x) for x in binarias])
            reg[f"dice_oficial_{nombre}"] = np.array([C.dice_binario(x, t) for x, t in zip(binarias, tg)])
        np.savez_compressed(salida / f"ventanas_{b}.npz", **reg)
        n_masas = [len(g) for g in gts]
        (salida / f"corridas_{b}.json").write_text(json.dumps({"corridas": corridas, "n_masas_imagen": n_masas, "pacientes_imagen": pacientes,
                                                               "n_ventanas": len(claves)}))
        resumen[b] = {"ventanas": len(claves), "masas": int(sum(n_masas)), "segundos": round(time.time() - t0, 1),
                      "umbrales": {k: v["umbral"] for k, v in corridas.items()}}
        print(f"[{b}] {len(claves)} ventanas, {sum(n_masas)} masas, {time.time() - t0:.0f} s", flush=True)
    (salida / "generar.json").write_text(json.dumps(resumen, indent=1))
    print("TERMINADO generar", flush=True)


# =============================== medir (CPU) ====================================================
def trabajo(cv, kind: str, i: int):
    d = cv.datos
    fila = d["val"].iloc[i]
    forma = (int(fila.height), int(fila.width))
    if kind == "cbis":
        return forma, d["por_imagen"].get_group(fila.image_id).mask_path.tolist()
    return forma, d["rutas"][fila.image_id]["json"]


def medir(salida: Path, workers: int = 16) -> None:
    from massfeat.autonomo import roles as R

    R.activar("val")
    bases = _bases("cpu")
    for b, (cv, *_) in bases.items():
        t0 = time.time()
        z = dict(np.load(salida / f"ventanas_{b}.npz"))
        kind = b
        por_imagen: dict[int, list] = {}
        for w in range(len(z["i"])):
            preds = {s: z[f"pred_{s}"][w] for s in SEGS}
            por_imagen.setdefault(int(z["i"][w]), []).append((w, int(z["masa"][w]), z["caja"][w].tolist(), z["caja_indice"][w].tolist(), preds))
        jobs = []
        for i, items in por_imagen.items():
            forma, spec = trabajo(cv, kind, i)
            jobs.append((kind, spec, forma, items))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            res = [r for lote in pool.map(procesar_imagen, jobs, chunksize=2) for r in lote]
        campos = ["dice_masa_sin", "dice_masa_rec", "dice_union_sin", "dice_union_rec", "fuera_masa", "fuera_union", "area_masa", "area_union"]
        out = {f"{c}__{s}": np.full(len(z["i"]), np.nan) for c in campos for s in SEGS}
        for w, s, m in res:
            for c in campos:
                out[f"{c}__{s}"][w] = m[c]
        np.savez_compressed(salida / f"medidas_{b}.npz", **out)
        print(f"[{b}] {len(res)} mediciones, {time.time() - t0:.0f} s", flush=True)
    print("TERMINADO medir", flush=True)


# =============================== resumir (CPU) ==================================================
def series(salida: Path, b: str) -> dict:
    """Por corrida (detector_regla) y segmentador: series por masa (orden de `tabla_masas`) de cada variante del Dice y de la fraccion fuera."""
    z, m = np.load(salida / f"ventanas_{b}.npz"), np.load(salida / f"medidas_{b}.npz")
    c = json.loads((salida / f"corridas_{b}.json").read_text())
    n_img = c["n_masas_imagen"]
    base = np.concatenate([[0], np.cumsum(n_img)])
    n = int(base[-1])
    out = {"umbral": {k: v["umbral"] for k, v in c["corridas"].items()}}
    for run, info in c["corridas"].items():
        for seg in SEGS:
            s = {"oficial": np.zeros(n), "hallada": np.zeros(n, bool)}
            for k in ("dice_masa_sin", "dice_masa_rec", "dice_union_sin", "dice_union_rec"):
                s[k] = np.zeros(n)
            for k in ("fuera_masa", "area_masa"):
                s[k] = np.full(n, np.nan)
            for i, j, w, _ in info["masas"]:
                p = base[i] + j
                s["hallada"][p] = True
                s["oficial"][p] = z[f"dice_oficial_{seg}"][w]
                for k in ("dice_masa_sin", "dice_masa_rec", "dice_union_sin", "dice_union_rec", "fuera_masa", "area_masa"):
                    s[k][p] = m[f"{k}__{seg}"][w]
            out[f"{run}|{seg}"] = s
    return out


def referencia(b: str) -> dict:
    """Cifras oficiales: Dice de mayor puntuacion de `tabla.json` y series por masa de los `dice_por_masa_*.npz` (solo validacion)."""
    carpeta, nombre, _ = BASES[b]
    t = json.loads((carpeta / "tabla.json").read_text())["bases"][nombre]
    z = {(d, r): dict(np.load(carpeta / f"{d}_{r}" / f"dice_por_masa_{nombre}.npz")) for d in ("campeon", "ev10") for r in ("cbis", "propio")}
    j = {(d, r): json.loads((carpeta / f"{d}_{r}" / "evaluar_seg.json").read_text()) for d in ("campeon", "ev10") for r in ("cbis", "propio")}
    return {"tabla": t, "z": z, "umbral": {f"{d}_{r}": j[(d, r)][f"umbral_{nombre}"] for d, r in j}, "grupos": np.asarray(z[("campeon", "cbis")]["grupos_cascada"]).astype(str)}


def _clave_serie(k: str) -> str:
    """'candidato|propio' -> clave de `series`: 'ev10_propio|c_saml'."""
    sis, regla = k.split("|")
    det, seg = SISTEMAS[sis]
    return f"{det}_{regla}|{seg}"


def resumir(salida: Path) -> dict:
    res = {"bases": {}, "reproduccion": {}}
    for b in BASES:
        s, ref = series(salida, b), referencia(b)
        g = ref["grupos"]
        filas, repro = {}, {}
        for sis, (det, seg) in SISTEMAS.items():
            for regla in ("cbis", "propio"):
                x = s[f"{det}_{regla}|{seg}"]
                of = ref["z"][(det, regla)][f"cascada_top__{seg}"]
                repro[f"{sis}|{regla}"] = {"mio": float(x["oficial"].mean()), "tabla": ref["tabla"]["sistemas"][f"{sis}|{regla}"]["dice_top"],
                                           "max_abs_por_masa": float(np.abs(x["oficial"] - of).max()),
                                           "dif_umbral": abs(s["umbral"][f"{det}_{regla}"] - ref["umbral"][f"{det}_{regla}"])}
                repro[f"{sis}|{regla}"]["dif_media"] = abs(repro[f"{sis}|{regla}"]["mio"] - repro[f"{sis}|{regla}"]["tabla"])
                h = x["hallada"]
                f = {"n_masas": int(len(g)), "n_halladas": int(h.sum()),
                     "dice_recortado_oficial": float(x["oficial"].mean()), "dice_masa_sin": float(x["dice_masa_sin"].mean()),
                     "dice_union_sin": float(x["dice_union_sin"].mean()), "dice_masa_rec": float(x["dice_masa_rec"].mean()),
                     "dice_union_rec": float(x["dice_union_rec"].mean()),
                     "dif_masa_sin_menos_oficial": ic_boot(x["dice_masa_sin"] - x["oficial"], g),
                     "dif_union_sin_menos_oficial": ic_boot(x["dice_union_sin"] - x["oficial"], g),
                     "dif_masa_sin_menos_masa_rec": ic_boot(x["dice_masa_sin"] - x["dice_masa_rec"], g),   # recorte puro, mismo pegado
                     "dif_masa_rec_menos_union_rec": ic_boot(x["dice_masa_rec"] - x["dice_union_rec"], g),  # otras masas de la imagen, mismo pegado
                     "ruido_pegado_union_rec_menos_oficial": float((x["dice_union_rec"] - x["oficial"]).mean()),
                     "ruido_pegado_abs_media_halladas": float(np.abs(x["dice_union_rec"] - x["oficial"])[h].mean()) if h.any() else float("nan")}
                if h.any():
                    fu = x["fuera_masa"][h]
                    mal = fu > UMBRAL_FUERA
                    f |= {"fuera_media_halladas": float(fu.mean()), "fuera_mediana_halladas": float(np.median(fu)),
                          "n_fuera_mayor_5pc": int(mal.sum()), "frac_fuera_mayor_5pc": float(mal.mean()),
                          "dice_oficial_halladas": float(x["oficial"][h].mean()), "dice_masa_sin_halladas": float(x["dice_masa_sin"][h].mean()),
                          "dice_oficial_fuera_mayor_5pc": float(x["oficial"][h][mal].mean()) if mal.any() else float("nan"),
                          "dice_masa_sin_fuera_mayor_5pc": float(x["dice_masa_sin"][h][mal].mean()) if mal.any() else float("nan")}
                filas[f"{sis}|{regla}"] = f
        contr = {}
        for etq, (a, c) in {"registrada: candidato(propio) - campeon(cbis)": ("candidato|propio", "campeon|cbis"),
                            "igual regla (propio): candidato - campeon": ("candidato|propio", "campeon|propio"),
                            "igual regla (cbis): candidato - campeon": ("candidato|cbis", "campeon|cbis"),
                            "detector, registrada: intermedio(propio) - campeon(cbis)": ("intermedio|propio", "campeon|cbis"),
                            "segmentador (propio): candidato - intermedio": ("candidato|propio", "intermedio|propio")}.items():
            xa, xc = (s[_clave_serie(k)] for k in (a, c))
            d_of = xa["oficial"] - xc["oficial"]
            d_masa = xa["dice_masa_sin"] - xc["dice_masa_sin"]
            d_union = xa["dice_union_sin"] - xc["dice_union_sin"]
            d_rec = xa["dice_masa_rec"] - xc["dice_masa_rec"]   # misma masa, recortada, en el mismo pegado: aisla el recorte
            contr[etq] = {"oficial": ic_boot(d_of, g), "masa_sin": ic_boot(d_masa, g), "union_sin": ic_boot(d_union, g),
                          "cambio_masa_sin_menos_oficial": ic_boot(d_masa - d_of, g), "cambio_union_sin_menos_oficial": ic_boot(d_union - d_of, g),
                          "cambio_recorte_puro": ic_boot(d_masa - d_rec, g)}
        res["bases"][b] = {"etiqueta": BASES[b][2], "n_masas": int(len(g)), "n_pacientes": int(len(set(g))), "sistemas": filas, "contrastes": contr}
        res["reproduccion"][b] = repro
    res["reproduccion_max"] = {"dif_media": max(v["dif_media"] for r in res["reproduccion"].values() for v in r.values()),
                               "max_abs_por_masa": max(v["max_abs_por_masa"] for r in res["reproduccion"].values() for v in r.values()),
                               "dif_umbral": max(v["dif_umbral"] for r in res["reproduccion"].values() for v in r.values())}
    (salida / "n6.json").write_text(json.dumps(res, indent=1))
    return res


def a_markdown(res: dict) -> str:
    f3 = lambda x: f"{x:.3f}".replace(".", ",")  # noqa: E731
    fd = lambda v: f"{v['dif']:+.3f} [{v['ic95'][0]:+.3f}; {v['ic95'][1]:+.3f}]".replace(".", ",")  # noqa: E731
    pc = lambda x: f"{100 * x:.1f} %".replace(".", ",")  # noqa: E731
    L = ["### Dice por base y sistema (cada sistema con su regla de umbral registrada)", "",
         "| Base | Sistema (regla) | Dice recortado (oficial) | Sin recortar, masa | Sin recortar, unión | Dif. masa - oficial [IC 95 %] | Dif. unión - oficial [IC 95 %] | "
         "Recorte puro (masa sin - masa recortada) [IC 95 %] | Halladas con > 5 % fuera | Fuera, media de halladas |", "|---|---|---|---|---|---|---|---|---|---|"]
    for b, t in res["bases"].items():
        for sis in SISTEMAS:
            f = t["sistemas"][f"{sis}|{REGISTRADA[sis]}"]
            L.append(f"| {t['etiqueta']} | {sis} ({REGISTRADA[sis]}) | {f3(f['dice_recortado_oficial'])} | {f3(f['dice_masa_sin'])} | {f3(f['dice_union_sin'])} | "
                     f"{fd(f['dif_masa_sin_menos_oficial'])} | {fd(f['dif_union_sin_menos_oficial'])} | {fd(f['dif_masa_sin_menos_masa_rec'])} | "
                     f"{f['n_fuera_mayor_5pc']}/{f['n_halladas']} ({pc(f['frac_fuera_mayor_5pc'])}) | {pc(f['fuera_media_halladas'])} |")
    L += ["", "### Las otras reglas de umbral (campeón e intermedio con la otra regla; candidato con `cbis`)", "",
          "| Base | Sistema (regla) | Oficial | Sin recortar, masa | Sin recortar, unión | Recorte puro [IC 95 %] | Halladas con > 5 % fuera |", "|---|---|---|---|---|---|---|"]
    for b, t in res["bases"].items():
        for sis in SISTEMAS:
            regla = "propio" if REGISTRADA[sis] == "cbis" else "cbis"
            f = t["sistemas"][f"{sis}|{regla}"]
            if b in ("cbis", "cesm", "inbreast") and sis == "campeon":
                continue  # en esas bases las dos reglas dan las mismas detecciones del campeon
            L.append(f"| {t['etiqueta']} | {sis} ({regla}) | {f3(f['dice_recortado_oficial'])} | {f3(f['dice_masa_sin'])} | {f3(f['dice_union_sin'])} | "
                     f"{fd(f['dif_masa_sin_menos_masa_rec'])} | {f['n_fuera_mayor_5pc']}/{f['n_halladas']} ({pc(f['frac_fuera_mayor_5pc'])}) |")
    L += ["", "### Diferencias entre sistemas, con y sin recorte", "",
          "| Base | Contraste | Oficial [IC 95 %] | Sin recortar, masa [IC 95 %] | Sin recortar, unión [IC 95 %] | Cambio (masa sin - oficial) [IC 95 %] | Cambio por el recorte puro [IC 95 %] |", "|---|---|---|---|---|---|---|"]
    for b, t in res["bases"].items():
        for etq, c in t["contrastes"].items():
            L.append(f"| {t['etiqueta']} | {etq} | {fd(c['oficial'])} | {fd(c['masa_sin'])} | {fd(c['union_sin'])} | {fd(c['cambio_masa_sin_menos_oficial'])} | {fd(c['cambio_recorte_puro'])} |")
    L += ["", "### Control del pegado (ruido de remuestreo)", "", "| Base | Pegado recortado a la unión - Dice oficial, media | Valor absoluto medio en halladas |", "|---|---|---|"]
    for b, t in res["bases"].items():
        f = t["sistemas"][f"candidato|{REGISTRADA['candidato']}"]
        L.append(f"| {t['etiqueta']} | {f['ruido_pegado_union_rec_menos_oficial']:+.4f} | {f['ruido_pegado_abs_media_halladas']:.4f} |".replace(".", ","))
    return "\n".join(L)


# =============================== CLI ============================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("orden", choices=["generar", "medir", "resumir"])
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--salida", type=Path, default=SALIDA)
    a = ap.parse_args(argv)
    if a.orden == "generar":
        generar(a.gpu, a.salida)
    elif a.orden == "medir":
        medir(a.salida)
    else:
        r = resumir(a.salida)
        md = a_markdown(r)
        (a.salida / "n6_tablas.md").write_text(md)
        print(json.dumps(r["reproduccion_max"], indent=1))
        print(md)


if __name__ == "__main__":
    sys.exit(main())
