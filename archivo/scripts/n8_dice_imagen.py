"""N8: Dice POR IMAGEN en el que las falsas alarmas cuentan. SOLO VALIDACION.

    python scripts/n8_dice_imagen.py generar --gpu 2    # GPU: reproduce detecciones y segmenta TODAS las que pasan el umbral
    python scripts/n8_dice_imagen.py medir              # CPU: pega cada prediccion en la imagen original y puntua contra la union anotada
    python scripts/n8_dice_imagen.py resumir            # CPU: tablas, IC por paciente, reproduccion, docs/n8_dice_imagen.md (solo tablas)

DEFINICION (fijada antes de mirar cifras; `docs/n8_dice_imagen.md`).
  * Prediccion de una imagen = UNION de las mascaras pegadas en la imagen original de TODAS las detecciones con puntuacion >= umbral
    (cada una segmentada en su cuadro de 512 px = 2 veces el lado mayor de la caja, como el sistema; componente central de `prob > 0,5`).
  * Verdad terreno = UNION de todas las mascaras anotadas de la imagen (en px originales, sin recortar).
  * Dice por imagen, solo en imagenes con masa: 2 |P n G| / (|P| + |G|); sin ninguna deteccion que pase el umbral vale 0.
    Media por imagen e IC 95 % por bootstrap de pacientes (el mismo calculo que `r1_contrastes.contraste`, via `n6_recorte_gt.ic_boot`).
  * Imagenes sin masa: fraccion con al menos una deteccion que pasa el umbral, numero medio de detecciones y area predicha media
    (en % del area de la imagen). En TOMPEI se separan las de `neg_kind == otros_hallazgos` y `normal` del indice.
  * Variante "solo la de mayor puntuacion de la imagen": igual, con una sola deteccion por imagen (la de mayor puntuacion que pasa el umbral).
  * Diagnostico (usa la anotacion; no es un sistema desplegable): "sin falsas alarmas" = solo las detecciones que aciertan una masa
    (centro dentro de una caja anotada). Separa lo que cuestan las falsas alarmas de lo que cuesta el contorno.
Referencia: el Dice de mayor puntuacion oficial (por masa) de `tabla.json`. Reglas de umbral: (a) = 1 FP/img de CBIS val trasladado;
(b) = 1 FP/img en el val_ext de cada base. Sistemas: campeon (a) y (b); intermedio = E_V10 + segmentador del campeon (b); candidato = E_V10 + c_saml (b).

Reutiliza `scripts/n6_recorte_gt.py` (geometria de pegado, bases, IC). Solo se leen imagenes `role == "val"` / `val_ext` (guardas de CascadaVal y
CascadaExterna). No se ajusta nada. INbreast: permiso en tramite.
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

REPO = Path(__file__).resolve().parents[1]


def _cargar(nombre: str):
    spec = importlib.util.spec_from_file_location(nombre, Path(__file__).resolve().parent / f"{nombre}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = m   # los procesos hijos (fork) deben poder desempaquetar lo que de el venga
    spec.loader.exec_module(m)
    return m


N6 = _cargar("n6_recorte_gt")
EXP = N6.EXP
SALIDA = EXP / "exp071_n8_dice_imagen"
CROP, SEGS, BASES, SISTEMAS = N6.CROP, N6.SEGS, N6.BASES, N6.SISTEMAS
VARIANTES = ("todas", "top", "sin_fp")
# sistema -> (detector, regla del umbral, segmentador); el campeon va con las dos reglas
SIS = {"campeon (a)": ("campeon", "cbis", "campeon"), "campeon (b)": ("campeon", "propio", "campeon"),
       "intermedio (b)": ("ev10", "propio", "campeon"), "candidato (b)": ("ev10", "propio", "c_saml")}
REGISTRADO = "campeon (a)"
CONTRASTES = {"candidato (b) - campeon (a) [registrada]": ("candidato (b)", "campeon (a)"),
              "intermedio (b) - campeon (a)": ("intermedio (b)", "campeon (a)"),
              "candidato (b) - campeon (b) [igual regla]": ("candidato (b)", "campeon (b)")}
REPLICAS = 10_000


# =============================== piezas puras (sin GPU) =========================================
def union_pegada(forma: tuple[int, int], items: list[tuple[np.ndarray, list]]) -> np.ndarray:
    """Union (bool, `forma` = alto x ancho de la imagen original) de las predicciones 512 x 512 pegadas con su caja `[x0, y0, x1, y1]` en px originales."""
    out = np.zeros(forma, bool)
    for pred, box in items:
        p, _, (y0, y1, x0, x1) = N6.pegar(pred, box)
        a0, a1, b0, b1 = max(y0, 0), min(y1, forma[0]), max(x0, 0), min(x1, forma[1])
        if a1 > a0 and b1 > b0:
            out[a0:a1, b0:b1] |= p[a0 - y0:a1 - y0, b0 - x0:b1 - x0]
    return out


def seleccion(dets: list[tuple], variante: str) -> list[tuple]:
    """`dets` = [(pred, box, score, masa)] de UNA imagen (todas con puntuacion >= umbral). Variante: todas / top / sin_fp."""
    if variante == "todas":
        return list(dets)
    if variante == "top":   # la de mayor puntuacion (la primera si hay empate, como `evaluar_seg.dice_top`)
        return [max(dets, key=lambda d: d[2])] if dets else []
    if variante == "sin_fp":
        return [d for d in dets if d[3] >= 0]
    raise ValueError(variante)


def metricas_imagen(dets: list[tuple], gt: np.ndarray) -> dict:
    """{variante: {dice, n, area}} de una imagen. `gt` = union anotada (bool, vacia si la imagen no tiene masa; entonces dice = NaN).

    Sin detecciones el Dice vale 0 en una imagen con masa. `n` = detecciones de la variante (cuentan aunque su mascara salga vacia)."""
    out, g = {}, float(gt.sum())
    for v in VARIANTES:
        sel = seleccion(dets, v)
        u = union_pegada(gt.shape, [(d[0], d[1]) for d in sel]) if sel else np.zeros(gt.shape, bool)
        a = float(u.sum())
        if g == 0:
            dice = float("nan")
        else:
            dice = 0.0 if a == 0 else 2.0 * float((u & gt).sum()) / (a + g)
        out[v] = {"dice": dice, "n": len(sel), "area": a}
    return out


def ic_media(x: np.ndarray, grupos: np.ndarray) -> dict:
    """Media de `x` (una por imagen) e IC 95 % por pacientes (`n6_recorte_gt.ic_boot`, 10.000 replicas, semilla 0)."""
    x = np.asarray(x, np.float64)
    if len(x) == 0:
        return {"media": float("nan"), "ic95": [float("nan")] * 2, "n": 0}
    r = N6.ic_boot(x, np.asarray(grupos).astype(str), REPLICAS)
    return {"media": r["dif"], "ic95": r["ic95"], "n": int(len(x))}


def ic_dif(a: np.ndarray, c: np.ndarray, grupos: np.ndarray) -> dict:
    """Diferencia pareada media(a - c) e IC 95 % por pacientes."""
    r = ic_media(np.asarray(a, np.float64) - np.asarray(c, np.float64), grupos)
    return {"dif": r["media"], "ic95": r["ic95"], "n": r["n"]}


# =============================== generar (GPU) ==================================================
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
    bases = N6._bases(device)
    cbis = bases["cbis"][0]
    modelos = {"campeon": cbis.modelo,
               "c_saml": ES.conjunto([ES.cargar_modelo(N6.X054 / f"saml_s{i}" / "best.pt", device) for i in (1, 2, 3, 4)])}
    platt = {b: F.platt_miembros(N6.MIEMBROS, carpeta, cbis.datos["gts"]) for b, (_, _, carpeta, _, _) in bases.items()}
    dets = {"campeon": {b: v[1] for b, v in bases.items()}, "ev10": {}}
    for b, (cv, _, carpeta, rol, _) in bases.items():
        t0 = time.time()
        dets["ev10"][b] = C.reajustar(F.fundir_conjunto(N6.MIEMBROS, carpeta, rol, None, platt=platt[b]), cv, 0.5, 1.0, C.CONTEXTO_REPORTE, True, 0.5)
        print(f"[{b}] E_V10 fundido y reajustado: {time.time() - t0:.0f} s", flush=True)
    umbral_cbis = {d: C.umbral_a_fp(dets[d]["cbis"], cbis.datos["gts"], 1.0)[0] for d in dets}
    resumen = {}
    for b, (cv, _, _, _, pacientes) in bases.items():
        t0 = time.time()
        gts, d = cv.datos["gts"], cv.datos
        cv.exigir(d["val"].to_dict("records"))
        corridas, ventanas = {}, {}
        for det in dets:
            propio = float(C.umbral_a_fp(dets[det][b], gts, 1.0)[0]) if b != "cbis" else float(umbral_cbis[det])
            for regla, u in (("cbis", float(umbral_cbis[det])), ("propio", propio)):
                lista = []
                for x in C.asignar_detecciones(dets[det][b], gts, u):   # TODAS las que pasan el umbral, tambien las falsas alarmas (masa = -1)
                    clave = cv._clave(x["i"], x["box"], C.CONTEXTO_REPORTE)
                    w = ventanas.setdefault(clave, len(ventanas))
                    lista.append([x["i"], x["masa"], w, x["score"]])
                corridas[f"{det}_{regla}"] = {"umbral": u, "dets": lista}
        claves = list(ventanas)
        pedidos = [(k[0], np.asarray(k[1]) * float(d["escala"][k[0]])) for k in claves]
        xg, _ = ES.ventanas(cv, pedidos, C.CONTEXTO_REPORTE)
        reg = {"i": np.array([k[0] for k in claves]), "caja": np.array([k[1] for k in claves], np.float64)}
        for nombre, m in modelos.items():
            pg = seg_lab.predict(m, xg, device, tta=True)
            reg[f"pred_{nombre}"] = np.stack([np.packbits(_central_component(p > 0.5)) for p in pg])
        np.savez_compressed(salida / f"ventanas_{b}.npz", **reg)
        val = d["val"]
        neg = val.neg_kind.astype(str).tolist() if "neg_kind" in val.columns else [""] * len(val)
        (salida / f"corridas_{b}.json").write_text(json.dumps({
            "corridas": corridas, "n_masas_imagen": [len(g) for g in gts], "pacientes_imagen": pacientes, "neg_kind": neg,
            "n_ventanas": len(claves), "forma": [[int(h), int(w_)] for h, w_ in zip(val.height, val.width)]}))
        n_det = {k: len(v["dets"]) for k, v in corridas.items()}
        resumen[b] = {"ventanas": len(claves), "imagenes": len(gts), "masas": int(sum(len(g) for g in gts)),
                      "segundos": round(time.time() - t0, 1), "detecciones_que_pasan": n_det,
                      "umbrales": {k: v["umbral"] for k, v in corridas.items()}}
        print(f"[{b}] {len(claves)} ventanas, detecciones {n_det}, {time.time() - t0:.0f} s", flush=True)
    (salida / "generar.json").write_text(json.dumps(resumen, indent=1))
    print("TERMINADO generar", flush=True)


# =============================== medir (CPU) ====================================================
def procesar_imagen(job):
    """job = (kind, spec, forma, n_masas, {w: (caja, {seg: pred empaquetada})}, {run: [(w, masa, score)]}) -> {f"{run}|{seg}": metricas_imagen}."""
    kind, spec, forma, n_masas, ventanas, runs = job
    if n_masas == 0:   # imagen sin masa (en TOMPEI las normales ni siquiera tienen JSON): verdad terreno vacia
        gt = np.zeros(forma, bool)
    else:
        masas, gt = N6.masas_imagen(kind, spec, forma)
        if len(masas) != n_masas:
            raise RuntimeError(f"{kind}: {len(masas)} masas reconstruidas frente a {n_masas} del indice")
    cache = {}

    def pred(w, seg):
        if (w, seg) not in cache:
            cache[(w, seg)] = np.unpackbits(ventanas[w][1][seg])[:CROP * CROP].reshape(CROP, CROP).astype(bool)
        return cache[(w, seg)]

    out = {}
    for run, lista in runs.items():
        for seg in SEGS:
            out[f"{run}|{seg}"] = metricas_imagen([(pred(w, seg), ventanas[w][0], s, m) for w, m, s in lista], gt)
    return out


def medir(salida: Path, workers: int = 16) -> None:
    from massfeat.autonomo import roles as R

    R.activar("val")
    bases = N6._bases("cpu")
    for b, (cv, *_) in bases.items():
        t0 = time.time()
        z = dict(np.load(salida / f"ventanas_{b}.npz"))
        c = json.loads((salida / f"corridas_{b}.json").read_text())
        n_img = len(c["n_masas_imagen"])
        por_img_runs = [dict() for _ in range(n_img)]
        for run, info in c["corridas"].items():
            for i, masa, w, score in info["dets"]:
                por_img_runs[i].setdefault(run, []).append((w, masa, score))
        jobs, indices = [], []
        for i in range(n_img):
            runs = {r: por_img_runs[i].get(r, []) for r in c["corridas"]}
            usadas = {w for lista in runs.values() for w, _, _ in lista}
            forma, spec = N6.trabajo(cv, b, i)
            assert list(forma) == c["forma"][i], (b, i)
            ventanas = {w: (z["caja"][w].tolist(), {s: z[f"pred_{s}"][w] for s in SEGS}) for w in usadas}
            jobs.append((b, spec, forma, c["n_masas_imagen"][i], ventanas, runs))
            indices.append(i)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            res = list(pool.map(procesar_imagen, jobs, chunksize=2))
        claves = [f"{r}|{s}" for r in c["corridas"] for s in SEGS]
        out = {"area_imagen": np.array([f[0] * f[1] for f in c["forma"]], np.float64)}
        for k in claves:
            for v in VARIANTES:
                for campo in ("dice", "n", "area"):
                    out[f"{k}|{v}|{campo}"] = np.array([r[k][v][campo] for r in res], np.float64)
        np.savez_compressed(salida / f"medidas_{b}.npz", **out)
        print(f"[{b}] {n_img} imagenes, {time.time() - t0:.0f} s", flush=True)
    print("TERMINADO medir", flush=True)


# =============================== resumir (CPU) ==================================================
def cargar_base(salida: Path, b: str) -> dict:
    c = json.loads((salida / f"corridas_{b}.json").read_text())
    m = np.load(salida / f"medidas_{b}.npz")
    n_masas = np.asarray(c["n_masas_imagen"])
    return {"c": c, "m": m, "con_masa": n_masas > 0, "pac": np.asarray(c["pacientes_imagen"]).astype(str), "neg": np.asarray(c["neg_kind"])}


def serie(B: dict, sistema: str, v: str, campo: str) -> np.ndarray:
    det, regla, seg = SIS[sistema]
    return B["m"][f"{det}_{regla}|{seg}|{v}|{campo}"]


def tabla_sistema(B: dict, sistema: str) -> dict:
    """Metricas de un sistema en una base: Dice por imagen (con masa) y falsas alarmas (sin masa), por variante."""
    cm, pac, am = B["con_masa"], B["pac"], B["m"]["area_imagen"]
    out = {"n_imagenes_con_masa": int(cm.sum()), "n_imagenes_sin_masa": int((~cm).sum()),
           "n_pacientes_con_masa": int(len(set(pac[cm]))), "n_pacientes_sin_masa": int(len(set(pac[~cm])))}
    for v in VARIANTES:
        d = serie(B, sistema, v, "dice")[cm]
        out[f"dice_{v}"] = ic_media(d, pac[cm])
        out[f"con_masa_{v}_area_pc"] = ic_media(100 * serie(B, sistema, v, "area")[cm] / am[cm], pac[cm])
        out[f"con_masa_{v}_n_det"] = ic_media(serie(B, sistema, v, "n")[cm], pac[cm])
    out["sin_masa"] = {}
    grupos = {"todas": ~cm}
    for k in sorted(set(B["neg"][~cm])):
        if k:
            grupos[k] = (~cm) & (B["neg"] == k)
    for g, msk in grupos.items():
        if not msk.any():
            continue
        f = {"n_imagenes": int(msk.sum())}
        n = serie(B, sistema, "todas", "n")[msk]
        f["frac_con_fp"] = ic_media((n > 0).astype(float), pac[msk])
        f["n_det_medio"] = ic_media(n, pac[msk])
        f["area_pc_todas"] = ic_media(100 * serie(B, sistema, "todas", "area")[msk] / am[msk], pac[msk])
        f["area_pc_top"] = ic_media(100 * serie(B, sistema, "top", "area")[msk] / am[msk], pac[msk])
        out["sin_masa"][g] = f
    return out


def tabla_contraste(B: dict, a: str, c: str) -> dict:
    cm, pac, am = B["con_masa"], B["pac"], B["m"]["area_imagen"]
    out = {}
    for v in VARIANTES:
        out[f"dice_{v}"] = ic_dif(serie(B, a, v, "dice")[cm], serie(B, c, v, "dice")[cm], pac[cm])
    out["sin_masa"] = {}
    grupos = {"todas": ~cm} | {k: (~cm) & (B["neg"] == k) for k in sorted(set(B["neg"][~cm])) if k}
    for g, msk in grupos.items():
        if not msk.any():
            continue
        na, nc = serie(B, a, "todas", "n")[msk], serie(B, c, "todas", "n")[msk]
        out["sin_masa"][g] = {
            "frac_con_fp": ic_dif((na > 0).astype(float), (nc > 0).astype(float), pac[msk]),
            "n_det_medio": ic_dif(na, nc, pac[msk]),
            "area_pc_todas": ic_dif(100 * serie(B, a, "todas", "area")[msk] / am[msk], 100 * serie(B, c, "todas", "area")[msk] / am[msk], pac[msk]),
            "area_pc_top": ic_dif(100 * serie(B, a, "top", "area")[msk] / am[msk], 100 * serie(B, c, "top", "area")[msk] / am[msk], pac[msk])}
    return out


def reproduccion(salida: Path, b: str) -> dict:
    """Controles: umbrales y sensibilidad frente a `tabla.json` / `evaluar_seg.json`; predicciones frente a las de N6 (misma ventana)."""
    carpeta, nombre, _ = BASES[b]
    t = json.loads((carpeta / "tabla.json").read_text())["bases"][nombre]["sistemas"]
    c = json.loads((salida / f"corridas_{b}.json").read_text())
    n_masas = c["n_masas_imagen"]
    total = sum(n_masas)
    out = {"dif_umbral_max": 0.0, "dif_sens_max": 0.0}
    for sis, (det, seg) in SISTEMAS.items():
        for regla in ("cbis", "propio"):
            run = c["corridas"][f"{det}_{regla}"]
            ej = json.loads((carpeta / f"{det}_{regla}" / "evaluar_seg.json").read_text())[f"umbral_{nombre}"]
            out["dif_umbral_max"] = max(out["dif_umbral_max"], abs(run["umbral"] - ej))
            halladas = {(i, m) for i, m, _, _ in run["dets"] if m >= 0}
            out["dif_sens_max"] = max(out["dif_sens_max"], abs(len(halladas) / total - t[f"{sis}|{regla}"]["sens_umbral"]))
    z6 = N6.SALIDA / f"ventanas_{b}.npz"
    if z6.exists():
        a, o = np.load(salida / f"ventanas_{b}.npz"), np.load(z6)
        indice = {(int(i), tuple(np.round(cj, 2))): k for k, (i, cj) in enumerate(zip(o["i"], o["caja"]))}
        iguales = {s: 0 for s in SEGS}
        casadas = 0
        for k, (i, cj) in enumerate(zip(a["i"], a["caja"])):
            j = indice.get((int(i), tuple(np.round(cj, 2))))
            if j is None:
                continue
            casadas += 1
            for s in SEGS:
                iguales[s] += int(np.array_equal(a[f"pred_{s}"][k], o[f"pred_{s}"][j]))
        out |= {"ventanas_en_n6": int(casadas), "ventanas_n8": int(len(a["i"])), "identicas_a_n6": iguales}
    return out


def resumir(salida: Path) -> dict:
    res = {"bases": {}, "reproduccion": {}}
    for b in BASES:
        B = cargar_base(salida, b)
        ref = N6.referencia(b)["tabla"]["sistemas"]
        sis = {s: tabla_sistema(B, s) | {"dice_oficial_top": ref[f"{ s.split(' (')[0] }|{ SIS[s][1] }"]["dice_top"]} for s in SIS}
        res["bases"][b] = {"etiqueta": BASES[b][2], "sistemas": sis, "contrastes": {e: tabla_contraste(B, *par) for e, par in CONTRASTES.items()},
                           "umbrales": {k: v["umbral"] for k, v in B["c"]["corridas"].items()}}
        res["reproduccion"][b] = reproduccion(salida, b)
    (salida / "n8.json").write_text(json.dumps(res, indent=1))
    return res


def a_markdown(res: dict) -> str:
    f3 = lambda x: f"{x:.3f}".replace(".", ",")  # noqa: E731
    f4 = lambda x: f"{x:.4f}".replace(".", ",")  # noqa: E731
    fm = lambda r: f"{f3(r['media'])} [{f3(r['ic95'][0])}; {f3(r['ic95'][1])}]"  # noqa: E731
    fd = lambda r: f"{r['dif']:+.3f} [{r['ic95'][0]:+.3f}; {r['ic95'][1]:+.3f}]".replace(".", ",")  # noqa: E731
    pc = lambda r: f"{100 * r['media']:.1f} %".replace(".", ",")  # noqa: E731
    L = ["### Imagenes con masa: Dice oficial (por masa) y Dice por imagen", "",
         "| Base (imagenes con masa) | Sistema | Dice oficial (mayor puntuacion, por masa) | Por imagen, todas las que pasan [IC 95 %] | Por imagen, solo la mayor [IC 95 %] | Por imagen, sin falsas alarmas (diagnostico) [IC 95 %] |",
         "|---|---|---|---|---|---|"]
    for b, t in res["bases"].items():
        for s, x in t["sistemas"].items():
            L.append(f"| {t['etiqueta']} ({x['n_imagenes_con_masa']}) | {s} | {f3(x['dice_oficial_top'])} | {fm(x['dice_todas'])} | {fm(x['dice_top'])} | {fm(x['dice_sin_fp'])} |")
    L += ["", "### Imagenes sin masa: falsas alarmas (con detecciones que pasan el umbral)", "",
          "| Base | Subconjunto (imagenes) | Sistema | Imagenes con al menos una deteccion [IC 95 %] | Detecciones por imagen [IC 95 %] | Area predicha, todas (% de la imagen) | Area predicha, solo la mayor (% de la imagen) |",
          "|---|---|---|---|---|---|---|"]
    for b, t in res["bases"].items():
        for s, x in t["sistemas"].items():
            for g, f in x["sin_masa"].items():
                L.append(f"| {t['etiqueta']} | {g} ({f['n_imagenes']}) | {s} | {pc(f['frac_con_fp'])} [{100 * f['frac_con_fp']['ic95'][0]:.1f}; {100 * f['frac_con_fp']['ic95'][1]:.1f}] | "
                         f"{fm(f['n_det_medio'])} | {f4(f['area_pc_todas']['media'])} | {f4(f['area_pc_top']['media'])} |")
    L += ["", "### Diferencias entre sistemas (media por imagen, IC 95 % por pacientes)", "",
          "| Base | Contraste | Dice por imagen, todas | Dice por imagen, solo la mayor | Dice por imagen, sin falsas alarmas | Sin masa: dif. de fraccion con deteccion | Sin masa: dif. de detecciones por imagen |",
          "|---|---|---|---|---|---|---|"]
    for b, t in res["bases"].items():
        for e, c in t["contrastes"].items():
            sm = c["sin_masa"].get("todas")
            L.append(f"| {t['etiqueta']} | {e} | {fd(c['dice_todas'])} | {fd(c['dice_top'])} | {fd(c['dice_sin_fp'])} | "
                     f"{fd(sm['frac_con_fp']) if sm else 'sin imagenes sin masa'} | {fd(sm['n_det_medio']) if sm else '-'} |")
    if any("otros_hallazgos" in t["contrastes"][e]["sin_masa"] for t in res["bases"].values() for e in t["contrastes"]):
        L += ["", "### Sin masa, separadas por tipo de imagen (diferencia de fraccion con deteccion)", "", "| Base | Contraste | Subconjunto | Dif. fraccion [IC 95 %] | Dif. area predicha, todas (pp de la imagen) |", "|---|---|---|---|---|"]
        for b, t in res["bases"].items():
            for e, c in t["contrastes"].items():
                for g, f in c["sin_masa"].items():
                    if g != "todas":
                        L.append(f"| {t['etiqueta']} | {e} | {g} | {fd(f['frac_con_fp'])} | {fd(f['area_pc_todas'])} |")
    L += ["", "### Controles de reproduccion", "", "| Base | Dif. max. de umbral | Dif. max. de sensibilidad | Ventanas comunes con N6 / ventanas | Identicas (campeon; c_saml) |", "|---|---|---|---|---|"]
    for b, r in res["reproduccion"].items():
        ig = r.get("identicas_a_n6", {})
        L.append(f"| {res['bases'][b]['etiqueta']} | {r['dif_umbral_max']:.2e} | {r['dif_sens_max']:.2e} | {r.get('ventanas_en_n6', '-')} / {r.get('ventanas_n8', '-')} | {ig.get('campeon', '-')}; {ig.get('c_saml', '-')} |")
    return "\n".join(L)


# =============================== CLI ============================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("orden", choices=["generar", "medir", "resumir"])
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--salida", type=Path, default=SALIDA)
    a = ap.parse_args(argv)
    if a.orden == "generar":
        generar(a.gpu, a.salida)
    elif a.orden == "medir":
        medir(a.salida)
    else:
        r = resumir(a.salida)
        md = a_markdown(r)
        (a.salida / "n8_tablas.md").write_text(md)
        print(md)


if __name__ == "__main__":
    sys.exit(main())
