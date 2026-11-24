"""Compara segmentadores dentro de la cascada, con las MISMAS detecciones del campeon (solo validacion).

Para cada base (CBIS `val`, TOMPEI-CMMD `val_ext`) y cada segmentador:

*   cascada: las detecciones del campeon por encima del umbral de CBIS (1 FP/img) que aciertan una masa se
    segmentan con ese modelo; Dice por masa = maximo entre sus detecciones, 0 si no se hallo (`tabla_masas`).
    La sensibilidad es identica para todos los modelos: la comparacion es pareada masa a masa.
    `cascada_top`: lo mismo con la deteccion de MAYOR PUNTUACION de cada masa en vez del maximo (el maximo
    elige la deteccion mirando la mascara anotada; exp030 lo cuantifica en -0,013 CBIS / -0,046 TOMPEI).
*   oraculo: Dice con la caja anotada y ventana de 2,5 / 3,0 / 3,6 veces su lado (robustez a la escala).

Las ventanas se recortan una sola vez y se reutilizan con todos los modelos. Comparaciones con IC 95 %
remuestreando pacientes: cada modelo frente al campeon y la media de un grupo frente a la de otro
(`--grupos esc=esc_s1,esc_s2 base=base_s1,base_s2`).

REGLA: nunca se lee `test` ni `test_ext` (guardas de `CascadaVal` / `CascadaExterna`), salvo con `--rol test`, que exige
`estado/PRUEBA_DESBLOQUEADA` (`roles.activar`) y `--congelado <evaluar_seg.json de la corrida de validacion>`: en prueba
no se ajusta nada (umbrales y Platt llegan de validacion). `--regla`: umbral de 1 FP/img de CBIS val trasladado (`cbis`)
o el de la validacion de cada base (`propio`). Lo usa `scripts/sistema/prueba_unica.sh` (docs/protocolo_prueba.md).

Uso:  python -m pseudomass.evaluacion.evaluar_seg --exp <exp033> --modelos base_s1 base_s2 esc_s1 esc_s2 \
          --grupos esc=esc_s1,esc_s2 base=base_s1,base_s2 --gpu 2 --out <carpeta>
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pseudomass.evaluacion import cascada_val as C

CONTEXTOS_ORACULO = (2.5, 3.0, 3.6)
FP_PUNTOS = (0.25, 0.5, 0.75, 1.0, 2.0, 4.0)   # D2 (16/11): se anade 0,75 FP/img a los puntos de siempre
CRITERIOS = ("center", "iou10", "iou50")        # acierto de la FROC: centro, IoU >= 0,1 (Garrucho 2022), IoU >= 0,5


def ventanas(cv: C.CascadaVal, pedidos: list[tuple[int, np.ndarray]], contexto: float, workers: int = 16):
    """[(i, caja en px de cache)] -> (imgs uint16 [N,512,512], tgts bool [N,512,512]) en el orden de `pedidos`."""
    claves = [cv._clave(i, b, contexto) for i, b in pedidos]
    por_img: dict[int, list] = {}
    for k in dict.fromkeys(claves):
        por_img.setdefault(k[0], []).append(k)
    jobs = [cv._trabajo(i, ks, contexto) for i, ks in por_img.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(cv._funcion_ventanas, jobs, chunksize=2))
    por_clave = dict(zip([k for ks in por_img.values() for k in ks], [w for ws in res for w in ws]))
    return np.stack([por_clave[k][0] for k in claves]), np.stack([por_clave[k][1] for k in claves])


def cargar_modelo(ruta: Path, device: str, encoder: str = "tu-convnext_tiny"):
    import torch

    from pseudomass.segmentacion import seg_lab

    spec = {"name": ruta.parent.name, "arch": "Unet", "encoder": encoder, "weights": None}
    resumen = ruta.parent / "summary.json"
    if resumen.exists():  # arquitectura y codificador de la corrida (exp005 trae EfficientNet y Mammo-CLIP)
        s = json.loads(resumen.read_text()).get("spec", {})
        spec |= {k: s[k] for k in ("arch", "encoder") if k in s}
        if str(s.get("weights", "")).startswith("mammo_clip"):  # entrada de 3 canales con su normalizacion
            spec["weights"] = s["weights"]
    m = seg_lab.build(spec).to(device)
    m.load_state_dict(torch.load(ruta, map_location=device))
    return m.eval()


def conjunto(modelos: list):
    """Modelo que promedia las PROBABILIDADES de varios segmentadores (devuelve el logit de la media)."""
    import torch

    class Conjunto(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.miembros = torch.nn.ModuleList(modelos)

        def forward(self, x):
            p = torch.stack([torch.sigmoid(m(x).float()) for m in self.miembros]).mean(0)
            return torch.logit(p.clamp(1e-6, 1 - 1e-6))

    return Conjunto().eval()


def dices(probs, tgts, umbral_bin: float = 0.5) -> np.ndarray:
    from pseudomass.evaluacion.analysis import _central_component

    return np.array([C.dice_binario(_central_component(p > umbral_bin), t) for p, t in zip(probs, tgts)])


def f1_borde(probs, tgts, umbral_bin: float = 0.5) -> np.ndarray:
    """F1 de borde (tolerancia 3 px en la ventana de 512) de la componente central, por ventana."""
    from pseudomass.evaluacion.analysis import _central_component
    from pseudomass.segmentacion.seg_lab import contour_metrics

    return np.array([contour_metrics(_central_component(p > umbral_bin), t)["bf1"] for p, t in zip(probs, tgts)])


def froc_puntos(preds: list[dict], gts: list[np.ndarray], criterio: str) -> dict:
    from pseudomass.deteccion import detector

    return {str(k): float(v) for k, v in detector.froc_table(preds, gts, criterio, FP_PUNTOS).items()}


def metricas_detector(preds: list[dict], gts: list[np.ndarray], umbral: float) -> dict:
    """Cifras del detector solo: FROC (centro, IoU >= 0,1 e IoU >= 0,5), AUC de la FROC en [0, 1] FP/img, mAP y punto operativo en `umbral`."""
    from pseudomass.evaluacion import campeon as E
    from pseudomass.deteccion import detector

    idx = list(range(len(preds)))
    return {"sens_centro": froc_puntos(preds, gts, "center"), "sens_iou10": froc_puntos(preds, gts, "iou10"),
            "sens_iou50": froc_puntos(preds, gts, "iou50"),
            "auc_froc01": {c: detector.froc_auc(preds, gts, c, 1.0) for c in CRITERIOS},
            "punto_operativo": E.punto_operativo(preds, gts, umbral, idx)} | E.mapas(preds, gts, idx)


def froc_crudo(preds: list[dict], gts: list[np.ndarray], pacientes: list[str]) -> dict[str, np.ndarray]:
    """Insumos de la FROC para el bootstrap por pacientes de `prueba_unica tabla`: por criterio, la mayor puntuacion que acierta cada
    masa (-inf si ninguna; orden i, j de `tabla_masas`) y las puntuaciones de los FP con la imagen de cada uno; y el paciente de cada imagen."""
    from pseudomass.deteccion import detector

    out: dict[str, np.ndarray] = {"grupos_imagen": np.array([str(p) for p in pacientes])}
    for c in CRITERIOS:
        gt_best, fp = detector.froc_inputs(preds, gts, c)
        out[f"froc_gt_best_{c}"] = gt_best
        out[f"froc_fp_{c}"] = np.concatenate(fp) if fp else np.zeros(0)
        out[f"froc_fp_img_{c}"] = np.concatenate([np.full(len(f), i) for i, f in enumerate(fp)]) if fp else np.zeros(0, int)
    return out


def contorno(probs, tgts, umbral_bin: float = 0.5) -> dict[str, np.ndarray]:
    """IoU de mascaras, HD95 (px de la ventana de evaluacion, 512 x 512 = 3 veces la caja detectada) y F1 de borde de la componente central.

    Prediccion vacia: IoU 0 y HD95 = diagonal de la ventana (724,1 px), convencion de `seg_lab.contour_metrics`."""
    from pseudomass.evaluacion.analysis import _central_component
    from pseudomass.segmentacion.seg_lab import contour_metrics

    m = [contour_metrics(_central_component(p > umbral_bin), t) for p, t in zip(probs, tgts)]
    return {k: np.array([x[k] for x in m]) for k in ("iou", "hd95", "bf1")}


def dice_top(n_masas_por_img: list[int], golpes: list[dict], dg, vacio: float = 0.0) -> np.ndarray:
    """Dice por masa con su deteccion de MAYOR PUNTUACION (`vacio` = 0 si no se hallo; NaN para promediar solo halladas); mismo orden que `tabla_masas`."""
    mejor: dict[tuple[int, int], tuple[float, float]] = {}
    for x, v in zip(golpes, dg):
        k = (x["i"], x["masa"])
        if k not in mejor or x["score"] > mejor[k][0]:
            mejor[k] = (x["score"], float(v))
    return np.array([mejor.get((i, j), (0.0, vacio))[1] for i, n in enumerate(n_masas_por_img) for j in range(n)])


def media_de_grupo(por_modelo: dict[str, np.ndarray], nombres: list[str]) -> np.ndarray:
    """Media por masa del Dice de varios modelos (semillas)."""
    return np.mean([por_modelo[n] for n in nombres], axis=0)


def comparar(a: np.ndarray, b: np.ndarray, grupos) -> dict:
    """Diferencia pareada media(a - b) con IC 95 % por pacientes."""
    from pseudomass.deteccion.diagnostico_digital import ic_pareado

    dif, lo, hi = ic_pareado(np.asarray(a) - np.asarray(b), np.asarray(grupos))
    return {"dif": dif, "ic95": [lo, hi]}


def evaluar_base(cv: C.CascadaVal, preds: list[dict], umbral: float, pacientes: list[str], modelos: dict, device: str,
                 workers: int = 16, contextos_cascada: tuple = (), borde: bool = False) -> dict:
    """{"cascada": {modelo: Dice por masa (0 si no hallada)}, "oraculo": {ctx: {modelo: Dice por masa}}, ...}."""
    from pseudomass.segmentacion import seg_lab

    d = cv.datos
    cv.exigir(d["val"].to_dict("records"))
    gts = d["gts"]
    golpes = [x for x in C.asignar_detecciones(preds, gts, umbral) if x["masa"] >= 0]
    xg, tg = ventanas(cv, [(x["i"], x["box"]) for x in golpes], C.CONTEXTO_REPORTE, workers)
    cajas_gt = [(i, b) for i, g in enumerate(gts) for b in g]
    orac = {ctx: ventanas(cv, cajas_gt, ctx, workers) for ctx in CONTEXTOS_ORACULO}
    xctx = {ctx: ventanas(cv, [(x["i"], x["box"]) for x in golpes], ctx, workers) for ctx in contextos_cascada}  # mismas detecciones, otra ventana
    out = {"cascada": {}, "cascada_top": {}, "bf1_top": {}, "iou_top": {}, "hd95_top": {}, "cascada_top_ctx": {ctx: {} for ctx in contextos_cascada}, "oraculo": {ctx: {} for ctx in CONTEXTOS_ORACULO}, "hallada": None,
           "grupos_cascada": None, "grupos_oraculo": [pacientes[i] for i, _ in cajas_gt]}
    for nombre, modelo in modelos.items():
        pg = seg_lab.predict(modelo, xg, device, tta=True)
        dg = dices(pg, tg)
        if borde:  # F1 de borde de la deteccion de mayor puntuacion (0 si la masa no se hallo)
            cm = contorno(pg, tg)  # mismo bf1 que `f1_borde`; ademas IoU y HD95 (NaN si no se hallo la masa)
            out["bf1_top"][nombre] = dice_top([len(g) for g in gts], golpes, cm["bf1"])
            out["iou_top"][nombre] = dice_top([len(g) for g in gts], golpes, cm["iou"], vacio=np.nan)
            out["hd95_top"][nombre] = dice_top([len(g) for g in gts], golpes, cm["hd95"], vacio=np.nan)
        t = C.tabla_masas(gts, [x | {"dice": float(v)} for x, v in zip(golpes, dg)])
        out["cascada"][nombre] = t.dice.to_numpy()
        out["cascada_top"][nombre] = dice_top([len(g) for g in gts], golpes, dg)
        out["hallada"], out["grupos_cascada"] = t.hallada.to_numpy(), [pacientes[i] for i in t.i]
        for ctx, (xc, tc) in xctx.items():
            out["cascada_top_ctx"][ctx][nombre] = dice_top([len(g) for g in gts], golpes, dices(seg_lab.predict(modelo, xc, device, tta=True), tc))
        for ctx, (xo, to) in orac.items():
            out["oraculo"][ctx][nombre] = dices(seg_lab.predict(modelo, xo, device, tta=True), to)
    return out


def resumir(r: dict, grupos_modelos: dict[str, list[str]], referencia: str = "campeon") -> dict:
    res = {"n_masas": int(len(r["hallada"])), "n_halladas": int(r["hallada"].sum()), "modelos": {}, "grupos": {}}
    series = {"cascada": (r["cascada"], r["grupos_cascada"])} | (
        {"cascada_top": (r["cascada_top"], r["grupos_cascada"])} if "cascada_top" in r else {}) | (
        {"bf1_top": (r["bf1_top"], r["grupos_cascada"])} if r.get("bf1_top") else {}) | {f"oraculo_{c:g}": (r["oraculo"][c], r["grupos_oraculo"])
                                                                 for c in r["oraculo"]} | {
        f"cascada_top_{c:g}x": (v, r["grupos_cascada"]) for c, v in r.get("cascada_top_ctx", {}).items()}
    for nombre in r["cascada"]:
        fila = {"dice_halladas": float(r["cascada"][nombre][r["hallada"]].mean())}
        for s, (por_modelo, grupos) in series.items():
            fila[s] = float(por_modelo[nombre].mean())
            if nombre != referencia and referencia in por_modelo:
                fila[f"{s}_vs_{referencia}"] = comparar(por_modelo[nombre], por_modelo[referencia], grupos)
        res["modelos"][nombre] = fila
    nombres = list(grupos_modelos)
    for s, (por_modelo, grupos) in series.items():
        medias = {g: media_de_grupo(por_modelo, grupos_modelos[g]) for g in nombres}
        res["grupos"][s] = {g: float(m.mean()) for g, m in medias.items()}
        for g in nombres[1:]:
            res["grupos"][s][f"{nombres[0]}_menos_{g}"] = comparar(medias[nombres[0]], medias[g], grupos)
        if referencia in por_modelo:
            for g in nombres:
                res["grupos"][s][f"{g}_menos_{referencia}"] = comparar(medias[g], por_modelo[referencia], grupos)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", type=Path, required=True, help="carpeta con <modelo>/best.pt")
    ap.add_argument("--modelos", nargs="+", required=True)
    ap.add_argument("--grupos", nargs="*", default=[], help="nombre=modelo1,modelo2 (el primero se compara con los demas)")
    ap.add_argument("--conjuntos", nargs="*", default=[], help="nombre=modelo1,modelo2: promedio de probabilidades (admite `campeon`)")
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cesm", type=Path, help="carpeta de exp047 (`pred_val_ext.npz` del campeon en CDD-CESM): anade esa base")
    ap.add_argument("--detecciones", type=Path, help="H-6b: carpeta con pred/<miembro>.npz (y cesm/pred/): usa ese conjunto fundido y reajustado "
                                                    "en vez de las detecciones del campeon, con el umbral PROPIO de cada base a 1 FP/img")
    ap.add_argument("--miembros", nargs="*", default=[])
    ap.add_argument("--contextos-cascada", nargs="*", type=float, default=[], help="H-3: ademas de 3x, Dice (mayor puntuacion) con las mismas "
                    "detecciones y la ventana de segmentacion a estos multiplos de la caja detectada")
    ap.add_argument("--rol", choices=["val", "test"], default="val", help="test: exige estado/PRUEBA_DESBLOQUEADA y --congelado")
    ap.add_argument("--regla", choices=["cbis", "propio"], default=None, help="umbral a 1 FP/img: el de CBIS val trasladado, o el de la "
                    "validacion de cada base. Por defecto: `cbis` con las detecciones del campeon, `propio` con --detecciones")
    ap.add_argument("--congelado", type=Path, help="evaluar_seg.json de la corrida de VALIDACION con la misma configuracion: en prueba se "
                    "usan sus umbrales y Platt; en validacion (ensayo) solo se comprueba que coinciden")
    ap.add_argument("--borde", action="store_true", help="anade el F1 de borde de la deteccion de mayor puntuacion")
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    from pseudomass.evaluacion import roles as R

    R.activar(a.rol)
    regla = a.regla or ("propio" if a.detecciones else "cbis")
    cong = json.loads(a.congelado.read_text())["congelado"] if a.congelado else None
    if R.en_prueba() and cong is None:
        raise SystemExit("--rol test exige --congelado (umbrales y Platt fijados en validacion)")
    if cong is not None and (cong["regla"], cong["miembros"], cong["detecciones"]) != (regla, list(a.miembros), bool(a.detecciones)):
        raise SystemExit(f"--congelado es de otra configuracion: {cong['regla']}, {len(cong['miembros'])} miembros")
    from pseudomass.evaluacion.auditoria import paciente_de
    from pseudomass.evaluacion import campeon as E

    a.out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    grupos_modelos = {g.split("=")[0]: g.split("=")[1].split(",") for g in a.grupos}
    cbis = C.CascadaVal(device)
    modelos = {"campeon": cbis.modelo} | {n: cargar_modelo(a.exp / n / "best.pt", device) for n in a.modelos}
    for c in a.conjuntos:
        modelos[c.split("=")[0]] = conjunto([modelos[n] for n in c.split("=")[1].split(",")])
    boxes, scores = C.cargar_npz_val(E.NPZ_CAMPEON)
    preds = [{"boxes": np.asarray(b, np.float32).reshape(-1, 4), "scores": np.asarray(s, np.float32)} for b, s in zip(boxes, scores)]
    rc, rx = R.cbis(), R.externo()
    filas = E.cargar_filas()
    tompei = E.CascadaExterna(filas, E.CACHE, json.loads(E.ruta_rutas(E.SALIDA).read_text()), device=device)
    umbrales: dict = {}   # base generica (cbis | tompei | cesm) -> umbral usado
    platt: dict = {}      # base generica -> {miembro: (a, b)} (solo con --detecciones)
    res: dict = {"rol": a.rol}
    bases = [(f"cbis_{rc}", cbis, preds, [paciente_de(s) for s in cbis.datos["val"].image_id], rc, a.detecciones),
             (f"tompei_{rx}", tompei, E.cargar_preds(E.ruta_pred(E.SALIDA)), filas.study_id.tolist(), rx, a.detecciones)]
    if a.cesm:
        from pseudomass.datos.externas import cdd_cesm

        cv_c, preds_c, _, pac_c = cdd_cesm.cargar(a.cesm, device)
        bases.append((f"cesm_{rx}", cv_c, preds_c, [str(x) for x in pac_c], rx, a.detecciones / "cesm" if a.detecciones else None))
    for nombre, cv, p, pac, rol, carpeta in bases:
        gen = nombre.split("_")[0]
        if a.detecciones:  # mismas cajas para todos los segmentadores: fundidas y reajustadas con el segmentador del campeon
            from pseudomass.deteccion import factores_digital as F

            # Platt por miembro: en prueba, el congelado; en validacion se ajusta en CBIS val (clave `val` de la carpeta de la base)
            platt[gen] = cong["platt"][gen] if R.en_prueba() else F.platt_miembros(a.miembros, carpeta, cbis.datos["gts"])
            p = C.reajustar(F.fundir_conjunto(a.miembros, carpeta, rol, None, platt=platt[gen]), cv, 0.5, 1.0, C.CONTEXTO_REPORTE, True, 0.5)
        if R.en_prueba():  # nada se ajusta en prueba
            u = cong["umbral"]["cbis" if regla == "cbis" else gen]
        elif regla == "propio" or gen == "cbis":
            u = C.umbral_a_fp(p, cv.datos["gts"], 1.0)[0]
        else:
            u = umbrales["cbis"]
        umbrales[gen] = float(u)
        res[f"umbral_{nombre}"] = float(u)
        if gen == "cbis":
            res["umbral"] = float(u)
        r = evaluar_base(cv, p, u, pac, modelos, device, contextos_cascada=tuple(a.contextos_cascada), borde=a.borde)
        np.savez_compressed(a.out / f"dice_por_masa_{nombre}.npz", hallada=r["hallada"], grupos_cascada=np.array(r["grupos_cascada"]),
                            **{f"bf1_top__{m}": v for m, v in r["bf1_top"].items()},
                            **{f"iou_top__{m}": v for m, v in r["iou_top"].items()}, **{f"hd95_top__{m}": v for m, v in r["hd95_top"].items()},
                            **froc_crudo(p, cv.datos["gts"], pac),
                            grupos_oraculo=np.array(r["grupos_oraculo"]), **{f"cascada__{m}": v for m, v in r["cascada"].items()},
                            **{f"cascada_top__{m}": v for m, v in r["cascada_top"].items()},
                            **{f"cascada_top_{c:g}x__{m}": v for c in r["cascada_top_ctx"] for m, v in r["cascada_top_ctx"][c].items()},
                            **{f"oraculo_{c:g}__{m}": v for c in r["oraculo"] for m, v in r["oraculo"][c].items()})
        res[nombre] = resumir(r, grupos_modelos) | {"detector": metricas_detector(p, cv.datos["gts"], u)}
        for m, f in res[nombre]["modelos"].items():
            print(f"{nombre} {m:10s} cascada todas {f['cascada']:.4f} top {f['cascada_top']:.4f} halladas {f['dice_halladas']:.4f} | oraculo " +
                  " ".join(f"{c:g}x {f[f'oraculo_{c:g}']:.4f}" for c in CONTEXTOS_ORACULO), flush=True)
        for s, g in res[nombre]["grupos"].items():
            print(f"{nombre} [{s}] " + " ".join(f"{k} {v['dif']:+.4f} [{v['ic95'][0]:+.4f}; {v['ic95'][1]:+.4f}]" if isinstance(v, dict)
                                                 else f"{k} {v:.4f}" for k, v in g.items()), flush=True)
    res["congelado"] = {"regla": regla, "miembros": list(a.miembros), "detecciones": bool(a.detecciones), "umbral": umbrales, "platt": platt}
    if cong is not None and not R.en_prueba():  # ensayo general: lo recalculado en validacion debe ser lo congelado
        igual = all(abs(umbrales[k] - cong["umbral"][k]) < 1e-9 for k in umbrales) and all(
            np.allclose(platt[g][m], cong["platt"][g][m], atol=1e-9) for g in platt for m in platt[g])
        print(f"ENSAYO congelado {'COINCIDE' if igual else 'NO COINCIDE'} con {a.congelado}", flush=True)
        res["ensayo_congelado_coincide"] = bool(igual)
    (a.out / "evaluar_seg.json").write_text(json.dumps(res, indent=1))
    print("TERMINADO", flush=True)


if __name__ == "__main__":
    main()
