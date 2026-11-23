"""R2 (marcador del capitulo de resultados, §2.3): Dice de la cascada con acierto por IoU >= 0,1 y por IoU >= 0,5 (validacion; prueba con `--rol test`).

El Dice de cascada vigente segmenta, por masa, la deteccion de MAYOR PUNTUACION entre las que aciertan por CENTRO (`evaluar_seg.dice_top`).
Aqui se mantiene esa deteccion (no se mira la anotacion para elegirla) y se anade el castigo geometrico: si su IoU de caja con la caja
anotada es < t, la masa cuenta 0 (t = 0,1 y 0,5). Como variante-cota: la de mayor puntuacion entre las de centro que ademas tienen IoU >= t
(elige mirando la anotacion; es la lectura "acierto por IoU" de la FROC).

Dos ordenes (se ejecutan por separado):

    calcular   GPU. Rehace las detecciones aceptadas (misma logica que `evaluar_seg.main`) y guarda, por deteccion, masa, puntuacion, IoU de
               caja y Dice (campeon o c_saml) en `r2_golpes_<base>.npz`. Comprueba que el modo "centro" reproduce `cascada_top` de exp057.
    resumir    CPU. Lee las cuatro corridas (sistema x regla), calcula Dice por criterio con IC 95 % bootstrap por paciente (10.000) y las
               diferencias candidato - campeon pareadas por paciente. Escribe `r2.json` y `r2_tablas.md`.

REGLA: por defecto solo `role == "val"` (CBIS) y `val_ext` (externas): `roles.activar("val")`.
`--rol test` (codigo POSTERIOR al congelado f59fa75; ver `docs/sesion_apertura_prueba.md` §0 g) pasa por la MISMA guarda unica que `evaluar_seg` y
`prueba_unica` (`roles.activar`): sin `estado/PRUEBA_DESBLOQUEADA` aborta ANTES de crear carpetas o cargar nada. En prueba nada se ajusta: los
umbrales y el Platt llegan de `--congelado` (el `evaluar_seg.json` de la corrida de VALIDACION con la misma configuracion, como en `evaluar_seg`),
y la comprobacion de `cascada_top` se hace contra la corrida de prueba de `evaluar_seg` (`--ref`, obligatorio en prueba).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

EXP = Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments")
SALIDA = EXP / "exp063_r2_dice_iou"
REF = EXP / "exp057_prueba_unica_saml" / "val"
UMBRALES_IOU = (0.1, 0.5)
B_BOOT = 10_000
SEMILLA = 0
MODOS = ("centro", "estricto_0.1", "estricto_0.5", "entre_0.1", "entre_0.5")


# --- piezas puras (sin GPU) ---------------------------------------------------------------------
def dice_por_masa(n_por_img, i, masa, score, iou, dice, modo: str, t: float | None = None) -> np.ndarray:
    """Dice por masa (orden: imagen, masa dentro de la imagen; 0 si la masa no tiene deteccion que cuente).

    Entradas por deteccion aceptada que acierta una masa por centro: imagen `i`, masa `masa`, `score`, `iou` de caja con la caja de esa masa y
    `dice` de su segmentacion. `modo`:
      centro    la de mayor puntuacion (criterio vigente, `evaluar_seg.dice_top`);
      estricto  la de mayor puntuacion; si su IoU < t la masa cuenta 0;
      entre     la de mayor puntuacion entre las de IoU >= t (0 si ninguna): elige mirando la anotacion (cota)."""
    mejor: dict[tuple[int, int], tuple[float, float]] = {}
    for a, m, s, u, d in zip(i, masa, score, iou, dice):
        if modo == "entre" and u < t:
            continue
        k = (int(a), int(m))
        if k not in mejor or s > mejor[k][0]:
            mejor[k] = (float(s), float(d) if (modo != "estricto" or u >= t) else 0.0)
    return np.array([mejor.get((a, j), (0.0, 0.0))[1] for a, n in enumerate(n_por_img) for j in range(n)])


def todos_los_modos(n_por_img, i, masa, score, iou, dice) -> dict[str, np.ndarray]:
    out = {"centro": dice_por_masa(n_por_img, i, masa, score, iou, dice, "centro")}
    for t in UMBRALES_IOU:
        out[f"estricto_{t:g}"] = dice_por_masa(n_por_img, i, masa, score, iou, dice, "estricto", t)
        out[f"entre_{t:g}"] = dice_por_masa(n_por_img, i, masa, score, iou, dice, "entre", t)
    return out


def tasa_hallazgo(n_por_img, i, masa, score, iou, t: float | None) -> float:
    """Fraccion de masas cuya deteccion de mayor puntuacion (entre las de centro) tiene IoU >= t (t=None: basta el centro)."""
    mejor: dict[tuple[int, int], tuple[float, float]] = {}
    for a, m, s, u in zip(i, masa, score, iou):
        k = (int(a), int(m))
        if k not in mejor or s > mejor[k][0]:
            mejor[k] = (float(s), float(u))
    n = int(sum(n_por_img))
    return sum(1 for _, u in mejor.values() if t is None or u >= t) / n


def pacientes_por_masa(n_por_img, pacientes) -> np.ndarray:
    return np.array([str(pacientes[a]) for a, n in enumerate(n_por_img) for _ in range(n)])


def _agrupar(valor, grupos):
    pac, inv = np.unique(np.asarray(grupos).astype(str), return_inverse=True)
    return pac, np.bincount(inv, np.asarray(valor, np.float64), len(pac)), np.bincount(inv, minlength=len(pac)).astype(np.float64)


def ic_bootstrap(valor, grupos, n_boot: int = B_BOOT, semilla: int = SEMILLA) -> dict:
    """Media por masa y por paciente, con IC 95 % percentil del bootstrap de pacientes (mismo remuestreo que `scripts/r1_contrastes.contraste`)."""
    v = np.asarray(valor, np.float64)
    pac, suma, n = _agrupar(v, grupos)
    k = len(pac)
    idx = np.random.default_rng(semilla).integers(0, k, size=(n_boot, k))
    b_masa, b_pac = suma[idx].sum(1) / n[idx].sum(1), (suma / n)[idx].mean(1)
    cola = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
    return {"n_masas": int(len(v)), "n_pacientes": int(k), "media_masa": float(v.mean()), "ic95_masa": cola(b_masa),
            "media_pac": float((suma / n).mean()), "ic95_pac": cola(b_pac)}


# --- GPU: detecciones aceptadas con su IoU y su Dice --------------------------------------------
def golpes_con_iou(preds, gts, umbral):
    """Detecciones aceptadas que aciertan una masa por centro (la primera, como `cascada_val.asignar_detecciones`), con IoU de caja."""
    from massfeat.autonomo import cascada_val as C
    from massfeat.detection import detector

    golpes = [x for x in C.asignar_detecciones(preds, gts, umbral) if x["masa"] >= 0]
    for x in golpes:
        x["iou"] = float(detector.box_iou(np.asarray(x["box"], np.float32).reshape(1, 4), np.asarray(gts[x["i"]], np.float32).reshape(-1, 4))[0, x["masa"]])
    return golpes


def activar_rol(rol: str) -> str:
    """Unica puerta al rol: `roles.activar` (lanza `ErrorPruebaBloqueada` sin `estado/PRUEBA_DESBLOQUEADA`). Se llama la primera, antes de todo."""
    from massfeat.autonomo import roles as R

    return R.activar(rol)


def calcular(a) -> None:
    activar_rol(a.rol)  # PRIMERO: en prueba, sin el archivo de desbloqueo aborta aqui, antes de cargar ningun dato
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    from massfeat.autonomo import cascada_val as C
    from massfeat.autonomo import evaluar_seg as S
    from massfeat.autonomo import roles as R
    from massfeat.autonomo.auditoria import paciente_de
    from massfeat.autonomo.externas import evaluar_campeon as E

    cong = None
    if R.en_prueba():
        if a.congelado is None or a.ref is None or "val" in a.ref.parts[-2:]:
            raise SystemExit("--rol test exige --congelado (evaluar_seg.json de validacion) y --ref (corrida de PRUEBA de evaluar_seg)")
        cong = json.loads(a.congelado.read_text())["congelado"]
        if (cong["regla"], cong["miembros"], cong["detecciones"]) != (a.regla, list(a.miembros), bool(a.detecciones)):
            raise SystemExit(f"--congelado es de otra configuracion: {cong['regla']}, {len(cong['miembros'])} miembros")
    elif a.ref is None:
        a.ref = REF
    if a.externa == "inbreast":
        from massfeat.autonomo.externas import inbreast as externa
    else:
        from massfeat.autonomo.externas import cdd_cesm as externa
    device = "cuda:0"
    a.out.mkdir(parents=True, exist_ok=True)
    cbis = C.CascadaVal(device)
    if a.sistema == "campeon":
        modelo, nombre_seg = cbis.modelo, "campeon"
    else:
        modelo = S.conjunto([S.cargar_modelo(a.exp / f"saml_s{k}" / "best.pt", device) for k in (1, 2, 3, 4)])
        nombre_seg = "c_saml"
    boxes, scores = C.cargar_npz_val(E.NPZ_CAMPEON)
    preds = [{"boxes": np.asarray(b, np.float32).reshape(-1, 4), "scores": np.asarray(s, np.float32)} for b, s in zip(boxes, scores)]
    rc, rx = R.cbis(), R.externo()
    filas = E.cargar_filas()
    cv_c, preds_c, _, pac_c = externa.cargar(a.cesm, device)
    bases = []
    if not a.solo_externa:
        tompei = E.CascadaExterna(filas, E.CACHE, json.loads(E.ruta_rutas(E.SALIDA).read_text()), device=device)
        bases += [(f"cbis_{rc}", cbis, preds, [paciente_de(s) for s in cbis.datos["val"].image_id], a.detecciones),
                  (f"tompei_{rx}", tompei, E.cargar_preds(E.ruta_pred(E.SALIDA)), filas.study_id.tolist(), a.detecciones)]
    bases.append((f"cesm_{rx}", cv_c, preds_c, [str(x) for x in pac_c], a.detecciones / "cesm" if a.detecciones else None))
    umbrales: dict = {}
    if cong is not None:  # prueba: nada se ajusta, todo viene congelado
        umbrales["cbis"] = float(cong["umbral"]["cbis"])
    elif a.solo_externa and a.regla == "cbis":  # el umbral de CBIS val (1 FP/img) ya esta en la corrida de referencia
        umbrales["cbis"] = float(json.loads((a.ref / f"{a.sistema}_cbis" / "evaluar_seg.json").read_text())["umbral"])
    res: dict = {"sistema": a.sistema, "regla": a.regla, "segmentador": nombre_seg, "externa": a.externa, "rol": a.rol}
    if a.detecciones:
        from massfeat.autonomo import factores_digital as F
    for nombre, cv, p, pac, carpeta in bases:
        gen = nombre.split("_")[0]
        if a.detecciones:
            platt = cong["platt"][gen] if cong is not None else F.platt_miembros(a.miembros, carpeta, cbis.datos["gts"])
            p = C.reajustar(F.fundir_conjunto(a.miembros, carpeta, rx if gen != "cbis" else rc, None, platt=platt), cv, 0.5, 1.0, C.CONTEXTO_REPORTE, True, 0.5)
        if cong is not None:
            u = cong["umbral"]["cbis" if a.regla == "cbis" else gen]
        elif a.regla == "propio" or gen == "cbis":
            u = C.umbral_a_fp(p, cv.datos["gts"], 1.0)[0]
        else:
            u = umbrales["cbis"]
        umbrales[gen] = float(u)
        d = cv.datos
        cv.exigir(d["val"].to_dict("records"))
        gts = d["gts"]
        golpes = golpes_con_iou(p, gts, u)
        xg, tg = S.ventanas(cv, [(x["i"], x["box"]) for x in golpes], C.CONTEXTO_REPORTE, 16)
        from massfeat.detection import seg_lab

        dg = S.dices(seg_lab.predict(modelo, xg, device, tta=True), tg)
        n_por_img = np.array([len(g) for g in gts])
        arr = {k: np.array([x[k] for x in golpes]) for k in ("i", "masa", "score", "iou")}
        modos = todos_los_modos(n_por_img, arr["i"], arr["masa"], arr["score"], arr["iou"], dg)
        # comprobacion: el modo "centro" ES `cascada_top` de exp057 (misma corrida)
        ref_npz = a.ref / f"{a.sistema}_{a.regla}" / f"dice_por_masa_{nombre}.npz"
        ref = np.load(ref_npz)[f"cascada_top__{nombre_seg}"]
        dif = float(np.abs(modos["centro"] - ref).max())
        res[nombre] = {"umbral": float(u), "n_masas": int(n_por_img.sum()), "n_golpes": len(golpes), "max_abs_dif_vs_exp057_centro": dif,
                       "media_centro": float(modos["centro"].mean()), "media_centro_exp057": float(ref.mean()),
                       "grupos_iguales": bool((pacientes_por_masa(n_por_img, pac) == np.load(ref_npz)["grupos_cascada"].astype(str)).all())}
        print(nombre, res[nombre], flush=True)
        np.savez_compressed(a.out / f"r2_golpes_{nombre}.npz", n_por_img=n_por_img, grupos_masa=pacientes_por_masa(n_por_img, pac), dice=dg,
                            **{f"g_{k}": v for k, v in arr.items()}, **{f"modo__{k}": v for k, v in modos.items()})
    (a.out / "r2_calculo.json").write_text(json.dumps(res, indent=1))
    print("TERMINADO", flush=True)


# --- CPU: tablas ---------------------------------------------------------------------------------
def bases_de(rol: str) -> dict:
    return {"cbis": f"cbis_{rol}", "tompei": f"tompei_{rol}_ext", "cesm": f"cesm_{rol}_ext"}


BASES = bases_de("val")
ETQ = {"cbis": "CBIS val", "tompei": "TOMPEI val_ext", "cesm": "CDD-CESM val_ext", "inbreast": "INbreast val_ext [INbreast: permiso en trámite]"}
NOMBRE_MODO = {"centro": "Centro (vigente)", "estricto_0.1": "IoU ≥ 0,1 (estricto)", "estricto_0.5": "IoU ≥ 0,5 (estricto)",
               "entre_0.1": "IoU ≥ 0,1 (cota: elige con la anotación)", "entre_0.5": "IoU ≥ 0,5 (cota: elige con la anotación)"}


def cargar_corrida(raiz: Path, sistema: str, regla: str, base: str, rol: str = "val") -> dict:
    z = np.load(raiz / f"{sistema}_{regla}" / f"r2_golpes_{bases_de(rol).get(base, f'cesm_{rol}_ext')}.npz")
    return {k: z[k] for k in z.files}


def resumir(raiz: Path, raiz_inb: Path | None = None, rol: str = "val") -> dict:
    out: dict = {}
    fuentes = {b: raiz for b in bases_de(rol)} | ({"inbreast": raiz_inb} if raiz_inb else {})
    for base, r in fuentes.items():
        d: dict = {}
        for sis in ("campeon", "ev10"):
            for regla in ("cbis", "propio"):
                z = cargar_corrida(r, sis, regla, base, rol)
                d[(sis, regla)] = z
        grupos = d[("campeon", "cbis")]["grupos_masa"].astype(str)
        for k, z in d.items():
            assert (z["grupos_masa"].astype(str) == grupos).all(), f"masas desalineadas en {base} {k}"
        reg: dict = {}
        # (campeon, regla) x (candidato, regla): la registrada es campeon (a) = "cbis" frente a candidato (b) = "propio"
        for etiqueta, rc, rd in (("registrada", "cbis", "propio"), ("igual_a", "cbis", "cbis"), ("igual_b", "propio", "propio")):
            blo: dict = {}
            for modo in MODOS:
                a, b = d[("ev10", rd)][f"modo__{modo}"], d[("campeon", rc)][f"modo__{modo}"]
                blo[modo] = {"campeon": ic_bootstrap(b, grupos), "candidato": ic_bootstrap(a, grupos), "dif": ic_bootstrap(a - b, grupos)}
            for t in UMBRALES_IOU:
                blo[f"hallazgo_{t:g}"] = {sis: tasa_hallazgo(z["n_por_img"], z["g_i"], z["g_masa"], z["g_score"], z["g_iou"], t)
                                          for sis, z in (("campeon", d[("campeon", rc)]), ("candidato", d[("ev10", rd)]))}
            blo["hallazgo_centro"] = {sis: tasa_hallazgo(z["n_por_img"], z["g_i"], z["g_masa"], z["g_score"], z["g_iou"], None)
                                      for sis, z in (("campeon", d[("campeon", rc)]), ("candidato", d[("ev10", rd)]))}
            reg[etiqueta] = blo
        out[base] = reg
    return out


def fmt(x, signo=False):
    s = f"{x:+.3f}" if signo else f"{x:.3f}"
    return s.replace(".", ",")


def celda(r: dict, signo=False, clave="media_masa", ic="ic95_masa") -> str:
    return f"{fmt(r[clave], signo)} [{fmt(r[ic][0], signo)}; {fmt(r[ic][1], signo)}]"


def tablas_md(res: dict) -> str:
    L = []
    for etiqueta, titulo in (("registrada", "Registrada: campeón con la regla (a) frente a candidato con la regla (b)"),
                             ("igual_b", "Misma regla (b) en ambos sistemas"), ("igual_a", "Misma regla (a) en ambos sistemas")):
        L += [f"### {titulo}", "", "Dice por masa (0 si la masa no cuenta), IC 95 % bootstrap por paciente (10.000). Dif. = candidato − campeón, pareada por paciente.", "",
              "| Base | Criterio de acierto | Campeón [IC 95 %] | Candidato [IC 95 %] | Dif. por masa [IC 95 %] | Dif. por paciente [IC 95 %] |", "|---|---|---|---|---|---|"]
        for base, reg in res.items():
            for modo in MODOS:
                r = reg[etiqueta][modo]
                L.append(f"| {ETQ[base]} | {NOMBRE_MODO[modo]} | {celda(r['campeon'])} | {celda(r['candidato'])} | {celda(r['dif'], True)} | "
                         f"{celda(r['dif'], True, 'media_pac', 'ic95_pac')} |")
        L += ["", "Masas cuya deteccion de mayor puntuacion (de centro) cumple el criterio (campeón / candidato):", "",
              "| Base | Centro | IoU ≥ 0,1 | IoU ≥ 0,5 |", "|---|---|---|---|"]
        for base, reg in res.items():
            r = reg[etiqueta]
            f = lambda k: f"{fmt(r[k]['campeon'])} / {fmt(r[k]['candidato'])}"  # noqa: E731
            L.append(f"| {ETQ[base]} | {f('hallazgo_centro')} | {f('hallazgo_0.1')} | {f('hallazgo_0.5')} |")
        L.append("")
    return "\n".join(L)


def tabla_principal(res: dict, etiqueta: str, bases=None, modos=("centro", "estricto_0.1", "estricto_0.5")) -> str:
    L = ["| Base | Criterio de acierto | Campeón [IC 95 %] | Candidato [IC 95 %] | Dif. por masa [IC 95 %] | Dif. por paciente [IC 95 %] | Masas con acierto, campeón / candidato |",
         "|---|---|---|---|---|---|---|"]
    clave_h = {"centro": "hallazgo_centro", "estricto_0.1": "hallazgo_0.1", "estricto_0.5": "hallazgo_0.5"}
    for base in bases or res:
        for modo in modos:
            r = res[base][etiqueta][modo]
            h = res[base][etiqueta].get(clave_h.get(modo, ""))
            hs = f"{fmt(h['campeon'])} / {fmt(h['candidato'])}" if h else "—"
            L.append(f"| {ETQ[base]} | {NOMBRE_MODO[modo]} | {celda(r['campeon'])} | {celda(r['candidato'])} | {celda(r['dif'], True)} | "
                     f"{celda(r['dif'], True, 'media_pac', 'ic95_pac')} | {hs} |")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="orden", required=True)
    c = sp.add_parser("calcular")
    c.add_argument("--sistema", choices=["campeon", "ev10"], required=True)
    c.add_argument("--regla", choices=["cbis", "propio"], required=True)
    c.add_argument("--exp", type=Path, default=EXP / "exp054_pseudo_sam", help="carpeta con saml_s1..4/best.pt (solo ev10)")
    c.add_argument("--cesm", type=Path, required=True, help="carpeta de la tercera base (exp047 CDD-CESM o exp059 INbreast)")
    c.add_argument("--externa", choices=["cdd_cesm", "inbreast"], default="cdd_cesm")
    c.add_argument("--solo-externa", action="store_true", help="solo la tercera base (INbreast)")
    c.add_argument("--detecciones", type=Path, help="solo ev10: carpeta con pred/<miembro>.npz")
    c.add_argument("--miembros", nargs="*", default=[])
    c.add_argument("--ref", type=Path, default=None, help="corrida de referencia (por defecto exp057 val; exp059 val para INbreast): umbral de CBIS y comprobacion de "
                   "`cascada_top`. Con --rol test es obligatoria y debe ser la corrida de PRUEBA de evaluar_seg")
    c.add_argument("--rol", choices=["val", "test"], default="val", help="test: exige estado/PRUEBA_DESBLOQUEADA (roles.activar) y --congelado")
    c.add_argument("--congelado", type=Path, help="solo --rol test: evaluar_seg.json de la corrida de VALIDACION con la misma configuracion (umbrales y Platt)")
    c.add_argument("--gpu", type=int, default=2)
    c.add_argument("--out", type=Path, required=True)
    r = sp.add_parser("resumir")
    r.add_argument("--rol", choices=["val", "test"], default="val", help="test: lee las corridas de prueba; exige estado/PRUEBA_DESBLOQUEADA")
    r.add_argument("--raiz", type=Path, default=None, help="por defecto exp063 (val) o exp063/test (test)")
    r.add_argument("--inbreast", type=Path, default=None)
    r.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.orden == "calcular":
        return calcular(a)
    activar_rol(a.rol)  # antes de leer nada
    a.raiz, a.out = a.raiz or (SALIDA if a.rol == "val" else SALIDA / "test"), a.out or (SALIDA if a.rol == "val" else SALIDA / "test")
    res = resumir(a.raiz, a.inbreast, a.rol)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "r2.json").write_text(json.dumps(res, indent=1))
    (a.out / "r2_tablas.md").write_text(tablas_md(res))
    print(tablas_md(res))


if __name__ == "__main__":
    main()
