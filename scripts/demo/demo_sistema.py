"""Demo de la defensa: ejecuta el sistema propuesto congelado (E_4 + c_saml) paso a paso sobre casos de VALIDACION.

Los casos son los de la Fig. 6 del documento final (differences.png), elegidos alli por una regla fija
(`e3_figuras2.json`): tres masas de TOMPEI-CMMD que solo halla el propuesto y la masa mediana de TOMPEI-CMMD,
CBIS-DDSM y CDD-CESM. Nunca lee filas `test` ni `test_ext`.

Por cada caso, EN VIVO en la GPU:
  1    entrada: mamografia de la cache de 1.536 px;
  1.1  los 4 Faster R-CNN (imagen + espejo), con sus cajas crudas;
  1.2  calibracion de Platt congelada por detector y fusion WBF;
       reajuste de la caja con la mascara (alfa 0,5, beta 1), como en el sistema evaluado (`evaluar_seg`);
  1.3  umbral de 1 FP/img fijado en la validacion de la base;
  2b   ventana de 3x la caja y U-Net x 4 semillas con volteos;
  3    salida: caja, puntuacion y contorno, frente al contorno del experto.
La linea base (12 detectores + U-Net ConvNeXt-T) se muestra con sus predicciones guardadas (algunos de sus miembros son YOLO).

Comprobacion de fidelidad: las cajas fundidas en vivo se comparan con las del recorrido guardado que produjo las cifras del
documento (`fundir_conjunto` + `reajustar` sobre la base completa) y se compara el Dice de la mascara con el guardado.

    source scripts/entorno.sh && $PY scripts/demo/demo_sistema.py --gpu 2 --out <carpeta>
Escribe <carpeta>/demo.pkl (lo dibuja scripts/demo/video_demo.py) y <carpeta>/demo.json (tiempos y comprobaciones).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from pseudomass import rutas

EXP = rutas.experimentos()
E4 = EXP / "exp064_e4_saml"
VAL = E4 / "val"
SAML = EXP / "exp054_pseudo_sam"
DET = EXP / "exp048_ultra_digital"
MIEMBROS = ["exp042_vd_cut_s11", "exp042_vd_cut_s13", "exp042_vd_cut_s12", "exp042_vd_top3_s4"]
CASOS = [("tompei", "D2-0141_L_MLO", 164), ("tompei", "D1-1746_R_MLO", 155), ("tompei", "D2-0426_R_MLO", 234),
         ("tompei", "D2-0573_R_MLO", 274), ("cbis", "P_00289_LEFT_CC", 30), ("cesm", "P161_R_DM_MLO", 15)]
CLAVE = {"cbis": "cbis_val", "tompei": "tompei_val_ext", "cesm": "cesm_val_ext"}


def cargar_bases(device: str, solo: set[str]) -> dict:
    """Lo mismo que `cargar_bases` de scripts/documento/p9_figuras.py, con los nombres del paquete `pseudomass` y los umbrales de la regla
    del documento (1 FP/img en la validacion de cada base, para los dos sistemas: carpetas `*_propio` de exp064)."""
    from pseudomass.config import Paths
    from pseudomass.datos.externas import cdd_cesm
    from pseudomass.evaluacion import campeon as E
    from pseudomass.evaluacion import cascada_val as C
    from pseudomass.evaluacion import roles as R

    campeon = json.loads((VAL / "campeon_propio" / "evaluar_seg.json").read_text())
    prop = json.loads((VAL / "ev10_propio" / "evaluar_seg.json").read_text())
    assert prop["congelado"]["miembros"] == MIEMBROS or sorted(prop["congelado"]["miembros"]) == sorted(MIEMBROS), prop["congelado"]["miembros"]
    out = {}
    for base in solo:
        if base == "cbis":
            cv = C.CascadaVal(device)
            boxes, scores = C.cargar_npz_val(E.NPZ_CAMPEON)
            preds = [{"boxes": np.asarray(b, np.float32).reshape(-1, 4), "scores": np.asarray(s, np.float32)} for b, s in zip(boxes, scores)]
            cache, rol, carpeta = Paths.load().datasets["cbis_detection_1536"], R.cbis(), DET
        elif base == "tompei":
            cv = E.CascadaExterna(E.cargar_filas(), E.CACHE, json.loads(E.ruta_rutas(E.SALIDA).read_text()), device=device)
            preds, cache, rol, carpeta = E.cargar_preds(E.ruta_pred(E.SALIDA)), E.CACHE, R.externo(), DET
        else:
            cv, preds, _, _ = cdd_cesm.cargar(EXP / "exp047_cdd_cesm", device)
            cache, rol, carpeta = cdd_cesm.SALIDA, R.externo(), DET / "cesm"
        d = cv.datos
        out[base] = {"cv": cv, "cache": Path(cache), "ids": d["val"].image_id.tolist(), "gts": d["gts"], "filas": d["val"],
                     "pred_campeon": preds, "umbral_campeon": campeon[f"umbral_{base}_{rol}"], "umbral": prop[f"umbral_{base}_{rol}"],
                     "platt": prop["congelado"]["platt"][base], "rol": rol, "carpeta": carpeta}
    return out


def deteccion_mayor(pred_img: dict, gt: np.ndarray, umbral: float, j: int = 0):
    """(caja, puntuacion, acierta) de la deteccion >= umbral de mayor puntuacion que acierta la masa; si ninguna, la mayor (falsa) o None."""
    from pseudomass.evaluacion import cascada_val as C

    dets = C.asignar_detecciones([pred_img], [gt], umbral)
    hit = [d for d in dets if d["masa"] == j]
    if hit:
        d = max(hit, key=lambda x: x["score"])
        return d["box"], d["score"], True
    if dets:
        d = max(dets, key=lambda x: x["score"])
        return d["box"], d["score"], False
    return None, None, False


def mascara_de_caja(cv, i: int, caja, modelo, device: str) -> dict:
    """Componente central del segmentador en la ventana de 3x la caja (el recorrido de `evaluar_seg`) y su geometria en px de la cache."""
    from pseudomass.evaluacion import cascada_val as C
    from pseudomass.evaluacion import evaluar_seg as S
    from pseudomass.evaluacion.analysis import _central_component
    from pseudomass.segmentacion import seg_lab

    xg, tg = S.ventanas(cv, [(i, caja)], C.CONTEXTO_REPORTE, workers=1)
    p = seg_lab.predict(modelo, xg, device, tta=True)[0]
    m = _central_component(p > 0.5)
    esc = float(cv.datos["escala"][i])
    x0, y0, x1, y1 = np.round(np.asarray(caja, np.float64) / esc, C.REDONDEO)
    lado = max(int(round(max(y1 - y0, x1 - x0) * C.CONTEXTO_REPORTE)), 64)
    top, left = int((y0 + y1) // 2 - lado // 2), int((x0 + x1) // 2 - lado // 2)
    f, c0 = lado / C.VENTANA, (C.VENTANA - m.shape[0]) // 2
    xs = (left + (c0 + np.arange(m.shape[1]) + 0.5) * f) * esc
    ys = (top + (c0 + np.arange(m.shape[0]) + 0.5) * f) * esc
    return {"mascara": m, "prob": p, "ventana": np.asarray(xg[0]), "gt": tg[0], "x": xs, "y": ys, "dice": C.dice_binario(m, tg[0])}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, required=True)
    a = ap.parse_args(argv)
    if a.gpu not in (0, 1, 2, 3):
        raise SystemExit("solo las GPU 0-3")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    a.out.mkdir(parents=True, exist_ok=True)
    import torch

    from pseudomass.deteccion import detector, ensemble, wbf
    from pseudomass.deteccion import factores_digital as FD
    from pseudomass.deteccion import reajuste
    from pseudomass.evaluacion import cascada_val as C
    from pseudomass.evaluacion import evaluar_seg as S

    device = "cuda:0"
    t0 = time.time()
    bases = cargar_bases(device, {b for b, _, _ in CASOS})
    print(f"bases cargadas en {time.time() - t0:.0f} s", flush=True)

    cong = json.loads((rutas.estado() / "congelado.json").read_text())["sha256"]
    dets = {n: FD._modelo({"cfg": cong[f"ev10/{n}/config"]["ruta"], "pesos": str(EXP / n / "faster_rcnn_r50_fpn" / "best.pt")}, device)
            for n in MIEMBROS}
    seg_prop = S.conjunto([S.cargar_modelo(SAML / f"saml_s{k}" / "best.pt", device) for k in (1, 2, 3, 4)]).eval()

    # recorrido guardado (el que produjo las cifras del documento): para comprobar que lo de vivo coincide
    guardado = {}
    for base in {b for b, _, _ in CASOS}:
        b = bases[base]
        guardado[base] = C.reajustar(FD.fundir_conjunto(MIEMBROS, b["carpeta"], b["rol"], None, platt=b["platt"]), b["cv"], 0.5, 1.0,
                                     C.CONTEXTO_REPORTE, True, 0.5)

    resultados, informe = [], []
    for base, iid, k in CASOS:
        b = bases[base]
        i = b["ids"].index(iid)
        j = k - sum(len(x) for x in b["gts"][:i])  # k = indice global de la masa; j = su posicion en la imagen
        assert 0 <= j < len(b["gts"][i]), (iid, k, j)
        gt = b["gts"][i][j]
        ds = detector.DetectionDataset(b["cache"], b["filas"].iloc[[i]].to_dict("records"), train=False)
        imagen = ds[0][0][0].numpy()
        # 1.1 detectores en vivo
        torch.cuda.synchronize()
        t = time.perf_counter()
        crudas = {n: ensemble.predict_tta(m, ds, device, True)[0] for n, m in dets.items()}
        torch.cuda.synchronize()
        t_det = time.perf_counter() - t
        # 1.2 Platt congelado + WBF (+ reajuste con mascara, como el sistema evaluado)
        cal = {n: wbf.calibrate({"r": [crudas[n]]}, tuple(b["platt"][n])) for n in MIEMBROS}
        fundida = [{"boxes": np.asarray(x["boxes"], np.float32).reshape(-1, 4), "scores": np.asarray(x["scores"], np.float32).reshape(-1)}
                   for x in wbf.fuse(cal, MIEMBROS, {}, "r", 0.55)][0]
        lista = [{"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32)} for _ in b["ids"]]
        lista[i] = fundida
        vivo = reajuste.apply(C.mascaras_de_cajas(lista, b["cv"], C.CONTEXTO_REPORTE, True, 0.5), 0.5, 1.0)[i]
        # 1.3 umbral
        caja, score, acierta = deteccion_mayor(vivo, b["gts"][i], b["umbral"], j)
        # 2b segmentacion en vivo
        seg = None
        if caja is not None:
            torch.cuda.synchronize()
            t = time.perf_counter()
            seg = mascara_de_caja(b["cv"], i, caja, seg_prop, device)
            torch.cuda.synchronize()
            seg["t"] = time.perf_counter() - t
        # linea base: predicciones guardadas, su umbral y su segmentador
        cb, sb, ab = deteccion_mayor(b["pred_campeon"][i], b["gts"][i], b["umbral_campeon"], j)
        seg_b = mascara_de_caja(b["cv"], i, cb, b["cv"].modelo, device) if cb is not None else None
        # comprobacion frente al recorrido guardado
        g = guardado[base][i]
        cg, sg, _ = deteccion_mayor(g, b["gts"][i], b["umbral"], j)
        dg_p = float(np.load(VAL / "ev10_propio" / f"dice_por_masa_{CLAVE[base]}.npz")["cascada_top__c_saml"][k])
        dg_b = float(np.load(VAL / "campeon_propio" / f"dice_por_masa_{CLAVE[base]}.npz")["cascada_top__campeon"][k])
        r = {"base": base, "id": iid, "k": k, "imagen": imagen, "gt": gt, "crudas": crudas, "fundida": fundida, "vivo": vivo,
             "umbral": b["umbral"], "caja": caja, "score": score, "acierta": acierta, "seg": seg,
             "base_caja": cb, "base_score": sb, "base_acierta": ab, "base_seg": seg_b, "umbral_base": b["umbral_campeon"],
             "dice_guardado": dg_p, "dice_guardado_base": dg_b, "t_det": t_det}
        c = {"base": base, "id": iid, "t_fase1_s": round(t_det, 3), "t_fase2_s": round(seg["t"], 3) if seg else None,
             "acierta": bool(acierta), "acierta_base": bool(ab),
             "dice_vivo": round(seg["dice"] if (seg and acierta) else 0.0, 4), "dice_guardado": round(dg_p, 4),
             "dice_base_recalc": round(seg_b["dice"] if (seg_b and ab) else 0.0, 4), "dice_base_guardado": round(dg_b, 4),
             "max_dif_caja_px": None if (caja is None or cg is None) else round(float(np.abs(np.asarray(caja) - np.asarray(cg)).max()), 3),
             "dif_score": None if (score is None or sg is None) else round(abs(score - sg), 5)}
        print(json.dumps(c), flush=True)
        resultados.append(r)
        informe.append(c)
    with open(a.out / "demo.pkl", "wb") as f:
        pickle.dump(resultados, f)
    (a.out / "demo.json").write_text(json.dumps(informe, indent=1))
    print("TERMINADO", flush=True)


if __name__ == "__main__":
    sys.exit(main())
