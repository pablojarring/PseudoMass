"""Apuesta A9: el segmentador del campeon como detector (ventanas deslizantes), sin entrenar.

El segmentador se entreno con ventanas centradas en la masa (la masa ocupa ~la mitad del lado). Aqui se pasa por toda la
mama en teselas de varios tamanos (paso de media tesela) y se guarda un mapa de probabilidad por imagen. Con el mapa:
(1) candidatos propios (componentes conexas) y su FROC; (2) cuantas masas que el detector NO halla a 1 FP/img tienen
respuesta del segmentador; (3) re-puntuacion de los candidatos del detector con la probabilidad media dentro de la caja.

    python -m pseudomass.descartados.autonomo.seg_detector mapas --out DIR --gpu 2
    python -m pseudomass.descartados.autonomo.seg_detector analizar --out DIR --pred DIR_exp041 --conjunto EV=det1,det2

Solo validacion: CBIS val y TOMPEI val_ext.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

ESCALAS = (160, 256, 400)  # lado de la tesela en px de cache (1.536): masas de ~80, 128 y 200 px
RED = 4  # el mapa se guarda a 1/4 de la resolucion de cache
PESOS = (0.25, 0.5, 1.0)


def teselas(img: np.ndarray, lado: int, min_mama: float = 0.1) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """Teselas `lado` x `lado` con paso `lado // 2` (imagen rellenada media tesela) y su esquina en la imagen original."""
    pad, paso = lado // 2, lado // 2
    im = np.pad(img, pad)
    out, pos = [], []
    for y in range(0, img.shape[0] + 1, paso):
        for x in range(0, img.shape[1] + 1, paso):
            t = im[y:y + lado, x:x + lado]
            if t.shape == (lado, lado) and (t > 0).mean() >= min_mama:
                out.append(t), pos.append((y - pad, x - pad))
    return out, pos


def componer(forma: tuple[int, int], probs, pos, lado: int, red: int = RED) -> np.ndarray:
    """Media de las probabilidades de las teselas solapadas, a 1/`red` de la resolucion."""
    import cv2

    hh, ww, t = forma[0] // red + 1, forma[1] // red + 1, max(1, lado // red)
    acc, cnt = np.zeros((hh, ww), np.float32), np.zeros((hh, ww), np.float32)
    for p, (y, x) in zip(probs, pos):
        s = cv2.resize(np.asarray(p, np.float32), (t, t), interpolation=cv2.INTER_AREA)
        y0, x0 = y // red, x // red
        ya, xa, yb, xb = max(y0, 0), max(x0, 0), min(y0 + t, hh), min(x0 + t, ww)
        if yb > ya and xb > xa:
            acc[ya:yb, xa:xb] += s[ya - y0:yb - y0, xa - x0:xb - x0]
            cnt[ya:yb, xa:xb] += 1
    return acc / np.maximum(cnt, 1)


def mapa(img_u16: np.ndarray, predecir, escalas=ESCALAS) -> np.ndarray:
    """(n_escalas, h/RED, w/RED) float16. `predecir(teselas uint16 (N, 512, 512)) -> prob (N, 512, 512)`."""
    import cv2

    out = []
    for lado in escalas:
        ts, pos = teselas(img_u16, lado)
        if not ts:
            out.append(np.zeros((img_u16.shape[0] // RED + 1, img_u16.shape[1] // RED + 1), np.float32))
            continue
        x = np.stack([cv2.resize(t, (512, 512), interpolation=cv2.INTER_AREA if lado > 512 else cv2.INTER_LINEAR) for t in ts])
        out.append(componer(img_u16.shape, predecir(x), pos, lado))
    return np.stack(out).astype(np.float16)


def candidatos_mapa(m: np.ndarray, umbral: float = 0.5, min_px: int = 4) -> dict:
    """Componentes conexas del maximo entre escalas: caja en px de cache y puntuacion = probabilidad media."""
    from scipy import ndimage

    h = m.astype(np.float32).max(0)
    etiq, n = ndimage.label(h > umbral)
    cajas, punt = [], []
    for k, sl in enumerate(ndimage.find_objects(etiq), 1):
        comp = etiq[sl] == k
        if comp.sum() < min_px:
            continue
        cajas.append([sl[1].start * RED, sl[0].start * RED, sl[1].stop * RED, sl[0].stop * RED])
        punt.append(float(h[sl][comp].mean()))
    return {"boxes": np.array(cajas, np.float32).reshape(-1, 4), "scores": np.array(punt, np.float32)}


def media_en_cajas(m: np.ndarray, cajas: np.ndarray) -> np.ndarray:
    """Probabilidad media (maximo entre escalas) dentro de cada caja en px de cache."""
    h = m.astype(np.float32).max(0)
    out = np.zeros(len(cajas), np.float32)
    for i, (x0, y0, x1, y1) in enumerate(np.asarray(cajas) / RED):
        ya, xa = int(np.clip(np.floor(y0), 0, h.shape[0] - 1)), int(np.clip(np.floor(x0), 0, h.shape[1] - 1))
        r = h[ya:max(int(np.ceil(y1)), ya + 1), xa:max(int(np.ceil(x1)), xa + 1)]
        out[i] = r.mean() if r.size else 0.0
    return out


def _bases(device: str = "cpu"):
    from pseudomass.evaluacion import auditoria as A
    from pseudomass.evaluacion import campeon as E
    from pseudomass.config import Paths

    cv, p, g, pac = A.cargar_cbis(device)
    yield "cbis_val", "val", Path(Paths.load().datasets["cbis_detection_1536"]), cv.datos["val"].image_id.tolist(), cv, p, g, pac
    cv, p, g, pac = A.cargar_tompei(device)
    yield "tompei_val_ext", "val_ext", Path(E.CACHE), cv.datos["val"].image_id.tolist(), cv, p, g, pac


def generar_mapas(out: Path, device: str) -> None:
    from pseudomass.segmentacion import seg_lab

    modelo = None
    for base, _, cache, ids, cv, *_ in _bases(device):
        modelo = cv.modelo if modelo is None else modelo
        (out / base).mkdir(parents=True, exist_ok=True)
        for n, i in enumerate(ids):
            f = out / base / f"{i}.npy"
            if not f.exists():
                np.save(f, mapa(np.load(cache / f"{i}.npy"), lambda x: seg_lab.predict(modelo, x, device, batch=64)))
            if n % 100 == 0:
                print(base, n, len(ids), flush=True)


def analizar(out: Path, pred: Path | None, conjuntos: dict[str, list[str]], reps: int = 2000) -> dict:
    from pseudomass.deteccion import factores_digital as F
    from pseudomass.evaluacion import verificador as V
    from pseudomass.deteccion import detector

    res: dict = {}
    datos = list(_bases("cpu"))
    gts_val = datos[0][6]
    for base, rol, _, ids, _, p_campeon, gts, pac in datos:
        mapas = [np.load(out / base / f"{i}.npy") for i in ids]
        n, pac = [len(g) for g in gts], np.asarray(pac).astype(str)
        propios = [candidatos_mapa(m) for m in mapas]
        r = {"seg_solo": {f"{k:g}": v for k, v in F.sens_fp(propios, gts).items()}, "cand_por_img": float(np.mean([len(c["scores"]) for c in propios]))}
        print(base, "segmentador solo:", r["seg_solo"], f"candidatos/img {r['cand_por_img']:.1f}", flush=True)
        dets = {"campeon": p_campeon} | ({k: F.fundir_conjunto(v, pred, rol, gts_val) for k, v in conjuntos.items()} if pred else {})
        for nombre, preds in dets.items():
            c = V.candidatos(preds, gts, 20)
            l = V.logit(np.clip(c["score"], 0, 1))
            hm = np.concatenate([media_en_cajas(mapas[i], c["caja"][c["img"] == i]) for i in range(len(gts))]) if len(l) else np.zeros(0)
            ref = V.por_imagen(c, l, n)
            # masas no halladas por el detector a 1 FP/img: tienen respuesta del segmentador (maximo en la caja anotada)?
            u = V.umbral_fp_img(c, l, len(gts))
            perdidas = [(i, j) for i, (mejor, _) in enumerate(ref) for j in range(len(mejor)) if not mejor[j] > u]
            resp = [float(mapas[i].astype(np.float32).max(0)[int(g[1] // RED):int(g[3] // RED) + 1, int(g[0] // RED):int(g[2] // RED) + 1].max()) for i, j in perdidas for g in [gts[i][j]]]
            # candidatos propios del segmentador que tocan una masa perdida, y su coste: componentes que no tocan ninguna masa
            toca = sum(bool(len(propios[i]["boxes"]) and detector.hit_matrix(propios[i]["boxes"], gts[i][j:j + 1], "center").any()) for i, j in perdidas)
            r[nombre] = {"perdidas_1fp": len(perdidas), "perdidas_con_respuesta_0.5": int(np.sum(np.array(resp) > 0.5)), "perdidas_con_candidato_seg": int(toca)}
            print(f"{base} {nombre}: perdidas a 1 FP/img {len(perdidas)}; con respuesta > 0,5 en su caja {r[nombre]['perdidas_con_respuesta_0.5']}; con candidato del segmentador {toca}", flush=True)
            for w in PESOS:
                cmp = V.comparar_froc(V.por_imagen(c, l + w * V.logit(np.clip(hm, 0, 1)), n), ref, pac, reps)
                r[nombre][f"repuntuar_{w:g}"] = cmp
                print(f"{base} {nombre} logit(p) + {w:g} logit(seg): " + "  ".join(f"{f}: {x['a']:.3f} ({x['dif']:+.3f} [{x['ic95'][0]:+.3f}; {x['ic95'][1]:+.3f}])" for f, x in cmp.items()), flush=True)
        res[base] = r
    (out / "analisis.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("orden", choices=["mapas", "analizar"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--pred", type=Path)
    ap.add_argument("--conjunto", nargs="*", default=[])
    a = ap.parse_args(argv)
    if a.orden == "mapas":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
        generar_mapas(a.out, "cuda:0")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        analizar(a.out, a.pred, {c.split("=")[0]: c.split("=")[1].split(",") for c in a.conjunto})
    print("TERMINADO", flush=True)


if __name__ == "__main__":
    main()
