"""A14 (control, sin entrenar): segmentador fundacional con la caja como indicacion (SAM, SAM 2.1, MedSAM).

Pregunta que hara un tribunal: "¿por que no SAM / MedSAM con la caja del detector?". Se mide en las tres bases de
validacion (CBIS val, TOMPEI val_ext, CDD-CESM val_ext), en las mismas ventanas que ve el segmentador de la tesis:

*   cota con caja ANOTADA: la indicacion es la caja exacta de la mascara de referencia. No es desplegable; se compara
    con el segmentador recortado a esa misma caja (A11) y con la elipse inscrita en la caja (geometria pura).
*   cascada: la indicacion es la caja DETECTADA (conjunto fundido, sin y con el reajuste por mascara), umbral propio de
    cada base a 1 FP/img. Dice por masa (0 si no hallada) con la mejor deteccion y con la de mayor puntuacion.

Corre en `.venv-yolo` (Ultralytics trae SAM). Solo validacion: las guardas de `CascadaVal` / `CascadaExterna` impiden
leer pruebas. MedSAM pudo ver CBIS-DDSM en su entrenamiento: su cifra en CBIS val no es limpia.

Uso:  python -m massfeat.autonomo.sam_control --gpu 0 --out <exp051> --pred <exp048>/pred --miembros <E_V10...>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

PESOS = Path("/home/pdjarrin/Datasets/weights/sam")
MODELOS = {"sam_l": PESOS / "sam_l.pt", "sam21_l": PESOS / "sam2.1_l.pt", "medsam": PESOS / "medsam" / "sam_b.pt"}


def a_gris8(img16: np.ndarray) -> np.ndarray:
    """Ventana uint16 -> uint8 con el rango de la propia ventana (como el preprocesado de MedSAM)."""
    x = img16.astype(np.float32)
    lo, hi = float(x.min()), float(x.max())
    return np.round((x - lo) / max(hi - lo, 1.0) * 255.0).astype(np.uint8)


def elipse(caja, forma: tuple[int, int]) -> np.ndarray:
    """Elipse inscrita en la caja (y0, x0, y1, x1)."""
    y0, x0, y1, x1 = (float(v) for v in caja)
    yy, xx = np.mgrid[: forma[0], : forma[1]]
    cy, cx, ry, rx = (y0 + y1) / 2, (x0 + x1) / 2, max((y1 - y0) / 2, 0.5), max((x1 - x0) / 2, 0.5)
    return ((yy + 0.5 - cy) / ry) ** 2 + ((xx + 0.5 - cx) / rx) ** 2 <= 1.0


def agregar(claves_hit: list[tuple[int, int]], puntuaciones, dices, n_masas: list[int]) -> dict:
    """Dice por masa (0 si no hallada): con la mejor deteccion (`mejor`) y con la de mayor puntuacion (`top`)."""
    mejor: dict = {}
    top: dict = {}
    for k, s, d in zip(claves_hit, puntuaciones, dices):
        mejor[k] = max(mejor.get(k, 0.0), float(d))
        if k not in top or s > top[k][0]:
            top[k] = (float(s), float(d))
    claves = [(i, j) for i, n in enumerate(n_masas) for j in range(n)]
    return {"mejor": np.array([mejor.get(k, 0.0) for k in claves]), "top": np.array([top.get(k, (0, 0.0))[1] for k in claves]),
            "img": np.array([k[0] for k in claves], int)}


class SamCaja:
    """Mascara de un modelo SAM de Ultralytics con una caja como indicacion, sobre una ventana cuadrada."""

    def __init__(self, ruta: Path, device: str = "cuda:0", medsam: bool = False, lado: int = 1024):
        from ultralytics import SAM

        self.modelo, self.device, self.medsam, self.lado, self._listo = SAM(str(ruta)), device, medsam, lado, False

    def _predecir(self, bgr, caja_xyxy):
        return self.modelo.predict(bgr, bboxes=[caja_xyxy], verbose=False, device=self.device, imgsz=self.lado)

    def mascara(self, img16: np.ndarray, caja) -> np.ndarray:
        import cv2

        h, w = img16.shape
        f = self.lado / h
        bgr = cv2.cvtColor(cv2.resize(a_gris8(img16), (self.lado, self.lado), interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2BGR)
        y0, x0, y1, x1 = (float(np.clip(v, 0, h)) * f for v in caja)
        xyxy = [x0, y0, max(x1, x0 + 2), max(y1, y0 + 2)]
        if self.medsam and not self._listo:  # MedSAM espera [0, 1] sin la media/desviacion de SAM
            import torch

            self._predecir(bgr, xyxy)  # crea el predictor
            p = self.modelo.predictor
            p.mean, p.std = torch.zeros_like(p.mean), torch.full_like(p.std, 255.0)
        self._listo = True
        r = self._predecir(bgr, xyxy)[0]
        if r.masks is None or len(r.masks.data) == 0:
            return np.zeros((h, w), bool)
        m = r.masks.data[0].detach().cpu().numpy().astype(np.uint8)
        return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)


def _dif(a: np.ndarray, b: np.ndarray, pac) -> list[float]:
    from massfeat.autonomo import diagnostico_digital as D

    return [float(v) for v in D.ic_pareado(a - b, pac)]


def oraculo(cv, pacientes, sams: dict, device: str = "cuda:0") -> dict:
    """Dice por masa con la caja anotada: segmentador, segmentador recortado a la caja, elipse y cada SAM."""
    from massfeat.autonomo import cascada_val as C
    from massfeat.autonomo import diagnostico_digital as D
    from massfeat.autonomo import recorte_caja as R
    from massfeat.detection.analysis import _central_component

    imgs, tgts, meta = D.ventanas_oraculo(cv, 3.0)
    probs = D.predecir(cv.modelo, imgs.astype(np.float32) / 65535.0, device)
    cajas = [R.caja_de(t) for t in tgts]
    seg = [_central_component(p > 0.5) for p in probs]
    pm = {"campeon": np.array([C.dice_binario(s, t) for s, t in zip(seg, tgts)]),
          "campeon_recorte": np.array([C.dice_binario(_central_component(R.recortar(p > 0.5, c, 0.0)), t) for p, c, t in zip(probs, cajas, tgts)]),
          "elipse": np.array([C.dice_binario(elipse(c, t.shape), t) for c, t in zip(cajas, tgts)])}
    for nombre, sam in sams.items():
        mk = [sam.mascara(im, c) for im, c in zip(imgs, cajas)]
        pm[nombre] = np.array([C.dice_binario(m, t) for m, t in zip(mk, tgts)])
    pac = np.asarray(pacientes).astype(str)[[i for i, _, _ in meta]]
    res = {"n": len(tgts)}
    for nombre, d in pm.items():
        res[nombre] = {"dice": float(d.mean()), "dif_campeon": _dif(d, pm["campeon"], pac), "dif_recorte": _dif(d, pm["campeon_recorte"], pac)}
    return res | {"_por_masa": pm}


def cascada(cv, gts, pacientes, preds: list[dict], sams: dict, device: str = "cuda:0", k: int = 20) -> dict:
    """Cascada con las cajas `preds`: Dice por masa del segmentador, de cada SAM y de su interseccion con el segmentador."""
    from massfeat.autonomo import cascada_val as C
    from massfeat.autonomo import diagnostico_digital as D
    from massfeat.autonomo import evaluar_seg as S
    from massfeat.autonomo import recorte_caja as R
    from massfeat.autonomo import verificador as V
    from massfeat.detection.analysis import _central_component

    n = [len(g) for g in gts]
    c = V.candidatos(preds, gts, k)
    umbral = V.umbral_fp_img(c, c["score"], len(gts))
    ac = np.flatnonzero((c["score"] > umbral) & (c["masa"] >= 0))
    imgs, tgts = S.ventanas(cv, [(int(c["img"][a]), c["caja"][a]) for a in ac], 3.0)
    probs = D.predecir(cv.modelo, imgs.astype(np.float32) / 65535.0, device)
    seg = [_central_component(p > 0.5) for p in probs]
    cajas = [R.caja_en_ventana(c["caja"][a]) for a in ac]
    claves, punt = [(int(c["img"][a]), int(c["masa"][a])) for a in ac], c["score"][ac]
    dices = {"campeon": [C.dice_binario(s, t) for s, t in zip(seg, tgts)]}
    for nombre, sam in sams.items():
        mk = [sam.mascara(im, cj) for im, cj in zip(imgs, cajas)]
        dices[nombre] = [C.dice_binario(m, t) for m, t in zip(mk, tgts)]
        dices[nombre + "_y_campeon"] = [C.dice_binario(_central_component(m & s), t) for m, s, t in zip(mk, seg, tgts)]
    pm = {nombre: agregar(claves, punt, d, n) for nombre, d in dices.items()}
    pac = np.asarray(pacientes).astype(str)[pm["campeon"]["img"]]
    res = {"umbral": float(umbral), "sens": float((pm["campeon"]["mejor"] > 0).mean())}
    for nombre, r in pm.items():
        res[nombre] = {met: float(r[met].mean()) for met in ("mejor", "top")} | \
                      {f"dif_{met}": _dif(r[met], pm["campeon"][met], pac) for met in ("mejor", "top")}
    return res | {"_por_masa": {f"{nombre}_{met}": r[met] for nombre, r in pm.items() for met in ("mejor", "top")}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--modelos", nargs="+", default=list(MODELOS))
    ap.add_argument("--cesm", type=Path, default=Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments/exp047_cdd_cesm"))
    ap.add_argument("--pred", type=Path, help="carpeta con pred/<miembro>.npz (y cesm/pred/)")
    ap.add_argument("--miembros", nargs="*", default=[], help="conjunto de detectores para la cascada")
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    from massfeat.autonomo import auditoria as A
    from massfeat.autonomo import cascada_val as C
    from massfeat.autonomo import factores_digital as F
    from massfeat.autonomo.externas import cdd_cesm as K

    a.out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    sams = {m: SamCaja(MODELOS[m], device, medsam=(m == "medsam")) for m in a.modelos}
    bases = {"cbis_val": ("val", a.pred, A.cargar_cbis(device)), "tompei_val_ext": ("val_ext", a.pred, A.cargar_tompei(device)),
             "cesm_val_ext": ("val_ext", a.pred / "cesm" if a.pred else None, K.cargar(a.cesm, device))}
    gts_val = bases["cbis_val"][2][2]
    res = {}
    for base, (rol, carpeta, (cv, _, gts, pac)) in bases.items():
        r = oraculo(cv, pac, sams, device)
        np.savez_compressed(a.out / f"oraculo_por_masa_{base}.npz", **r.pop("_por_masa"))
        res[base] = {"oraculo": r}
        for nombre, f in r.items():
            if nombre != "n":
                print(f"{base:15s} caja anotada {nombre:16s} {f['dice']:.4f} | - campeon {f['dif_campeon'][0]:+.4f} [{f['dif_campeon'][1]:+.4f}; {f['dif_campeon'][2]:+.4f}]"
                      f" | - campeon recortado {f['dif_recorte'][0]:+.4f} [{f['dif_recorte'][1]:+.4f}; {f['dif_recorte'][2]:+.4f}]", flush=True)
        if not a.miembros:
            continue
        fund = F.fundir_conjunto(a.miembros, carpeta, rol, gts_val)
        for origen, preds in (("fundida", fund), ("reajustada", C.reajustar(fund, cv, 0.5, 1.0, C.CONTEXTO_REPORTE, True, 0.5))):
            r = cascada(cv, gts, pac, preds, sams, device)
            np.savez_compressed(a.out / f"cascada_{origen}_por_masa_{base}.npz", **r.pop("_por_masa"))
            res[base][f"cascada_{origen}"] = r
            for nombre, f in r.items():
                if isinstance(f, dict):
                    print(f"{base:15s} caja {origen:10s} {nombre:20s} mejor {f['mejor']:.4f} ({f['dif_mejor'][0]:+.4f} [{f['dif_mejor'][1]:+.4f}; {f['dif_mejor'][2]:+.4f}])"
                          f" top {f['top']:.4f} ({f['dif_top'][0]:+.4f} [{f['dif_top'][1]:+.4f}; {f['dif_top'][2]:+.4f}])", flush=True)
        (a.out / "sam_control.json").write_text(json.dumps(res, indent=1))
    (a.out / "sam_control.json").write_text(json.dumps(res, indent=1))
    print("TERMINADO", flush=True)


if __name__ == "__main__":
    main()
