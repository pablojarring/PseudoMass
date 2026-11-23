"""Entregable 3: figuras con los resultados de la PRUEBA (despues de la apertura del 21/11/2026; exige estado/PRUEBA_DESBLOQUEADA).

  froc_test.png          FROC de la prueba (mismo diseno que froc.png).
  crossdataset_test.png  protocolo + Dice de extremo a extremo en la prueba de cada base.
  baselines_test.png     detectores (validacion, igual que antes) + Fase 2 sola en la prueba (mismas cajas; caja anotada).

    PYTHONPATH=src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src .venv/bin/python scripts/e3_figuras_test.py --out <carpeta> [--gpu N]
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import e3_figuras as F3  # noqa: E402
import e3_figuras2 as F2  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=None)
    a = ap.parse_args()
    from massfeat.autonomo import roles as R

    R.activar("test")  # solo para dejar constancia de que se leen salidas de prueba con el desbloqueo
    E4 = F2.E4
    F3.figura_froc(a.out / "froc_test.png", rol="test")
    F2.DICE_JSON = "dice_condicionado_test.json"
    F2.figura_baselines(a.out / "baselines_test.png")
    F2.BASES4 = {"CBIS-DDSM": (E4 / "test", "cbis_test"), "TOMPEI-CMMD": (E4 / "test", "tompei_test_ext"),
                 "CDD-CESM": (E4 / "test", "cesm_test_ext"), "INbreast": (E4 / "inbreast" / "test", "cesm_test_ext")}
    # miniaturas: las mismas de la figura de validacion (imagenes de validacion; no se muestran imagenes de prueba)
    R.activar("val")
    P = F3._modulo("p9_figuras")
    P.VAL, P.MIEMBROS = E4 / "val", F2.MIEMBROS
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu if a.gpu is not None else P.gpu_mas_libre())
    from massfeat.autonomo.externas import evaluar_campeon as EC
    from massfeat.autonomo.externas import inbreast as IB
    from massfeat.detection import detector

    bases = P.cargar_bases("cuda:0")
    mini = {}
    for base_, nombre in (("cbis", "CBIS-DDSM"), ("tompei", "TOMPEI-CMMD"), ("cesm", "CDD-CESM")):
        b = bases[base_]
        i = next(i for i, g in enumerate(b["gts"]) if len(g) == 1)
        im = detector.DetectionDataset(b["cache"], b["filas"].iloc[[i]].to_dict("records"), train=False)[0][0][0].numpy()
        mini[nombre] = (P._vista(im), b["gts"][i][0])
    filas_ib = EC.cargar_filas(IB.SALIDA)
    filas_ib = filas_ib[filas_ib.role.astype(str).str.startswith("val")].reset_index(drop=True)
    for i in range(len(filas_ib)):
        im, t = detector.DetectionDataset(IB.SALIDA, filas_ib.iloc[[i]].to_dict("records"), train=False)[0]
        if len(t["boxes"]) == 1:
            mini["INbreast"] = (P._vista(im[0].numpy()), t["boxes"][0].numpy())
            break
    v = np.load(F2.EXP / "exp054_pseudo_sam" / "saml" / "extra_sam.npz")
    vcaja = v["cajas"][0]
    mini["VinDr-Mammo"] = (P._vista(v["images"][0].astype(np.float32)), np.array([vcaja[1], vcaja[0], vcaja[3], vcaja[2]]))
    F2.figura_cross(mini, a.out / "crossdataset_test.png")
    print("TERMINADO", flush=True)


if __name__ == "__main__":
    main()
