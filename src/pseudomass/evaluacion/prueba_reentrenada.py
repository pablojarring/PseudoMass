"""Prueba de un sistema REENTRENADO con este repositorio (lo usa `scripts/sistema/evaluar_prueba.sh`).

La tesis evaluo su sistema en las particiones de prueba una sola vez, el 21-22/11/2026, con los pesos originales
(`scripts/sistema/apertura_prueba.sh`). Los pesos no estan en el repositorio, asi que quien quiera comprobar el comportamiento
del sistema lo reentrena (`scripts/sistema/entrenar.sh`, `scripts/linea_base/entrenar.sh`) y lo evalua en validacion
(`scripts/sistema/predecir_val.sh`, `scripts/sistema/e4_saml_val.sh`). Este modulo hace despues, con esos pesos nuevos, lo
mismo que hizo la tesis antes de abrir su prueba:

1. `congelar`: antes de leer la prueba guarda el sha256 de cada peso (los 4 detectores de E_4, las 4 U-Net de `c_saml`, la
   U-Net que reajusta las cajas y los miembros de la linea base) y de cada JSON de validacion con umbrales y Platt, y los
   parametros y las predicciones de validacion de la fusion de la linea base.
2. `verificar`: comprueba que nada cambio desde el congelado.
3. `linea_base_cbis`: la linea base se predijo en octubre tambien sobre la prueba de CBIS-DDSM, pero su entrenamiento
   (`linea_base/entrenar.sh conjunto`) solo predice validacion. Aqui se predice la prueba con los mismos miembros y se repite
   la fusion, que elige todo en validacion; `verificar` comprueba despues que salieron los mismos parametros y las mismas
   predicciones de validacion.
4. `comparar`: pone lado a lado dos tablas de `prueba_unica tabla`, por ejemplo la prueba propia y la del documento
   (`resultados/experiments/exp064_e4_saml`), o el ensayo general en validacion y la validacion de `e4_saml_val.sh`.

    python -m pseudomass.evaluacion.prueba_reentrenada congelar  --out <exp064_e4_saml> --destino <json>
    python -m pseudomass.evaluacion.prueba_reentrenada verificar --out <exp064_e4_saml> --origen <json>
    python -m pseudomass.evaluacion.prueba_reentrenada linea_base_cbis --gpu <n>      # exige estado/PRUEBA_DESBLOQUEADA
    python -m pseudomass.evaluacion.prueba_reentrenada comparar --a <carpeta> --b <carpeta> --rol test|val [--salida <md>]
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path

import numpy as np

from pseudomass import rutas
from pseudomass.config import REPO_ROOT
from pseudomass.evaluacion import prueba_unica as P

E_4 = ["exp042_vd_cut_s11", "exp042_vd_cut_s13", "exp042_vd_cut_s12", "exp042_vd_top3_s4"]  # igual que scripts/entorno.sh
DOCUMENTO = REPO_ROOT / "resultados" / "experiments" / "exp064_e4_saml"
PARAMETROS = ("members", "weights", "iou_thr", "alpha", "beta", "calibration")  # lo que la fusion de la linea base elige en validacion
# al repetir la fusion, la U-Net que reajusta las cajas vuelve a inferir en la GPU: se admite un desvio minimo en las
# predicciones de validacion de la linea base (en pixeles de la cache de 1.536 para las cajas, absoluto para las puntuaciones)
TOLERANCIA = {"boxes": 0.5, "scores": 1e-3}
NOMBRES = {"cbis": "CBIS-DDSM", "tompei": "TOMPEI-CMMD", "cesm": "CDD-CESM", "inbreast": "INbreast"}


def archivos(out: Path) -> dict[str, Path]:
    """Pesos y JSON de validacion que definen los dos sistemas reentrenados."""
    a = P.archivos_congelados(out, detectores=E_4)
    # summary.json y final_predictions.npz de la linea base se reescriben al anadir la prueba de CBIS-DDSM: se congelan sus
    # parametros y sus predicciones de validacion (`_linea_base`), no el archivo
    a.pop("campeon/summary.json")
    a.pop("campeon/final_predictions.npz")
    for d, r in P.CORRIDAS:
        a[f"validacion/inbreast/{d}_{r}/evaluar_seg.json"] = out / "inbreast" / "val" / f"{d}_{r}" / "evaluar_seg.json"
    return a


def _linea_base() -> tuple[dict, dict[str, np.ndarray]]:
    """Parametros de la fusion de la linea base y sus predicciones finales de validacion de CBIS-DDSM."""
    from pseudomass.evaluacion import campeon as E

    resumen = json.loads(E.RESUMEN_CAMPEON.read_text())
    z = np.load(E.NPZ_CAMPEON)
    return {k: resumen[k] for k in PARAMETROS}, {k: z[k] for k in z.files if k.startswith("val_")}


def _ruta_val_linea_base(destino: Path) -> Path:
    return destino.with_name(destino.stem + "_linea_base_val.npz")


def congelar(out: Path, destino: Path) -> dict:
    if (out / "test").exists():
        raise SystemExit(f"{out / 'test'} ya existe: la prueba ya se evaluo y no se vuelve a congelar")
    arch = archivos(out)
    faltan = [f"{k}: {v}" for k, v in arch.items() if not v.exists()]
    if faltan:
        raise SystemExit("Faltan archivos. Antes: entrenar.sh, linea_base/entrenar.sh, predecir_val.sh y e4_saml_val.sh\n  "
                         + "\n  ".join(faltan))
    parametros, val = _linea_base()
    destino.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(_ruta_val_linea_base(destino), **val)
    c = {"fecha": datetime.datetime.now().isoformat(timespec="seconds"), "git_head": P.git_head(), "salida": str(out),
         "sha256": {k: {"ruta": str(v), "sha256": P.sha256(v)} for k, v in arch.items()},
         "umbrales": {f"{d}_{r}": json.loads((out / "val" / f"{d}_{r}" / "evaluar_seg.json").read_text())["congelado"]["umbral"]
                      for d, r in P.CORRIDAS},
         "linea_base": {"parametros": parametros, "predicciones_val": str(_ruta_val_linea_base(destino))}}
    destino.write_text(json.dumps(c, indent=1))
    return c


def verificar(out: Path, origen: Path) -> list[str]:
    """Diferencias entre el congelado y el disco (lista vacia = todo coincide)."""
    c, mal = json.loads(origen.read_text()), []
    actuales = archivos(out)
    if set(actuales) != set(c["sha256"]):
        mal.append(f"cambio la lista de archivos: {sorted(set(actuales) ^ set(c['sha256']))}")
    for k, v in c["sha256"].items():
        ruta = Path(v["ruta"])
        if not ruta.exists():
            mal.append(f"falta {k}: {ruta}")
        elif P.sha256(ruta) != v["sha256"]:
            mal.append(f"cambio {k}: {ruta}")
    parametros, val = _linea_base()
    if json.loads(json.dumps(parametros)) != c["linea_base"]["parametros"]:
        mal.append("cambiaron los parametros de la fusion de la linea base (miembros, pesos, IoU, alfa, beta o Platt)")
    z = np.load(c["linea_base"]["predicciones_val"])
    if set(z.files) != set(val):
        mal.append("cambio el numero de predicciones de validacion de la linea base")
        return mal
    for campo, tol in TOLERANCIA.items():
        claves = [k for k in val if k.endswith(f"_{campo}")]
        if any(z[k].shape != val[k].shape for k in claves):
            mal.append(f"cambio el numero de cajas de validacion de la linea base ({campo})")
            continue
        dif = max((float(np.abs(z[k] - val[k]).max()) for k in claves if val[k].size), default=0.0)
        if dif > tol:
            mal.append(f"cambiaron las predicciones de validacion de la linea base ({campo}: diferencia maxima {dif:.2e})")
    return mal


def linea_base_cbis(gpu: int) -> None:
    """Predice la prueba de CBIS-DDSM con los miembros de la linea base y repite su fusion con `roles=("val", "test")`."""
    from pseudomass.evaluacion import roles as R

    R.activar("test")  # sin estado/PRUEBA_DESBLOQUEADA se detiene aqui, antes de cargar o leer nada
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import pandas as pd
    import torch

    from pseudomass.config import Paths, load_yaml
    from pseudomass.deteccion import detector, ensemble, ultra_predecir, wbf
    from pseudomass.evaluacion import campeon as E

    if any(k.startswith("test_") for k in np.load(E.NPZ_CAMPEON).files):
        # la linea base de la tesis (octubre) ya se predijo en val y test: no se vuelve a fusionar ni se reescribe
        print(f"[linea base] {E.NPZ_CAMPEON} ya tiene la prueba de CBIS-DDSM: no se toca", flush=True)
        return
    cache = Paths.load().datasets["cbis_detection_1536"]
    indice = pd.read_csv(cache / "index.csv", keep_default_na=False)
    prueba = detector.DetectionDataset(cache, indice[indice.role == R.cbis()].to_dict("records"), train=False)
    configs = dict(ensemble.candidates(REPO_ROOT))
    # los mismos Faster R-CNN que carga wbf.load_members: los 8 mejores por separado en validacion
    sueltos = json.loads((wbf.FRCNN_STORE.parent / "summary.json").read_text())["single_val_tta"]
    for nombre in sorted(sueltos, key=lambda n: -sueltos[n])[:8]:
        f = wbf.FRCNN_STORE / f"{nombre}_tta.npz"
        p = ensemble._load(f)
        if "test" in p:
            continue
        modelo = detector.build_detector(load_yaml(configs[nombre])["model"], 1536).to("cuda")
        modelo.load_state_dict(torch.load(rutas.experimento(nombre) / "faster_rcnn_r50_fpn" / "best.pt", map_location="cuda"))
        p["test"] = ensemble.predict_tta(modelo, prueba, "cuda", True)
        ensemble._save(f, p)
        del modelo
        torch.cuda.empty_cache()
        print(f"[linea base] {nombre}: prueba de CBIS-DDSM predicha", flush=True)
    raiz = rutas.campeon() / "outputs"
    for f in sorted((raiz / "predicciones").glob("*_tta.npz")):
        p = ensemble._load(f)
        if "test" in p:
            continue
        run = f.stem[: -len("_tta")]
        p["test"] = ultra_predecir.predict(raiz / "members" / run / "weights" / "best.pt", "test", "0")
        ensemble._save(f, p)
        print(f"[linea base] {run}: prueba de CBIS-DDSM predicha", flush=True)
    wbf.run(roles=("val", "test"))


def _tablas(carpeta: Path, rol: str) -> dict[str, dict]:
    """{base: entrada de tabla.json} de las cuatro bases. INbreast se evalua en la subcarpeta `inbreast` con el codigo de
    CDD-CESM, asi que alli su entrada lleva la clave de CDD-CESM."""
    ext = f"{rol}_ext"
    t = json.loads((carpeta / rol / "tabla.json").read_text())["bases"]
    out = {"cbis": t[f"cbis_{rol}"], "tompei": t[f"tompei_{ext}"], "cesm": t[f"cesm_{ext}"]}
    f = carpeta / "inbreast" / rol / "tabla.json"
    if f.exists():
        out["inbreast"] = json.loads(f.read_text())["bases"][f"cesm_{ext}"]
    return out


def comparar(a: Path, b: Path, rol: str, nombre_a: str = "documento", nombre_b: str = "reentrenado") -> str:
    """Tabla de Markdown con las cifras principales de dos evaluaciones de los mismos dos sistemas."""
    ta, tb = _tablas(a, rol), _tablas(b, rol)
    f3 = lambda x: f"{x:.3f}".replace(".", ",")  # noqa: E731
    lineas = [f"| Base | Medida | {nombre_a} | {nombre_b} | Diferencia |", "|---|---|---|---|---|"]
    for base in ta:
        if base not in tb:
            continue
        x, y = ta[base], tb[base]
        filas = [
            ("Sensibilidad a 1 FP/img, linea base (IoU >= 0,1)", x["detector"]["campeon"]["sens_iou10"]["1.0"], y["detector"]["campeon"]["sens_iou10"]["1.0"]),
            ("Sensibilidad a 1 FP/img, sistema propuesto (IoU >= 0,1)", x["detector"]["ev10"]["sens_iou10"]["1.0"], y["detector"]["ev10"]["sens_iou10"]["1.0"]),
            ("Dice de extremo a extremo, linea base", x["sistemas"]["campeon|propio"]["dice_top"], y["sistemas"]["campeon|propio"]["dice_top"]),
            ("Dice de extremo a extremo, sistema propuesto", x["sistemas"]["candidato|propio"]["dice_top"], y["sistemas"]["candidato|propio"]["dice_top"]),
            ("Mejora del Dice (umbral de cada base)", x["diferencias"]["igual regla (propio): candidato - campeon"]["dif"],
             y["diferencias"]["igual regla (propio): candidato - campeon"]["dif"]),
            ("Mejora del Dice (linea base con el umbral de CBIS-DDSM, regla registrada)",
             x["diferencias"]["registrada: candidato(propio) - campeon(cbis)"]["dif"], y["diferencias"]["registrada: candidato(propio) - campeon(cbis)"]["dif"]),
        ]
        for medida, va, vb in filas:
            lineas.append(f"| {NOMBRES[base]} | {medida} | {f3(va)} | {f3(vb)} | {f3(vb - va)} |")
        ic = y["diferencias"]["igual regla (propio): candidato - campeon"]["ic95"]
        lineas.append(f"| {NOMBRES[base]} | IC 95 % de la mejora, {nombre_b} | | [{f3(ic[0])}; {f3(ic[1])}] | |")
    return "\n".join(lineas)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["congelar", "verificar", "linea_base_cbis", "comparar"])
    ap.add_argument("--out", type=Path, default=rutas.experimento("exp064_e4_saml"))
    ap.add_argument("--destino", type=Path, default=rutas.estado() / "congelado_reentrenado.json")
    ap.add_argument("--origen", type=Path, default=rutas.estado() / "congelado_reentrenado.json")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--a", type=Path, default=DOCUMENTO, help="comparar: primera evaluacion (por defecto, la del documento)")
    ap.add_argument("--b", type=Path, default=rutas.experimento("exp064_e4_saml"), help="comparar: segunda evaluacion")
    ap.add_argument("--rol", choices=["val", "test"], default="test")
    ap.add_argument("--nombres", nargs=2, default=["documento", "reentrenado"])
    ap.add_argument("--salida", type=Path, default=None, help="comparar: escribe tambien la tabla en este archivo")
    a = ap.parse_args(argv)
    if a.orden == "congelar":
        c = congelar(a.out, a.destino)
        print(f"congelado: {len(c['sha256'])} archivos y la fusion de la linea base, git {c['git_head'][:8]} -> {a.destino}")
    elif a.orden == "verificar":
        mal = verificar(a.out, a.origen)
        print("\n".join(mal) if mal else "congelado: todo coincide")
        if mal:
            raise SystemExit(1)
    elif a.orden == "linea_base_cbis":
        linea_base_cbis(a.gpu)
        print("TERMINADO", flush=True)
    else:
        md = comparar(a.a, a.b, a.rol, *a.nombres)
        print(md)
        if a.salida:
            a.salida.write_text(md + "\n")


if __name__ == "__main__":
    main()
