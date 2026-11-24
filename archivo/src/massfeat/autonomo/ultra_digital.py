"""H-7: miembros Ultralytics (YOLOv11, RT-DETR) entrenados con pelicula (CBIS train) + cajas digitales de VinDr.

Los miembros Ultralytics del campeon solo vieron pelicula y se hunden en digital (sens. a 1 FP/img 0,53-0,64 en TOMPEI
frente a 0,71-0,80 en CBIS). H4 mostro en los Faster R-CNN que anadir las cajas de VinDr al entrenamiento da +0,20 de
sensibilidad en digital. Aqui se repite el mismo factor en la otra familia, con todo lo demas igual que
`detmax.train_ultra` (pesos COCO, epocas, aumentos; la mejor epoca se elige en CBIS val).

Ordenes (entorno `.venv-yolo`):
  exportar                      conjunto YOLO: CBIS train + VinDr (roles train y val) para entrenar; CBIS val para validar.
  entrenar <miembro> --seed S   entrena en `--out/members/<miembro>_vd_s<S>`.
  importar                      copia las predicciones de los 4 miembros de solo pelicula al formato `pred/<nombre>.npz`.
  predecir <run> ...            vistas (original + espejo) en CBIS val, TOMPEI val_ext y CDD-CESM val_ext.
  tabla                         sensibilidad a 0,25-2 FP/img de cada miembro Ultralytics en las tres bases.

REGLA: no se toca ninguna particion de prueba. El conjunto YOLO no contiene `test` de CBIS ni `test` de VinDr; las
bases externas pasan por `exigir_val_ext`; de los `.npz` antiguos solo se leen las claves `val|`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DERIVADOS = Path("/home/pdjarrin/Datasets/derived")
CBIS_YOLO = DERIVADOS / "cbis_yolo_1536"
RAIZ_YOLO = DERIVADOS / "cbis_vindr_yolo_1536"
VINDR = DERIVADOS / "vindr_detection_1280"
DETECTOR = Path("/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR")
EXPS = Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments")
PELICULA = ("yolo11l_s0", "yolo11l_s1", "yolo11x_s0", "rtdetr_x_s0")  # miembros Ultralytics del campeon
ROLES_VINDR = ("train", "val")  # los mismos que `extra_train` de exp042; `test` de VinDr no entra


def lineas_yolo(masas: list[dict], escala: float, ancho: int, alto: int) -> list[str]:
    """Cajas (pixeles de la imagen original) -> lineas YOLO normalizadas, igual que `detmax.data.export`."""
    lineas = []
    for m in masas:
        x0, y0, x1, y1 = (np.asarray(m["box"], float) * float(escala)).tolist()
        x0, x1 = np.clip([x0, x1], 0, ancho)
        y0, y1 = np.clip([y0, y1], 0, alto)
        cx, cy = (x0 + x1) / 2 / ancho, (y0 + y1) / 2 / alto
        w, h = max(x1 - x0, 2) / ancho, max(y1 - y0, 2) / alto
        lineas.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lineas


def filas_vindr(indice, roles=ROLES_VINDR):
    """Filas de VinDr que entran al entrenamiento. Nunca `test`."""
    if "test" in roles:
        raise ValueError("La particion test de VinDr no entra al entrenamiento.")
    return indice[indice.role.isin(list(roles))]


def _png(job):
    import cv2

    src, dst = job
    cv2.imwrite(dst, (np.load(src).astype(np.float32) / 65535.0 * 255).round().astype(np.uint8))


def exportar(raiz: Path = RAIZ_YOLO, trabajadores: int = 24) -> Path:
    import pandas as pd

    for rol in ("train", "val"):  # CBIS: enlaces a los PNG ya exportados; etiquetas copiadas
        for sub in ("images", "labels"):
            (raiz / sub / rol).mkdir(parents=True, exist_ok=True)
        for img in sorted((CBIS_YOLO / "images" / rol).glob("*.png")):
            dst = raiz / "images" / rol / img.name
            if not dst.exists():
                dst.symlink_to(img)
            (raiz / "labels" / rol / f"{img.stem}.txt").write_text((CBIS_YOLO / "labels" / rol / f"{img.stem}.txt").read_text())
    vd = filas_vindr(pd.read_csv(VINDR / "index.csv", keep_default_na=False))
    trabajos = []
    for r in vd.itertuples():
        nombre = f"vd_{r.image_id}"
        lineas = lineas_yolo(json.loads(r.masses), r.scale, r.cache_w, r.cache_h)
        (raiz / "labels" / "train" / f"{nombre}.txt").write_text("\n".join(lineas) + ("\n" if lineas else ""))
        dst = raiz / "images" / "train" / f"{nombre}.png"
        if not dst.exists():
            trabajos.append((str(VINDR / f"{r.image_id}.npy"), str(dst)))
    with ProcessPoolExecutor(max_workers=trabajadores) as pool:
        list(pool.map(_png, trabajos, chunksize=8))
    yaml = raiz / "cbis_vindr_mass_1536.yaml"
    yaml.write_text(f"path: {raiz}\ntrain: images/train\nval: images/val\nnames:\n  0: mass\n")
    n = len(list((raiz / "images" / "train").glob("*.png")))
    print(f"train {n} imagenes ({len(vd)} de VinDr, {int((vd.n_masses.astype(int) > 0).sum())} con masa); val {len(list((raiz / 'images' / 'val').glob('*.png')))}")
    return yaml


def entrenar(miembro: str, semilla: int, out: Path, device: str) -> None:
    from detmax.train_ultra import AUG, MEMBERS

    pesos, epocas, lote, opt, lr0 = MEMBERS[miembro]
    if miembro.startswith("rtdetr"):
        from ultralytics import RTDETR as Modelo
    else:
        from ultralytics import YOLO as Modelo
    extra = {"lr0": lr0} if lr0 else {}
    Modelo(str(DETECTOR / "outputs" / pesos)).train(
        data=str(RAIZ_YOLO / "cbis_vindr_mass_1536.yaml"), epochs=epocas, imgsz=1536, batch=lote, optimizer=opt, device=device,
        project=str(out / "members"), name=f"{miembro}_vd_s{semilla}", seed=semilla, deterministic=False, workers=8, exist_ok=True,
        patience=40, cos_lr=True, plots=False, amp=True, **AUG, **extra)
    print("TERMINADO entrenar", flush=True)


def _solo_val(ruta: Path) -> list[list[dict]]:
    """Vistas `val` de un `.npz` de `ensemble._save`, sin abrir ninguna otra clave (los antiguos traen `test`)."""
    z = np.load(ruta)
    n = 1 + max(int(k.split("|")[1]) for k in z.files if k.startswith("val|"))
    return [[{"boxes": z[f"val|{i}|{v}|boxes"], "scores": z[f"val|{i}|{v}|scores"]} for v in (0, 1)] for i in range(n)]


def _bases():
    """nombre -> (carpeta de salida, cache, filas val_ext). TOMPEI en `out/pred`, CDD-CESM en `out/cesm/pred`."""
    from massfeat.autonomo.externas import cdd_cesm as K
    from massfeat.autonomo.externas import evaluar_campeon as E

    return {"tompei": ("pred", E.CACHE, E.cargar_filas()), "cesm": ("cesm/pred", K.SALIDA, E.cargar_filas(K.SALIDA))}


def importar(out: Path) -> None:
    """Miembros de solo pelicula: CBIS val de `DETECTOR/outputs/predicciones`, externas de exp028 y exp047."""
    from massfeat.detection import ensemble

    origen = {"tompei": EXPS / "exp028_tompei_campeon" / "miembros", "cesm": EXPS / "exp047_cdd_cesm" / "miembros"}
    for run in PELICULA:
        val = _solo_val(DETECTOR / "outputs" / "predicciones" / f"{run}_tta.npz")
        for base, (sub, _, filas) in _bases().items():
            ext = ensemble._load(origen[base] / f"ultra_{run}_tta.npz")["val_ext"]
            if len(ext) != len(filas):
                raise RuntimeError(f"{run} {base}: {len(ext)} predicciones para {len(filas)} imagenes")
            (out / sub).mkdir(parents=True, exist_ok=True)
            ensemble._save(out / sub / f"ultra_{run}.npz", {"val": val, "val_ext": ext})
    print("TERMINADO importar", flush=True)


def predecir(runs: list[str], out: Path, device: str) -> None:
    from detmax.data import rows

    from massfeat.autonomo.externas import evaluar_campeon as E
    from massfeat.detection import ensemble

    cache_cbis, cbis = rows("val")
    bases = _bases()
    for run in runs:
        pesos = out / "members" / run / "weights" / "best.pt"
        t0 = time.time()
        val = E._ultra(str(pesos), cbis, cache_cbis, device)
        for base, (sub, cache, filas) in bases.items():
            E.exigir_val_ext(filas)
            (out / sub).mkdir(parents=True, exist_ok=True)
            ensemble._save(out / sub / f"ultra_{run}.npz", {"val": val, "val_ext": E._ultra(str(pesos), E._registros(filas), cache, device)})
        print(f"[{run}] {time.time() - t0:.0f} s", flush=True)
    print("TERMINADO predecir", flush=True)


def tabla(out: Path) -> list[dict]:
    """Sensibilidad (criterio de centro, umbral propio de cada base) de cada `ultra_*.npz`."""
    from detmax.data import gts as gts_cbis

    from massfeat.autonomo import factores_digital as F
    from massfeat.detection import detector, ensemble

    filas = []
    bases = _bases()
    gts = {"cbis": gts_cbis("val")} | {b: detector._gts(detector.DetectionDataset(Path(c), f.to_dict("records"), train=False)) for b, (_, c, f) in bases.items()}
    for f in sorted((out / "pred").glob("ultra_*.npz")):
        p = ensemble._load(f)
        fila = {"nombre": f.stem}
        for base, vistas in (("cbis", p["val"]), ("tompei", p["val_ext"]), ("cesm", ensemble._load(out / "cesm" / "pred" / f.name)["val_ext"])):
            for fp, s in F.sens_fp(F.fundir_vistas(vistas), gts[base]).items():
                fila[f"{base}_{fp:g}"] = round(s, 4)
        filas.append(fila)
        print(" ".join(f"{k} {v}" for k, v in fila.items()), flush=True)
    (out / "tabla_ultra.json").write_text(json.dumps(filas, indent=1))
    return filas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("orden", choices=["exportar", "entrenar", "importar", "predecir", "tabla"])
    ap.add_argument("nombres", nargs="*")
    ap.add_argument("--out", type=Path, default=EXPS / "exp048_ultra_digital")
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.orden == "exportar":
        print(exportar())
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    if a.orden == "entrenar":
        entrenar(a.nombres[0], a.seed, a.out, "0")
    elif a.orden == "importar":
        importar(a.out)
    elif a.orden == "predecir":
        predecir(a.nombres, a.out, "cuda:0")
    else:
        tabla(a.out)


if __name__ == "__main__":
    main()
