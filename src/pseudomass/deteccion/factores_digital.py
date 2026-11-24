"""Que hace robusto en digital a un detector entrenado en pelicula: estudio factorial con detectores ya entrenados.

En disco hay ~46 Faster R-CNN de la busqueda exp017 y de exp022 que difieren en factores controlados (arquitectura,
preentrenamiento, cajas de VinDr anadidas al entrenamiento y con que transformacion, tasa de aprendizaje, EMA, ...).
Todos se eligieron mirando solo CBIS val. Aqui se pasan, SIN reentrenar, por TOMPEI `val_ext` (digital, externa) y por
CBIS val, y se relaciona la sensibilidad a FP/img fijos con los factores.

    python -m pseudomass.deteccion.factores_digital predecir --out DIR --gpu 2 --parte 0 --de 3
    python -m pseudomass.deteccion.factores_digital tabla --out DIR

Solo validacion: CBIS `role == "val"` y TOMPEI `val_ext` (guardas de `cascada_val` y `evaluar_campeon`).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

FPS = (0.25, 0.5, 1.0, 2.0)


def factores(cfg: dict) -> dict:
    """Factores de diseno de un detector a partir de su YAML (los mismos que el genoma de exp017)."""
    m, t = cfg.get("model", {}), cfg.get("training", {})
    extra = (cfg.get("images", {}).get("extra_train") or cfg.get("extra_train") or [])
    vindr = next((e for e in extra if "vindr" in str(e.get("cache", ""))), None)
    arch = {"fasterrcnn_efficientnet_b5": "effb5"}.get(m.get("arch", "r50"), "r50")
    pesos = str(m.get("weights", "coco"))
    return {"arch": arch + ("_mc" if "mammo_clip" in pesos else "_in" if arch == "effb5" else ""), "preentreno": pesos,
            "vindr": int(vindr is not None), "vindr_transf": str(vindr.get("transform", "none")) if vindr else "no",
            "vindr_ratio": float(vindr.get("ratio", 1.0)) if vindr else 0.0, "lr": float(t.get("lr", 0.0)),
            "ema": float(t.get("ema", 0.0) or 0.0), "cutout": float(t.get("cutout", 0.0) or 0.0),
            "jitter": float(t.get("scale_jitter", t.get("jitter", 0.0)) or 0.0), "epochs": int(t.get("epochs", 0)),
            "seed": int(cfg.get("seed", 0))}


def detectores_en_disco(raiz: Path | None = None) -> list[dict]:
    """Detectores Faster R-CNN con `best.pt` y YAML, con sus factores. Orden: primero los EfficientNet con Mammo-CLIP."""
    from pseudomass.config import load_yaml

    out = []
    from pseudomass import rutas

    # `raiz`: carpeta con `configs/experiments` y `outputs/experiments` (por defecto, este repositorio y sus salidas)
    cfgs = (raiz / "configs" / "experiments") if raiz else rutas.configs_experimentos()
    exps = (raiz / "outputs" / "experiments") if raiz else rutas.experimentos()
    vistos = set()
    for cfg_path in sorted(cfgs.glob("**/*.yaml")):
        nombre = cfg_path.stem
        if nombre in vistos:
            continue
        vistos.add(nombre)
        pesos = exps / nombre / "faster_rcnn_r50_fpn" / "best.pt"
        if not pesos.exists():
            continue
        cfg = load_yaml(cfg_path)
        if cfg.get("images", {}).get("long_side", 1536) != 1536 or "cbis_detection_1536" not in str(cfg.get("images", {}).get("cache", "")):
            continue
        out.append({"nombre": nombre, "cfg": str(cfg_path), "pesos": str(pesos)} | factores(cfg))
    return sorted(out, key=lambda d: (d["arch"] != "effb5_mc", d["nombre"]))


def _modelo(d: dict, device: str):
    import torch

    from pseudomass.config import load_yaml
    from pseudomass.deteccion import detector

    modelo = detector.build_detector(load_yaml(Path(d["cfg"]))["model"], 1536)
    modelo.load_state_dict(torch.load(d["pesos"], map_location="cpu"))
    return modelo.to(device).eval()


def predecir(out: Path, device: str, parte: int = 0, de: int = 1, solo: list[str] | None = None) -> None:
    """Vistas (original + espejo) de cada detector en CBIS val y TOMPEI val_ext -> `out/pred/<nombre>.npz`.

    Con `roles.activar("test")` (prueba desbloqueada): CBIS `test` y TOMPEI `test_ext` -> `out/pred_test/<nombre>.npz`.
    `solo`: nombres de los detectores a predecir (por defecto, todos los de disco).
    """
    from pseudomass.evaluacion import cascada_val as C
    from pseudomass.evaluacion import roles as R
    from pseudomass.evaluacion import campeon as E
    from pseudomass.deteccion import detector, ensemble

    cbis = C.CascadaVal("cpu").datos["val"].to_dict("records")
    C.exigir_val(cbis)
    from pseudomass.config import Paths

    cache_cbis = Paths.load().datasets["cbis_detection_1536"]
    filas = E.cargar_filas()
    E.exigir_val_ext(filas)
    tompei = E._registros(filas)
    (out / R.carpeta_pred()).mkdir(parents=True, exist_ok=True)
    for d in [d for d in detectores_en_disco() if solo is None or d["nombre"] in solo][parte::de]:
        f = out / R.carpeta_pred() / f"{d['nombre']}.npz"
        if f.exists():
            continue
        t0 = time.time()
        try:
            modelo = _modelo(d, device)
            preds = {R.cbis(): ensemble.predict_tta(modelo, detector.DetectionDataset(Path(cache_cbis), cbis, train=False), device, True),
                     R.externo(): ensemble.predict_tta(modelo, detector.DetectionDataset(Path(E.CACHE), tompei, train=False), device, True)}
        except Exception as e:  # un detector que no carga no debe parar la cola
            print(f"[{d['nombre']}] ERROR {type(e).__name__}: {e}", flush=True)
            continue
        ensemble._save(f, preds)
        print(f"[{d['nombre']}] {time.time() - t0:.0f} s", flush=True)
    print("TERMINADO", flush=True)


def fundir_vistas(vistas_por_img: list[list[dict]], iou: float = 0.55) -> list[dict]:
    from pseudomass.deteccion import ensemble

    return [{"boxes": np.asarray(p["boxes"], np.float32).reshape(-1, 4), "scores": np.asarray(p["scores"], np.float32).reshape(-1)}
            for p in ensemble.fuse([vistas_por_img], iou)]


def sens_fp(preds: list[dict], gts: list[np.ndarray], fps=FPS) -> dict[float, float]:
    """Sensibilidad (criterio de centro) a `fps` FP/img con el umbral propio de la base."""
    from pseudomass.deteccion import detector

    gt_best, fp = detector.froc_inputs(preds, gts, "center")
    fp_all = np.sort(np.concatenate(fp))[::-1] if len(fp) else np.zeros(0)
    return {f: float(detector.sensitivity_at(gt_best, fp_all, len(preds), f)) for f in fps}


def tabla(out: Path):
    """Una fila por detector: factores y sensibilidad en las dos bases. Guarda `out/tabla.csv`."""
    import pandas as pd

    from pseudomass.evaluacion import auditoria as A
    from pseudomass.deteccion import ensemble

    gts = {"val": A.cargar_cbis("cpu")[2], "val_ext": A.cargar_tompei("cpu")[2]}
    filas = []
    for d in detectores_en_disco():
        f = out / "pred" / f"{d['nombre']}.npz"
        if not f.exists():
            continue
        p = ensemble._load(f)
        fila = {k: v for k, v in d.items() if k not in ("cfg", "pesos")}
        for rol, base in (("val", "cbis"), ("val_ext", "tompei")):
            for fp, s in sens_fp(fundir_vistas(p[rol]), gts[rol]).items():
                fila[f"{base}_{fp:g}"] = s
        filas.append(fila)
    t = pd.DataFrame(filas)
    t.to_csv(out / "tabla.csv", index=False)
    return t


# --- conjunto por regla de diseno y Dice de cascada ---------------------------------------------
def platt_miembros(nombres: list[str], out: Path, gts_val: list[np.ndarray]) -> dict[str, list[float]]:
    """(a, b) de Platt de cada miembro, ajustados en CBIS val (`out/pred/<n>.npz`, clave `val`). Es lo que se congela."""
    from pseudomass.deteccion import wbf as fuse
    from pseudomass.deteccion import ensemble

    return {n: [float(x) for x in fuse.platt({"val": ensemble._load(out / "pred" / f"{n}.npz")["val"]}, gts_val)] for n in nombres}


def fundir_conjunto(nombres: list[str], out: Path, rol: str, gts_val: list[np.ndarray] | None, iou: float = 0.55,
                    platt: dict | None = None) -> list[dict]:
    """Platt por miembro ajustado en CBIS val, pesos uniformes y WBF. Devuelve las predicciones fundidas del `rol`.

    `platt`: {miembro: (a, b)} ya ajustados (congelados). Obligatorio para `test` / `test_ext`, que se leen de
    `out/pred_test/` y nunca tocan la validacion; en validacion, si falta, se ajusta aqui con `gts_val`.
    """
    from pseudomass.deteccion import wbf as fuse
    from pseudomass.deteccion import ensemble

    prueba = rol.startswith("test")
    if prueba:
        from pseudomass.evaluacion import roles as R

        if not R.en_prueba() or platt is None:
            raise RuntimeError("rol de prueba: hace falta roles.activar('test') y los parametros de Platt congelados")
    cal = {}
    for n in nombres:
        p = ensemble._load(out / ("pred_test" if prueba else "pred") / f"{n}.npz")
        cal[n] = fuse.calibrate({rol: p[rol]}, tuple(platt[n]) if platt is not None else fuse.platt({"val": p["val"]}, gts_val))
    return [{"boxes": np.asarray(x["boxes"], np.float32).reshape(-1, 4), "scores": np.asarray(x["scores"], np.float32).reshape(-1)}
            for x in fuse.fuse(cal, nombres, {}, rol, iou)]


def evaluar_conjuntos(out: Path, conjuntos: dict[str, list[str]], device: str, alfa: float = 0.5, beta: float = 1.0, k: int = 20,
                      referencias: tuple[str, ...] = (), salida: str = "conjuntos.json", externas: dict | None = None) -> dict:
    """Dice de cascada de cada conjunto frente al campeon, en CBIS val y TOMPEI val_ext (pareado, IC por paciente).

    Todo se fija en CBIS val: Platt, y el umbral de 1 FP/img que se traslada a TOMPEI. Reajuste con mascara como el campeon.
    """
    from pseudomass.evaluacion import auditoria as A
    from pseudomass.evaluacion import cascada_val as C
    from pseudomass.evaluacion import verificador as V
    from pseudomass.deteccion.diagnostico_digital import ic_pareado

    # `externas`: nombre -> ("val_ext", cv, preds del campeon, gts, pacientes); por defecto TOMPEI (p. ej. CDD-CESM en `cdd_cesm.py`)
    bases = {"cbis_val": ("val",) + A.cargar_cbis(device)} | (externas or {"tompei_val_ext": ("val_ext",) + A.cargar_tompei(device)})
    gts_val = bases["cbis_val"][3]
    cand: dict = {}
    for base, (rol, cv, preds_campeon, gts, pac) in bases.items():
        cand[base] = {"campeon": V.candidatos(preds_campeon, gts, k)}
        for nombre, miembros in conjuntos.items():
            fund = fundir_conjunto(miembros, out, rol, gts_val)
            cand[base][nombre] = V.candidatos(C.reajustar(fund, cv, alfa, beta, C.CONTEXTO_REPORTE, True, 0.5), gts, k)
    res: dict = {}
    for base, (rol, cv, _, gts, pac) in bases.items():
        n, pac, res[base] = [len(g) for g in gts], np.asarray(pac).astype(str), {}
        filas = {}
        for nombre, c in cand[base].items():
            cc = cand["cbis_val"][nombre]
            for regla, u in (("cbis", V.umbral_fp_img(cc, cc["score"], len(gts_val))), ("propio", V.umbral_fp_img(c, c["score"], len(gts)))):
                t = V.dice_cascada(cv, c, c["score"], u, n)
                filas[(nombre, regla)] = t | {"fp_img": float(((c["score"] > u) & (c["masa"] < 0)).sum() / len(gts))}
        for (nombre, regla), t in filas.items():
            r = {"fp_img": t["fp_img"], "sens": float((t["mejor"] > 0).mean()), "dice": float(t["mejor"].mean()), "dice_top": float(t["top"].mean()),
                 "dice_halladas": float(t["mejor"][t["mejor"] > 0].mean())}
            if nombre != "campeon":
                for m in ("mejor", "top"):
                    dif, lo, hi = ic_pareado(t[m] - filas[("campeon", regla)][m], pac[t["img"]])
                    r[f"dif_{m}"] = {"dif": dif, "ic95": [lo, hi]}
                # Diferencia con el conjunto de referencia del mismo grupo (p. ej. "EV@adabn" frente a "EV").
                ref = next((x for x in referencias if nombre.startswith(x + "@")), None)
                if ref:
                    dif, lo, hi = ic_pareado(t["mejor"] - filas[(ref, regla)]["mejor"], pac[t["img"]])
                    r["dif_ref"] = {"dif": dif, "ic95": [lo, hi]}
            res[base][f"{nombre}|{regla}"] = r
            print(f"{base:15s} {nombre:14s} umbral {regla:6s} FP/img {r['fp_img']:.2f} sens {r['sens']:.3f} Dice {r['dice']:.4f} top {r['dice_top']:.4f} halladas {r['dice_halladas']:.4f} " +
                  " ".join(f"dif_{m} {r[f'dif_{m}']['dif']:+.4f} [{r[f'dif_{m}']['ic95'][0]:+.4f}; {r[f'dif_{m}']['ic95'][1]:+.4f}]" for m in ("mejor", "top", "ref") if f"dif_{m}" in r), flush=True)
    (out / salida).write_text(json.dumps({"conjuntos": conjuntos, "resultados": res}, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("orden", choices=["predecir", "tabla", "listar", "conjuntos"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--parte", type=int, default=0)
    ap.add_argument("--de", type=int, default=1)
    ap.add_argument("--conjunto", nargs="*", default=[], help="nombre=det1,det2,...")
    ap.add_argument("--miembros", nargs="*", default=None, help="predecir: solo estos detectores")
    ap.add_argument("--salida", default="conjuntos.json", help="conjuntos: nombre del JSON dentro de --out (no pisar el existente)")
    ap.add_argument("--rol", choices=["val", "test"], default="val", help="test (solo `predecir`): exige estado/PRUEBA_DESBLOQUEADA")
    a = ap.parse_args(argv)
    from pseudomass.evaluacion import roles as R

    R.activar(a.rol)
    if a.rol == "test" and a.orden != "predecir":
        raise SystemExit("--rol test solo vale para `predecir`; las cifras de prueba las calcula scripts/sistema/prueba_unica.sh")
    if a.orden == "conjuntos":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
        if (a.out / a.salida).exists():
            raise SystemExit(f"{a.out / a.salida} ya existe: usa otro --salida")
        evaluar_conjuntos(a.out, {c.split("=")[0]: c.split("=")[1].split(",") for c in a.conjunto}, "cuda:0", salida=a.salida)
        print("TERMINADO", flush=True)
        return
    if a.orden == "listar":
        for d in detectores_en_disco():
            print(json.dumps({k: v for k, v in d.items() if k not in ("cfg", "pesos")}))
        return
    if a.orden == "predecir":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
        predecir(a.out, "cuda:0", a.parte, a.de, a.miembros)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        t = tabla(a.out)
        print(t.sort_values("tompei_1", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
