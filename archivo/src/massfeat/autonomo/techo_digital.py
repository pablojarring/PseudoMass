"""A15 (diagnostico): ¿cuanto de la brecha del segmentador en digital cerrarian unas pocas mascaras digitales?

Todo lo probado para adaptar el segmentador a digital SIN mascaras digitales fallo (H2, H3, A10, A13). Antes de seguir
hay que saber si la brecha (Dice con caja anotada 0,84 en pelicula frente a 0,78 en TOMPEI) es cambio de dominio (se
cierra con supervision digital) o dificultad propia de esas masas (no se cierra). Se mide el techo: validacion cruzada
por paciente DENTRO de `val_ext` de TOMPEI-CMMD. Para cada pliegue se entrena el segmentador con CBIS train + las
mascaras de los otros pliegues y se mide en las masas del pliegue apartado; al juntar los pliegues, cada masa de
`val_ext` tiene un Dice de un modelo que nunca vio a su paciente.

ES UN DIAGNOSTICO, NO UN METODO: usa las mascaras de `val_ext` para entrenar, asi que estos modelos no pueden ser
campeones ni medirse luego en `val_ext` como si fueran ajenos. `test_ext` no se toca (guardas de `CascadaExterna`).

Uso:
  python -m massfeat.autonomo.techo_digital preparar --out <exp052>            # parches + pliegues
  (entrenar con `entrenar_seg --extra <exp052>/extra_f<k>.npz --nombre dig_f<k>_s<s>` y `ref_s<s>` sin extra)
  python -m massfeat.autonomo.techo_digital resumir --out <exp052> --eval <exp052>/eval
"""

from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

LADO = 768  # mismo formato que los parches de CBIS (`cbis_ddsm_patches`): la masa ocupa el tercio central
CONTEXTO = 3.0
PLIEGUES = 5


def cortar_parches(image: np.ndarray, union: np.ndarray, boxes, lado: int = LADO, contexto: float = CONTEXTO):
    """Como `cascada_val.cortar_ventanas`, pero devuelve el parche completo de `lado` px (sin el recorte central)."""
    import cv2

    from massfeat.detection.patches import _crop

    out = []
    for x0, y0, x1, y1 in boxes:
        side = max(int(round(max(y1 - y0, x1 - x0) * contexto)), 64)
        top, left = int((y0 + y1) // 2 - side // 2), int((x0 + x1) // 2 - side // 2)
        patch = cv2.resize(_crop(image, top, left, side), (lado, lado), interpolation=cv2.INTER_AREA)
        tgt = cv2.resize(_crop(union, top, left, side), (lado, lado), interpolation=cv2.INTER_NEAREST)
        out.append(((patch * 65535).astype(np.uint16), tgt > 0))
    return out


def _parches_externa(job):
    """Parches de las masas de una imagen de TOMPEI (lee el DICOM y los poligonos una vez)."""
    from massfeat.autonomo.externas import evaluar_campeon as E
    from massfeat.detection.patches import _normalise

    dicom, ruta_json, cajas, _, contexto = job
    cruda = E.T._imagen_cruda(dicom)
    union = np.zeros(cruda.shape, np.uint8)
    if ruta_json:
        polis = [p for e, p in E.T.leer_json(ruta_json)["poligonos"] if e == "mass"]
        union = E.T.rasterizar(polis, cruda.shape).astype(np.uint8)
    return cortar_parches(_normalise(cruda), union, cajas, LADO, contexto)


def asignar_pliegues(pacientes, k: int = PLIEGUES, semilla: int = 0) -> dict[str, int]:
    """Pliegue de cada paciente (todas sus masas van juntas); reparto fijo por semilla."""
    unicos = sorted({str(p) for p in pacientes})
    orden = np.random.default_rng(semilla).permutation(len(unicos))
    return {unicos[i]: int(pos % k) for pos, i in enumerate(orden)}


def preparar(out: Path, workers: int = 16) -> dict:
    from massfeat.autonomo import auditoria as A

    cv, _, gts, pac = A.cargar_tompei("cuda:0")
    cv.exigir(cv.datos["val"].to_dict("records"))  # solo `val_ext`
    por_img, meta = {}, []
    for i, g in enumerate(gts):
        for j, b in enumerate(g):
            por_img.setdefault(i, []).append(cv._clave(i, b, CONTEXTO))
            meta.append((i, j))
    jobs = [cv._trabajo(i, ks, CONTEXTO) for i, ks in por_img.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(_parches_externa, jobs, chunksize=2))
    v = [w for ws in res for w in ws]
    images, unions = np.stack([w[0] for w in v]), np.stack([w[1] for w in v])
    pac_masa = np.asarray(pac).astype(str)[[i for i, _ in meta]]
    pliegues = asignar_pliegues(pac_masa)
    f = np.array([pliegues[p] for p in pac_masa])
    out.mkdir(parents=True, exist_ok=True)
    (out / "pliegues.json").write_text(json.dumps(pliegues, indent=0))
    for k in range(PLIEGUES):
        np.savez_compressed(out / f"extra_f{k}.npz", images=images[f != k], unions=unions[f != k])
    r = {"n_masas": int(len(v)), "n_pacientes": len(pliegues), "masas_por_pliegue": [int((f == k).sum()) for k in range(PLIEGUES)],
         "fraccion_mascara": float(unions.mean())}
    (out / "preparar.json").write_text(json.dumps(r, indent=1))
    print("TERMINADO preparar", json.dumps(r), flush=True)
    return r


def fuera_de_pliegue(por_modelo: dict[str, np.ndarray], grupos, pliegues: dict[str, int], prefijo: str = "dig") -> np.ndarray:
    """Dice por masa usando, para cada masa, solo los modelos `<prefijo>_f<k>_s<s>` cuyo pliegue apartado es el de su paciente."""
    f = np.array([pliegues[str(g)] for g in grupos])
    out, n = np.zeros(len(f)), np.zeros(len(f))
    for nombre, d in por_modelo.items():
        m = re.fullmatch(rf"{prefijo}_f(\d+)_s\d+", nombre)
        if m:
            sel = f == int(m.group(1))
            out[sel] += d[sel]
            n[sel] += 1
    if (n == 0).any():
        raise ValueError("hay masas sin modelo fuera de pliegue")
    return out / n


def _media(por_modelo: dict[str, np.ndarray], patron: str) -> np.ndarray:
    v = [d for nombre, d in por_modelo.items() if re.fullmatch(patron, nombre)]
    if not v:
        raise ValueError(f"ningun modelo casa con {patron}")
    return np.mean(v, axis=0)


def resumir(out: Path, carpeta_eval: Path) -> dict:
    """Con las tablas por masa de `evaluar_seg`: TOMPEI fuera de pliegue y CBIS / CDD-CESM (media de todos) frente a `ref`."""
    from massfeat.autonomo import diagnostico_digital as D

    pliegues = json.loads((out / "pliegues.json").read_text())
    res = {}
    for base in ("cbis_val", "tompei_val_ext", "cesm_val_ext"):
        ruta = carpeta_eval / f"dice_por_masa_{base}.npz"
        if not ruta.exists():
            continue
        z = np.load(ruta)
        res[base] = {}
        for metrica, grupos in (("oraculo_3", z["grupos_oraculo"]), ("cascada", z["grupos_cascada"]), ("cascada_top", z["grupos_cascada"])):
            pm = {k.split("__", 1)[1]: z[k] for k in z.files if k.startswith(metrica + "__")}
            ref = _media(pm, r"ref_s\d+")
            dig = fuera_de_pliegue(pm, grupos, pliegues) if base == "tompei_val_ext" else _media(pm, r"dig_f\d+_s\d+")
            dif, lo, hi = D.ic_pareado(dig - ref, grupos)
            res[base][metrica] = {"ref": float(ref.mean()), "dig": float(dig.mean()), "campeon": float(pm["campeon"].mean()), "dif": dif, "ic95": [lo, hi]}
            print(f"{base:15s} {metrica:12s} campeon {pm['campeon'].mean():.4f} ref {ref.mean():.4f} con mascaras digitales {dig.mean():.4f} "
                  f"dif {dif:+.4f} [{lo:+.4f}; {hi:+.4f}]" + (" (fuera de pliegue)" if base == "tompei_val_ext" else ""), flush=True)
    (out / "techo.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("orden", choices=["preparar", "resumir"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--eval", type=Path)
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    if a.orden == "preparar":
        preparar(a.out)
    else:
        resumir(a.out, a.eval or a.out / "eval")
        print("TERMINADO resumir", flush=True)


if __name__ == "__main__":
    main()
