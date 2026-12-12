"""P4: ¿cuantos detectores de E_V10 hacen falta? Subconjuntos al azar de tamano 1, 2, 4, 6 y 10 (sin entrenar nada).

    python -m pseudomass.estudios.cuantos_detectores args                 # imprime los --conjunto para `factores_digital conjuntos`
    python -m pseudomass.estudios.cuantos_detectores resumen <json> ...   # media y dispersion por tamano

Cada subconjunto se funde (Platt en CBIS val + WBF), se reajusta y se segmenta con el segmentador del CAMPEON, igual que
`factores_digital.evaluar_conjuntos` (asi la diferencia con el campeon es solo del detector). Solo validacion. No cambia el
candidato del protocolo: es una pregunta de despliegue.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from pseudomass.evaluacion.prueba_unica import E_V10

TAMANOS = {1: 10, 2: 8, 4: 8, 6: 8, 10: 1}  # tamano -> numero de subconjuntos


def subconjuntos(miembros: list[str] = E_V10, tamanos: dict[int, int] = TAMANOS, semilla: int = 20261115) -> dict[str, list[str]]:
    """{`kT_NN`: miembros}. Tamano 1: cada miembro; resto: subconjuntos distintos al azar (semilla fija)."""
    rng, out = np.random.default_rng(semilla), {}
    for k, n in tamanos.items():
        if k == 1:
            vistos = [(i,) for i in range(len(miembros))][:n]
        elif k == len(miembros):
            vistos = [tuple(range(len(miembros)))]
        else:
            vistos = []
            while len(vistos) < n:
                c = tuple(sorted(rng.choice(len(miembros), k, replace=False).tolist()))
                if c not in vistos:
                    vistos.append(c)
        for j, c in enumerate(vistos):
            out[f"k{k}_{j:02d}"] = [miembros[i] for i in c]
    return out


def resumen(rutas: list[Path]) -> dict:
    """{base: {regla: {tamano: {metrica: (media, de, min, max, n)}}}} a partir de los JSON de `evaluar_conjuntos`."""
    res: dict = {}
    for ruta in rutas:
        for base, filas in json.loads(Path(ruta).read_text())["resultados"].items():
            for clave, r in filas.items():
                nombre, regla = clave.split("|")
                if not nombre.startswith("k"):
                    continue
                k = int(nombre[1:].split("_")[0])
                d = res.setdefault(base, {}).setdefault(regla, {}).setdefault(k, {})
                for m, v in (("sens", r["sens"]), ("dice_top", r["dice_top"]), ("dif_top", r["dif_top"]["dif"]), ("fp_img", r["fp_img"])):
                    d.setdefault(m, []).append(v)
    return {b: {g: {k: {m: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, float(np.min(v)), float(np.max(v)), len(v))
                        for m, v in ms.items()} for k, ms in sorted(ks.items())} for g, ks in rs.items()} for b, rs in res.items()}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[0] == "args":
        print(" ".join(f"{n}={','.join(m)}" for n, m in subconjuntos().items()))
        return
    r = resumen([Path(x) for x in argv[1:]])
    for base, rs in r.items():
        for regla, ks in rs.items():
            for k, ms in ks.items():
                print(f"{base:15s} umbral {regla:6s} k={k:2d} (n={ms['sens'][4]:2d}) " + " ".join(
                    f"{m} {v[0]:.4f} ± {v[1]:.4f} [{v[2]:.4f}; {v[3]:.4f}]" for m, v in ms.items()))
    return r


if __name__ == "__main__":
    main()
