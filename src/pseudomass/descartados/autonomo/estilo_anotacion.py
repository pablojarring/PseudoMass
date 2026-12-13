"""A1: cuanto del Dice perdido en digital (TOMPEI) se debe al ESTILO de anotacion (contorno mas holgado o mas cenido).

Sin entrenar. Con la caja anotada (ventanas de `diagnostico_digital`, exp031: la masa mide 256 px de lado en una
ventana de 512), la mascara predicha se dilata (r > 0) o erosiona (r < 0) `r` px con un disco y se mide el Dice.
Si un desplazamiento fijo del borde recupera buena parte de la brecha pelicula -> digital, la brecha es de
convencion de contorno y no de calidad de la segmentacion.

El desplazamiento se elige con validacion cruzada por paciente DENTRO de cada particion de validacion (se elige en
k-1 pliegues y se mide en el reservado), de modo que la ganancia informada no es optimista. Solo `val` / `val_ext`.

Uso:  python -m pseudomass.descartados.autonomo.estilo_anotacion --exp031 <carpeta exp031> --out <carpeta>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RADIOS = (-16, -12, -8, -6, -4, -2, 0, 2, 4, 6, 8, 12, 16, 20, 24)


def mover_borde(mascara: np.ndarray, r: int) -> np.ndarray:
    """Dilata (r > 0) o erosiona (r < 0) la mascara binaria con un disco de radio |r| px."""
    import cv2

    if r == 0:
        return mascara.astype(bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(r) + 1, 2 * abs(r) + 1))
    f = cv2.dilate if r > 0 else cv2.erode
    return f(mascara.astype(np.uint8), k) > 0


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 1.0


def elegir_cv(tabla: np.ndarray, grupos, k: int = 5, semilla: int = 0) -> tuple[np.ndarray, list[int]]:
    """`tabla` [n_masas, n_radios]. Devuelve el Dice por masa con el radio elegido FUERA de su pliegue y los radios elegidos."""
    grupos = np.asarray(grupos)
    unicos = np.unique(grupos)
    rng = np.random.default_rng(semilla)
    pliegue = dict(zip(unicos, rng.permutation(len(unicos)) % k))
    f = np.array([pliegue[g] for g in grupos])
    out, elegidos = np.empty(len(tabla)), []
    for j in range(k):
        mejor = int(np.argmax(tabla[f != j].mean(0)))
        out[f == j] = tabla[f == j, mejor]
        elegidos.append(mejor)
    return out, elegidos


def main(argv=None):
    import pandas as pd

    from pseudomass.deteccion.diagnostico_digital import ic_pareado
    from pseudomass.evaluacion.analysis import _central_component

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp031", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    masas = pd.read_csv(a.exp031 / "masas_oraculo.csv", dtype={"paciente": str})
    res = {"radios_px_en_ventana_de_512_masa_256": list(RADIOS)}
    for base in ("cbis_val", "tompei_val_ext"):
        with np.load(a.exp031 / f"oraculo_{base}.npz") as d:
            prob, tgt = d["prob"].astype(np.float32), d["tgt"]
        m = masas[masas.base == base].reset_index(drop=True)
        assert len(m) == len(prob)
        pred = [_central_component(p > 0.5) for p in prob]
        tabla = np.array([[dice(mover_borde(p, r), t) for r in RADIOS] for p, t in zip(pred, tgt)])
        i0 = RADIOS.index(0)
        cv, elegidos = elegir_cv(tabla, m.paciente.to_numpy())
        dif, lo, hi = ic_pareado(cv - tabla[:, i0], m.paciente.to_numpy())
        area = np.array([p.sum() / max(t.sum(), 1) for p, t in zip(pred, tgt)])
        # radio equivalente: diferencia de radios de los circulos de igual area (px de ventana; > 0 = prediccion mas grande)
        dr = np.sqrt(np.array([p.sum() for p in pred]) / np.pi) - np.sqrt(tgt.sum((1, 2)) / np.pi)
        chicas = (m.lado_px <= m.lado_px.median()).to_numpy()
        res[base] = {"n": int(len(m)), "dice_por_radio": dict(zip(map(str, RADIOS), tabla.mean(0).round(4).tolist())),
                     "dice_base": float(tabla[:, i0].mean()), "mejor_radio_en_muestra": int(RADIOS[int(np.argmax(tabla.mean(0)))]),
                     "dice_mejor_en_muestra": float(tabla.mean(0).max()), "dice_cv": float(cv.mean()),
                     "radios_elegidos_cv": [int(RADIOS[e]) for e in elegidos], "dif_cv": dif, "ic95_dif_cv": [lo, hi],
                     "cociente_area_mediana": float(np.median(area)), "dif_radio_equivalente_px": {"mediana": float(np.median(dr)),
                                                                                                "p10": float(np.percentile(dr, 10)), "p90": float(np.percentile(dr, 90))},
                     "precision_media": float(m.precision.mean()), "exhaustividad_media": float(m.exhaustividad.mean()),
                     "dice_oraculo_por_masa_ideal": float(tabla.max(1).mean()),
                     "dif_en_muestra_masas_chicas": float((tabla[chicas].mean(0).max() - tabla[chicas, i0].mean())),
                     "dif_en_muestra_masas_grandes": float((tabla[~chicas].mean(0).max() - tabla[~chicas, i0].mean()))}
        r = res[base]
        print(f"{base}: base {r['dice_base']:.4f} | mejor radio en muestra {r['mejor_radio_en_muestra']:+d} px -> {r['dice_mejor_en_muestra']:.4f} | "
              f"CV {r['dice_cv']:.4f} dif {dif:+.4f} [{lo:+.4f}; {hi:+.4f}] radios {r['radios_elegidos_cv']} | area pred/anotada mediana "
              f"{r['cociente_area_mediana']:.3f} | precision {r['precision_media']:.3f} exhaustividad {r['exhaustividad_media']:.3f} | "
              f"radio ideal por masa {r['dice_oraculo_por_masa_ideal']:.4f}", flush=True)
        print("   ", r["dice_por_radio"], flush=True)
    (a.out / "estilo_anotacion.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
