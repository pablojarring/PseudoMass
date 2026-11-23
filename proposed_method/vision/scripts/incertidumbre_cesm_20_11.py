"""IC con semillas (bootstrap jerarquico, P3) de los contrastes de la Tabla 4 en CDD-CESM val_ext. Sin GPU, solo validacion.

Reutiliza `CONTRASTES` de `scripts/tablas_tesis.py` (mismas carpetas de `evaluar_seg`, mismos brazos y semillas) y
`incertidumbre_semillas.de_npz` (misma semilla de bootstrap, 0; 5.000 replicas). Reproduce antes las celdas de TOMPEI
(cascada) y escribe todo en `--out`. Si falta el npz de CDD-CESM de una carpeta, el contraste se anota como no disponible.

    python scripts/incertidumbre_cesm_20_11.py --out <.../exp054_pseudo_sam/incertidumbre_cesm_20_11.json>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from massfeat.autonomo import incertidumbre_semillas as I

_spec = importlib.util.spec_from_file_location("tablas_tesis", Path(__file__).resolve().parent / "tablas_tesis.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

BASES = ("tompei_val_ext", "cesm_val_ext")
SERIES = ("cascada_top", "oraculo_3")


def calcular(contrastes=None, bases=BASES, series=SERIES, n: int = 5000) -> dict:
    out = {}
    for etiqueta, carpeta, a, b in (contrastes or T.CONTRASTES):
        for base in bases:
            f = Path(carpeta) / f"dice_por_masa_{base}.npz"
            for serie in series:
                clave = f"{etiqueta}|{base}|{serie}"
                if not f.exists():
                    out[clave] = {"disponible": False, "motivo": f"no existe {f}"}
                    continue
                r = I.de_npz(f, a, b, serie, n)
                r.update({"disponible": True, "origen": str(f), "a": a, "b": b, "n_semillas_a": len(a), "n_semillas_b": len(b)})
                out[clave] = r
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} ya existe; no se sobrescribe")
    res = calcular()
    a.out.write_text(json.dumps({"metodo": "bootstrap jerarquico pacientes x semillas, 5000 replicas, semilla 0; IC de la tabla = ic95_analitico",
                                 "resultados": res}, indent=1, ensure_ascii=False))
    for k, r in res.items():
        if r["disponible"] and k.endswith("cascada_top"):
            print(k, f"{r['dif']:+.4f}", [round(x, 4) for x in r["ic95_analitico"]], r["n_masas"], r["n_pacientes"])
        elif not r["disponible"]:
            print(k, "NO DISPONIBLE")


if __name__ == "__main__":
    main()
