"""R2 (B): Tabla 2 del capitulo de resultados con IC 95 % por paciente en TODAS las celdas (solo validacion).

    python scripts/r2_tabla2.py [--out <carpeta>]

Lee `exp057_prueba_unica_saml/val/tabla.json` (`bases.<base>.detector.<sistema>.froc_ic`: valor e IC 95 % por bootstrap de pacientes,
2.000 replicas, de la sensibilidad a cada FP/img y del AUC, por criterio de acierto) y comprueba que cada cifra puntual coincide con la
Tabla 2 vigente de `docs/capitulo_resultados.md`. El mAP50-95 no tiene IC en `tabla.json` y va sin IC. No calcula nada nuevo ni toca la prueba.
Escribe `<out>/tabla2.md` y `<out>/tabla2.json`.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

EXP = Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments")
TABLA = EXP / "exp057_prueba_unica_saml" / "val" / "tabla.json"
CAPITULO = Path(__file__).resolve().parents[1] / "docs" / "capitulo_resultados.md"
ETQ = {"cbis_val": "CBIS val", "tompei_val_ext": "TOMPEI val_ext", "cesm_val_ext": "CDD-CESM val_ext"}
SIS = {"campeon": "campeón", "ev10": "E_V10"}
# (titulo de columna, criterio, FP/img o "auc")
CELDAS = [("Centro 0,25 FP/img", "center", "0.25"), ("Centro 1 FP/img", "center", "1.0"), ("Centro 4 FP/img", "center", "4.0"),
          ("IoU ≥ 0,5 a 1 FP/img", "iou50", "1.0"), ("IoU ≥ 0,5 a 4 FP/img", "iou50", "4.0"),
          ("TPR 0,75 FP/img (IoU ≥ 0,1)", "iou10", "0.75"), ("AUC FROC [0, 1] (IoU ≥ 0,1)", "iou10", "auc")]


def f3(x: float) -> str:
    return f"{x:.3f}".replace(".", ",")


def celda(v: dict) -> str:
    return f"{f3(v['valor'])} [{f3(v['ic95'][0])}; {f3(v['ic95'][1])}]"


def valor(d: dict, crit: str, k: str) -> dict:
    return d["froc_ic"][crit]["auc01"] if k == "auc" else d["froc_ic"][crit]["sens"][k]


def cifras_vigentes() -> dict[tuple[str, str], list[str]]:
    """Cifras puntuales de la Tabla 2 del capitulo: (base, detector) -> las 7 celdas + mAP, como texto."""
    out, dentro = {}, False
    for linea in CAPITULO.read_text().splitlines():
        dentro = dentro or linea.startswith("**Tabla 2.")
        if not dentro or linea.startswith("**Tabla 3."):
            continue
        if not re.match(r"\| (CBIS val|TOMPEI val_ext|CDD-CESM val_ext) \| (campeón|E_V10) \|", linea):
            continue
        c = [x.strip().replace("*", "") for x in linea.strip().strip("|").split("|")]
        if len(c) != 7:
            continue
        n = lambda t: re.findall(r"\d,\d{3}", t)  # noqa: E731
        out[(c[0], c[1])] = n(c[2]) + n(c[3]) + n(c[4])[:1] + n(c[5])[:1] + n(c[6])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=EXP / "exp063_r2_dice_iou")
    a = ap.parse_args(argv)
    tj = json.loads(TABLA.read_text())["bases"]
    vig = cifras_vigentes()
    filas, js, dif = [], {}, []
    for base, etq in ETQ.items():
        for sis, nombre in SIS.items():
            d = tj[base]["detector"][sis]
            c = [celda(valor(d, crit, k)) for _, crit, k in CELDAS]
            mapa = f3(d["mAP50_95"])
            filas.append(f"| {etq} | {nombre} | " + " | ".join(c) + f" | {mapa} |")
            js[f"{base}|{sis}"] = {t: valor(d, crit, k) for t, crit, k in CELDAS} | {"mAP50_95": d["mAP50_95"]}
            mio = [f3(valor(d, crit, k)["valor"]) for _, crit, k in CELDAS] + [mapa]
            esp = vig.get((etq, nombre))
            dif.append((base, sis, esp == mio if esp else None))
    cab = "| Base | Detector | " + " | ".join(t + " †" for t, _, _ in CELDAS) + " | mAP50-95 |"
    md = "\n".join([cab, "|---|---|" + "---|" * (len(CELDAS) + 1), *filas])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "tabla2.md").write_text(md + "\n")
    (a.out / "tabla2.json").write_text(json.dumps({"origen": str(TABLA), "comprobacion_vs_capitulo": [list(x) for x in dif], "celdas": js}, indent=1))
    print(md)
    print("coincide con la Tabla 2 vigente:", dif)
    assert all(x[2] for x in dif), "alguna cifra puntual no coincide con el capitulo"


if __name__ == "__main__":
    main()
