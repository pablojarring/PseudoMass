"""Regla de eleccion de E_4 como codigo verificable (Entregable 3).

Regla (antes solo comentario en scripts/e4_saml_val.sh): entre los Faster R-CNN entrenados con VinDr que nunca vieron
CBIS test, los k de mayor media de la sensibilidad de la FROC de CBIS *validacion* a 0,25 / 0,5 / 1 / 2 FP/img
(columnas cbis_0.25, cbis_0.5, cbis_1, cbis_2 de la tabla de exp041). Desempate determinista por nombre.
Solo se leen esas cuatro columnas, la de VinDr y el nombre; cualquier otra (p. ej. de test) se ignora.
Uso: python scripts/e4_regla.py [tabla.csv] [e4_saml_val.sh]. Sale con codigo 1 si la lista no coincide con la del .sh.
"""
import csv
import re
import sys
from pathlib import Path

B = Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction")
TABLA = B / "outputs/experiments/exp041_factores_digital/tabla.csv"
SH = Path(__file__).resolve().parent / "e4_saml_val.sh"
COLUMNAS = ("cbis_0.25", "cbis_0.5", "cbis_1", "cbis_2")
# Detectores con VinDr que ya midieron CBIS test (docs/auditoria_prueba_exp022.md); se comparan por prefijo de nombre.
EXPUESTOS = ("exp017_g2_05", "exp022_top3_s2", "exp022_top3_s3")


def _expuesto(nombre, expuestos):
    return any(nombre == e or nombre.startswith(e + "_") for e in expuestos)


def elegir_e4(tabla_csv, expuestos=EXPUESTOS, k=4):
    """Devuelve [(nombre, media)] de los k detectores con VinDr no expuestos de mayor media de COLUMNAS."""
    with open(tabla_csv, newline="") as f:
        filas = list(csv.DictReader(f))
    cand = []
    for r in filas:
        if str(r["vindr"]).strip() not in ("1", "1.0", "True", "true") or _expuesto(r["nombre"], expuestos):
            continue
        cand.append((r["nombre"], sum(float(r[c]) for c in COLUMNAS) / len(COLUMNAS)))
    cand.sort(key=lambda t: (-t[1], t[0]))
    return cand[:k]


def lista_sh(sh=SH):
    m = re.search(r'^MIEMBROS="([^"]*)"', Path(sh).read_text(), re.M)
    if not m:
        raise SystemExit(f"no hay MIEMBROS=... en {sh}")
    return m.group(1).split()


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    tabla, sh = (Path(a[0]) if a else TABLA), (Path(a[1]) if len(a) > 1 else SH)
    elegidos = elegir_e4(tabla)
    print(f"tabla: {tabla}\ncolumnas: {', '.join(COLUMNAS)}\nexpuestos excluidos: {', '.join(EXPUESTOS)}")
    for n, m in elegidos:
        print(f"  {n}  media={m:.4f}")
    fijada = lista_sh(sh)
    nombres = [n for n, _ in elegidos]
    ok = nombres == fijada
    print(f"fijada en {sh.name}: {' '.join(fijada)}\ncoincide: {'si' if ok else 'NO'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
