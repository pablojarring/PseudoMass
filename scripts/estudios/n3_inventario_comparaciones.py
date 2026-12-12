"""N3: inventario de las comparaciones de diseno hechas en las particiones `val_ext` y correccion por comparaciones multiples.

    python scripts/estudios/n3_inventario_comparaciones.py [--csv docs/historico/n3_comparaciones_val_ext.csv] [--alfa 0.05] [--md]

SOLO VALIDACION. Lee la tabla `docs/historico/n3_comparaciones_val_ext.csv` (una fila por comparacion: base, brazo - control, metrica, estimacion,
IC 95 %, uso, archivo de origen; construida a mano desde los logs y JSON de `outputs/experiments`, ver `docs/historico/n3_inventario_comparaciones.md`)
y no abre ningun otro archivo: no lee `test`, `test_ext` ni predicciones.

Metodo
1. p bilateral APROXIMADO desde el IC 95 % (supuesto normal): ee = (sup - inf) / (2 * 1,96), z = estimacion / ee, p = 2 * (1 - Phi(|z|)).
   No es un p exacto: un IC de bootstrap no es simetrico ni exactamente normal, y las filas con IC que incluye la varianza entre semillas
   (cuantil t con pocos grados de libertad) tendrian un p algo mayor con la t. Si la fila trae `p_exacto` (permutacion con cambio de signo
   por paciente, `exp060_r1_contrastes/r1.json`), el modo `mixto` usa ese p; el modo `ic` usa siempre el aproximado.
2. Holm (control de la tasa de error por familia) y Benjamini-Hochberg (FDR) sobre la familia completa, en global y por base.
3. Familias: `principal` (una fila por contraste y base con su metrica principal: `en_familia == 1` y `nivel == P`), `elegir` (la
   anterior restringida a las comparaciones cuyo resultado se uso para adoptar o descartar un diseno) y `todas` (todas las filas del CSV,
   incluidas las duplicadas y las de metrica secundaria; sensibilidad).
Las filas con IC de ancho cero (p indefinido si la estimacion no es 0) quedan fuera de la familia y se avisa.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CSV_DEFECTO = REPO / "docs" / "historico" / "n3_comparaciones_val_ext.csv"


# --- estadistica ----------------------------------------------------------------------------------
def p_desde_ic(est: float, inf: float, sup: float, nivel_z: float = 1.96) -> float:
    """p bilateral aproximado desde un IC 95 % simetrico: ee = (sup - inf) / (2 * 1,96), z = est / ee. NaN si el IC no tiene ancho y est != 0."""
    ee = (sup - inf) / (2.0 * nivel_z)
    if ee <= 0:
        return 1.0 if est == 0 else float("nan")
    z = est / ee
    return math.erfc(abs(z) / math.sqrt(2.0))


def holm(ps):
    """p ajustados de Holm (descendente por escalon, monotonos, tope 1). Los NaN se excluyen de la familia y quedan NaN."""
    idx = [i for i, p in enumerate(ps) if p == p]
    m = len(idx)
    out = [float("nan")] * len(ps)
    orden = sorted(idx, key=lambda i: ps[i])
    maximo = 0.0
    for k, i in enumerate(orden):
        maximo = max(maximo, min(1.0, (m - k) * ps[i]))
        out[i] = maximo
    return out


def benjamini_hochberg(ps):
    """q ajustados de Benjamini-Hochberg (ascendente por escalon, monotonos, tope 1). Los NaN se excluyen y quedan NaN."""
    idx = [i for i, p in enumerate(ps) if p == p]
    m = len(idx)
    out = [float("nan")] * len(ps)
    orden = sorted(idx, key=lambda i: ps[i], reverse=True)
    minimo = 1.0
    for k, i in enumerate(orden):
        rango = m - k
        minimo = min(minimo, ps[i] * m / rango)
        out[i] = minimo
    return out


# --- lectura ---------------------------------------------------------------------------------------
def _f(x):
    x = (x or "").strip()
    return float(x) if x != "" else float("nan")


def leer_csv(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    for r in filas:
        r["estimacion"], r["ic_inf"], r["ic_sup"] = _f(r["estimacion"]), _f(r["ic_inf"]), _f(r["ic_sup"])
        r["p_exacto"] = _f(r.get("p_exacto", ""))
        r["en_familia"] = int(r["en_familia"] or 0)
        r["n"] = int(r["n"])
    return filas


def base_corta(base: str) -> str:
    if base.startswith("TOMPEI"):
        return "TOMPEI"
    if base.startswith("CDD"):
        return "CDD-CESM"
    if base.startswith("INbreast"):
        return "INbreast"
    return base


def usa_para_elegir(r) -> bool:
    return r["uso"].startswith("s")


def asignar_p(filas, modo: str = "mixto"):
    """Añade `p` (aproximado o exacto segun el modo) y `p_ic` (siempre aproximado) a cada fila."""
    for r in filas:
        r["p_ic"] = p_desde_ic(r["estimacion"], r["ic_inf"], r["ic_sup"])
        r["p"] = r["p_exacto"] if (modo == "mixto" and r["p_exacto"] == r["p_exacto"]) else r["p_ic"]


def seleccionar(filas, familia: str):
    if familia == "principal":
        return [r for r in filas if r["en_familia"] == 1 and r["nivel"] == "P"]
    if familia == "elegir":
        return [r for r in filas if r["en_familia"] == 1 and r["nivel"] == "P" and usa_para_elegir(r)]
    if familia == "todas":
        return list(filas)
    raise ValueError(familia)


def corregir(filas, familia: str = "principal", modo: str = "mixto"):
    """Devuelve las filas de la familia con `holm_global`, `bh_global`, `holm_base` y `bh_base`."""
    asignar_p(filas, modo)
    sel = seleccionar(filas, familia)
    for r, h, b in zip(sel, holm([r["p"] for r in sel]), benjamini_hochberg([r["p"] for r in sel])):
        r["holm_global"], r["bh_global"] = h, b
    por_base: dict[str, list] = {}
    for r in sel:
        por_base.setdefault(base_corta(r["base"]), []).append(r)
    for rs in por_base.values():
        for r, h, b in zip(rs, holm([r["p"] for r in rs]), benjamini_hochberg([r["p"] for r in rs])):
            r["holm_base"], r["bh_base"] = h, b
    return sel


def sobreviven(sel, clave: str, alfa: float):
    return [r for r in sel if r[clave] == r[clave] and r[clave] < alfa]


# --- afirmaciones principales -----------------------------------------------------------------------
AFIRMACIONES = (
    ("H4 detector: E_V10 - campeon (TOMPEI)", "H-5 (exp041)", "TOMPEI", "E_V10", ""),
    ("H4 detector: E_V10 - campeon (CDD-CESM)", "H-6 (exp047)", "CDD", "E_V10", ""),
    ("Total: candidato `c_saml` - campeon (TOMPEI)", "R1 total", "TOMPEI", "", ""),
    ("Total: candidato `c_saml` - campeon (CDD-CESM)", "R1 total", "CDD", "", ""),
    ("Total: candidato `c_saml` - campeon (INbreast)", "INbreast total", "INbreast", "", ""),
    ("(ii) segmentador: `c_saml` - E_V10+seg. campeon (TOMPEI)", "R1 (ii) segmentador", "TOMPEI", "", ""),
    ("(ii) segmentador: `c_saml` - E_V10+seg. campeon (CDD-CESM)", "R1 (ii) segmentador", "CDD", "", ""),
    ("A16: `sam` - `ev4`, 6 semillas (TOMPEI)", "A16", "TOMPEI", "`sam`", "`ev4`"),
    ("A16: `sam` - `ev4`, 6 semillas (CDD-CESM)", "A16", "CDD", "`sam`", "`ev4`"),
    ("A16 con c_saml: `saml` - `ev4`, 6 semillas (TOMPEI)", "A16 (maestro SAM ViT-L)", "TOMPEI", "`saml` (SAM ViT-L)", "`ev4`"),
    ("A16 con c_saml: `saml` - `ev4`, 6 semillas (CDD-CESM)", "A16 (maestro SAM ViT-L)", "CDD", "`saml` (SAM ViT-L)", "`ev4`"),
    ("A16 control: `sam` - `elipse` (TOMPEI)", "A16 (control elipse)", "TOMPEI", "`sam`", "`elipse`"),
    ("A13: `ev4` - `in`, 4 semillas (TOMPEI)", "A13 (4 semillas)", "TOMPEI", "`ev4`", "`in`"),
)


def buscar(filas, ident, base, brazo, control):
    for r in filas:
        if r["id"] == ident and base_corta(r["base"]).startswith(base) and r["brazo"].startswith(brazo) and r["control"].startswith(control) \
                and r["nivel"] == "P" and r["tipo"] != "sistema":
            return r
    return None


# --- salida -----------------------------------------------------------------------------------------
def _fp(p):
    if p != p:
        return "n/d"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}" if p < 0.1 else f"{p:.3f}"


def resumen(filas, alfa: float = 0.05, modo: str = "mixto") -> str:
    out = []
    out.append(f"Filas en el CSV: {len(filas)}; modo de p: {modo}; alfa = {alfa}")
    for fam in ("principal", "elegir", "todas"):
        sel = corregir(filas, fam, modo)
        out.append("")
        out.append(f"== Familia `{fam}`: {len(sel)} comparaciones ==")
        bases = sorted({base_corta(r["base"]) for r in sel})
        for b in bases + ["GLOBAL"]:
            rs = sel if b == "GLOBAL" else [r for r in sel if base_corta(r["base"]) == b]
            n = len(rs)
            if n == 0:
                continue
            nominal = sum(1 for r in rs if r["p"] == r["p"] and r["p"] < alfa)
            eleg = sum(1 for r in rs if usa_para_elegir(r))
            if b == "GLOBAL":
                h = len(sobreviven(rs, "holm_global", alfa))
                bh = len(sobreviven(rs, "bh_global", alfa))
            else:
                h = len(sobreviven(rs, "holm_base", alfa))
                bh = len(sobreviven(rs, "bh_base", alfa))
            hg = len(sobreviven(rs, "holm_global", alfa))
            bg = len(sobreviven(rs, "bh_global", alfa))
            hp = sum(1 for r in sobreviven(rs, "holm_global" if b == "GLOBAL" else "holm_base", alfa) if r["estimacion"] > 0)
            bp = sum(1 for r in sobreviven(rs, "bh_global" if b == "GLOBAL" else "bh_base", alfa) if r["estimacion"] > 0)
            lin = (f"  {b:9s} n={n:3d} (usadas para elegir: {eleg:3d}) | p<{alfa} sin ajustar: {nominal:3d} | Holm: {h:3d} (a favor: {hp:3d}) "
                   f"| BH: {bh:3d} (a favor: {bp:3d})")
            if b != "GLOBAL":
                lin += f" | (con la familia global: Holm {hg:3d}, BH {bg:3d})"
            out.append(lin)
    out.append("")
    out.append("== Uso de las comparaciones de la familia `principal` (adopto / descarto un diseno / ningun uso) ==")
    sel = seleccionar(filas, "principal")
    for b in sorted({base_corta(r["base"]) for r in sel}) + ["GLOBAL"]:
        rs = sel if b == "GLOBAL" else [r for r in sel if base_corta(r["base"]) == b]
        ad = sum(1 for r in rs if r["uso"].startswith("s") and "adopt" in r["uso"])
        de = sum(1 for r in rs if r["uso"].startswith("s") and "descart" in r["uso"])
        out.append(f"  {b:9s} n={len(rs):3d} | adopto: {ad:3d} | descarto: {de:3d} | ninguno: {len(rs) - ad - de:3d}")
    sd = [r["n"] for r in filas if r.get("solo_diario") in ("si", "sí")]
    sp = [r["n"] for r in filas if r.get("solo_diario") == "parcial"]
    out.append(f"  Filas cuya cifra solo esta en un diario: {len(sd)} -> {sd}; en un diario y recalculada en un documento generado: {len(sp)} -> {sp}")
    out.append("")
    out.append("== Afirmaciones principales (familia `principal`, modo " + modo + ") ==")
    sel = corregir(filas, "principal", modo)
    for etiqueta, ident, base, brazo, control in AFIRMACIONES:
        r = buscar(sel, ident, base, brazo, control)
        if r is None:
            out.append(f"  {etiqueta}: (no encontrada)")
            continue
        out.append(f"  {etiqueta}: {r['estimacion']:+.4f} [{r['ic_inf']:+.4f}; {r['ic_sup']:+.4f}] p_ic={_fp(r['p_ic'])} p_exacto={_fp(r['p_exacto'])} "
                   f"| Holm global {_fp(r['holm_global'])}, base {_fp(r['holm_base'])} | BH global {_fp(r['bh_global'])}, base {_fp(r['bh_base'])}")
    return "\n".join(out)


def tabla_md(filas, familia: str = "principal", modo: str = "mixto", alfa: float = 0.05, solo_supervivientes: bool = True, solo_a_favor: bool = False) -> str:
    sel = corregir(filas, familia, modo)
    cab = ("| n | Base | Id | Brazo - control | Estimacion [IC 95 %] | p (IC) | p exacto | Holm global | Holm base | BH global | BH base |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|")
    lin = []
    for r in sel:
        if solo_supervivientes and not (r["holm_base"] < alfa or r["bh_global"] < alfa or r["holm_global"] < alfa or r["bh_base"] < alfa):
            continue
        if solo_a_favor and not r["estimacion"] > 0:
            continue
        lin.append(f"| {r['n']} | {base_corta(r['base'])} | {r['id']} | {r['brazo']} - {r['control']} | {r['estimacion']:+.3f} [{r['ic_inf']:+.3f}; {r['ic_sup']:+.3f}] | "
                   f"{_fp(r['p_ic'])} | {_fp(r['p_exacto']) if r['p_exacto'] == r['p_exacto'] else ''} | {_fp(r['holm_global'])} | {_fp(r['holm_base'])} | {_fp(r['bh_global'])} | {_fp(r['bh_base'])} |")
    return cab + "\n" + "\n".join(lin)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", default=str(CSV_DEFECTO))
    ap.add_argument("--alfa", type=float, default=0.05)
    ap.add_argument("--modo", choices=("mixto", "ic"), default="mixto", help="mixto: p exacto de permutacion donde exista; ic: siempre desde el IC")
    ap.add_argument("--md", action="store_true", help="imprime ademas la tabla Markdown de las comparaciones que pasan alguna correccion")
    ap.add_argument("--a-favor", action="store_true", help="con --md: solo las de estimacion positiva (el brazo mejora al control)")
    a = ap.parse_args(argv)
    filas = leer_csv(a.csv)
    asignar_p(filas, a.modo)
    ancho0 = [r["n"] for r in filas if r["p_ic"] != r["p_ic"]]
    print(resumen(filas, a.alfa, a.modo))
    if ancho0:
        print(f"\nAviso: filas con IC de ancho cero y estimacion distinta de 0 (sin p): {ancho0}")
    if a.md:
        print("\n" + tabla_md(filas, "principal", a.modo, a.alfa, solo_a_favor=a.a_favor))


if __name__ == "__main__":
    main()
