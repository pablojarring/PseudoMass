"""N2: dos calculos menores, solo validacion (nunca `test` ni `test_ext`).

    python scripts/n2_calculos_menores.py

1. Imagenes sin masa de TOMPEI `val_ext` (pacientes sin ninguna masa anotada) y tipo de otro hallazgo anotado (columna `other_findings`
   del indice `tompei_cmmd_1536/index.csv`, que viene de los JSON de TOMPEI-CMMD). Se filtra `role == "val_ext"` al leer el indice.
2. Estabilidad del IC 95 % por bootstrap de pacientes de la diferencia por masa candidato - campeon en Dice de mayor puntuacion
   (`exp057_prueba_unica_saml/val`, mismas series que `r1_contrastes.py`) con 2.000, 5.000 (las replicas del protocolo, `prueba_unica.REPLICAS`;
   las 2.000 son las de la FROC) y 10.000 replicas, 5 semillas cada una. Con semilla 0 y 5.000 replicas se reproduce `tabla.json`.

Escribe `<exp066>/n2.json` y `<exp066>/n2.md`. No modifica nada existente.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_contrastes as R1  # noqa: E402

EXP = R1.EXP
SALIDA = EXP / "exp066_n2_calculos_menores"
INDICE = Path("/home/pdjarrin/Datasets/derived/tompei_cmmd_1536/index.csv")
REPLICAS = (2000, 5000, 10000)
SEMILLAS = (0, 1, 2, 3, 4)
CONTRASTES = {
    "registrada (candidato regla b - campeon regla a)": (("candidato", "propio"), ("campeon", "cbis")),
    "igual regla (a): candidato - campeon": (("candidato", "cbis"), ("campeon", "cbis")),
    "igual regla (b): candidato - campeon": (("candidato", "propio"), ("campeon", "propio")),
}


def ic(dif: np.ndarray, grupos: np.ndarray, n: int, semilla: int) -> list[float]:
    """Misma construccion que `diagnostico_digital.ic_pareado` (media de masas por replica, percentiles 2,5 y 97,5)."""
    from massfeat.autonomo.diagnostico_digital import ic_pareado

    return list(ic_pareado(dif, grupos, n=n, semilla=semilla))


def parte1() -> dict:
    import pandas as pd

    d = pd.read_csv(INDICE)
    v = d[d["role"] == "val_ext"].copy()  # unica filtracion: el resto del indice no se usa
    del d
    con_masa = set(v.loc[v["is_positive"], "study_id"])
    s = v[~v["study_id"].isin(con_masa)]
    of = s["other_findings"].fillna("")
    tokens = of.str.split(",").explode().str.strip()
    tokens = tokens[tokens != ""]
    sin_hallazgo = s[of == ""]
    otros = s[of != ""]
    return {
        "val_ext_imagenes": int(len(v)), "val_ext_pacientes": int(v["study_id"].nunique()),
        "con_masa_imagenes": int(v["is_positive"].sum()), "con_masa_pacientes": int(len(con_masa)),
        "sin_masa_imagenes": int(len(s)), "sin_masa_pacientes": int(s["study_id"].nunique()),
        "sin_masa_con_otro_hallazgo_imagenes": int(len(otros)), "sin_masa_con_otro_hallazgo_pacientes": int(otros["study_id"].nunique()),
        "sin_masa_sin_hallazgo_imagenes": int(len(sin_hallazgo)), "sin_masa_sin_hallazgo_pacientes": int(sin_hallazgo["study_id"].nunique()),
        "otro_hallazgo_combinacion_exacta": {k: int(x) for k, x in of[of != ""].value_counts().items()},
        "otro_hallazgo_por_etiqueta_imagenes": {k: int(x) for k, x in tokens.value_counts().items()},
        "otro_hallazgo_por_etiqueta_pacientes": {k: int(x) for k, x in
                                                  s.assign(t=of.str.split(","))[of != ""].explode("t").assign(t=lambda x: x["t"].str.strip())
                                                  .groupby("t")["study_id"].nunique().items()},
        "clasificacion_hoja_clinica_imagenes": {k: int(x) for k, x in s["classification"].value_counts().items()},
        "imagenes_negativas_val_ext_total": int((~v["is_positive"]).sum()),
        "imagenes_negativas_de_pacientes_con_masa": int((~v["is_positive"] & v["study_id"].isin(con_masa)).sum()),
    }


def parte2() -> dict:
    out: dict = {}
    for base in R1.BASES:
        d = R1.cargar(base)
        z, g = d["z"], np.asarray(d["z"][("campeon", "cbis")]["grupos_cascada"]).astype(str)
        tj = json.loads((R1.ENTRADA / "tabla.json").read_text())["bases"][R1.BASES[base]]["diferencias"]
        out[base] = {"n_masas": int(len(g)), "n_pacientes": int(len(np.unique(g))), "contrastes": {}}
        claves_tabla = {"registrada (candidato regla b - campeon regla a)": "registrada: candidato(propio) - campeon(cbis)",
                        "igual regla (a): candidato - campeon": "igual regla (cbis): candidato - campeon",
                        "igual regla (b): candidato - campeon": "igual regla (propio): candidato - campeon"}
        for nombre, ((sa, ra), (sb, rb)) in CONTRASTES.items():
            dif = R1.serie(z, sa, ra) - R1.serie(z, sb, rb)
            ref = tj[claves_tabla[nombre]]
            c = {"dif": float(dif.mean()), "tabla_exp057": [ref["dif"], *ref["ic95"]], "por_replicas": {}}
            for n in REPLICAS:
                lim = np.array([ic(dif, g, n, s)[1:] for s in SEMILLAS])  # (semillas, 2)
                c["por_replicas"][str(n)] = {
                    "semillas": list(SEMILLAS), "lo": lim[:, 0].tolist(), "hi": lim[:, 1].tolist(),
                    "lo_rango": [float(lim[:, 0].min()), float(lim[:, 0].max())], "hi_rango": [float(lim[:, 1].min()), float(lim[:, 1].max())],
                    "amplitud_rango_semillas": float(max(np.ptp(lim[:, 0]), np.ptp(lim[:, 1]))),
                    "lo_redondeo_3": sorted({round(float(x), 3) for x in lim[:, 0]}), "hi_redondeo_3": sorted({round(float(x), 3) for x in lim[:, 1]}),
                }
            c["semilla0_5000_vs_tabla_max_abs_dif"] = float(np.abs(np.array([c["dif"], *c["por_replicas"]["5000"]["lo"][:1], *c["por_replicas"]["5000"]["hi"][:1]])
                                                                  - np.array(c["tabla_exp057"])).max())
            todo_lo = [x for n in ("2000", "10000") for x in c["por_replicas"][str(n)]["lo"]]
            todo_hi = [x for n in ("2000", "10000") for x in c["por_replicas"][str(n)]["hi"]]
            c["cambia_3er_decimal_2000_vs_10000"] = bool(len({round(x, 3) for x in todo_lo}) > 1 or len({round(x, 3) for x in todo_hi}) > 1)
            c["max_dif_abs_extremos_2000_vs_10000_todas_semillas"] = float(max(np.ptp(todo_lo), np.ptp(todo_hi)))
            out[base]["contrastes"][nombre] = c
    return out


def md(r: dict) -> str:
    p1, p2 = r["parte1"], r["parte2"]
    L = ["# N2: calculos menores (solo validacion)", "",
         f"## 1. Imagenes sin masa de TOMPEI val_ext", "",
         f"- val_ext: {p1['val_ext_imagenes']} imagenes, {p1['val_ext_pacientes']} pacientes; con masa {p1['con_masa_imagenes']} imagenes ({p1['con_masa_pacientes']} pacientes).",
         f"- Pacientes sin ninguna masa: {p1['sin_masa_imagenes']} imagenes, {p1['sin_masa_pacientes']} pacientes.",
         f"- De esas, con otro hallazgo anotado: {p1['sin_masa_con_otro_hallazgo_imagenes']} imagenes ({p1['sin_masa_con_otro_hallazgo_pacientes']} pacientes); "
         f"sin hallazgo (mama Normal de la hoja): {p1['sin_masa_sin_hallazgo_imagenes']}.",
         f"- Por etiqueta (una imagen puede llevar dos): {p1['otro_hallazgo_por_etiqueta_imagenes']}.",
         f"- Combinacion exacta: {p1['otro_hallazgo_combinacion_exacta']}.",
         f"- Clasificacion de la hoja clinica en esas {p1['sin_masa_imagenes']} imagenes: {p1['clasificacion_hoja_clinica_imagenes']}.", "",
         "## 2. Estabilidad del IC 95 % (media de la diferencia por masa, bootstrap de pacientes)", "",
         "Rango (min-max) de cada extremo entre las 5 semillas.", "",
         "| Base | Contraste | Replicas | Dif | IC inf | IC sup | amplitud entre semillas |", "|---|---|---|---|---|---|---|"]
    for b, x in p2.items():
        for nombre, c in x["contrastes"].items():
            for n, q in c["por_replicas"].items():
                L.append(f"| {R1.ETIQUETA[b]} | {nombre} | {n} | {c['dif']:.4f} | {q['lo_rango'][0]:.4f} a {q['lo_rango'][1]:.4f} | "
                         f"{q['hi_rango'][0]:.4f} a {q['hi_rango'][1]:.4f} | {q['amplitud_rango_semillas']:.4f} |")
    L += ["", "Cambia la tercera cifra decimal (2.000 frente a 10.000, todas las semillas):", ""]
    for b, x in p2.items():
        for nombre, c in x["contrastes"].items():
            L.append(f"- {R1.ETIQUETA[b]}, {nombre}: {'si' if c['cambia_3er_decimal_2000_vs_10000'] else 'no'} "
                     f"(max |dif| de extremos {c['max_dif_abs_extremos_2000_vs_10000_todas_semillas']:.4f}; "
                     f"semilla 0 y 5.000 vs tabla.json: {c['semilla0_5000_vs_tabla_max_abs_dif']:.1e})")
    return "\n".join(L) + "\n"


def main() -> None:
    SALIDA.mkdir(parents=True, exist_ok=False)  # nunca sobrescribe un expNNN
    r = {"parte1": parte1(), "parte2": parte2()}
    (SALIDA / "n2.json").write_text(json.dumps(r, indent=1))
    (SALIDA / "n2.md").write_text(md(r))
    print(md(r))


if __name__ == "__main__":
    main()
