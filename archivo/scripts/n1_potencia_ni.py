"""N1: precision esperada en la prueba de CBIS de la comparacion de no inferioridad "candidato - campeon" (Dice de cascada, regla (b)).

    python scripts/n1_potencia_ni.py [--n-sim 2000] [--n-boot 10000] [--semilla 0]

SOLO VALIDACION. Parte de las diferencias pareadas por masa de CBIS val (`exp057_prueba_unica_saml/val`, candidato - campeon, regla (b),
detecciones de mayor puntuacion; las mismas series que `scripts/r1_contrastes.py`) y simula la prueba:

1. Remuestrea pacientes de validacion (con reemplazo) hasta el numero de pacientes de la prueba de CBIS, recalcula el IC 95 % bootstrap
   por paciente (mismo bootstrap que `r1_contrastes.contraste`: `n_boot` replicas, percentiles 2,5 y 97,5) por masa y por media de paciente,
   y guarda el semiancho (hi - lo) / 2 de cada simulacion.
2. Fija la diferencia real desplazando las diferencias (cada masa en el analisis por masa, cada media de paciente en el analisis por
   paciente) para que la media poblacional de validacion valga el valor supuesto. El bootstrap es equivariante a la traslacion, asi que el
   IC de la simulacion desplazada es el IC sin desplazar mas la constante. Desenlaces: confirmada (extremo inferior > -delta), refutada
   (extremo superior < -delta), no concluyente (el resto).

De la prueba solo se CUENTAN filas del indice (`role == "test"`: imagenes, masas, pacientes con masa); no se lee ninguna prediccion,
imagen, mascara ni metrica de la prueba. No existe ni se crea `estado/PRUEBA_DESBLOQUEADA`.

Escribe `<exp065>/n1.json`, `<exp065>/n1_tablas.md` y la figura `diario/2026-11-19/n1_potencia_ni.png`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

EXP = Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments")
SALIDA = EXP / "exp065_n1_potencia_ni"
INDICE = Path("/home/pdjarrin/Datasets/derived/cbis_detection_1536/index.csv")
FIG = Path("/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/diario/2026-11-19/n1_potencia_ni.png")
REPO = Path(__file__).resolve().parents[1]
N_SIM, B_BOOT, SEMILLA = 2000, 10_000, 0
DELTAS = (0.01, 0.02, 0.03)
DIF_REAL = (0.0, -0.002, -0.008, -0.015)  # supuestos pedidos: 0, val por masa, val por paciente, -0,015
REJILLA = tuple(sorted({round(-0.0025 * i, 4) for i in range(0, 13)} | set(DIF_REAL), reverse=True))  # 0 ... -0,03 para la figura
ANALISIS = ("masa", "paciente")


def _cargar_r1():
    spec = importlib.util.spec_from_file_location("r1_contrastes", REPO / "scripts" / "r1_contrastes.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# --- guardas y recuento --------------------------------------------------------------------------
class ErrorPrueba(RuntimeError):
    """Se intento usar datos de la prueba para algo distinto de contar filas."""


def contar_prueba(indice) -> dict:
    """Cuenta imagenes, masas y pacientes con masa de `role == "test"` en el indice. Lee SOLO las columnas role, study_id y n_masses
    y devuelve enteros: no hay ninguna otra lectura de la prueba."""
    import pandas as pd

    ix = pd.read_csv(indice, keep_default_na=False, usecols=["role", "study_id", "n_masses"])
    out = {}
    for rol in ("val", "test"):
        f = ix[ix.role == rol]
        out[rol] = {"n_imagenes": int(len(f)), "n_masas": int(f.n_masses.astype(int).sum()),
                    "n_pacientes": int(f.study_id.nunique()), "n_pacientes_con_masa": int(f[f.n_masses.astype(int) > 0].study_id.nunique())}
    return out


def exigir_pacientes_val(grupos, indice) -> None:
    """Falla si algun paciente de `grupos` no es de `role == "val"` en el indice (nunca debe entrar un paciente de prueba)."""
    import pandas as pd

    ix = pd.read_csv(indice, keep_default_na=False, usecols=["role", "study_id"])
    rol = ix.drop_duplicates("study_id").set_index("study_id").role
    g = np.unique(np.asarray(grupos).astype(str))
    faltan = [p for p in g if p not in rol.index]
    malos = [p for p in g if p in rol.index and rol[p] != "val"]
    if faltan or malos:
        raise ErrorPrueba(f"Solo pacientes role == 'val'; fuera de val: {malos[:5]} (sin fila en el indice: {faltan[:5]})")


# --- bootstrap y simulacion (solo arrays: no abren archivos) --------------------------------------
def ic_boot(suma: np.ndarray, n: np.ndarray, rng: np.random.Generator, n_boot: int = B_BOOT) -> dict:
    """IC 95 % bootstrap de pacientes, identico a `r1_contrastes.contraste`: razon de sumas (masa) y media de medias (paciente)."""
    k = len(suma)
    idx = rng.integers(0, k, size=(n_boot, k))
    b_masa = suma[idx].sum(1) / n[idx].sum(1)
    b_pac = (suma / n)[idx].mean(1)
    return {a: np.percentile(b, [2.5, 97.5]) for a, b in (("masa", b_masa), ("paciente", b_pac))}


def simular_ic(suma: np.ndarray, n: np.ndarray, k_test: int, n_sim: int, n_boot: int, rng: np.random.Generator) -> dict:
    """`n_sim` pruebas simuladas: remuestrea `k_test` pacientes de (suma, n) y calcula el IC y el punto por masa y por paciente."""
    k = len(suma)
    lo = {a: np.empty(n_sim) for a in ANALISIS}
    hi = {a: np.empty(n_sim) for a in ANALISIS}
    pt = {a: np.empty(n_sim) for a in ANALISIS}
    n_masas = np.empty(n_sim)
    for s in range(n_sim):
        p = rng.integers(0, k, size=k_test)
        ss, nn = suma[p], n[p]
        ic = ic_boot(ss, nn, rng, n_boot)
        pt["masa"][s], pt["paciente"][s] = ss.sum() / nn.sum(), (ss / nn).mean()
        n_masas[s] = nn.sum()
        for a in ANALISIS:
            lo[a][s], hi[a][s] = ic[a]
    return {"lo": lo, "hi": hi, "punto": pt, "n_masas": n_masas}


def media_poblacional(suma: np.ndarray, n: np.ndarray) -> dict:
    return {"masa": float(suma.sum() / n.sum()), "paciente": float((suma / n).mean())}


def desenlaces(lo: np.ndarray, hi: np.ndarray, desplazo: float, delta: float) -> dict:
    """Probabilidades de confirmada (lo > -delta), refutada (hi < -delta) y no concluyente, con el IC desplazado `desplazo`."""
    L, H = lo + desplazo, hi + desplazo
    conf, ref = float((L > -delta).mean()), float((H < -delta).mean())
    return {"confirmada": conf, "refutada": ref, "no_concluyente": 1.0 - conf - ref}


def tabla_prob(sim: dict, poblacion: dict, difs=DIF_REAL, deltas=DELTAS) -> dict:
    return {a: {f"{d:+.4f}": {f"{dl:.2f}": desenlaces(sim["lo"][a], sim["hi"][a], d - poblacion[a], dl) for dl in deltas} for d in difs}
            for a in ANALISIS}


def resumen_semiancho(sim: dict) -> dict:
    out = {}
    for a in ANALISIS:
        w = (sim["hi"][a] - sim["lo"][a]) / 2
        p = np.percentile(w, [10, 50, 90])
        out[a] = {"mediana": float(p[1]), "p10": float(p[0]), "p90": float(p[2]), "media": float(w.mean())}
    return out


# --- salida --------------------------------------------------------------------------------------
def fm(x: float, d: int = 3, signo: bool = False) -> str:
    return (f"{x:+.{d}f}" if signo else f"{x:.{d}f}").replace(".", ",")


def pc(x: float) -> str:
    return f"{100 * x:.1f}".replace(".", ",") + " %"


def figura(sim: dict, poblacion: dict, ruta: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401

    col = {0.01: "#2a78d6", 0.02: "#eb6834", 0.03: "#1baf7a"}
    mk = {0.01: "o", 0.02: "s", 0.03: "^"}
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#52514e", "text.color": "#0b0b0b", "axes.labelcolor": "#0b0b0b"})
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True, facecolor="#fcfcfb")
    x = np.array(REJILLA)
    for ax, a, tit in zip(axs, ANALISIS, ("Por masa (media de todas las masas)", "Por paciente (media de medias)")):
        ax.set_facecolor("#fcfcfb")
        for d in DELTAS:
            y = np.array([desenlaces(sim["lo"][a], sim["hi"][a], v - poblacion[a], d)["confirmada"] for v in REJILLA])
            ax.plot(x, y, color=col[d], lw=2, marker=mk[d], ms=5, label=f"δ = {fm(d, 2)}")
        for v in (-0.002, -0.008):
            ax.axvline(v, color="#52514e", lw=0.8, ls=":")
        ax.axhline(0.5, color="#c3c2b7", lw=0.8)
        ax.set_xlim(0.001, -0.031)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(tit, fontsize=10.5, loc="left")
        ax.set_xlabel("Diferencia real candidato − campeón (Dice)\npunteadas: −0,002 (val, por masa) y −0,008 (val, por paciente)")
        ax.grid(axis="y", color="#e5e4df", lw=0.7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.62))
    axs[0].set_ylabel("Probabilidad de confirmar la no inferioridad")
    for ax in axs:
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.3f}".replace(".", ",").replace("-", "−")))
    fig.suptitle("Potencia simulada de la prueba de CBIS (solo datos de validación; extremo inferior del IC 95 % > −δ)", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=160, facecolor=fig.get_facecolor())


def tablas_md(res: dict) -> str:
    c = res["conteo"]
    L = [f"# N1: tablas (n_sim = {res['n_sim']}, n_boot = {res['n_boot']}, semilla {res['semilla']})", "",
         f"CBIS val: {c['val']['n_masas']} masas, {c['val']['n_pacientes_con_masa']} pacientes con masa. "
         f"CBIS test (solo recuento del indice): {c['test']['n_masas']} masas, {c['test']['n_pacientes_con_masa']} pacientes con masa.", "",
         "## Semiancho del IC 95 % en la prueba (mediana [P10; P90])", "",
         "| Análisis | Val observado | Extrapolación √(n_val/n_test) | Simulado, mediana [P10; P90] |", "|---|---|---|---|"]
    for a in ANALISIS:
        s, e, o = res["semiancho"][a], res["extrapolacion"][a], res["val_observado"][a]
        L.append(f"| {a} | {fm(o['semiancho'])} | {fm(e['por_pacientes'])} | {fm(s['mediana'])} [{fm(s['p10'])}; {fm(s['p90'])}] |")
    L += ["", "## Probabilidad de cada desenlace (confirmada / refutada / no concluyente)", ""]
    for a in ANALISIS:
        L += [f"### Por {a}", "", "| Dif. real | " + " | ".join(f"δ = {fm(float(d), 2)}" for d in res["prob"][a][next(iter(res["prob"][a]))]) + " |",
              "|---|" + "---|" * len(DELTAS)]
        for dif, fila in res["prob"][a].items():
            if float(dif) in DIF_REAL:
                L.append(f"| {fm(float(dif), 3, True)} | " + " | ".join(f"{pc(v['confirmada'])} / {pc(v['refutada'])} / {pc(v['no_concluyente'])}" for v in fila.values()) + " |")
        L.append("")
    return "\n".join(L)


def main(n_sim: int = N_SIM, n_boot: int = B_BOOT, semilla: int = SEMILLA) -> dict:
    R = _cargar_r1()
    d = R.cargar("cbis")
    z = d["z"]
    g = np.asarray(z[("campeon", "propio")]["grupos_cascada"]).astype(str)
    exigir_pacientes_val(g, INDICE)
    dif = R.serie(z, "candidato", "propio") - R.serie(z, "campeon", "propio")  # regla (b), Dice de la deteccion de mayor puntuacion
    pac, suma, n = R.por_paciente(dif, g)
    conteo = contar_prueba(INDICE)
    k_test = conteo["test"]["n_pacientes_con_masa"]
    poblacion = media_poblacional(suma, n)

    # control: el IC observado de val con la semilla de r1 coincide con r1_contrastes
    ref = R.contraste(dif, g, n_boot=n_boot, semilla=0)
    mio = ic_boot(suma, n, np.random.default_rng(0), n_boot)
    val_obs = {"masa": {"dif": poblacion["masa"], "ic95": mio["masa"].tolist(), "semiancho": float((mio["masa"][1] - mio["masa"][0]) / 2),
                        "max_dif_con_r1": float(np.abs(mio["masa"] - np.array(ref["ic95_masa"])).max())},
               "paciente": {"dif": poblacion["paciente"], "ic95": mio["paciente"].tolist(), "semiancho": float((mio["paciente"][1] - mio["paciente"][0]) / 2),
                            "max_dif_con_r1": float(np.abs(mio["paciente"] - np.array(ref["ic95_pac"])).max())}}

    rng = np.random.default_rng(semilla)
    sim = simular_ic(suma, n, k_test, n_sim, n_boot, rng)
    k_val, m_val, m_test = len(pac), int(n.sum()), conteo["test"]["n_masas"]
    extrap = {a: {"por_pacientes": val_obs[a]["semiancho"] * np.sqrt(k_val / k_test), "por_masas": val_obs[a]["semiancho"] * np.sqrt(m_val / m_test)}
              for a in ANALISIS}
    # normal: 1,96 * sd / sqrt(k_test) de las contribuciones por paciente
    media_pac = suma / n
    extrap["paciente"]["normal"] = float(1.96 * media_pac.std(ddof=1) / np.sqrt(k_test))
    res = {"n_sim": n_sim, "n_boot": n_boot, "semilla": semilla, "conteo": conteo, "origen_conteo": str(INDICE), "k_val": k_val, "m_val": m_val,
           "k_test": k_test, "poblacion_val": poblacion, "val_observado": val_obs, "extrapolacion": extrap,
           "semiancho": resumen_semiancho(sim), "n_masas_simuladas": {"mediana": float(np.median(sim["n_masas"])),
                                                                      "p10": float(np.percentile(sim["n_masas"], 10)), "p90": float(np.percentile(sim["n_masas"], 90))},
           "punto_simulado": {a: {"sd": float(sim["punto"][a].std(ddof=1))} for a in ANALISIS},
           "prob": tabla_prob(sim, poblacion),
           "curvas": {a: {f"{dl:.2f}": [desenlaces(sim["lo"][a], sim["hi"][a], v - poblacion[a], dl)["confirmada"] for v in REJILLA] for dl in DELTAS} for a in ANALISIS},
           "rejilla": list(REJILLA), "error_mc_max": float(np.sqrt(0.25 / n_sim))}
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "n1.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    (SALIDA / "n1_tablas.md").write_text(tablas_md(res))
    figura(sim, poblacion, FIG)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sim", type=int, default=N_SIM)
    ap.add_argument("--n-boot", type=int, default=B_BOOT)
    ap.add_argument("--semilla", type=int, default=SEMILLA)
    a = ap.parse_args()
    r = main(a.n_sim, a.n_boot, a.semilla)
    print(json.dumps({k: r[k] for k in ("conteo", "val_observado", "extrapolacion", "semiancho", "n_masas_simuladas")}, indent=1))
    print((SALIDA / "n1_tablas.md").read_text())
