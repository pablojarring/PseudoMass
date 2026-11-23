"""R1 (analisis 1 y 2 de `docs/revision_capitulo.md` §5): contrastes pareados por paciente, composicion y estabilidad del umbral.

    python scripts/r1_contrastes.py [--lectura <archivo.md>]

SOLO VALIDACION (CBIS val, TOMPEI val_ext, CDD-CESM val_ext), a partir de `exp057_prueba_unica_saml/val/*/dice_por_masa_*.npz`
y `evaluar_seg.json`. Es un analisis de robustez: no elige nada ni cambia el candidato. No toca la prueba.

Sistemas (igual que `prueba_unica.tabla_base`): campeon = detecciones del campeon + su segmentador; intermedio = E_V10 + segmentador del
campeon; candidato = E_V10 + `c_saml`. Regla (a) = umbral de 1 FP/img de CBIS val trasladado (corrida `*_cbis`); regla (b) = el de cada base
(corrida `*_propio`). Las series van en el orden de las masas anotadas, asi que las diferencias son pareadas masa a masa.

Escribe `<exp060>/r1.json`, `<exp060>/r1_tablas.md`, `docs/r1_contrastes.md` y la figura `diario/2026-11-17/r1_contrastes.png`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EXP = Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments")
ENTRADA = EXP / "exp057_prueba_unica_saml" / "val"
SALIDA = EXP / "exp060_r1_contrastes"
REPO = Path(__file__).resolve().parents[1]
FIG = Path("/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/diario/2026-11-17")
BASES = {"cbis": "cbis_val", "tompei": "tompei_val_ext", "cesm": "cesm_val_ext"}
ETIQUETA = {"cbis": "CBIS val", "tompei": "TOMPEI val_ext", "cesm": "CDD-CESM val_ext"}
B_BOOT = 10_000
N_PERM = 1_000_000  # permutaciones de cambio de signo cuando no se enumeran todas
SEMILLA = 0
EXACTO_HASTA = 22  # pacientes con diferencia no nula hasta los cuales se enumeran los 2^k cambios de signo
TOL = 1e-12


# --- estadistica ---------------------------------------------------------------------------------
def por_paciente(valor: np.ndarray, grupos: np.ndarray):
    """(pacientes, suma por paciente, nº de masas por paciente)."""
    pac, inv = np.unique(np.asarray(grupos).astype(str), return_inverse=True)
    return pac, np.bincount(inv, np.asarray(valor, np.float64), len(pac)), np.bincount(inv, minlength=len(pac)).astype(np.float64)


def perm_signos(v: np.ndarray, n_perm: int = N_PERM, semilla: int = SEMILLA, exacto_hasta: int = EXACTO_HASTA,
                trozo: int = 20_000) -> dict:
    """Prueba de permutacion con cambio de signo por paciente, bilateral, del estadistico T = sum_i v_i.

    `v[i]` = contribucion del paciente i (suma de diferencias de sus masas, o su media). Bajo H0 (la diferencia es simetrica en cero
    dentro de cada paciente) cada v_i cambia de signo con probabilidad 1/2. Los pacientes con v_i = 0 no cambian T y se ignoran.
    Con k <= `exacto_hasta` pacientes no nulos se enumeran los 2^k cambios (p exacto = #{|T*| >= |T|} / 2^k); si no, Monte Carlo
    con `n_perm` cambios y p = (1 + #{|T*| >= |T|}) / (1 + n_perm) (nunca 0)."""
    v = np.asarray(v, np.float64)
    v = v[np.abs(v) > TOL]
    k = len(v)
    if k == 0:
        return {"p": 1.0, "exacta": True, "k": 0, "n_perm": 0}
    obs = abs(v.sum())
    eps = 1e-9 * max(1.0, np.abs(v).sum())
    if k <= exacto_hasta:
        total, cuenta = 1 << k, 0
        bits = np.arange(k)
        for ini in range(0, total, trozo):
            idx = np.arange(ini, min(ini + trozo, total))
            s = 1.0 - 2.0 * ((idx[:, None] >> bits) & 1)
            cuenta += int((np.abs(s @ v) >= obs - eps).sum())
        return {"p": cuenta / total, "exacta": True, "k": k, "n_perm": total}
    rng, cuenta = np.random.default_rng(semilla), 0
    hecho = 0
    while hecho < n_perm:
        m = min(trozo, n_perm - hecho)
        s = rng.integers(0, 2, size=(m, k)).astype(np.float64) * 2.0 - 1.0
        cuenta += int((np.abs(s @ v) >= obs - eps).sum())
        hecho += m
    return {"p": (1 + cuenta) / (1 + n_perm), "exacta": False, "k": k, "n_perm": n_perm}


def holm(p: list[float]) -> list[float]:
    """p ajustados de Holm-Bonferroni (control de la tasa de error por familia), en el orden de entrada."""
    p = np.asarray(p, np.float64)
    m = len(p)
    o = np.argsort(p, kind="stable")
    aj = np.empty(m)
    previo = 0.0
    for r, i in enumerate(o):
        previo = max(previo, min(1.0, (m - r) * p[i]))
        aj[i] = previo
    return aj.tolist()


def contraste(dif: np.ndarray, grupos: np.ndarray, n_boot: int = B_BOOT, semilla: int = SEMILLA) -> dict:
    """Diferencia pareada (primer sistema - segundo) por masa y por paciente, IC bootstrap de pacientes, t, permutacion y victorias."""
    from scipy import stats

    dif = np.asarray(dif, np.float64)
    pac, suma, n = por_paciente(dif, grupos)
    k = len(pac)
    media_pac = suma / n
    rng = np.random.default_rng(semilla)
    idx = rng.integers(0, k, size=(n_boot, k))
    b_masa = suma[idx].sum(1) / n[idx].sum(1)
    b_pac = media_pac[idx].mean(1)
    cola = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
    sd = media_pac.std(ddof=1) if k > 1 else float("nan")
    t = stats.t.ppf(0.975, k - 1) * sd / np.sqrt(k) if k > 1 else float("nan")
    return {
        "n_masas": int(len(dif)), "n_pacientes": int(k),
        "dif_masa": float(dif.mean()), "ic95_masa": cola(b_masa),
        "dif_pac": float(media_pac.mean()), "ic95_pac": cola(b_pac),
        "ic95_t_pac": [float(media_pac.mean() - t), float(media_pac.mean() + t)],
        "p_perm_masa": perm_signos(suma, semilla=semilla), "p_perm_pac": perm_signos(media_pac, semilla=semilla),
        "gana_primero": int((media_pac > TOL).sum()), "gana_segundo": int((media_pac < -TOL).sum()),
        "empates": int((np.abs(media_pac) <= TOL).sum()),
        "dif_pac_por_paciente": {str(a): float(b) for a, b in zip(pac, media_pac)},
    }


# --- datos ---------------------------------------------------------------------------------------
def cargar(base: str) -> dict:
    """npz y json de las cuatro corridas (detecciones x regla) de una base."""
    nombre = BASES[base]
    z = {(d, r): dict(np.load(ENTRADA / f"{d}_{r}" / f"dice_por_masa_{nombre}.npz")) for d in ("campeon", "ev10") for r in ("cbis", "propio")}
    j = {(d, r): json.loads((ENTRADA / f"{d}_{r}" / "evaluar_seg.json").read_text()) for d in ("campeon", "ev10") for r in ("cbis", "propio")}
    return {"nombre": nombre, "z": z, "j": j}


def serie(z, sis: str, regla: str) -> np.ndarray:
    det, seg = {"campeon": ("campeon", "campeon"), "intermedio": ("ev10", "campeon"), "candidato": ("ev10", "c_saml")}[sis]
    return np.asarray(z[(det, regla)][f"cascada_top__{seg}"], np.float64)


def contrastes_base(d: dict) -> dict:
    z, g = d["z"], np.asarray(d["z"][("campeon", "cbis")]["grupos_cascada"]).astype(str)
    out: dict = {}
    for regla in ("cbis", "propio"):
        etq = "a" if regla == "cbis" else "b"
        out[f"total_{etq}"] = {"def": f"candidato - campeon, regla ({etq})", "dice_a": float(serie(z, "candidato", regla).mean()),
                               "dice_b": float(serie(z, "campeon", regla).mean()),
                               **contraste(serie(z, "candidato", regla) - serie(z, "campeon", regla), g)}
        out[f"detector_{etq}"] = {"def": f"(i) detector: intermedio - campeon, regla ({etq})", "dice_a": float(serie(z, "intermedio", regla).mean()),
                                  "dice_b": float(serie(z, "campeon", regla).mean()),
                                  **contraste(serie(z, "intermedio", regla) - serie(z, "campeon", regla), g)}
        out[f"segmentador_{etq}"] = {"def": f"(ii) segmentador: candidato - intermedio, regla ({etq})", "dice_a": float(serie(z, "candidato", regla).mean()),
                                     "dice_b": float(serie(z, "intermedio", regla).mean()),
                                     **contraste(serie(z, "candidato", regla) - serie(z, "intermedio", regla), g)}
    out["registrada"] = {"def": "registrada: candidato(b) - campeon(a)", "dice_a": float(serie(z, "candidato", "propio").mean()),
                         "dice_b": float(serie(z, "campeon", "cbis").mean()),
                         **contraste(serie(z, "candidato", "propio") - serie(z, "campeon", "cbis"), g)}
    return out


def reproduce_tabla(base: str, c: dict) -> list[dict]:
    """Compara con `exp057_prueba_unica_saml/val/tabla.json` las diferencias por masa (punto y IC con 5000 replicas, como `prueba_unica.ic`)."""
    from massfeat.autonomo.diagnostico_digital import ic_pareado

    tj = json.loads((ENTRADA / "tabla.json").read_text())["bases"][BASES[base]]["diferencias"]
    d = cargar(base)
    z, g = d["z"], np.asarray(d["z"][("campeon", "cbis")]["grupos_cascada"]).astype(str)
    pares = {
        "registrada: candidato(propio) - campeon(cbis)": serie(z, "candidato", "propio") - serie(z, "campeon", "cbis"),
        "igual regla (cbis): candidato - campeon": serie(z, "candidato", "cbis") - serie(z, "campeon", "cbis"),
        "(i) detector (cbis): intermedio - campeon": serie(z, "intermedio", "cbis") - serie(z, "campeon", "cbis"),
        "(ii) segmentador (cbis): candidato - intermedio": serie(z, "candidato", "cbis") - serie(z, "intermedio", "cbis"),
        "igual regla (propio): candidato - campeon": serie(z, "candidato", "propio") - serie(z, "campeon", "propio"),
        "(i) detector (propio): intermedio - campeon": serie(z, "intermedio", "propio") - serie(z, "campeon", "propio"),
        "(ii) segmentador (propio): candidato - intermedio": serie(z, "candidato", "propio") - serie(z, "intermedio", "propio"),
        "(i) detector (registrada): intermedio(propio) - campeon(cbis)": serie(z, "intermedio", "propio") - serie(z, "campeon", "cbis"),
    }
    filas = []
    for k, v in pares.items():
        m, lo, hi = ic_pareado(v, g, n=5000)  # mismas replicas y semilla que `prueba_unica.ic`
        ref = tj[k]
        filas.append({"clave": k, "mio": [m, lo, hi], "tabla": [ref["dif"], *ref["ic95"]],
                      "max_abs_dif": float(np.abs(np.array([m, lo, hi]) - np.array([ref["dif"], *ref["ic95"]])).max())})
    return filas


# --- composicion y umbral ------------------------------------------------------------------------
def umbral_a_fp(fp: np.ndarray, n_img: int, fp_img: float = 1.0) -> float:
    """Misma regla que `cascada_val.umbral_a_fp`: puntuacion del FP numero floor(fp_img * N) en orden descendente (0,0 si hay menos)."""
    s = np.sort(fp)[::-1]
    k = int(np.floor(fp_img * n_img))
    return float(s[k]) if k < len(s) else 0.0


def composicion(d: dict, det: str) -> dict:
    """Cifras por tipo de imagen con las corridas `det` (campeon o ev10). Una imagen es "de paciente con masa" si su paciente tiene
    alguna masa anotada en la base (el npz no guarda a que imagen pertenece cada masa)."""
    out = {}
    for regla in ("cbis", "propio"):
        z = d["z"][(det, regla)]
        nombre = d["nombre"]
        u = float(d["j"][(det, regla)][f"umbral_{nombre}"])
        g_img, g_masa = np.asarray(z["grupos_imagen"]).astype(str), np.asarray(z["grupos_cascada"]).astype(str)
        con = np.isin(g_img, np.unique(g_masa))
        fp, fp_img, gt = np.asarray(z["froc_fp_center"], float), np.asarray(z["froc_fp_img_center"], int), np.asarray(z["froc_gt_best_center"], float)
        u_re = umbral_a_fp(fp, len(g_img)) if regla == "propio" or nombre == "cbis_val" else None
        acepta = fp >= u
        n_fp = np.bincount(fp_img[acepta], minlength=len(g_img))
        pac_img = g_img
        res = {"umbral": u, "umbral_recalculado": u_re, "n_imagenes": int(len(g_img)), "n_imagenes_con": int(con.sum()),
               "n_imagenes_sin": int((~con).sum()),
               "fp_img_total": float(n_fp.sum() / len(g_img)),
               "fp_img_con": float(n_fp[con].sum() / con.sum()) if con.any() else float("nan"),
               "fp_img_sin": float(n_fp[~con].sum() / (~con).sum()) if (~con).any() else float("nan"),
               "frac_imagenes_sin_con_fp": float((n_fp[~con] > 0).mean()) if (~con).any() else float("nan"),
               "frac_imagenes_con_con_fp": float((n_fp[con] > 0).mean()) if con.any() else float("nan"),
               "sens_total": float((gt >= u).mean()),
               "sens_hallada_npz": float(np.asarray(z["hallada"], bool).mean())}
        # IC 95 % bootstrap de pacientes de FP/img por tipo de imagen
        pac, inv = np.unique(pac_img, return_inverse=True)
        k = len(pac)
        n_i, n_f = np.bincount(inv, minlength=k).astype(float), np.bincount(inv, n_fp.astype(float), k)
        pc = np.isin(pac, np.unique(g_masa))
        rng = np.random.default_rng(SEMILLA)
        idx = rng.integers(0, k, size=(5000, k))
        for et, m in (("total", np.ones(k, bool)), ("con", pc), ("sin", ~pc)):
            if m.any():
                den, num = (n_i * m)[idx].sum(1), (n_f * m)[idx].sum(1)
                ok = den > 0
                res[f"fp_img_{et}_ic95"] = [float(np.percentile(num[ok] / den[ok], 2.5)), float(np.percentile(num[ok] / den[ok], 97.5))]
        out[regla] = res
    return out


def estabilidad(d: dict, det: str, n_part: int = 50, semilla: int = 12345) -> dict:
    """Umbral (b) por mitades de pacientes: se fija a 1 FP/img en la mitad A y se mide FP/img y sensibilidad en la mitad B."""
    z = d["z"][(det, "propio")]
    g_img, g_masa = np.asarray(z["grupos_imagen"]).astype(str), np.asarray(z["grupos_cascada"]).astype(str)
    fp, fp_img, gt = np.asarray(z["froc_fp_center"], float), np.asarray(z["froc_fp_img_center"], int), np.asarray(z["froc_gt_best_center"], float)
    pac = np.unique(g_img)
    rng = np.random.default_rng(semilla)
    fp_b, sens_b, u_a = [], [], []
    for _ in range(n_part):
        p = rng.permutation(pac)
        en_a = np.isin(g_img, p[: len(p) // 2])
        masa_a = np.isin(g_masa, p[: len(p) // 2])
        u = umbral_a_fp(fp[en_a[fp_img]], int(en_a.sum()))
        b_img = ~en_a
        fb = fp[b_img[fp_img]] >= u
        fp_b.append(float(fb.sum() / b_img.sum()))
        sens_b.append(float((gt[~masa_a] >= u).mean()) if (~masa_a).any() else float("nan"))
        u_a.append(u)
    q = lambda v: {"media": float(np.nanmean(v)), "p2_5": float(np.nanpercentile(v, 2.5)), "p97_5": float(np.nanpercentile(v, 97.5)),
                   "min": float(np.nanmin(v)), "max": float(np.nanmax(v))}  # noqa: E731
    u_tot = float(d["j"][(det, "propio")][f"umbral_{d['nombre']}"])
    return {"n_particiones": n_part, "semilla": semilla, "fp_img_mitad_B": q(fp_b), "sens_mitad_B": q(sens_b), "umbral_mitad_A": q(u_a),
            "umbral_base_completa": u_tot, "sens_base_completa": float((gt >= u_tot).mean())}


def composicion_base(d: dict) -> dict:
    z = d["z"][("campeon", "propio")]
    g_img, g_masa = np.asarray(z["grupos_imagen"]).astype(str), np.asarray(z["grupos_cascada"]).astype(str)
    con = np.unique(g_masa)
    return {"n_imagenes": int(len(g_img)), "n_pacientes": int(len(np.unique(g_img))), "n_pacientes_con_masa": int(len(con)),
            "n_pacientes_sin_masa": int(len(np.setdiff1d(np.unique(g_img), con))), "n_masas": int(len(g_masa)),
            "pacientes_con_masa_fuera_de_imagenes": int(len(np.setdiff1d(con, np.unique(g_img))))}


# --- salida --------------------------------------------------------------------------------------
c3 = lambda x: f"{x:.3f}".replace(".", ",")  # noqa: E731
s3 = lambda x: f"{x:+.3f}".replace(".", ",")  # noqa: E731
ci = lambda v: f"[{s3(v[0])}; {s3(v[1])}]"  # noqa: E731


def fp_(p: dict) -> str:
    v = p["p"]
    if p["exacta"]:
        return f"{v:.2g} (exacta)".replace(".", ",")
    if v <= 1.5 / (1 + p["n_perm"]):
        return "≤ 1e-6"  # ninguna permutacion alcanzo el estadistico observado: p = 1/(1 + N)
    return f"{v:.2g}".replace(".", ",")


def fh(x: float) -> str:
    return "≤ 1e-5" if x < 1e-5 else f"{x:.2g}".replace(".", ",")


def tablas(res: dict) -> list[str]:
    L = ["## 1. Diferencias pareadas (Dice de la detección de mayor puntuación; masa no hallada = 0)", "",
         f"Remuestreo de pacientes: {B_BOOT} réplicas (semilla {SEMILLA}). Permutación con cambio de signo por paciente, bilateral: "
         f"exacta si hay ≤ {EXACTO_HASTA} pacientes con diferencia no nula, si no 10⁶ cambios de signo (p = (1 + cuenta)/(1 + N)). "
         "'Dif. masa' = media de las diferencias de todas las masas; 'Dif. paciente' = media de las medias por paciente. "
         "Gana A / B = pacientes en cuya media pareada es mayor el primer / segundo sistema.", ""]
    L += ["| Base | Contraste (A − B) | Regla | Dice A | Dice B | Dif. masa [IC 95 %] | Dif. paciente [IC 95 %] | p perm. (masa) | p perm. (paciente) | Gana A / B / empate |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for b in BASES:
        for clave, nom in (("total", "candidato − campeón"), ("detector", "(i) intermedio − campeón"), ("segmentador", "(ii) candidato − intermedio")):
            for r in ("a", "b"):
                if b == "cbis" and r == "a":
                    continue  # CBIS: las dos reglas coinciden (el umbral es el de CBIS)
                c = res["contrastes"][b][f"{clave}_{r}"]
                regla = "(a) = (b)" if b == "cbis" else f"({r})"
                L.append(f"| {ETIQUETA[b]} | {nom} | {regla} | {c3(c['dice_a'])} | {c3(c['dice_b'])} | {s3(c['dif_masa'])} {ci(c['ic95_masa'])} | "
                         f"{s3(c['dif_pac'])} {ci(c['ic95_pac'])} | {fp_(c['p_perm_masa'])} | {fp_(c['p_perm_pac'])} | "
                         f"{c['gana_primero']} / {c['gana_segundo']} / {c['empates']} |")
        c = res["contrastes"][b]["registrada"]
        L.append(f"| {ETIQUETA[b]} | registrada: candidato(b) − campeón(a) | mixta | {c3(c['dice_a'])} | {c3(c['dice_b'])} | {s3(c['dif_masa'])} {ci(c['ic95_masa'])} | "
                 f"{s3(c['dif_pac'])} {ci(c['ic95_pac'])} | {fp_(c['p_perm_masa'])} | {fp_(c['p_perm_pac'])} | {c['gana_primero']} / {c['gana_segundo']} / {c['empates']} |")
    L += ["", "### IC t por paciente (media de medias por paciente; n = pacientes con masa)", "",
          "| Base | Contraste, regla (b) | n pac. | Dif. paciente | IC 95 % t | IC 95 % bootstrap |", "|---|---|---|---|---|---|"]
    for b in BASES:
        for clave, nom in (("total", "candidato − campeón"), ("detector", "(i) detector"), ("segmentador", "(ii) segmentador")):
            c = res["contrastes"][b][f"{clave}_b"]
            L.append(f"| {ETIQUETA[b]} | {nom} | {c['n_pacientes']} | {s3(c['dif_pac'])} | {ci(c['ic95_t_pac'])} | {ci(c['ic95_pac'])} |")
    h = res["holm"]
    L += ["", "### Familia registrada de 9 contrastes con Holm (3 bases × {total, (i), (ii)}, regla (b))", "",
          "p de la permutación con cambio de signo por paciente. Holm sobre los 9 p de cada estadístico (masa y paciente).", "",
          "| Base | Contraste | Dif. masa | p perm. (masa) | p Holm (masa) | p perm. (paciente) | p Holm (paciente) |", "|---|---|---|---|---|---|---|"]
    for f in h["filas"]:
        L.append(f"| {ETIQUETA[f['base']]} | {f['contraste']} | {s3(f['dif_masa'])} | {fp_(f['p_masa'])} | {fh(f['holm_masa'])} | {fp_(f['p_pac'])} | {fh(f['holm_pac'])} |")
    L += ["", f"Los p con cota (`≤ 1e-6`) son el mínimo alcanzable con 10⁶ permutaciones (ninguna alcanzó el estadístico observado); Holm se aplica a ese valor, así que el ajustado es una cota superior.", ""]
    L += ["## 2. Reproducción de `tabla.json` (diferencias por masa, 5000 réplicas, misma función `ic_pareado`)", "",
          "| Base | Diferencia | Mío | `tabla.json` | máx. diferencia absoluta |", "|---|---|---|---|---|"]
    for b in BASES:
        for f in res["reproduccion"][b]:
            L.append(f"| {ETIQUETA[b]} | {f['clave']} | {s3(f['mio'][0])} [{s3(f['mio'][1])}; {s3(f['mio'][2])}] | "
                     f"{s3(f['tabla'][0])} [{s3(f['tabla'][1])}; {s3(f['tabla'][2])}] | {f['max_abs_dif']:.1e} |".replace(".", ","))
    L += ["", "## 3. Composición de cada base y FP/img por tipo de imagen", "",
          "Imagen \"con masa\" = imagen de un paciente con alguna masa anotada en la base; \"sin masa\" = imagen de un paciente sin ninguna "
          "(el npz no guarda la imagen de cada masa, así que las imágenes contralaterales de un paciente con masa cuentan como \"con masa\"). "
          "La sensibilidad solo existe donde hay masas. "
          "\"Sens. (centro)\" = fracción de masas con una detección ≥ umbral cuyo centro cae en la caja (criterio de la FROC); \"`hallada`\" es la columna "
          "\"Sens. al umbral\" de `tabla.json` (criterio de la cascada), que en CDD-CESM es menor (37 de 42 frente a 40 de 42).", "",
          "| Base | Imágenes | Pacientes | Con masa | Sin masa | Masas |", "|---|---|---|---|---|---|"]
    for b in BASES:
        c = res["composicion"][b]
        L.append(f"| {ETIQUETA[b]} | {c['n_imagenes']} | {c['n_pacientes']} | {c['n_pacientes_con_masa']} | {c['n_pacientes_sin_masa']} | {c['n_masas']} |")
    L += ["", "FP/img = falsas alarmas por centro con puntuación ≥ umbral, entre las imágenes del tipo (IC 95 % por bootstrap de pacientes, 5000 réplicas).", "",
          "| Base | Regla | Sistema | Umbral | FP/img total | FP/img con masa [IC] | FP/img sin masa [IC] | % imág. sin masa con ≥ 1 FP | Sens. (centro) | Sens. (`hallada` de la cascada) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for b in BASES:
        for r, rn in (("propio", "(b)"), ("cbis", "(a)")):
            if b == "cbis" and r == "cbis":
                continue
            for sis, det in (("candidato", "ev10"), ("campeón", "campeon")):
                x = res["composicion_por_tipo"][b][det][r]
                sin = (f"{x['fp_img_sin']:.2f} [{x['fp_img_sin_ic95'][0]:.2f}; {x['fp_img_sin_ic95'][1]:.2f}]".replace(".", ",")
                       if x["n_imagenes_sin"] else "—")
                fsin = f"{100 * x['frac_imagenes_sin_con_fp']:.0f} %" if x["n_imagenes_sin"] else "—"
                L.append(f"| {ETIQUETA[b]} | {rn if b != 'cbis' else '(a) = (b)'} | {sis} | {x['umbral']:.4f} | {x['fp_img_total']:.2f} | "
                         f"{x['fp_img_con']:.2f} [{x['fp_img_con_ic95'][0]:.2f}; {x['fp_img_con_ic95'][1]:.2f}] | {sin} | {fsin} | {c3(x['sens_total'])} | {c3(x['sens_hallada_npz'])} |".replace(".", ","))
    L += ["", "## 4. Estabilidad del umbral (b) por mitades de pacientes", "",
          f"{res['estabilidad']['cbis']['campeon']['n_particiones']} particiones aleatorias de los pacientes de cada base en dos mitades (semilla "
          f"{res['estabilidad']['cbis']['campeon']['semilla']}); el umbral a 1 FP/img se fija en la mitad A y se mide en la mitad B. Media y percentiles 2,5–97,5 sobre las particiones.", "",
          "| Base | Sistema | Umbral base completa | Umbral mitad A (media; p2,5–p97,5) | FP/img en B (media; p2,5–p97,5) | Sens. en B (media; p2,5–p97,5) | Sens. base completa |",
          "|---|---|---|---|---|---|---|"]
    for b in BASES:
        for sis, det in (("candidato", "ev10"), ("campeón", "campeon")):
            e = res["estabilidad"][b][det]
            f, s, u = e["fp_img_mitad_B"], e["sens_mitad_B"], e["umbral_mitad_A"]
            L.append(f"| {ETIQUETA[b]} | {sis} | {e['umbral_base_completa']:.4f} | {u['media']:.4f}; {u['p2_5']:.4f}–{u['p97_5']:.4f} | "
                     f"{f['media']:.2f}; {f['p2_5']:.2f}–{f['p97_5']:.2f} | {s['media']:.3f}; {s['p2_5']:.3f}–{s['p97_5']:.3f} | {e['sens_base_completa']:.3f} |".replace(".", ","))
    return L


def figura(res: dict, ruta: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1.25, 1]})
    a = ax[0]
    col = {"cbis": "#0072B2", "tompei": "#D55E00", "cesm": "#009E73"}
    filas = res["holm"]["filas"]
    for i, f in enumerate(filas):
        y = len(filas) - 1 - i - (i // 3) * 0.5
        c = res["contrastes"][f["base"]][{"total": "total_b", "(i) detector": "detector_b", "(ii) segmentador": "segmentador_b"}[f["contraste"]]]
        a.errorbar(c["dif_masa"], y, xerr=[[c["dif_masa"] - c["ic95_masa"][0]], [c["ic95_masa"][1] - c["dif_masa"]]], fmt="o", color=col[f["base"]], capsize=3)
        a.text(0.155, y, f"p Holm {fh(f['holm_masa'])}", va="center", fontsize=8.5)
        a.text(-0.045, y, f"{ETIQUETA[f['base']]}: {f['contraste']}", va="center", ha="right", fontsize=8.5)
    a.axvline(0, color="#555", lw=0.8)
    a.set_xlim(-0.04, 0.21)
    a.set_yticks([])
    a.set_xlabel("Diferencia de Dice por masa (IC 95 % bootstrap de pacientes), regla (b)")
    a.set_title("Nueve contrastes registrados (candidato frente a campeón)", fontsize=10)
    a.spines[["top", "right", "left"]].set_visible(False)
    b = ax[1]
    for k, base in enumerate(("tompei", "cesm")):
        v = np.array(sorted(res["contrastes"][base]["total_b"]["dif_pac_por_paciente"].values()))
        x = np.linspace(k - 0.28, k + 0.28, len(v)) if len(v) < 60 else k + (np.random.default_rng(0).random(len(v)) - 0.5) * 0.5
        b.scatter(x, v, s=14, color=col[base], alpha=0.6, edgecolor="none")
        b.plot([k - 0.35, k + 0.35], [v.mean()] * 2, color="black", lw=2)
        b.text(k, -1.0, f"gana el candidato en {res['contrastes'][base]['total_b']['gana_primero']} de "
               f"{res['contrastes'][base]['total_b']['n_pacientes']} pacientes", ha="center", fontsize=8.5)
    b.set_ylim(-1.05, 1.05)
    b.axhline(0, color="#555", lw=0.8)
    b.set_xticks([0, 1], [ETIQUETA["tompei"], ETIQUETA["cesm"]])
    b.set_ylabel("Candidato − campeón, Dice medio por paciente (regla (b))")
    b.set_title("Diferencia total por paciente (barra = media de medias)", fontsize=10)
    b.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lectura", type=Path, default=None, help="Markdown con la lectura honesta, que se pega al final de docs/r1_contrastes.md")
    a = ap.parse_args(argv)
    SALIDA.mkdir(parents=True, exist_ok=True)
    res: dict = {"semilla": SEMILLA, "n_boot": B_BOOT, "n_perm": N_PERM, "entrada": str(ENTRADA), "contrastes": {}, "reproduccion": {}, "composicion": {},
                 "composicion_por_tipo": {}, "estabilidad": {}}
    for b in BASES:
        d = cargar(b)
        res["contrastes"][b] = contrastes_base(d)
        res["reproduccion"][b] = reproduce_tabla(b, res["contrastes"][b])
        res["composicion"][b] = composicion_base(d)
        res["composicion_por_tipo"][b] = {det: composicion(d, det) for det in ("ev10", "campeon")}
        res["estabilidad"][b] = {det: estabilidad(d, det) for det in ("ev10", "campeon")}
    filas = []
    for b in BASES:
        for clave, nom in (("total", "total"), ("detector", "(i) detector"), ("segmentador", "(ii) segmentador")):
            c = res["contrastes"][b][f"{clave}_b"]
            filas.append({"base": b, "contraste": nom, "dif_masa": c["dif_masa"], "p_masa": c["p_perm_masa"], "p_pac": c["p_perm_pac"]})
    hm, hp = holm([f["p_masa"]["p"] for f in filas]), holm([f["p_pac"]["p"] for f in filas])
    for f, x, y in zip(filas, hm, hp):
        f["holm_masa"], f["holm_pac"] = x, y
    res["holm"] = {"familia": "3 bases x {total, (i) detector, (ii) segmentador}, regla (b); p de permutacion con cambio de signo por paciente", "filas": filas}
    # las series por paciente van solo a la figura; el JSON las conserva (son 300 numeros como mucho)
    (SALIDA / "r1.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    figura(res, FIG / "r1_contrastes.png")
    L = ["# R1: contrastes pareados por paciente, composición y estabilidad del umbral (solo validación)", "",
         "Análisis de robustez para el capítulo de resultados (`docs/revision_capitulo.md` §5, puntos 1 y 2). **No elige nada** ni cambia el candidato "
         "(E_V10 + `c_saml`) ni el protocolo. Solo validación: CBIS val, TOMPEI `val_ext`, CDD-CESM `val_ext`; no se calcula nada sobre la prueba. "
         f"Origen: `{ENTRADA}/{{campeon,ev10}}_{{cbis,propio}}/` (`dice_por_masa_*.npz`, `evaluar_seg.json`) y `tabla.json`; código `scripts/r1_contrastes.py`; "
         f"resultados completos en `{SALIDA}/r1.json`. Figura: `{FIG}/r1_contrastes.png`.", ""] + tablas(res)
    (SALIDA / "r1_tablas.md").write_text("\n".join(L) + "\n")
    if a.lectura and a.lectura.exists():
        L += ["", a.lectura.read_text().rstrip(), ""]
    (REPO / "docs" / "r1_contrastes.md").write_text("\n".join(L) + "\n")
    print("ok")


if __name__ == "__main__":
    main()
