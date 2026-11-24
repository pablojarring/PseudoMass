"""P3: incertidumbre de un efecto de ENTRENAMIENTO (brazo A - brazo B del segmentador) que incluye las semillas.

El IC por pacientes de `evaluar_seg` (media de semillas de A - media de semillas de B, remuestreando pacientes) responde a
"con ESTOS modelos entrenados, ¿la diferencia se sostiene en otros pacientes?". No dice si otro entrenamiento con otra
semilla daria lo mismo. Aqui se remuestrean las dos cosas (bootstrap jerarquico):

    replica = pacientes con reemplazo  x  semillas de A con reemplazo  x  semillas de B con reemplazo (independientes)

Con 4-6 semillas el bootstrap de semillas se queda corto (su varianza es (S-1)/S de la muestral y no conoce las colas),
asi que se da tambien un intervalo analitico: varianza de pacientes (bootstrap) + (s_A^2/S_A + s_B^2/S_B) entre semillas,
con cuantil t de Welch-Satterthwaite sobre los grados de libertad de las semillas. Se reportan los tres; el que manda
para decir "el efecto es mayor que el ruido entre semillas" es el mas ancho.

Sin GPU: lee los `dice_por_masa_<base>.npz` de `evaluar_seg`. Solo validacion (los npz de prueba no existen).

    python -m pseudomass.evaluacion.incertidumbre_semillas --npz <eval>/dice_por_masa_tompei_val_ext.npz \
        --a sam_s1 sam_s2 sam_s3 sam_s4 --b ev4_s1 ev4_s2 ev4_s3 ev4_s4 --serie cascada_top
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def bootstrap_jerarquico(a: np.ndarray, b: np.ndarray, grupos, n: int = 5000, semilla: int = 0) -> dict:
    """`a` [S_a, N] y `b` [S_b, N]: Dice por masa de cada semilla de cada brazo; `grupos` [N]: paciente de cada masa."""
    from scipy import stats

    a, b = np.atleast_2d(np.asarray(a, np.float64)), np.atleast_2d(np.asarray(b, np.float64))
    _, inv = np.unique(np.asarray(grupos).astype(str), return_inverse=True)
    k = inv.max() + 1
    cuenta = np.bincount(inv, minlength=k).astype(np.float64)
    sa = np.stack([np.bincount(inv, x, k) for x in a])  # [S_a, k] suma por paciente
    sb = np.stack([np.bincount(inv, x, k) for x in b])
    rng = np.random.default_rng(semilla)
    idx = rng.integers(0, k, size=(n, k))
    den = cuenta[idx].sum(1)
    # solo pacientes: medias de semillas fijas
    d_fijo = sa.mean(0) - sb.mean(0)
    solo_pac = d_fijo[idx].sum(1) / den
    # jerarquico: ademas, semillas con reemplazo, independientes en cada brazo
    ia, ib = rng.integers(0, len(a), size=(n, len(a))), rng.integers(0, len(b), size=(n, len(b)))
    d_rep = sa[ia].mean(1) - sb[ib].mean(1)  # [n, k]
    jer = np.take_along_axis(d_rep, idx, 1).sum(1) / den
    # analitico: var(pacientes) + var(semillas)
    ma, mb = a.mean(1), b.mean(1)  # media por semilla sobre las masas (conjunto fijo)
    va = ma.var(ddof=1) / len(ma) if len(ma) > 1 else float("nan")
    vb = mb.var(ddof=1) / len(mb) if len(mb) > 1 else float("nan")
    v_sem, v_pac = va + vb, solo_pac.var(ddof=1)
    gl = v_sem ** 2 / (va ** 2 / (len(ma) - 1) + vb ** 2 / (len(mb) - 1)) if v_sem > 0 else float("inf")
    dif = float(a.mean() - b.mean())
    t_sem = stats.t.ppf(0.975, gl) if np.isfinite(gl) else 1.96
    # semiancho: combina en cuadratura el de pacientes (normal) y el de semillas (t con pocos grados de libertad)
    semi = float(np.sqrt(1.96 ** 2 * v_pac + t_sem ** 2 * v_sem))
    pct = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
    return {"dif": dif, "ic95_pacientes": pct(solo_pac), "ic95_jerarquico": pct(jer), "ic95_analitico": [dif - semi, dif + semi],
            "ic95_solo_semillas": [dif - float(t_sem * np.sqrt(v_sem)), dif + float(t_sem * np.sqrt(v_sem))],
            "de_pacientes": float(np.sqrt(v_pac)), "de_semillas": float(np.sqrt(v_sem)), "gl_semillas": float(gl),
            "por_semilla_a": ma.tolist(), "por_semilla_b": mb.tolist(), "n_masas": int(a.shape[1]), "n_pacientes": int(k)}


def de_npz(ruta: Path, a: list[str], b: list[str], serie: str = "cascada_top", n: int = 5000) -> dict:
    z = np.load(ruta)
    g = z["grupos_oraculo"] if serie.startswith("oraculo") else z["grupos_cascada"]
    return bootstrap_jerarquico(np.stack([z[f"{serie}__{m}"] for m in a]), np.stack([z[f"{serie}__{m}"] for m in b]), g, n)


def linea(nombre: str, r: dict) -> str:
    f = lambda v: f"[{v[0]:+.4f}; {v[1]:+.4f}]"  # noqa: E731
    return (f"{nombre}: {r['dif']:+.4f} | pacientes {f(r['ic95_pacientes'])} | jerarquico {f(r['ic95_jerarquico'])} | analitico {f(r['ic95_analitico'])} "
            f"| solo semillas {f(r['ic95_solo_semillas'])} (DE pac {r['de_pacientes']:.4f}, DE sem {r['de_semillas']:.4f}, gl {r['gl_semillas']:.1f})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--npz", type=Path, nargs="+", required=True)
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--serie", nargs="+", default=["cascada_top"])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    res = {}
    for f in a.npz:
        for s in a.serie:
            res[f"{f.parent.name}/{f.stem}|{s}"] = de_npz(f, a.a, a.b, s)
            print(linea(f"{f.stem.replace('dice_por_masa_', '')} {s}", res[f"{f.parent.name}/{f.stem}|{s}"]), flush=True)
    if a.out:
        a.out.write_text(json.dumps({"a": a.a, "b": a.b, "resultados": res}, indent=1))
    return res


if __name__ == "__main__":
    main()
