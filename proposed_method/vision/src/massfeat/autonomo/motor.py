"""Motor genetico, fase A, etapa 1: evolucion regularizada (Real et al., AAAI 2019) del conjunto de deteccion.

*   Poblacion fija; en cada paso se toma un torneo, el ganador se muta y reemplaza al **mas viejo**
    (no al peor), como en la evolucion regularizada. Se guarda todo lo evaluado.
*   Aptitud: 0,6 sens@1FP + 0,4 sens media(0,25-4 FP) - 0,002 por miembro (ver `genome.evaluate`),
    sobre las imagenes de busqueda. Platt se ajusta solo con las imagenes de busqueda.
*   Para medir cuanto sobreajusta el *procedimiento*, validacion cruzada anidada por paciente: en cada
    uno de los 5 pliegues externos se busca con los otros 4 y se mide el mejor genoma en el pliegue
    reservado. Luego se busca con toda la validacion para el resultado final.
Escribe `estado/motor.json` y `estado/leaderboard.csv`.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from massfeat.autonomo import genome as G
from massfeat.autonomo.pool import Pool

_POOL: Pool | None = None


def _eval(args):
    g, idx = args
    r = G.evaluate(_POOL, g, idx)
    r.pop("preds")
    return r


def mutate(g: dict, names: list[str], rng) -> dict:
    g = json.loads(json.dumps(g))
    for _ in range(int(rng.integers(1, 4))):
        what = rng.choice(["w", "w", "w", "iou", "calib", "flip", "agg", "top"])
        if what == "w":
            j = int(rng.integers(len(names)))
            g["w"][j] = int(rng.choice([v for v in G.WEIGHTS if v != g["w"][j]]))
            if sum(w > 0 for w in g["w"]) == 0:
                g["w"][j] = 1
        else:
            g[what] = G.STAGE1[what][int(rng.integers(len(G.STAGE1[what])))]
    return g


def crossover(a: dict, b: dict, rng) -> dict:
    c = {k: (a[k] if rng.random() < 0.5 else b[k]) for k in G.STAGE1}
    c["w"] = [x if rng.random() < 0.5 else y for x, y in zip(a["w"], b["w"])]
    if sum(w > 0 for w in c["w"]) == 0:
        c["w"][0] = 1
    return c


def search(pool: Pool, idx: tuple[int, ...], pool_size: int = 48, steps: int = 600, workers: int = 16,
           seed: int = 0, log=print, batch: int = 16) -> list[dict]:
    """Devuelve todo lo evaluado, ordenado por aptitud."""
    rng = np.random.default_rng(seed)
    global _POOL
    _POOL = pool
    seen: dict[str, dict] = {}
    population: list[dict] = []  # genomas con "fitness", en orden de antiguedad
    with mp.get_context("fork").Pool(workers) as ex:
        def run(genomes):
            new = [g for g in genomes if G.key(g) not in seen]
            for g, r in zip(new, ex.map(_eval, [(g, idx) for g in new])):
                seen[G.key(g)] = g | r
            return [seen[G.key(g)] for g in genomes]

        init = [G.random_genome(pool.names, rng) for _ in range(pool_size)]
        population = run(init)
        t0, done = time.time(), 0
        while done < steps:
            children = []
            for _ in range(batch):
                ranked = [population[i] for i in rng.choice(len(population), 5, replace=False)]
                p1 = max(ranked, key=lambda v: v["fitness"])
                if rng.random() < 0.3:
                    ranked2 = [population[i] for i in rng.choice(len(population), 5, replace=False)]
                    p2 = max(ranked2, key=lambda v: v["fitness"])
                    child = crossover(p1, p2, rng)
                else:
                    child = p1
                children.append(mutate({k: child[k] for k in (*G.STAGE1, "w")}, pool.names, rng))
            population = population[len(children):] + run(children)  # sale el mas viejo
            done += len(children)
            if done % (batch * 8) == 0:
                best = max(seen.values(), key=lambda v: v["fitness"])
                log(f"  paso {done}/{steps}: mejor {best['fitness']:.4f} (sens@1FP {best['sens_1fp']:.3f}, n={best['n']}) "
                    f"[{time.time() - t0:.0f}s]")
    return sorted(seen.values(), key=lambda v: -v["fitness"])


def reference_genomes(pool: Pool) -> dict[str, dict]:
    """El campeon (aprox.: 8 mejores Faster R-CNN + 4 ultra, Platt, WBF 0,55) y 'todos los miembros'."""
    import json as _j

    single = _j.loads((Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments/"
                            "exp020_conjunto_final/summary.json")).read_text())["single_val_tta"]
    top8 = {f"frcnn:{n}" for n in sorted(single, key=lambda n: -single[n])[:8]}
    champ = {"iou": 0.55, "calib": "platt", "flip": True, "agg": "sum_total", "top": 60,
             "w": [1 if (n in top8 or n.startswith("ultra")) else 0 for n in pool.names]}
    allm = champ | {"w": [1] * len(pool.names)}
    return {"campeon_aprox": champ, "todos": allm}


def run(out_dir: Path, steps: int = 600, workers: int = 16, seeds: int = 1) -> dict:
    out_dir = Path(out_dir)
    pool = Pool()
    logf = open(out_dir / "motor.log", "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    refs = reference_genomes(pool)
    allidx = tuple(range(pool.n_images))
    report: dict = {"fecha": time.strftime("%F"), "n_miembros": len(pool.names), "pasos": steps, "externos": []}
    log(f"pool: {len(pool.names)} miembros, {pool.n_images} imagenes de validacion")
    # Validacion cruzada anidada.
    for f in range(pool.folds):
        train = tuple(int(i) for i in np.where(pool.fold != f)[0])
        test = tuple(int(i) for i in np.where(pool.fold == f)[0])
        log(f"pliegue externo {f}: busqueda en {len(train)} imagenes, reservadas {len(test)}")
        res = search(pool, train, steps=steps, workers=workers, seed=f, log=log)
        best = res[0]
        g = {k: best[k] for k in (*G.STAGE1, "w")}
        held = G.evaluate(pool, g, test, fit_idx=train); held.pop("preds")
        ref = {n: (lambda r: (r.pop("preds"), r)[1])(G.evaluate(pool, rg, test, fit_idx=train)) for n, rg in refs.items()}
        rec = {"fold": f, "busqueda": {k: best[k] for k in ("sens_1fp", "sens_mean", "fitness", "n")},
               "reservado": held, "referencias_reservado": ref, "genoma": g}
        report["externos"].append(rec)
        log(f"  reservado: sens@1FP {held['sens_1fp']:.3f} aptitud {held['fitness']:.4f} | campeon aprox. "
            f"{ref['campeon_aprox']['sens_1fp']:.3f} / {ref['campeon_aprox']['fitness']:.4f}")
    ext = report["externos"]
    report["resumen_externo"] = {
        "aptitud_motor": float(np.mean([e["reservado"]["fitness"] for e in ext])),
        "aptitud_campeon_aprox": float(np.mean([e["referencias_reservado"]["campeon_aprox"]["fitness"] for e in ext])),
        "sens1fp_motor": float(np.mean([e["reservado"]["sens_1fp"] for e in ext])),
        "sens1fp_campeon_aprox": float(np.mean([e["referencias_reservado"]["campeon_aprox"]["sens_1fp"] for e in ext])),
        "optimismo_busqueda": float(np.mean([e["busqueda"]["fitness"] - e["reservado"]["fitness"] for e in ext]))}
    log(f"resumen externo: {report['resumen_externo']}")
    # Busqueda final con toda la validacion.
    res = search(pool, allidx, steps=steps, workers=workers, seed=99, log=log)
    report["final"] = [{k: v for k, v in r.items()} for r in res[:20]]
    report["referencias_val_completa"] = {n: (lambda r: (r.pop("preds"), r)[1])(G.evaluate(pool, rg, allidx))
                                          for n, rg in refs.items()}
    report["nombres"] = pool.names
    return report


if __name__ == "__main__":
    import sys

    est = Path(sys.argv[1])
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    rep = run(est, steps=steps)
    (est / "motor.json").write_text(json.dumps(rep, indent=1))
    import csv

    with open(est / "leaderboard.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rango", "fitness", "sens_1fp", "sens_mean", "n", "iou", "calib", "flip", "agg", "top", "miembros"])
        for i, r in enumerate(rep["final"]):
            w.writerow([i + 1, round(r["fitness"], 4), round(r["sens_1fp"], 4), round(r["sens_mean"], 4), r["n"], r["iou"],
                        r["calib"], r["flip"], r["agg"], r["top"],
                        ";".join(f"{n}x{x}" for n, x in zip(rep["nombres"], r["w"]) if x)])
