"""Busqueda evolutiva del detector de la cascada (bucle 3, exp017).

exp010 probo cuatro variantes sueltas del detector y ninguna mejoro; exp011 a
exp013 mostraron que mas datos de CBIS ayudan pero que VinDr, tal cual, casi no.
En vez de seguir probando una cosa cada vez, aqui se explora el espacio de
configuraciones con un algoritmo genetico sencillo, con elitismo:

1.  **Generacion 0**: ablaciones de un factor alrededor de la linea base (exp009),
    mas las hipotesis del bucle 3 (VinDr armonizado, transferencia secuencial,
    codificador de mamografia con ajuste parcial).
2.  **Generaciones siguientes**: los mejores de todo lo evaluado hasta ese momento
    (seleccion por torneo segun el rango) se cruzan gen a gen (cruce uniforme) y
    cada hijo sufre una mutacion. Se descartan los genomas ya evaluados.
3.  **Parada**: un numero maximo de generaciones, o dos seguidas sin mejorar la
    mejor aptitud en al menos `min_gain`.

**Aptitud = sensibilidad media (0,25-4 FP/img, criterio del centro) en la
validacion de CBIS-DDSM**, la misma que elige la epoca. La prueba no se mira
durante la busqueda (`skip_test`); solo se mide al final, con varias semillas,
para los ganadores y la linea base.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# Valores posibles de cada gen. El primero de cada lista es el de la linea base (exp009).
SPACE = {
    "arch": ["r50", "r50v2", "effb5_mc", "effb5_in"],
    "vindr": ["no", "none", "iss", "film", "fda"],   # VinDr en el entrenamiento y su transformacion
    "ratio": [1.0, 0.5, 2.0],                         # imagenes de VinDr por imagen de CBIS en cada epoca
    "init": ["coco", "vindr", "vindr_film"],          # vindr*: detector preentrenado en VinDr (solo r50)
    "lr": [0.005, 0.0025, 0.01],
    "epochs": [24, 12, 36],
    "ema": [0.0, 0.998],
    "cutout": [0.0, 0.1],
    "jitter": [0.0, 0.3],
    "trainable": [3, 5],                              # r50: capas del ResNet que se ajustan
    "freeze": [0, 5],                                 # effb5: etapas congeladas; 5 = solo se ajustan las 2 ultimas (Trujillo)
}
BASE = {k: v[0] for k, v in SPACE.items()}
INIT_FROM = {"vindr": "exp003_detector_vindr", "vindr_film": "exp017_pre_vindr_film"}


def repair(g: dict) -> dict:
    """Genes que no aplican se llevan a su valor base, para que dos genomas equivalentes coincidan."""
    g = dict(g)
    if g["vindr"] == "no":
        g["ratio"] = BASE["ratio"]
    if not g["arch"].startswith("r50"):
        g["init"], g["trainable"] = "coco", BASE["trainable"]
    if g["arch"] != "r50":
        g["init"] = "coco"  # los detectores preentrenados en VinDr son R50-FPN v1
    if not g["arch"].startswith("effb5"):
        g["freeze"] = BASE["freeze"]
    return g


def key(g: dict) -> str:
    return hashlib.sha1(json.dumps(repair(g), sort_keys=True).encode()).hexdigest()[:8]


def describe(g: dict) -> str:
    g = repair(g)
    diff = {k: v for k, v in g.items() if v != BASE[k]}
    return ", ".join(f"{k}={v}" for k, v in diff.items()) or "linea base"


def to_config(g: dict, name: str, seed: int = 20260922, skip_test: bool = True) -> dict:
    g = repair(g)
    arch = {"r50": ("fasterrcnn_resnet50_fpn", "coco"), "r50v2": ("fasterrcnn_resnet50_fpn_v2", "coco"),
            "effb5_mc": ("fasterrcnn_efficientnet_b5", "mammo_clip_b5"),
            "effb5_in": ("fasterrcnn_efficientnet_b5", "imagenet")}[g["arch"]]
    model = {"arch": arch[0], "weights": arch[1]}
    if g["arch"].startswith("r50") and g["trainable"] != 3:
        model["trainable_layers"] = int(g["trainable"])
    if g["arch"].startswith("effb5") and g["freeze"]:
        model["freeze_stages"] = int(g["freeze"])
    if g["init"] != "coco":
        model["init_from"] = INIT_FROM[g["init"]]
    images = {"cache": "cbis_detection_1536", "long_side": 1536}
    if g["vindr"] != "no":
        images["extra_train"] = [{"cache": "vindr_detection_1280", "roles": ["train", "val"],
                                  "transform": g["vindr"], "ratio": float(g["ratio"])}]
    training = {"epochs": int(g["epochs"]), "batch_size": 2, "accumulate": 2, "lr": float(g["lr"]),
                "warmup_steps": 200, "workers": 6, "skip_test": skip_test}
    for gene, field in (("ema", "ema"), ("cutout", "cutout"), ("jitter", "scale_jitter")):
        if g[gene]:
            training[field] = float(g[gene])
    return {"name": name, "dataset": "cbis_ddsm", "seed": int(seed), "split_from": "exp002_segmentacion_roi_cbis",
            "images": images, "model": model, "training": training,
            "evaluation": {"fp_per_image": [0.25, 0.5, 1.0, 2.0, 4.0], "bootstrap": 200},
            "segmenter": {"config": "exp005_lab_segmentacion.yaml", "run": "r1_enc_convnext_t", "tta": True},
            "genome": g}


def need_mib(g: dict) -> int:
    return 15000 if g["arch"].startswith("effb5") else 8000


# --- ejecucion -----------------------------------------------------------------------
class Runner:
    """Reparte trabajos `pseudomass det-train` entre las GPU con memoria, con un tope por GPU."""

    def __init__(self, root: Path, gpus: list[int], per_gpu: int = 3, log=print):
        self.root, self.gpus, self.per_gpu, self.log = Path(root), gpus, per_gpu, log
        self.running: dict[str, tuple] = {}

    def _free(self) -> dict[int, int]:
        from pseudomass.utils.gpu import gpu_free_mib

        return gpu_free_mib()

    def run_all(self, jobs: list[tuple[str, Path, int]], poll: int = 30) -> None:
        """`jobs`: (nombre, ruta del yaml, MiB necesarios). Vuelve cuando terminan todos."""
        queue = list(jobs)
        while queue or self.running:
            for name, (proc, gpu, log_file) in list(self.running.items()):
                if proc.poll() is not None:
                    log_file.close()
                    self.log(f"  terminado {name} (codigo {proc.returncode}, GPU {gpu})")
                    del self.running[name]
            free = self._free()
            started = True
            while queue and started:
                started = False
                name, cfg, need = queue[0]
                load = {g: sum(1 for p in self.running.values() if p[1] == g) for g in self.gpus}
                options = [g for g in self.gpus if load[g] < self.per_gpu and free.get(g, 0) >= need + 4000]
                if options:
                    gpu = max(options, key=lambda g: (free[g] - 30000 * load[g]))
                    log_file = open(self.root / "outputs" / "experiments" / f"{name}_train.log", "a")
                    env = os.environ | {"CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"}
                    proc = subprocess.Popen([sys.executable, "-m", "pseudomass.cli", "det-train", str(cfg), "--label", name],
                                            cwd=self.root, env=env, stdout=log_file, stderr=subprocess.STDOUT)
                    self.running[name] = (proc, gpu, log_file)
                    free[gpu] = free.get(gpu, 0) - need
                    queue.pop(0)
                    started = True
                    self.log(f"  lanzado {name} en GPU {gpu}")
            time.sleep(poll)


def fitness(root: Path, name: str) -> float | None:
    """Mejor sensibilidad media de validacion de una corrida terminada (None si fallo)."""
    run = Path(root) / "outputs" / "experiments" / name / "faster_rcnn_r50_fpn"
    summary = run / "summary.json"
    if not summary.exists():
        return None
    import pandas as pd

    history = pd.read_csv(run / "history.csv")
    return float(history.val_mean_sens_center.max())


# --- algoritmo genetico ----------------------------------------------------------
def generation0() -> list[dict]:
    """Ablaciones de un factor y las hipotesis del bucle 3."""
    one = lambda **kw: repair(BASE | kw)  # noqa: E731
    return [
        one(vindr="none"), one(vindr="iss"), one(vindr="film"), one(vindr="fda"),
        one(init="vindr"), one(init="vindr", vindr="film", ratio=0.5),
        one(arch="effb5_mc"), one(arch="effb5_mc", freeze=5), one(arch="effb5_in", freeze=5),
        one(ema=0.998), one(cutout=0.1), one(trainable=5), one(lr=0.01), one(lr=0.0025), one(epochs=12),
    ]


def offspring(evaluated: dict[str, dict], n: int, rng, n_parents: int = 4, allowed_init=("coco", "vindr")) -> list[dict]:
    ranked = sorted((v for v in evaluated.values() if v["fitness"] is not None), key=lambda v: -v["fitness"])
    parents = [v["genome"] for v in ranked[:n_parents]]
    weights = np.array([n_parents - i for i in range(len(parents))], float)
    weights /= weights.sum()
    seen, children, tries = set(evaluated), [], 0
    while len(children) < n and tries < 2000:
        tries += 1
        a, b = rng.choice(len(parents), 2, replace=len(parents) < 2, p=weights)
        child = {k: (parents[a][k] if rng.random() < 0.5 else parents[b][k]) for k in SPACE}
        gene = rng.choice([k for k in SPACE if len(SPACE[k]) > 1])
        values = [v for v in SPACE[gene] if v != child[gene] and (gene != "init" or v in allowed_init)]
        child[gene] = values[rng.integers(len(values))]
        child = repair(child)
        if child["init"] not in allowed_init:
            continue
        k = key(child)
        if k in seen:
            continue
        seen.add(k)
        children.append(child)
    return children


def run(root: Path, gpus: list[int], per_gpu: int = 3, max_generations: int = 3, children: int = 8,
        min_gain: float = 0.005, seed: int = 0) -> dict:
    root = Path(root)
    cfg_dir = root / "configs" / "experiments" / "exp017_busqueda"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    out = root / "outputs" / "experiments" / "exp017_busqueda"
    out.mkdir(parents=True, exist_ok=True)
    state_file = out / "search_state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {"evaluated": {}, "generations": []}
    log_path = out / "search.log"

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    def save():
        state_file.write_text(json.dumps(state, indent=1))

    import yaml

    runner = Runner(root, gpus, per_gpu, log)
    rng = np.random.default_rng(seed)

    def evaluate(genomes: list[dict], gen: int) -> None:
        jobs = []
        for i, g in enumerate(genomes):
            k = key(g)
            if k in state["evaluated"]:
                v = state["evaluated"][k]
                # Generacion interrumpida: se relanza con el mismo nombre y det-train reanuda desde last.pt.
                if v["generation"] == gen and fitness(root, v["name"]) is None:
                    jobs.append((v["name"], cfg_dir / f"{v['name']}.yaml", need_mib(g)))
                continue
            name = f"exp017_g{gen}_{i:02d}_{k}"
            path = cfg_dir / f"{name}.yaml"
            path.write_text(yaml.safe_dump(to_config(g, name), sort_keys=False), encoding="utf-8")
            state["evaluated"][k] = {"name": name, "genome": repair(g), "generation": gen, "fitness": None,
                                     "describe": describe(g)}
            jobs.append((name, path, need_mib(g)))
        save()
        log(f"generacion {gen}: {len(jobs)} corridas")
        runner.run_all(jobs)
        for k, v in state["evaluated"].items():
            if v["generation"] == gen:
                v["fitness"] = fitness(root, v["name"])
                log(f"  {v['name']}: {v['fitness']}  ({v['describe']})")
        save()

    def best() -> float:
        vals = [v["fitness"] for v in state["evaluated"].values() if v["fitness"] is not None]
        return max(vals) if vals else -1.0

    # Linea base: dos semillas ya corridas (exp009 y exp011 al 100 %), con la misma aptitud.
    for name in ("exp009_cascada_cbis", "exp011_curva_det_f100_s2"):
        f = fitness(root, name)
        state.setdefault("baseline", {})[name] = f
    log(f"linea base (validacion): {state['baseline']}")

    gen = len(state["generations"])
    if gen == 0:
        evaluate(generation0(), 0)
        state["generations"].append({"gen": 0, "best": best()})
        save()
        gen = 1

    def allowed() -> tuple:
        return ("coco", "vindr", "vindr_film") if fitness(root, INIT_FROM["vindr_film"]) is not None else ("coco", "vindr")

    def earlier(gen: int) -> dict:
        return {k: v for k, v in state["evaluated"].items() if v["generation"] < gen}

    # Al reanudar se repite el sorteo de las generaciones cerradas, para que el generador aleatorio
    # quede donde estaba y la generacion interrumpida reciba los mismos hijos.
    for done in range(1, gen):
        offspring(earlier(done), children, rng, allowed_init=allowed())
    stall = 0
    for prev, cur in zip(state["generations"], state["generations"][1:]):
        stall = stall + 1 if cur["best"] - prev["best"] < min_gain else 0
    while gen <= max_generations:
        before = best()
        evaluate(offspring(earlier(gen), children, rng, allowed_init=allowed()), gen)
        after = best()
        state["generations"].append({"gen": gen, "best": after})
        save()
        log(f"generacion {gen}: mejor {after:.4f} (antes {before:.4f})")
        stall = stall + 1 if after - before < min_gain else 0
        if stall >= 2:
            log("dos generaciones sin mejora: fin de la busqueda")
            break
        gen += 1
    return state


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--per-gpu", type=int, default=3)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--children", type=int, default=8)
    args = parser.parse_args()
    run(Path(args.root).resolve(), [int(g) for g in args.gpus.split(",")], args.per_gpu, args.generations, args.children)


if __name__ == "__main__":
    main()
