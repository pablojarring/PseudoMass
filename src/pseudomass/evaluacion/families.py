"""Comparacion de familias de extraccion sobre la masa anotada (exp001, OE3).

Pregunta: cuanta informacion de forma y margen deja leer cada familia de
caracteristicas cuando se le da la masa ya segmentada con la mascara del
radiologo. Se mide con una sonda lineal, que no puede inventar informacion: si
acierta, es que el vector ya la traia en una forma facil de leer.

Protocolo:

*   **Validacion cruzada repetida y agrupada por paciente.** `folds` pliegues,
    `repeats` veces con barajado distinto. Ninguna paciente aparece a ambos
    lados de un pliegue. Todas las familias usan **exactamente los mismos
    pliegues**, de modo que las diferencias estan pareadas.
*   **Sonda fija.** Regresion logistica con C=0,1 y pesos de clase balanceados,
    sin ajustar nada en los pliegues de prueba. Es la misma sonda de exp002.
*   **Metrica.** Exactitud balanceada (la clase mayoritaria no puede inflarla) y
    F1 macro, por pliegue.
*   **Estadistica.** Wilcoxon de rangos con signo sobre los pares de pliegues,
    corregido con Holm entre los objetivos. Los pliegues de una validacion
    cruzada comparten datos, asi que no son independientes y el p-valor es
    orientativo; la lectura principal es la diferencia y su intervalo.
*   **Coste.** Segundos por masa de cada extractor, medidos por la clase base.
"""

from __future__ import annotations

import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pseudomass.schema import NOT_APPLICABLE


def _extract_one(job):
    """Un extractor sobre una masa. Corre en un proceso aparte para los de CPU."""
    from pseudomass.caracteristicas import build

    name, kwargs, lesion_id, image, mask = job
    result = build(name, **kwargs).run(lesion_id, image.astype(np.float32) / 65535.0, mask)
    return (None if result.failed else result.vector), result.seconds, result.error


def extract_matrix(spec: dict, ids, images, masks):
    """Matriz (n, dim) de un extractor, con NaN en las filas que fallaron, y su coste."""
    from pseudomass.caracteristicas import build

    name = spec["name"]
    kwargs = {k: v for k, v in spec.items() if k not in ("name", "workers", "label", "combine")}
    device = kwargs.pop("device", "cpu")
    if device != "cpu":
        kwargs["device"] = device  # solo se pasa al extractor cuando no es el valor por defecto
    started = time.time()
    if device == "cpu":
        jobs = [(name, kwargs, i, im, m) for i, im, m in zip(ids, images, masks)]
        with ProcessPoolExecutor(max_workers=int(spec.get("workers", 16))) as pool:
            results = list(pool.map(_extract_one, jobs, chunksize=8))
    else:
        extractor = build(name, **kwargs)
        extractor.warmup()  # la carga de pesos no cuenta en el coste por masa
        results = [_extract_one_with(extractor, i, im, m) for i, im, m in zip(ids, images, masks)]
    dims = {len(v) for v, _, _ in results if v is not None}
    if not dims:
        raise RuntimeError(f"{name}: fallo en todas las masas. Primer error: {results[0][2]}")
    if len(dims) != 1:
        raise ValueError(f"{name}: vectores de longitudes distintas {sorted(dims)}")
    dim = dims.pop()
    matrix = np.stack([v if v is not None else np.full(dim, np.nan) for v, _, _ in results])
    seconds = np.array([s for _, s, _ in results])
    failed = int(sum(v is None for v, _, _ in results))
    info = {"extractor": spec.get("label", name), "family": build(name, **kwargs).family, "dim": dim,
            "n": len(ids), "failed": failed, "seconds_per_lesion_mean": float(seconds.mean()),
            "seconds_per_lesion_median": float(np.median(seconds)),
            "wall_seconds": round(time.time() - started, 1), "device": device}
    return matrix, seconds, info


def _extract_one_with(extractor, lesion_id, image, mask):
    result = extractor.run(lesion_id, image.astype(np.float32) / 65535.0, mask)
    return (None if result.failed else result.vector), result.seconds, result.error


def make_probe():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced", C=0.1),
    )


def _fit_score(job):
    from sklearn.metrics import balanced_accuracy_score, f1_score

    extractor, target, repeat, fold, x_train, y_train, x_test, y_test = job
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        predicted = make_probe().fit(x_train, y_train).predict(x_test)
        return {"extractor": extractor, "target": target, "repeat": repeat, "fold": fold,
                "n_test": len(y_test),
                "balanced_accuracy": float(balanced_accuracy_score(y_test, predicted)),
                "macro_f1": float(f1_score(y_test, predicted, average="macro"))}


def cv_splits(y: np.ndarray, groups: np.ndarray, folds: int, repeats: int, seed: int):
    """(repeat, fold, indices de entrenamiento, indices de prueba), agrupado por paciente."""
    from sklearn.model_selection import StratifiedGroupKFold

    for repeat in range(repeats):
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed + repeat)
        for fold, (train, test) in enumerate(splitter.split(np.zeros(len(y)), y, groups)):
            if set(groups[train]) & set(groups[test]):
                raise RuntimeError("Una paciente aparece a ambos lados de un pliegue.")
            yield repeat, fold, train, test


def run(config_path, smoke: bool = False, status=None, label: str = "exp001"):
    import pandas as pd
    from joblib import Parallel, delayed

    from pseudomass.config import Paths, load_yaml
    from pseudomass.datos.curation.cbis_ddsm import MARGIN_MAP, PATHOLOGY_MAP, SHAPE_MAP
    from pseudomass.evaluacion.analysis import _center, _first_term
    from pseudomass.segmentacion.segmentation import load_patches
    from pseudomass.evaluacion.statistics import compare_pair, holm_bonferroni
    from pseudomass.utils.gpu import report_status

    config = load_yaml(config_path)
    paths = Paths.load()
    patch_dir = paths.datasets[config["patches"]]
    out_dir = paths.outputs / "experiments" / config["name"] / ("_smoke" if smoke else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config["seed"])
    cv = dict(config["cv"])
    if smoke:
        cv |= {"folds": 2, "repeats": 1}

    index = pd.read_csv(patch_dir / "index.csv", dtype=str, keep_default_na=False)
    built = pd.read_csv(patch_dir / "_patches.csv", dtype=str, keep_default_na=False)
    index = index[index.lesion_id.isin(set(built[built.problem == ""].lesion_id))].reset_index(drop=True)
    if smoke:
        index = index.sample(160, random_state=seed).reset_index(drop=True)
    index["shape"] = index.mass_shape.map(lambda v: _first_term(v, SHAPE_MAP))
    index["margin"] = index.mass_margin.map(lambda v: _first_term(v, MARGIN_MAP))
    index["malignant"] = index.pathology.map(
        lambda v: "malignant" if PATHOLOGY_MAP.get(v.upper()) == "malignant" else "benign")

    images, _, masks = load_patches(patch_dir, index.lesion_id)
    images, masks = _center(images), _center(masks) > 0
    print(f"[{label}] {len(index)} masas, {index.patient_id.nunique()} pacientes", flush=True)

    matrices, costs = {}, []
    for spec in config["extractors"]:
        spec = {"name": spec} if isinstance(spec, str) else dict(spec)
        key = spec.get("label", spec["name"])
        if "combine" in spec:
            # Representacion compuesta: concatenacion de otras ya extraidas (sin coste nuevo).
            matrices[key] = np.hstack([matrices[part] for part in spec["combine"]])
            costs.append({"extractor": key, "family": "combinada", "dim": matrices[key].shape[1], "n": len(index),
                          "failed": 0, "seconds_per_lesion_mean": float("nan"), "device": "-"})
            continue
        cache = out_dir / f"features_{key}.npz"
        if cache.exists() and not smoke:
            data = np.load(cache, allow_pickle=True)
            if list(data["ids"]) == index.lesion_id.tolist():
                matrices[key] = data["vectors"]
                costs.append(json.loads(str(data["info"])) if "info" in data else {"extractor": key})
                print(f"[{label}] {key}: reutilizado de la cache", flush=True)
                continue
        report_status(status, label, "extrayendo", extractor=key)
        matrix, seconds, info = extract_matrix(spec, index.lesion_id.tolist(), images, masks)
        matrices[key] = matrix
        costs.append(info)
        np.savez_compressed(cache, ids=index.lesion_id.to_numpy(), vectors=matrix, seconds=seconds,
                            info=json.dumps(info))
        print(f"[{label}] {key}: dim {info['dim']}, fallos {info['failed']}, "
              f"{info['seconds_per_lesion_mean'] * 1000:.1f} ms por masa", flush=True)
    pd.DataFrame(costs).to_csv(out_dir / "cost.csv", index=False)

    report_status(status, label, "validacion_cruzada")
    jobs, chance = [], {}
    groups_all = index.patient_id.to_numpy()
    for target in config["options"]["targets"]:
        valid = (index[target] != NOT_APPLICABLE).to_numpy()
        y = index[target].to_numpy()[valid]
        groups = groups_all[valid]
        chance[target] = round(1 / len(set(y)), 3)
        for repeat, fold, train, test in cv_splits(y, groups, cv["folds"], cv["repeats"], seed):
            for name, matrix in matrices.items():
                x = matrix[valid]
                jobs.append((name, target, repeat, fold, x[train], y[train], x[test], y[test]))
    print(f"[{label}] {len(jobs)} ajustes de la sonda lineal", flush=True)
    rows = Parallel(n_jobs=int(config.get("n_jobs", 16)), backend="loky")(delayed(_fit_score)(j) for j in jobs)
    folds = pd.DataFrame(rows)
    folds.to_csv(out_dir / "folds.csv", index=False)

    summary = []
    for (target, name), group in folds.groupby(["target", "extractor"]):
        values = group.balanced_accuracy.to_numpy()
        summary.append({"target": target, "extractor": name, "chance": chance[target],
                        "n_folds": len(values), "bal_acc_mean": round(values.mean(), 4),
                        "bal_acc_std": round(values.std(ddof=1), 4),
                        "bal_acc_p2.5": round(np.percentile(values, 2.5), 4),
                        "bal_acc_p97.5": round(np.percentile(values, 97.5), 4),
                        "macro_f1_mean": round(group.macro_f1.mean(), 4)})
    pd.DataFrame(summary).to_csv(out_dir / "summary.csv", index=False)

    # Comparacion pareada entre extractores, con Holm entre los objetivos.
    names = list(matrices)
    comparison = []
    for a_i in range(len(names)):
        for b_i in range(a_i + 1, len(names)):
            a, b = names[a_i], names[b_i]
            for target in config["options"]["targets"]:
                sub = folds[folds.target == target]
                va = sub[sub.extractor == a].sort_values(["repeat", "fold"]).balanced_accuracy.to_numpy()
                vb = sub[sub.extractor == b].sort_values(["repeat", "fold"]).balanced_accuracy.to_numpy()
                test, stat, p, effect = compare_pair(a, va, b, vb, paired=True)
                diff = va - vb
                comparison.append({"target": target, "a": a, "b": b, "n_pairs": len(va),
                                   "mean_a": round(va.mean(), 4), "mean_b": round(vb.mean(), 4),
                                   "mean_diff_a_minus_b": round(diff.mean(), 4),
                                   "diff_p2.5": round(np.percentile(diff, 2.5), 4),
                                   "diff_p97.5": round(np.percentile(diff, 97.5), 4),
                                   "test": test, "p": p, "effect_rank_biserial": round(effect, 3)})
    # Holm sobre TODAS las comparaciones (pares x objetivos): con muchas representaciones
    # corregir solo dentro de cada par dejaria pasar falsos positivos.
    for row, adjusted in zip(comparison, holm_bonferroni([r["p"] for r in comparison])):
        row["p_holm"] = adjusted
        row["significant_0.05"] = adjusted < 0.05
    frame = pd.DataFrame(comparison)
    frame.to_csv(out_dir / "comparison.csv", index=False)

    result = {"name": config["name"], "smoke": smoke, "n_masses": len(index),
              "n_patients": int(index.patient_id.nunique()), "cv": cv, "chance": chance,
              "summary": summary, "comparison": comparison, "cost": costs}
    (out_dir / "run.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    report_status(status, label, "terminado" if not smoke else "humo_ok",
                  summary=[{k: s[k] for k in ("target", "extractor", "bal_acc_mean")} for s in summary])
    return result
