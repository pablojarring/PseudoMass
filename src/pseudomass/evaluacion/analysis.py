"""Analisis de un experimento de segmentacion ya entrenado.

Tres preguntas, una funcion cada una:

*   `breakdown`  - donde falla el segmentador: Dice por margen, forma, sutileza,
    patologia y tamano de la masa.
*   `explain`    - en que se apoya: Seg-Grad-CAM y oclusion sobre todo el
    conjunto de prueba, repartidos por zonas, mas una figura de ejemplos.
*   `probe`      - cuanta informacion BI-RADS conserva cada representacion de
    la masa, y cuanta se pierde al pasar de la mascara anotada a la predicha.

La tercera es la que conecta con el objetivo de la tesis. Se entrena un
clasificador lineal sobre cada vector para predecir forma y margen. Un
clasificador lineal no puede inventar informacion: si acierta, es que el vector
ya la traia en una forma facil de leer. Por eso se le llama *sonda lineal* y es
la forma habitual de comparar representaciones.
"""

from __future__ import annotations

import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pseudomass.datos.curation.cbis_ddsm import MARGIN_MAP, PATHOLOGY_MAP, SHAPE_MAP
from pseudomass.segmentacion.segmentation import CROP, build_model, load_patches
from pseudomass.schema import NOT_APPLICABLE


def _first_term(raw: str, mapping: dict) -> str:
    """Primer termino de un valor crudo del CSV, mapeado al vocabulario canonico."""
    terms = [t for t in (raw or "").upper().split("-") if t]
    return mapping.get(terms[0], NOT_APPLICABLE) if terms else NOT_APPLICABLE


def _load(config_path, model_name):
    import pandas as pd
    import torch

    from pseudomass.config import Paths, load_yaml

    config = load_yaml(config_path)
    paths = Paths.load()
    experiment_dir = paths.outputs / "experiments" / config["name"]
    run_dir = experiment_dir / model_name
    split = pd.read_csv(experiment_dir / "split.csv", dtype=str, keep_default_na=False)
    split["shape"] = split.mass_shape.map(lambda v: _first_term(v, SHAPE_MAP))
    split["margin"] = split.mass_margin.map(lambda v: _first_term(v, MARGIN_MAP))
    split["malignant"] = split.pathology.map(
        lambda v: "malignant" if PATHOLOGY_MAP.get(v.upper()) == "malignant" else "benign"
    )
    spec = next(m for m in config["models"] if m["name"] == model_name)
    model = build_model(spec | {"weights": None})
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    return config, paths.datasets[config["patches"]], run_dir, split, model.eval()


def _center(array: np.ndarray) -> np.ndarray:
    o = (array.shape[-1] - CROP) // 2
    return array[..., o : o + CROP, o : o + CROP]


# --- 1. donde falla -------------------------------------------------------
def breakdown(config_path, model_name: str):
    """Dice de prueba desglosado por las propiedades de la masa."""
    import pandas as pd

    _, patch_dir, run_dir, split, _ = _load(config_path, model_name)
    scores = pd.read_csv(run_dir / "test_per_lesion.csv").merge(split, on="lesion_id")
    built = pd.read_csv(patch_dir / "_patches.csv")
    scores = scores.merge(built[["lesion_id", "window_side_px"]], on="lesion_id")
    # El lado de la ventana es 3 veces el lado mayor de la masa, en pixeles de la
    # mamografia original: sirve como medida de tamano.
    scores["size"] = pd.qcut(scores.window_side_px / 3, 3, labels=["pequena", "mediana", "grande"])
    rows = []
    for column in ("margin", "shape", "subtlety", "malignant", "breast_density", "size"):
        for value, group in scores.groupby(column, observed=True):
            rows.append({"factor": column, "value": value, "n": len(group),
                         "dice_mean": round(group.dice.mean(), 3),
                         "dice_median": round(group.dice.median(), 3),
                         "below_0.5": round((group.dice < 0.5).mean(), 3)})
    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "breakdown.csv", index=False)
    return table


# --- 2. en que se apoya ---------------------------------------------------
def explain(config_path, model_name: str, device: str = "cuda", figure_rows: int = 8):
    """Mapas de explicacion sobre todo el conjunto de prueba y figura de ejemplos."""
    import pandas as pd
    import torch

    from pseudomass.evaluacion.explain import occlusion_map, seg_grad_cam, zone_shares

    _, patch_dir, run_dir, split, model = _load(config_path, model_name)
    model = model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    test = split[split.split == "test"].reset_index(drop=True)
    images, unions, _ = load_patches(patch_dir, test.lesion_id)
    images, unions = _center(images), _center(unions)
    scores = pd.read_csv(run_dir / "test_per_lesion.csv").set_index("lesion_id").dice

    layers = {"gradcam_encoder": model.encoder.layer4, "gradcam_decoder": model.decoder.blocks[-2]}
    rows, kept = [], {}
    order = scores.sort_values()
    picks = list(order.index[np.linspace(0, len(order) - 1, figure_rows).round().astype(int)])
    for i, lesion_id in enumerate(test.lesion_id):
        tensor = torch.from_numpy(images[i].astype(np.float32) / 65535.0)[None, None].to(device)
        maps = {name: seg_grad_cam(model, tensor, layer) for name, layer in layers.items()}
        maps["occlusion"] = occlusion_map(model, tensor)
        with torch.no_grad():
            prediction = (torch.sigmoid(model(tensor)) > 0.5)[0, 0].cpu().numpy()
        row = {"lesion_id": lesion_id, "dice": float(scores[lesion_id])}
        for name, heatmap in maps.items():
            row |= {f"{name}_{k}": v for k, v in zone_shares(heatmap, unions[i] > 0).items()}
        rows.append(row)
        if lesion_id in picks:
            kept[lesion_id] = (images[i], unions[i] > 0, prediction, maps)
    frame = pd.DataFrame(rows)
    frame.to_csv(run_dir / "explain_zones.csv", index=False)

    summary = {}
    for name in ("gradcam_encoder", "gradcam_decoder", "occlusion"):
        summary[name] = {zone: {"share": round(float(frame[f"{name}_{zone}_share"].mean()), 3),
                                "area": round(float(frame[f"{name}_{zone}_area"].mean()), 3),
                                "density": round(float(frame[f"{name}_{zone}_density"].mean()), 2)}
                         for zone in ("interior", "border", "exterior")}
    (run_dir / "explain_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _figure(kept, picks, scores, run_dir / "explain_examples.png")
    return summary


def _figure(kept: dict, picks: list, scores, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = ["mamografia", "anotada (verde) y predicha (rojo)", "Seg-Grad-CAM codificador",
              "Seg-Grad-CAM decodificador", "oclusion"]
    fig, axes = plt.subplots(len(picks), 5, figsize=(15, 3 * len(picks)))
    for r, lesion_id in enumerate(picks):
        image, target, prediction, maps = kept[lesion_id]
        for c in range(5):
            ax = axes[r, c]
            ax.imshow(image, cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=10)
        axes[r, 0].set_ylabel(f"{lesion_id}\nDice {scores[lesion_id]:.2f}", fontsize=8)
        axes[r, 1].contour(target, levels=[0.5], colors="lime", linewidths=1.2)
        if prediction.any():
            axes[r, 1].contour(prediction, levels=[0.5], colors="red", linewidths=1.2)
        for c, name in enumerate(("gradcam_encoder", "gradcam_decoder", "occlusion"), start=2):
            axes[r, c].imshow(maps[name], cmap="inferno", alpha=0.55, vmin=0, vmax=1)
            axes[r, c].contour(target, levels=[0.5], colors="lime", linewidths=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --- 3. cuanta informacion conserva cada representacion --------------------
def _central_component(mask: np.ndarray) -> np.ndarray:
    """De una mascara predicha, la componente que mas ocupa la zona central."""
    from scipy import ndimage

    labels, count = ndimage.label(mask)
    if count == 0:
        return mask
    quarter = mask.shape[0] // 4
    centre = labels[quarter:-quarter, quarter:-quarter]
    votes = np.bincount(centre.ravel(), minlength=count + 1)[1:]
    if votes.max() == 0:
        votes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    return labels == (int(votes.argmax()) + 1)


def _handcrafted(job):
    from pseudomass.caracteristicas import build

    image, mask = job
    if not mask.any():
        return None
    return build("shape_texture").extract(image.astype(np.float32) / 65535.0, mask)


def _handcrafted_matrix(images, masks, workers: int = 32) -> np.ndarray:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        vectors = list(pool.map(_handcrafted, zip(images, masks), chunksize=8))
    dim = next(len(v) for v in vectors if v is not None)
    return np.stack([v if v is not None else np.full(dim, np.nan) for v in vectors])


def _encoder_embeddings(model, images, masks, device) -> np.ndarray:
    """Embedding del codificador del segmentador, promediado dentro de la mascara.

    Se toman los dos ultimos niveles del codificador y en cada uno se promedian
    las activaciones solo donde hay masa (*masked average pooling*). Con
    `masks=None` se promedia la ventana entera, que es la variante sin mascara.
    """
    import torch
    import torch.nn.functional as F

    out = []
    with torch.no_grad():
        for start in range(0, len(images), 32):
            batch = torch.from_numpy(images[start : start + 32].astype(np.float32) / 65535.0)
            features = model.encoder(batch[:, None].to(device))[-2:]
            if masks is None:
                pooled = [f.mean(dim=(2, 3)) for f in features]
            else:
                weight = torch.from_numpy(masks[start : start + 32].astype(np.float32))[:, None]
                pooled = []
                for f in features:
                    w = F.interpolate(weight.to(device), size=f.shape[-2:], mode="area")
                    w = torch.where(w.sum(dim=(2, 3), keepdim=True) > 0, w, torch.ones_like(w))
                    pooled.append((f * w).sum(dim=(2, 3)) / w.sum(dim=(2, 3)))
            out.append(torch.cat(pooled, dim=1).cpu().numpy())
    return np.concatenate(out)


def _score(train_x, train_y, test_x, test_y, seed: int, resamples: int = 1000) -> dict:
    """Sonda lineal: exactitud balanceada y F1 macro, con intervalo por bootstrap."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    probe = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced", C=0.1),
    )
    probe.fit(train_x, train_y)
    predicted = probe.predict(test_x)
    rng = np.random.default_rng(seed)
    samples = []
    with warnings.catch_warnings():
        # Un remuestreo puede dejar fuera una clase minoritaria; sklearn avisa cada vez.
        warnings.simplefilter("ignore")
        for _ in range(resamples):
            pick = rng.integers(0, len(test_y), len(test_y))
            samples.append(balanced_accuracy_score(test_y[pick], predicted[pick]))
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"balanced_accuracy": round(float(balanced_accuracy_score(test_y, predicted)), 3),
            "ci95_low": round(float(low), 3), "ci95_high": round(float(high), 3),
            "macro_f1": round(float(f1_score(test_y, predicted, average="macro")), 3)}


def probe(config_path, model_name: str, device: str = "cuda"):
    """Compara representaciones de la masa por lo que dejan leer de forma y margen."""
    import pandas as pd

    config, patch_dir, run_dir, split, model = _load(config_path, model_name)
    model = model.to(device)
    seed = int(config["seed"])
    train = split[split.split != "test"].reset_index(drop=True)
    test = split[split.split == "test"].reset_index(drop=True)

    train_images, _, train_masks = load_patches(patch_dir, train.lesion_id)
    test_images, _, test_masks = load_patches(patch_dir, test.lesion_id)
    train_images, train_masks = _center(train_images), _center(train_masks) > 0
    test_images, test_masks = _center(test_images), _center(test_masks) > 0
    predicted = np.stack([_central_component(p > 127) for p in np.load(run_dir / "test_prob.npy")])
    empty = int((~predicted.any(axis=(1, 2))).sum())

    # Cada representacion: (matriz de entrenamiento, prueba con mascara anotada,
    # prueba con mascara predicha). El clasificador se entrena siempre con la
    # anotada; cambiar solo la de prueba mide lo que cuesta no tenerla.
    representations = {
        "handcrafted (forma+margen+textura)": (
            _handcrafted_matrix(train_images, train_masks),
            _handcrafted_matrix(test_images, test_masks),
            _handcrafted_matrix(test_images, predicted),
        ),
        "embedding del segmentador, dentro de la mascara": (
            _encoder_embeddings(model, train_images, train_masks, device),
            _encoder_embeddings(model, test_images, test_masks, device),
            _encoder_embeddings(model, test_images, predicted, device),
        ),
        "embedding del segmentador, ventana entera": (
            _encoder_embeddings(model, train_images, None, device),
            _encoder_embeddings(model, test_images, None, device),
            None,
        ),
    }
    hand = representations["handcrafted (forma+margen+textura)"]
    deep = representations["embedding del segmentador, dentro de la mascara"]
    representations["handcrafted + embedding"] = tuple(
        np.hstack([a, b]) for a, b in zip(hand, deep)
    )

    rows = []
    for target in ("shape", "margin", "malignant"):
        keep_train = (train[target] != NOT_APPLICABLE).to_numpy()
        keep_test = (test[target] != NOT_APPLICABLE).to_numpy()
        y_train, y_test = train[target].to_numpy()[keep_train], test[target].to_numpy()[keep_test]
        classes = sorted(set(y_train))
        for name, (x_train, x_gt, x_pred) in representations.items():
            for source, x_test in (("anotada", x_gt), ("predicha", x_pred)):
                if x_test is None:
                    continue
                rows.append({"target": target, "classes": len(classes), "chance": round(1 / len(classes), 3),
                             "representation": name, "dim": x_train.shape[1], "test_mask": source,
                             "n_train": int(keep_train.sum()), "n_test": int(keep_test.sum()),
                             **_score(x_train[keep_train], y_train, x_test[keep_test], y_test, seed)})
    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "probe.csv", index=False)
    (run_dir / "probe_notes.json").write_text(
        json.dumps({"test_predictions_without_any_mask": empty, "n_test": len(test)}, indent=2),
        encoding="utf-8",
    )
    return table


# --- 4. se sostiene fuera de CBIS-DDSM? -----------------------------------
def _bbox(mask: np.ndarray):
    rows, cols = np.where(mask)
    return rows.min(), cols.min(), rows.max() + 1, cols.max() + 1


def _box_agreement(predicted: np.ndarray, box: tuple) -> dict:
    """Compara una mascara predicha con una caja anotada (fila0, col0, fila1, col1)."""
    inside = np.zeros_like(predicted)
    inside[box[0] : box[2], box[1] : box[3]] = True
    if not predicted.any():
        return {"empty": True, "box_iou": 0.0, "inside_box": 0.0, "box_fill": 0.0}
    p = _bbox(predicted)
    height = max(0, min(p[2], box[2]) - max(p[0], box[0]))
    width = max(0, min(p[3], box[3]) - max(p[1], box[1]))
    area_p = (p[2] - p[0]) * (p[3] - p[1])
    area_b = (box[2] - box[0]) * (box[3] - box[1])
    intersection = height * width
    return {
        "empty": False,
        "box_iou": intersection / float(area_p + area_b - intersection),
        "inside_box": float((predicted & inside).sum()) / float(predicted.sum()),
        "box_fill": float((predicted & inside).sum()) / float(area_b),
    }


def _vindr_patch(job):
    """Ventana alrededor de una caja de VinDr, construida igual que las de CBIS-DDSM."""
    import cv2
    import pydicom
    from pydicom.pixels import apply_voi_lut

    from pseudomass.datos.patches import _crop, _normalise

    path, box, size, context = job
    dataset = pydicom.dcmread(path)
    image = apply_voi_lut(dataset.pixel_array, dataset).astype(np.float32)
    if dataset.PhotometricInterpretation == "MONOCHROME1":
        image = image.max() - image  # en MONOCHROME1 el tejido denso viene oscuro
    r0, c0, r1, c1 = box
    side = max(int(round(max(r1 - r0, c1 - c0) * context)), 64)
    top, left = (r0 + r1) // 2 - side // 2, (c0 + c1) // 2 - side // 2
    patch = cv2.resize(_crop(_normalise(image), top, left, side), (size, size),
                       interpolation=cv2.INTER_AREA)
    scale = size / side
    local = tuple(int(round((v - o) * scale)) for v, o in zip(box, (top, left, top, left)))
    return (patch * 65535.0).astype(np.uint16), local


def vindr_shift(config_path, model_name: str, device: str = "cuda", workers: int = 32):
    """Aplica el segmentador entrenado en CBIS-DDSM a las masas de VinDr-Mammo.

    CBIS-DDSM es pelicula digitalizada de los anos noventa; VinDr-Mammo es
    mamografia digital directa, como la de un centro actual. VinDr no trae
    mascaras, solo cajas, asi que no se puede medir Dice. Lo que si se puede
    medir es si la mascara predicha es coherente con la caja del radiologo. Para
    tener con que comparar, las mismas medidas se calculan en la prueba de
    CBIS-DDSM usando la caja de la mascara anotada.
    """
    import pandas as pd
    import torch

    from pseudomass.config import Paths

    _, patch_dir, run_dir, split, model = _load(config_path, model_name)
    model = model.to(device)

    def segment(images: np.ndarray) -> np.ndarray:
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(images), 32):
                batch = torch.from_numpy(images[start : start + 32].astype(np.float32) / 65535.0)
                out.append((torch.sigmoid(model(batch[:, None].to(device)).float()) > 0.5)
                           .cpu().numpy()[:, 0])
        return np.stack([_central_component(m) for m in np.concatenate(out)])

    # Referencia: prueba de CBIS-DDSM, con la caja de la mascara anotada.
    test = split[split.split == "test"]
    images, _, masks = load_patches(patch_dir, test.lesion_id)
    predicted = segment(_center(images))
    rows = [{"dataset": "cbis_ddsm (prueba)", **_box_agreement(p, _bbox(m))}
            for p, m in zip(predicted, _center(masks) > 0)]

    root = Paths.load().dataset("vindr_mammo")
    findings = pd.read_csv(root / "finding_annotations.csv")
    findings = findings[findings.finding_categories.str.contains("Mass")]
    findings = findings.assign(
        path=[str(root / "images" / s / f"{i}.dicom") for s, i in zip(findings.study_id, findings.image_id)]
    )
    findings = findings[findings.path.map(lambda p: Path(p).exists())].reset_index(drop=True)
    jobs = [(r.path, (int(r.ymin), int(r.xmin), int(r.ymax), int(r.xmax)), 768, 3.0)
            for r in findings.itertuples()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        built = list(pool.map(_vindr_patch, jobs, chunksize=4))
    offset = (768 - CROP) // 2
    vindr_images = _center(np.stack([b[0] for b in built]))
    boxes = [tuple(v - offset for v in b[1]) for b in built]
    vindr_predicted = segment(vindr_images)
    rows += [{"dataset": "vindr_mammo", **_box_agreement(p, b)} for p, b in zip(vindr_predicted, boxes)]

    frame = pd.DataFrame(rows)
    frame.to_csv(run_dir / "vindr_shift_per_lesion.csv", index=False)
    np.savez_compressed(run_dir / "vindr_shift_examples.npz", images=vindr_images[:24],
                        predicted=vindr_predicted[:24], boxes=np.array(boxes[:24]))
    summary = frame.groupby("dataset").agg(
        n=("empty", "size"), sin_prediccion=("empty", "mean"), box_iou_mediana=("box_iou", "median"),
        box_iou_media=("box_iou", "mean"), dentro_de_la_caja=("inside_box", "mean"),
        llenado_de_la_caja=("box_fill", "mean"),
    ).round(3)
    summary.to_csv(run_dir / "vindr_shift.csv")
    return summary


# --- 5. cuanto del Dice es merito del modelo? ------------------------------
def prior_control(config_path, model_names: list[str], device: str = "cuda"):
    """Compara cada modelo con una linea base que no mira la imagen.

    En el escenario a nivel de ROI la ventana se construye a partir de la caja
    de la masa, asi que la masa esta siempre centrada y ocupa siempre un tercio
    del parche. Un circulo centrado de ese diametro, que no mira un solo pixel,
    ya acierta buena parte de la mascara. Sin ese numero al lado, un Dice alto
    no dice cuanto aprendio el modelo.

    Se mide en dos condiciones: con la masa centrada, que es la evaluacion
    habitual, y desplazando la ventana al azar, donde el circulo centrado deja
    de servir y solo se sostiene un modelo que de verdad localiza la masa.
    """
    import pandas as pd
    import torch

    config, patch_dir, _, split, _ = _load(config_path, model_names[0])
    test = split[split.split == "test"]
    images, unions, _ = load_patches(patch_dir, test.lesion_id)
    margin = images.shape[-1] - CROP
    rng = np.random.default_rng(int(config["seed"]))
    offsets = {"centrada": np.full((len(images), 2), margin // 2),
               "desplazada": rng.integers(0, margin + 1, size=(len(images), 2))}
    rows_, cols_ = np.ogrid[:CROP, :CROP]
    circle = (rows_ - CROP / 2) ** 2 + (cols_ - CROP / 2) ** 2 <= (images.shape[-1] / 6) ** 2

    rows = []
    for condition, offset in offsets.items():
        crops = np.stack([i[t : t + CROP, l : l + CROP] for i, (t, l) in zip(images, offset)])
        targets = np.stack([u[t : t + CROP, l : l + CROP] for u, (t, l) in zip(unions, offset)]) > 0
        scores = {"circulo centrado, sin mirar la imagen": [circle] * len(crops)}
        for name in model_names:
            model = _load(config_path, name)[4].to(device)
            out = []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for start in range(0, len(crops), 32):
                    batch = torch.from_numpy(crops[start : start + 32].astype(np.float32) / 65535.0)
                    out.append((torch.sigmoid(model(batch[:, None].to(device)).float()) > 0.5)
                               .cpu().numpy()[:, 0])
            scores[name] = np.concatenate(out)
        for name, predicted in scores.items():
            dice = [2.0 * (p & t).sum() / max(p.sum() + t.sum(), 1) for p, t in zip(predicted, targets)]
            rows.append({"condicion": condition, "modelo": name,
                         "dice_medio": round(float(np.mean(dice)), 3),
                         "dice_mediana": round(float(np.median(dice)), 3)})
    table = pd.DataFrame(rows)
    table.to_csv(_load(config_path, model_names[0])[2].parent / "prior_control.csv", index=False)
    return table
