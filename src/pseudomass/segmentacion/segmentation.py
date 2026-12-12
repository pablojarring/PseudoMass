"""Entrenamiento y evaluacion de segmentadores de masa sobre parches.

Todo lo que cambia un resultado entra por el YAML del experimento: arquitectura,
codificador, tamano de entrada, semilla, epocas. Este modulo solo ejecuta.

Tres decisiones que conviene entender antes de leer los numeros:

*   **Particion.** Se respeta la particion oficial de CBIS-DDSM para la prueba,
    de modo que los resultados sean comparables con los publicados. El conjunto
    de validacion se saca del de entrenamiento **agrupando por paciente**: las
    dos vistas de una misma mujer nunca quedan a ambos lados.

*   **Seleccion de modelo.** Se guarda la epoca con mejor Dice de validacion y
    es esa la que se mide en prueba. El conjunto de prueba no interviene en
    ninguna decision.

*   **Metrica por lesion.** El Dice se calcula masa a masa y luego se promedia.
    Calcularlo sobre todos los pixeles juntos deja que las masas grandes
    dominen y esconde los fallos en las pequenas, que son las dificiles.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

CROP = 512  # lado de la ventana que ve el modelo, dentro del parche de 768


# --- datos ----------------------------------------------------------------
def patient_split(index, val_fraction: float, seed: int):
    """Anade la columna `split` (train/val/test) agrupando la validacion por paciente."""
    from sklearn.model_selection import GroupShuffleSplit

    index = index.copy()
    index["split"] = index["official_split"]
    train = index[index["official_split"] == "train"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    _, val_idx = next(splitter.split(train, groups=train["patient_id"]))
    index.loc[train.index[val_idx], "split"] = "val"
    leaked = set(index[index.split == "train"].patient_id) & set(index[index.split != "train"].patient_id)
    if leaked:
        raise RuntimeError(f"{len(leaked)} pacientes aparecen en entrenamiento y fuera de el.")
    return index


def load_patches(patch_dir: Path, lesion_ids) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carga en memoria imagen, mascara union y mascara de la lesion de cada parche."""
    images, unions, masks = [], [], []
    for lesion_id in lesion_ids:
        with np.load(patch_dir / f"{lesion_id}.npz") as data:
            images.append(data["image"])
            unions.append(data["union"])
            masks.append(data["mask"])
    return np.stack(images), np.stack(unions), np.stack(masks)


class PatchDataset:
    """Parches en memoria. En entrenamiento recorta y aumenta; en evaluacion, centra."""

    def __init__(self, images, targets, train: bool, seed: int = 0):
        self.images, self.targets, self.train = images, targets, train
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        import torch

        image, target = self.images[i], self.targets[i]
        margin = image.shape[0] - CROP
        if self.train:
            # La masa ocupa el tercio central del parche, asi que cualquier
            # desplazamiento en [0, margin] la deja entera dentro de la ventana.
            top, left = self.rng.integers(0, margin + 1, size=2)
        else:
            top = left = margin // 2
        image = image[top : top + CROP, left : left + CROP].astype(np.float32) / 65535.0
        target = target[top : top + CROP, left : left + CROP].astype(np.float32)
        if self.train:
            k = int(self.rng.integers(0, 4))
            image, target = np.rot90(image, k), np.rot90(target, k)
            if self.rng.random() < 0.5:
                image, target = image[:, ::-1], target[:, ::-1]
            # Gamma y ganancia: imitan diferencias de exposicion y de escaner.
            image = np.clip(image ** self.rng.uniform(0.7, 1.4) * self.rng.uniform(0.9, 1.1), 0, 1)
        return (
            torch.from_numpy(np.ascontiguousarray(image))[None],
            torch.from_numpy(np.ascontiguousarray(target))[None],
        )


# --- modelo y metricas ----------------------------------------------------
def build_model(spec: dict):
    import segmentation_models_pytorch as smp

    return smp.create_model(
        spec["arch"],
        encoder_name=spec["encoder"],
        encoder_weights=spec.get("weights", "imagenet"),
        in_channels=1,
        classes=1,
    )


def dice_iou(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Dice e IoU de dos mascaras booleanas. Dos mascaras vacias cuentan como acierto."""
    intersection = float(np.logical_and(pred, target).sum())
    total = float(pred.sum() + target.sum())
    if total == 0:
        return 1.0, 1.0
    return 2 * intersection / total, intersection / (total - intersection)


def _loss(logits, target):
    """Entropia cruzada mas Dice blando.

    La entropia cruzada da gradiente estable pixel a pixel; el Dice compensa que
    la masa es minoria frente al fondo y optimiza directamente lo que se mide.
    """
    import torch
    import torch.nn.functional as F

    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = torch.sigmoid(logits)
    dims = (1, 2, 3)
    inter = (prob * target).sum(dims)
    dice = 1 - (2 * inter + 1) / (prob.sum(dims) + target.sum(dims) + 1)
    return bce + dice.mean()


def predict(model, dataset, device, batch_size: int = 32) -> np.ndarray:
    """Probabilidades por pixel de todo el conjunto, en el orden del dataset."""
    import torch

    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    out = []
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for image, _ in loader:
            out.append(torch.sigmoid(model(image.to(device)).float()).cpu().numpy()[:, 0])
    return np.concatenate(out)


def evaluate(probabilities: np.ndarray, dataset: PatchDataset) -> list[tuple[float, float]]:
    margin = dataset.targets.shape[1] - CROP
    o = margin // 2
    targets = dataset.targets[:, o : o + CROP, o : o + CROP] > 0
    return [dice_iou(p > 0.5, t) for p, t in zip(probabilities, targets)]


# --- una corrida ----------------------------------------------------------
def run(spec: dict, config: dict, index, patch_dir: Path, out_dir: Path, device: str) -> dict:
    """Entrena un modelo, lo selecciona en validacion y lo mide en prueba."""
    import torch

    seed = int(config["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    parts = {}
    for name in ("train", "val", "test"):
        ids = index[index.split == name].lesion_id.tolist()
        images, unions, _ = load_patches(patch_dir, ids)
        parts[name] = (ids, PatchDataset(images, unions, train=(name == "train"), seed=seed))

    training = config["training"]
    loader = torch.utils.data.DataLoader(
        parts["train"][1], batch_size=training["batch_size"], shuffle=True, drop_last=True
    )
    model = build_model(spec).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=training["lr"], weight_decay=1e-4)
    epochs = training["epochs"]
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=training["lr"], total_steps=epochs * len(loader), pct_start=0.1
    )

    history, best, started = [], -1.0, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for image, target in loader:
            image, target = image.to(device), target.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(image)
            loss = _loss(logits.float(), target)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            scheduler.step()
            losses.append(loss.item())
        val = evaluate(predict(model, parts["val"][1], device), parts["val"][1])
        val_dice = float(np.mean([d for d, _ in val]))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_dice": val_dice})
        if val_dice > best:
            best = val_dice
            torch.save(model.state_dict(), out_dir / "best.pt")
        if epoch % 10 == 0 or epoch == 1:
            print(f"  [{spec['name']}] epoca {epoch:3d}  perdida {np.mean(losses):.3f}  "
                  f"dice val {val_dice:.3f}  (mejor {best:.3f})", flush=True)

    import pandas as pd

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))

    summary = {
        "name": spec["name"], "arch": spec["arch"], "encoder": spec["encoder"],
        "weights": spec.get("weights", "imagenet"),
        "parameters_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "train_minutes": round((time.time() - started) / 60, 2),
        "best_epoch": int(max(history, key=lambda h: h["val_dice"])["epoch"]),
        "sizes": {name: len(ids) for name, (ids, _) in parts.items()},
    }
    for name in ("val", "test"):
        ids, dataset = parts[name]
        probabilities = predict(model, dataset, device)
        scores = evaluate(probabilities, dataset)
        frame = pd.DataFrame({"lesion_id": ids, "dice": [d for d, _ in scores],
                              "iou": [i for _, i in scores]})
        frame.to_csv(out_dir / f"{name}_per_lesion.csv", index=False)
        np.save(out_dir / f"{name}_prob.npy", (probabilities * 255).astype(np.uint8))
        summary[f"{name}_dice_mean"] = round(float(frame.dice.mean()), 4)
        summary[f"{name}_dice_median"] = round(float(frame.dice.median()), 4)
        summary[f"{name}_iou_mean"] = round(float(frame.iou.mean()), 4)
        summary[f"{name}_dice_below_0.5"] = round(float((frame.dice < 0.5).mean()), 4)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def particion(config_path: str | Path) -> dict:
    """Escribe `split.csv` de un experimento sin entrenar nada ni leer imagenes. Si ya existe, comprueba que es la misma."""
    import pandas as pd

    from pseudomass.config import Paths, load_yaml

    config, paths = load_yaml(config_path), Paths.load()
    index = _indice_particionado(config, paths.datasets[config["patches"]])
    destino = paths.outputs / "experiments" / config["name"] / "split.csv"
    if destino.exists():
        anterior = pd.read_csv(destino, dtype=str, keep_default_na=False)
        if dict(zip(anterior.lesion_id, anterior.split)) != dict(zip(index.lesion_id, index.split)):
            raise RuntimeError(f"{destino} existe y es otra particion; no se sobrescribe")
    else:
        destino.parent.mkdir(parents=True, exist_ok=True)
        index.to_csv(destino, index=False)
    return {"archivo": str(destino), "masas": index.split.value_counts().to_dict(),
            "pacientes": index.groupby("split").patient_id.nunique().to_dict()}


def _indice_particionado(config: dict, patch_dir: Path):
    import pandas as pd

    index = pd.read_csv(patch_dir / "index.csv", dtype=str, keep_default_na=False)
    built = pd.read_csv(patch_dir / "_patches.csv", dtype=str, keep_default_na=False)
    ok = set(built[built.problem == ""].lesion_id)
    index = index[index.lesion_id.isin(ok)].reset_index(drop=True)
    return patient_split(index, config["split"]["val_fraction"], int(config["seed"]))


def run_experiment(config_path: str | Path, only: str | None = None, device: str = "cuda") -> list[dict]:
    """Ejecuta todos los modelos de un experimento y escribe la tabla comparativa."""
    import pandas as pd

    from pseudomass.config import Paths, load_yaml

    config = load_yaml(config_path)
    paths = Paths.load()
    patch_dir = paths.datasets[config["patches"]]
    experiment_dir = paths.outputs / "experiments" / config["name"]
    experiment_dir.mkdir(parents=True, exist_ok=True)

    index = _indice_particionado(config, patch_dir)
    index.to_csv(experiment_dir / "split.csv", index=False)

    summaries = []
    for spec in config["models"]:
        if only and spec["name"] != only:
            continue
        print(f"== {spec['name']}: {spec['arch']} / {spec['encoder']}", flush=True)
        summaries.append(run(spec, config, index, patch_dir, experiment_dir / spec["name"], device))
    table = experiment_dir / "summary.csv"
    previous = pd.read_csv(table) if table.exists() and only else pd.DataFrame()
    frame = pd.concat([previous, pd.json_normalize(summaries)], ignore_index=True)
    frame.drop_duplicates("name", keep="last").to_csv(table, index=False)
    return summaries


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config")
    parser.add_argument("--only", help="ejecuta solo el modelo con este nombre")
    arguments = parser.parse_args()
    for row in run_experiment(arguments.config, arguments.only):
        print(json.dumps(row, indent=2))
