"""Parches de entrenamiento: una ventana cuadrada alrededor de cada masa.

Este es el escenario **a nivel de ROI**, el mas comun en la literatura de
segmentacion de masas: se asume que algo (un detector, o el radiologo) ya dijo
donde esta la masa, y el modelo solo tiene que delinearla. Es mas facil que
segmentar la mamografia entera y hay que declararlo siempre que se cite un Dice
obtenido asi. La caja que aqui sale de la anotacion saldra del detector cuando
exista, y la diferencia entre ambos resultados es lo que cuesta no tener una
localizacion perfecta.

Como se construye cada parche:

*   La ventana es un cuadrado centrado en la caja de la mascara, de lado
    `context` veces el lado mayor de la caja. Con `context=3` la masa ocupa
    alrededor de un tercio del parche y queda margen para que el entrenamiento
    recorte al azar una subventana (asi la masa no esta siempre centrada).
*   Donde la ventana se sale de la mamografia se rellena con cero, que es el
    valor del fondo.
*   Se reescala a `size` x `size`: la imagen por area, la mascara por vecino
    mas cercano para que siga siendo binaria.
*   La intensidad se normaliza con los percentiles 1 y 99,5 de la zona de mama
    de la mamografia completa, no del parche: asi dos parches de la misma
    imagen comparten escala, y un par de pixeles saturados no aplastan el
    contraste.
*   La mascara objetivo es la **union de todas las masas de la imagen** que
    caigan en la ventana. Si no, una segunda masa visible en el parche contaria
    como fondo y se penalizaria al modelo por acertarla.

Cada parche se guarda como `.npz` con la imagen en uint16, la mascara de la
lesion, la mascara union y la geometria necesaria para volver a coordenadas de
la mamografia original.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def _read(path: str) -> np.ndarray:
    import pydicom

    return pydicom.dcmread(path).pixel_array


def _normalise(image: np.ndarray) -> np.ndarray:
    """Lleva la mamografia a [0, 1] usando percentiles de la zona de mama."""
    image = image.astype(np.float32)
    sample = image[::8, ::8]
    breast = sample[sample > sample.min()]
    if breast.size < 100:
        breast = sample.ravel()
    lo, hi = np.percentile(breast, [1.0, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((image - lo) / (hi - lo), 0.0, 1.0)


def _window(mask: np.ndarray, context: float) -> tuple[int, int, int]:
    """(fila, columna, lado) de la ventana cuadrada alrededor de la mascara."""
    rows, cols = np.where(mask)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    side = int(round(max(r1 - r0, c1 - c0) * context))
    side = max(side, 64)
    return int((r0 + r1) // 2 - side // 2), int((c0 + c1) // 2 - side // 2), side


def _crop(array: np.ndarray, top: int, left: int, side: int) -> np.ndarray:
    """Recorta rellenando con cero lo que caiga fuera de la imagen."""
    out = np.zeros((side, side), dtype=array.dtype)
    r0, c0 = max(top, 0), max(left, 0)
    r1, c1 = min(top + side, array.shape[0]), min(left + side, array.shape[1])
    if r1 > r0 and c1 > c0:
        out[r0 - top : r1 - top, c0 - left : c1 - left] = array[r0:r1, c0:c1]
    return out


def _build_image(job: tuple) -> list[dict]:
    """Procesa todas las masas de una mamografia. Devuelve una ficha por masa."""
    import cv2

    image_path, lesions, out_dir, size, context = job
    out_dir = Path(out_dir)
    results = []
    try:
        image = _read(image_path)
    except Exception as exc:  # noqa: BLE001
        return [{"lesion_id": l["lesion_id"], "problem": f"imagen ilegible: {exc}"} for l in lesions]
    normalised = _normalise(image)

    masks = {}
    for lesion in lesions:
        try:
            mask = _read(lesion["mask_path"])
        except Exception as exc:  # noqa: BLE001
            results.append({"lesion_id": lesion["lesion_id"], "problem": f"mascara ilegible: {exc}"})
            continue
        values = np.unique(mask[::4, ::4])
        if len(values) > 2:
            results.append(
                {"lesion_id": lesion["lesion_id"],
                 "problem": f"la mascara no es binaria ({len(values)} valores): es el recorte"}
            )
            continue
        mask = mask > 0
        if mask.shape != image.shape:
            mask = cv2.resize(
                mask.astype(np.uint8), (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        if not mask.any():
            results.append({"lesion_id": lesion["lesion_id"], "problem": "mascara vacia"})
            continue
        masks[lesion["lesion_id"]] = mask

    if not masks:
        return results
    union = np.any(np.stack(list(masks.values())), axis=0)

    for lesion_id, mask in masks.items():
        top, left, side = _window(mask, context)
        patch = cv2.resize(_crop(normalised, top, left, side), (size, size),
                           interpolation=cv2.INTER_AREA)
        patch_mask = cv2.resize(_crop(mask.astype(np.uint8), top, left, side), (size, size),
                                interpolation=cv2.INTER_NEAREST)
        patch_union = cv2.resize(_crop(union.astype(np.uint8), top, left, side), (size, size),
                                 interpolation=cv2.INTER_NEAREST)
        np.savez_compressed(
            out_dir / f"{lesion_id}.npz",
            image=(patch * 65535.0).astype(np.uint16),
            mask=patch_mask,
            union=patch_union,
            window=np.array([top, left, side], dtype=np.int64),
            image_shape=np.array(image.shape, dtype=np.int64),
        )
        results.append(
            {
                "lesion_id": lesion_id,
                "problem": "",
                "window_side_px": side,
                "mask_area_px": int(mask.sum()),
                "mask_area_fraction": float(mask.mean()),
            }
        )
    return results


def build_patches(index_csv: str | Path, out_dir: str | Path, size: int = 768,
                  context: float = 3.0, workers: int = 32):
    """Construye los parches de todas las masas utilizables del indice."""
    import pandas as pd

    index = pd.read_csv(index_csv, dtype=str, keep_default_na=False)
    index = index[index["usable"] == "True"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        (image_path, group[["lesion_id", "mask_path"]].to_dict("records"), str(out_dir), size, context)
        for image_path, group in index.groupby("image_path")
    ]
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(_build_image, jobs, chunksize=4):
            rows.extend(result)
    report = pd.DataFrame(rows)
    report.to_csv(out_dir / "_patches.csv", index=False)
    return report
