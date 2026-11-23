"""Grupo de detectores ya entrenados, solo con las predicciones de **validacion**.

La prueba oficial esta bloqueada (regla 1): este modulo nunca lee las claves `test|...` de los .npz.
Cada miembro es una lista (una por imagen) de vistas (original y espejo); cada vista tiene
`boxes` (cache px, 1.536) y `scores`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

HOME = Path("/home/pdjarrin/ProyectoIntegrador")
FRCNN_DIR = HOME / "BreastMassFeatureExtraction/outputs/experiments/exp020_conjunto_final/predicciones"
ULTRA_DIR = HOME / "TESIS/DETECTOR/outputs/predicciones"


def member_files() -> dict[str, Path]:
    files = {f"frcnn:{f.stem[:-4]}": f for f in sorted(FRCNN_DIR.glob("*_tta.npz"))}
    files |= {f"ultra:{f.stem[:-4]}": f for f in sorted(ULTRA_DIR.glob("*_tta.npz"))}
    return files


def family(name: str) -> str:
    return name.split(":")[1].split("_")[0] if name.startswith("ultra") else "frcnn"


def load_val(path: Path, top_k: int = 60) -> list[list[dict]]:
    """Vistas de validacion de un miembro; se conservan las `top_k` cajas de mayor puntuacion por vista."""
    data = np.load(path)
    out: dict = {}
    for key in data.files:
        if not key.startswith("val|"):  # regla 1: nunca se toca la prueba
            continue
        _, i, v, field = key.split("|")
        out.setdefault(int(i), {}).setdefault(int(v), {})[field] = data[key]
    images = []
    for _, views in sorted(out.items()):
        row = []
        for _, view in sorted(views.items()):
            order = np.argsort(-view["scores"])[:top_k]
            row.append({"boxes": view["boxes"][order].astype(np.float32), "scores": view["scores"][order].astype(np.float32)})
        images.append(row)
    return images


class Pool:
    """Predicciones de validacion de todos los miembros, GT y pliegues por paciente."""

    def __init__(self, top_k: int = 60, folds: int = 5, seed: int = 0):
        from detmax import data

        self.names = list(member_files())
        self.preds = {n: load_val(f, top_k) for n, f in member_files().items()}
        _, rows = data.rows("val")
        self.rows = rows
        self.gts = data.gts("val")
        self.n_images = len(self.gts)
        for n, m in self.preds.items():
            if len(m) != self.n_images:
                raise RuntimeError(f"{n}: {len(m)} imagenes, se esperaban {self.n_images}")
        patients = sorted({r["study_id"] for r in rows})
        rng = np.random.default_rng(seed)
        rng.shuffle(patients)
        fold_of = {p: i % folds for i, p in enumerate(patients)}
        self.fold = np.array([fold_of[r["study_id"]] for r in rows])
        self.folds = folds
        self._platt: dict = {}

    def platt(self, name: str, idx: tuple[int, ...]) -> tuple[float, float]:
        """(a, b) de sigmoid(a*logit(s)+b) ajustados en las imagenes `idx`."""
        key = (name, idx)
        if key not in self._platt:
            from sklearn.linear_model import LogisticRegression

            from detmax import metrics as M

            x, y = [], []
            for i in idx:
                g = self.gts[i]
                for v in self.preds[name][i]:
                    s = np.clip(v["scores"], 1e-4, 1 - 1e-4)
                    hit = M.box_iou(v["boxes"], g).max(1) >= 0.5 if len(g) and len(s) else np.zeros(len(s), bool)
                    x.append(np.log(s / (1 - s)))
                    y.append(hit)
            x, y = np.concatenate(x)[:, None], np.concatenate(y)
            if y.sum() < 5:
                self._platt[key] = (1.0, 0.0)
            else:
                lr = LogisticRegression(C=1e3).fit(x, y)
                self._platt[key] = (float(lr.coef_[0, 0]), float(lr.intercept_[0]))
        return self._platt[key]
