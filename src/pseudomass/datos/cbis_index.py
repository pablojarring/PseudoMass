"""Indice de CBIS-DDSM: que fichero es la mamografia y cual la mascara de cada masa.

Los CSV de TCIA dan tres rutas por lesion (imagen completa, recorte, mascara),
pero no sirven tal cual por dos razones comprobadas sobre la descarga:

1.  Los nombres de fichero no coinciden. El CSV dice `000000.dcm` y TCIA entrega
    `00000001.dcm`. Solo son fiables los tres primeros niveles de la ruta
    (PatientID / StudyInstanceUID / SeriesInstanceUID).

2.  En las series de dos imagenes, mascara y recorte comparten carpeta y el
    orden entre ambas no es consistente. Es un defecto conocido de la coleccion.

Asi que se decide por contenido, leyendo solo las cabeceras: dentro de las
carpetas de una lesion, **la mascara es el DICOM de mayor superficie**, porque
tiene el tamano de la mamografia entera mientras que el recorte es una ventana
pequena alrededor de la masa. Que la mascara sea realmente binaria se comprueba
despues, al construir los parches, donde ya hay que leer los pixeles.
"""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from pseudomass.datos.curation.cbis_ddsm import CSV_FILES


@dataclass
class MassEntry:
    """Una masa de CBIS-DDSM con sus ficheros ya resueltos."""

    lesion_id: str       # P_00001_LEFT_CC_1
    image_id: str        # P_00001_LEFT_CC
    patient_id: str
    official_split: str  # train | test, la particion que publica la coleccion
    laterality: str
    view: str
    abnormality_id: int
    mass_shape: str      # valor crudo del CSV
    mass_margin: str     # valor crudo del CSV
    assessment: str
    pathology: str
    subtlety: str
    breast_density: str
    image_path: str | None = None
    mask_path: str | None = None
    image_rows: int = 0
    image_cols: int = 0
    mask_rows: int = 0
    mask_cols: int = 0
    problem: str = ""

    @property
    def usable(self) -> bool:
        return bool(self.image_path and self.mask_path and not self.problem)


def _series_dir(root: Path, csv_path: str) -> Path:
    parts = csv_path.strip().split("/")
    return root.joinpath(*parts[:3])


def _dicom_sizes(directory: Path) -> list[tuple[int, Path, int, int]]:
    """(superficie, ruta, filas, columnas) de cada DICOM de la carpeta, sin leer pixeles."""
    import pydicom

    out = []
    for path in sorted(directory.glob("*.dcm")):
        header = pydicom.dcmread(path, stop_before_pixels=True)
        out.append((int(header.Rows) * int(header.Columns), path, int(header.Rows), int(header.Columns)))
    return out


def _resolve(root: Path, row: dict, split: str) -> MassEntry:
    patient = row["patient_id"].strip()
    side = row["left or right breast"].strip().upper()
    view = row["image view"].strip().upper()
    abnormality = int(row["abnormality id"])
    image_id = f"{patient}_{side}_{view}"
    entry = MassEntry(
        lesion_id=f"{image_id}_{abnormality}",
        image_id=image_id,
        patient_id=patient,
        official_split=split,
        laterality=side,
        view=view,
        abnormality_id=abnormality,
        mass_shape=row["mass shape"].strip(),
        mass_margin=row["mass margins"].strip(),
        assessment=row["assessment"].strip(),
        pathology=row["pathology"].strip(),
        subtlety=row["subtlety"].strip(),
        breast_density=row["breast_density"].strip(),
    )

    image_dir = _series_dir(root, row["image file path"])
    if not image_dir.is_dir():
        entry.problem = "falta la serie de la mamografia"
        return entry
    full = _dicom_sizes(image_dir)
    if len(full) != 1:
        entry.problem = f"la serie de la mamografia trae {len(full)} ficheros"
        return entry
    _, path, rows, cols = full[0]
    entry.image_path, entry.image_rows, entry.image_cols = str(path), rows, cols

    candidates = []
    for key in ("ROI mask file path", "cropped image file path"):
        directory = _series_dir(root, row[key])
        if directory.is_dir():
            candidates.extend(_dicom_sizes(directory))
    if not candidates:
        entry.problem = "falta la serie de la mascara"
        return entry
    _, path, rows, cols = max(candidates, key=lambda c: c[0])
    entry.mask_path, entry.mask_rows, entry.mask_cols = str(path), rows, cols

    # La mascara deberia medir lo mismo que la mamografia. Una diferencia pequena
    # se corrige al reescalar; una grande indica que se cogio el recorte.
    ratio = (rows * cols) / float(entry.image_rows * entry.image_cols)
    if ratio < 0.5:
        entry.problem = f"la mayor imagen de la lesion cubre solo {ratio:.0%} de la mamografia"
    return entry


def build_index(root: str | Path, workers: int = 32) -> list[MassEntry]:
    """Recorre los dos CSV de masas y resuelve los ficheros de cada lesion."""
    root = Path(root)
    jobs = []
    for split, filename in CSV_FILES.items():
        with (root / "metadata-csv" / filename).open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                jobs.append((row, split))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda job: _resolve(root, job[0], job[1]), jobs))


def save_index(entries: list[MassEntry], path: str | Path) -> Path:
    import pandas as pd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(e) | {"usable": e.usable} for e in entries]).to_csv(path, index=False)
    return path
