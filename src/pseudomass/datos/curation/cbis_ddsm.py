"""Curador de CBIS-DDSM.

CBIS-DDSM es el conjunto principal del proyecto porque es el unico candidato
publico que etiqueta forma y margen de cada masa, que son los descriptores que
esta tesis busca recuperar.

    Lee et al., "A curated mammography data set for use in computer-aided
    detection and diagnosis research", Scientific Data 4:170177, 2017.
    doi:10.1038/sdata.2017.177

Ficheros de entrada, tal como los distribuye TCIA:

    mass_case_description_train_set.csv   1318 filas, 691 pacientes
    mass_case_description_test_set.csv     378 filas, 201 pacientes

Columnas (verificadas sobre los ficheros, 2026-09-22):

    patient_id, breast_density, left or right breast, image view,
    abnormality id, abnormality type, mass shape, mass margins,
    assessment, pathology, subtlety,
    image file path, cropped image file path, ROI mask file path

Dos decisiones de mapeo que conviene tener presentes:

*   `ILL_DEFINED` se mapea a `indistinct`. Son el mismo descriptor: DDSM usa la
    nomenclatura previa y el ACR BI-RADS Atlas vigente lo llama indistinct.

*   La columna `mass shape` mezcla formas de masa con otros tipos de hallazgo
    (`ARCHITECTURAL_DISTORTION`, `LYMPH_NODE`, `ASYMMETRIC_BREAST_TISSUE`,
    `FOCAL_ASYMMETRIC_DENSITY`). Esos no son formas: el registro conserva el
    tipo de lesion correspondiente y deja la forma como `n/a`.

Los valores compuestos, del estilo `CIRCUMSCRIBED-ILL_DEFINED`, significan que
el radiologo marco mas de un descriptor. Se conservan tal cual en `notes` y el
campo canonico toma el primer termino. Para quedarte solo con los inequivocos,
filtra despues con `pseudomass.datos.filters.unambiguous_morphology`, en vez de
perder informacion aqui.
"""

from __future__ import annotations

import csv
from pathlib import Path

from pseudomass.datos.curation.base import CurationReport, Curator
from pseudomass.schema import NOT_APPLICABLE, DatasetCapabilities, LesionRecord, VocabularyError

CSV_FILES = {
    "train": "mass_case_description_train_set.csv",
    "test": "mass_case_description_test_set.csv",
}

#: Terminos de `mass shape` que si son formas de masa.
SHAPE_MAP = {
    "OVAL": "oval",
    "ROUND": "round",
    "LOBULATED": "lobulated",
    "IRREGULAR": "irregular",
    "N/A": NOT_APPLICABLE,
    "": NOT_APPLICABLE,
}

#: Terminos de `mass shape` que en realidad nombran otro tipo de hallazgo.
SHAPE_AS_LESION_TYPE = {
    "ARCHITECTURAL_DISTORTION": "architectural_distortion",
    "ASYMMETRIC_BREAST_TISSUE": "asymmetry",
    "FOCAL_ASYMMETRIC_DENSITY": "asymmetry",
    "LYMPH_NODE": "other",
}

MARGIN_MAP = {
    "CIRCUMSCRIBED": "circumscribed",
    "OBSCURED": "obscured",
    "MICROLOBULATED": "microlobulated",
    "ILL_DEFINED": "indistinct",
    "SPICULATED": "spiculated",
    "N/A": NOT_APPLICABLE,
    "": NOT_APPLICABLE,
}

PATHOLOGY_MAP = {
    "MALIGNANT": "malignant",
    "BENIGN": "benign",
    "BENIGN_WITHOUT_CALLBACK": "benign_without_callback",
}

#: CBIS codifica la densidad como 1-4; el atlas vigente usa a-d.
DENSITY_MAP = {"1": "a", "2": "b", "3": "c", "4": "d", "": NOT_APPLICABLE}

LATERALITY_MAP = {"LEFT": "L", "RIGHT": "R"}


def _split_terms(raw: str) -> list[str]:
    return [t for t in (raw or "").strip().upper().split("-") if t]


class CbisDdsmCurator(Curator):
    capabilities = DatasetCapabilities(
        name="cbis_ddsm",
        has_mass_shape=True,
        has_mass_margin=True,
        has_patient_id=True,
        roi_kind="contour",
        has_free_text_report=False,
        bit_depth=16,
        has_pixel_spacing=False,
        citation_key="Lee2017",
        notes=(
            "Digitaliza mamografia de pelicula (SFM), por lo que la adquisicion es "
            "anterior a la de los equipos digitales actuales. Comprobado sobre los "
            "DICOM descargados (2026-10-11): 16 bits, y la cabecera no trae "
            "PixelSpacing ni ImagerPixelSpacing; la resolucion depende del escaner "
            "de cada caso y esta en la documentacion de DDSM."
        ),
    )

    def __init__(self, root, csv_subdir: str = "metadata-csv") -> None:
        super().__init__(root)
        self.csv_dir = self.root / csv_subdir
        if not self.csv_dir.is_dir():
            # TCIA no siempre entrega los CSV en el mismo subdirectorio.
            found = [d for d in self.root.rglob("*") if d.is_dir() and any(
                (d / name).exists() for name in CSV_FILES.values())]
            if not found:
                raise FileNotFoundError(
                    f"No se encontraron los CSV de descripcion de casos bajo {self.root}. "
                    f"Se buscaron: {sorted(CSV_FILES.values())}"
                )
            self.csv_dir = found[0]

    def curate(self) -> tuple[list[LesionRecord], CurationReport]:
        report = CurationReport(dataset="cbis_ddsm")
        records: list[LesionRecord] = []

        for split, filename in CSV_FILES.items():
            path = self.csv_dir / filename
            if not path.exists():
                report.issue(f"falta {filename}; ese split queda fuera")
                continue
            records.extend(self._read_csv(path, split, report))

        report.records = len(records)
        report.images = len({r.image_id for r in records})
        report.patients = len({r.patient_id for r in records if r.patient_id})
        report.tally("mass_shape", (r.mass_shape for r in records))
        report.tally("mass_margin", (r.mass_margin for r in records))
        report.tally("pathology", (r.pathology for r in records))
        report.tally("breast_density", (r.breast_density for r in records))
        report.tally("lesion_type", (r.lesion_type for r in records))
        return records, report

    def _read_csv(self, path: Path, split: str, report: CurationReport) -> list[LesionRecord]:
        out: list[LesionRecord] = []
        with path.open(encoding="utf-8", errors="replace", newline="") as fh:
            for i, row in enumerate(csv.DictReader(fh), start=2):
                row = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
                notes: list[str] = [f"split={split}"]

                shape_terms = _split_terms(row.get("mass shape", ""))
                margin_terms = _split_terms(row.get("mass margins", ""))

                lesion_type = "mass"
                shape = NOT_APPLICABLE
                if shape_terms:
                    head = shape_terms[0]
                    if head in SHAPE_AS_LESION_TYPE:
                        lesion_type = SHAPE_AS_LESION_TYPE[head]
                        notes.append(f"shape_column_was_lesion_type={row.get('mass shape')}")
                    elif head in SHAPE_MAP:
                        shape = SHAPE_MAP[head]
                    else:
                        report.issue(f"{path.name}:{i} forma no mapeada: {head!r}")
                        continue
                    if len(shape_terms) > 1:
                        notes.append(f"shape_raw={row.get('mass shape')}")

                margin = NOT_APPLICABLE
                if margin_terms:
                    head = margin_terms[0]
                    if head in MARGIN_MAP:
                        margin = MARGIN_MAP[head]
                    else:
                        report.issue(f"{path.name}:{i} margen no mapeado: {head!r}")
                        continue
                    if len(margin_terms) > 1:
                        notes.append(f"margin_raw={row.get('mass margins')}")

                assessment = (row.get("assessment") or "").strip()
                pathology_raw = (row.get("pathology") or "").strip().upper()
                if pathology_raw and pathology_raw not in PATHOLOGY_MAP:
                    report.issue(f"{path.name}:{i} patologia no mapeada: {pathology_raw!r}")
                    continue

                image_path = row.get("image file path", "")
                roi_ref = row.get("ROI mask file path") or row.get("cropped image file path") or None

                try:
                    out.append(
                        LesionRecord(
                            dataset="cbis_ddsm",
                            image_id=image_path.split("/")[0] if image_path else f"row{i}",
                            lesion_id=f"{row.get('patient_id','?')}_{split}_{i}",
                            image_path=image_path,
                            patient_id=row.get("patient_id") or None,
                            study_id=None,
                            laterality=LATERALITY_MAP.get(
                                (row.get("left or right breast") or "").upper(), NOT_APPLICABLE
                            ),
                            projection=(row.get("image view") or NOT_APPLICABLE).upper(),
                            lesion_type=lesion_type,
                            mass_shape=shape,
                            mass_margin=margin,
                            breast_density=DENSITY_MAP.get(
                                (row.get("breast_density") or "").strip(), NOT_APPLICABLE
                            ),
                            birads=assessment if assessment else NOT_APPLICABLE,
                            pathology=PATHOLOGY_MAP.get(pathology_raw, "unknown"),
                            roi_kind="contour" if roi_ref else "none",
                            roi_ref=roi_ref,
                            source_row=i,
                            notes="; ".join(notes),
                        )
                    )
                except VocabularyError as exc:
                    report.issue(f"{path.name}:{i} {exc}")
        return out
