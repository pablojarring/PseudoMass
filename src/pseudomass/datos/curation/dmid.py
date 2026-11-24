"""Curador de DMID.

DMID es el conjunto de desarrollo e integracion del proyecto, no el de las
mediciones finales. La razon de usarlo es que es el unico candidato publico que
empareja cada mamografia con un informe de radiologo en texto libre, lo que
permite ejercitar el flujo completo. La razon de no usarlo para las mediciones
esta en `capabilities`: no publica identificador de paciente y las imagenes son
de 8 bits sin pixel spacing.

    Oza et al., "Digital mammography dataset for breast cancer diagnosis
    research (DMID) with breast mass segmentation analysis", Biomedical
    Engineering Letters 14(2):317-330, 2024. doi:10.1007/s13534-023-00339-y
    Datos: doi:10.6084/m9.figshare.24522883.v2, licencia CC BY 4.0

Estructura esperada bajo `root`:

    raw/Metadata.xlsx
    extract/tiff/TIFF Images/IMGxxx.tif
    extract/roi/ROI Masks/IMGxxx.tif
    extract/reports/Reports/Imgxxx.txt

Incidencias conocidas, comprobadas sobre la distribucion (2026-09-22):

*   511 ficheros TIFF para 510 mamografias anotadas. El sobrante se llama
    literalmente `IMG279 - COPY`.
*   El campo de anomalia usa veinte grafias para catorce categorias reales, con
    errores de separador (`MISC + CALC`), de orden (`CALC+CIRC`) y de
    transposicion (`ARCH+CLAC`).
*   Tres filas traen el codigo de vista mal formado como `CCLRT`.
*   El tejido de fondo sigue el esquema de MIAS (F, G, D), que **no** es la
    escala de densidad ACR a-d. La densidad ACR se extrae del informe, no de
    esta columna, porque son escalas distintas y mezclarlas seria un error.
*   269 de las 310 imagenes con hallazgo traen mascara; las 41 restantes solo
    tienen centro y radio.
"""

from __future__ import annotations

import re
from pathlib import Path

from pseudomass.datos.curation.base import CurationReport, Curator
from pseudomass.schema import NOT_APPLICABLE, DatasetCapabilities, LesionRecord

FIRST_DATA_ROW = 32
DUPLICATE_IMAGE = "IMG279 - COPY"

#: Erratas observadas en la columna de anomalia.
TOKEN_FIXES = {"CLAC": "CALC"}

#: Los tres tokens de masa de DMID son, en realidad, descriptores de margen.
MARGIN_FROM_TOKEN = {
    "CIRC": "circumscribed",
    "SPIC": "spiculated",
    "MISC": "indistinct",
}

#: Cuando una lesion trae varios margenes hay que quedarse con uno, y el criterio
#: no puede ser alfabetico: `CIRC+SPIC` acabaria etiquetada como circunscrita,
#: que es justo el descriptor opuesto en sospecha. Se toma el mas sospechoso, que
#: es el que gobierna el manejo de la paciente. Las lesiones afectadas quedan
#: marcadas como `multilabel` en `notes` por si un experimento prefiere excluirlas.
MARGIN_PRIORITY = ("SPIC", "MISC", "CIRC")

#: Tokens que nombran otro tipo de hallazgo.
LESION_TYPE_FROM_TOKEN = {
    "CALC": "calcification",
    "ARCH": "architectural_distortion",
    "ASYM": "asymmetry",
    "NORM": "normal",
}

CLASS_MAP = {"B": "benign", "M": "malignant", "N": "unknown", "": NOT_APPLICABLE}

BIRADS_RE = re.compile(r"BIRADS\s*[:\-]?\s*([^\n]+)", re.IGNORECASE)
BIRADS_TOKEN_RE = re.compile(r"\b([0-6][abc]?)\b")
ACR_RE = re.compile(r"ACR\s*([A-D])\b", re.IGNORECASE)


def normalise_abnormality(raw: str) -> list[str]:
    """`'MISC + CALC'`, `'CALC+MISC'` y `'ARCH+CLAC'` producen tokens canonicos."""
    tokens = [t.strip().upper() for t in (raw or "").split("+") if t.strip()]
    return sorted(TOKEN_FIXES.get(t, t) for t in tokens)


def parse_view(view: str) -> tuple[str, str]:
    """`'MLOLT'` produce `('MLO', 'L')`. Devuelve `n/a` si no encaja."""
    v = (view or "").strip().upper()
    for projection in ("MLO", "CC"):
        if v.startswith(projection):
            side = v[len(projection):]
            return projection, {"LT": "L", "RT": "R"}.get(side, NOT_APPLICABLE)
    return NOT_APPLICABLE, NOT_APPLICABLE


class DmidCurator(Curator):
    capabilities = DatasetCapabilities(
        name="dmid",
        has_mass_shape=False,
        has_mass_margin=True,
        has_patient_id=False,
        roi_kind="mask",
        has_free_text_report=True,
        bit_depth=8,
        has_pixel_spacing=False,
        citation_key="Oza2024",
        notes=(
            "El margen es un proxy de tres valores derivado del esquema de MIAS "
            "(CIRC, SPIC, MISC); no hay descriptor de forma. Los 510 DICOM declaran "
            "BitsAllocated 8 y Modality OT, y ninguno trae PixelSpacing, de modo que "
            "no se puede medir en milimetros ni recuperar el rango dinamico original."
        ),
    )

    def __init__(self, root) -> None:
        super().__init__(root)
        self.metadata = self.root / "raw" / "Metadata.xlsx"
        self.tiff_dir = self.root / "extract" / "tiff" / "TIFF Images"
        self.mask_dir = self.root / "extract" / "roi" / "ROI Masks"
        self.report_dir = self.root / "extract" / "reports" / "Reports"

    # -- informes -----------------------------------------------------------
    def _read_reports(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        if not self.report_dir.is_dir():
            return out
        for path in sorted(self.report_dir.glob("*.txt")):
            text = path.read_text(encoding="utf-8", errors="replace")
            match = BIRADS_RE.search(text)
            categories = BIRADS_TOKEN_RE.findall(match.group(1)) if match else []
            acr = ACR_RE.search(text)
            out[path.stem.upper()] = {
                # Cuando el informe menciona varias categorias se toma la mayor,
                # que es la que gobierna el manejo de la paciente.
                "birads": max(categories, key=lambda c: (int(c[0]), c)) if categories else NOT_APPLICABLE,
                "acr": acr.group(1).lower() if acr else NOT_APPLICABLE,
                "report_path": str(path),
            }
        return out

    # -- curacion -----------------------------------------------------------
    def curate(self) -> tuple[list[LesionRecord], CurationReport]:
        import openpyxl

        report = CurationReport(dataset="dmid")

        if not self.metadata.exists():
            raise FileNotFoundError(f"No se encontro {self.metadata}")

        sheet = openpyxl.load_workbook(self.metadata)["Sheet1"]
        reports = self._read_reports()
        masks = (
            {p.stem.upper() for p in self.mask_dir.glob("*.tif")}
            if self.mask_dir.is_dir()
            else set()
        )
        tiffs = (
            {p.stem.upper(): p for p in self.tiff_dir.glob("*.tif")}
            if self.tiff_dir.is_dir()
            else {}
        )
        if DUPLICATE_IMAGE in tiffs:
            tiffs.pop(DUPLICATE_IMAGE)
            report.issue(f"fichero duplicado descartado: {DUPLICATE_IMAGE}")

        records: list[LesionRecord] = []
        per_image_counter: dict[str, int] = {}

        for i, raw_row in enumerate(
            sheet.iter_rows(min_row=FIRST_DATA_ROW, values_only=True), start=FIRST_DATA_ROW
        ):
            cells = [str(c).strip() if c is not None else "" for c in raw_row]
            if not cells or not cells[0]:
                continue

            image_id = cells[0].upper()
            projection, laterality = parse_view(cells[1])
            if projection == NOT_APPLICABLE:
                report.issue(f"fila {i}: codigo de vista mal formado {cells[1]!r}")

            tokens = normalise_abnormality(cells[3])
            if not tokens:
                report.issue(f"fila {i}: anomalia vacia")
                continue

            per_image_counter[image_id] = per_image_counter.get(image_id, 0) + 1
            lesion_id = f"{image_id}_{per_image_counter[image_id]}"

            margin = NOT_APPLICABLE
            lesion_type = "mass"
            margin_tokens = [t for t in MARGIN_PRIORITY if t in tokens]
            if margin_tokens:
                margin = MARGIN_FROM_TOKEN[margin_tokens[0]]
            else:
                lesion_type = LESION_TYPE_FROM_TOKEN.get(tokens[0], "other")

            info = reports.get(image_id, {})
            has_mask = image_id in masks
            notes = [f"abnormality_raw={cells[3]}", f"mias_background_tissue={cells[2]}"]
            if len(tokens) > 1:
                notes.append("multilabel")

            records.append(
                LesionRecord(
                    dataset="dmid",
                    image_id=image_id,
                    lesion_id=lesion_id,
                    image_path=str(tiffs.get(image_id, "")),
                    # DMID no publica identificador de paciente. Se deja en None
                    # a proposito: pseudomass.datos.splits se niega a particionar
                    # por paciente cuando falta.
                    patient_id=None,
                    study_id=None,
                    laterality=laterality,
                    projection=projection,
                    lesion_type=lesion_type,
                    mass_shape=None,  # DMID no publica forma de la masa
                    mass_margin=margin,
                    breast_density=info.get("acr", NOT_APPLICABLE),
                    birads=info.get("birads", NOT_APPLICABLE),
                    pathology=CLASS_MAP.get(cells[4].upper(), "unknown"),
                    roi_kind="mask" if has_mask else ("circle" if cells[5] else "none"),
                    roi_ref=str(self.mask_dir / f"{image_id}.tif") if has_mask else None,
                    source_row=i,
                    notes="; ".join(notes),
                )
            )

        abnormal = {r.image_id for r in records if r.lesion_type != "normal"}
        report.records = len(records)
        report.images = len({r.image_id for r in records})
        report.patients = 0
        report.issue(
            f"{len(abnormal - masks)} imagenes con hallazgo no tienen mascara; "
            f"solo se dispone de centro y radio"
        )
        report.issue(
            "la base no publica identificador de paciente: no se pueden garantizar "
            "particiones por paciente"
        )
        report.tally("lesion_type", (r.lesion_type for r in records))
        report.tally("mass_margin", (r.mass_margin for r in records))
        report.tally("pathology", (r.pathology for r in records))
        report.tally("birads", (r.birads for r in records))
        report.tally("breast_density", (r.breast_density for r in records))
        report.tally("roi_kind", (r.roi_kind for r in records))
        return records, report
