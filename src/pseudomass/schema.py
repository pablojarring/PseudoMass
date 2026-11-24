"""Registro canonico de lesion y los vocabularios controlados del lexico BI-RADS.

Este modulo es el contrato interno del proyecto. Cada base de datos se normaliza
a `LesionRecord` antes de que ninguna otra parte del codigo la toque, de modo que
detectores, extractores de caracteristicas y evaluacion trabajan siempre sobre el
mismo vocabulario.

Dos decisiones de diseno que conviene entender antes de tocar nada:

1.  **Los vocabularios son cerrados y la normalizacion falla en voz alta.** Si una
    base trae un valor que no esta mapeado, `normalise_*` lanza `VocabularyError`
    en lugar de devolver `None` en silencio. Un descriptor mal mapeado es
    indistinguible de un modelo que se equivoca, y esta tesis mide justamente
    descriptores.

2.  **La ausencia se representa explicitamente.** `None` significa "esta base no
    publica ese campo", que no es lo mismo que "el radiologo no lo consigno".
    Para el segundo caso existe el valor `NOT_APPLICABLE`. La diferencia importa:
    la primera condiciona que dataset puede usarse para que objetivo.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

NOT_APPLICABLE = "n/a"

# --- Lexico BI-RADS -------------------------------------------------------
# Forma y margen de la masa son los atributos que esta tesis busca recuperar.
# El vocabulario sigue el ACR BI-RADS Atlas. Se conserva `lobulated` porque las
# bases derivadas de DDSM lo etiquetan asi, aunque ediciones posteriores del
# atlas lo absorben dentro de `irregular`.

MASS_SHAPES = frozenset({"oval", "round", "lobulated", "irregular", NOT_APPLICABLE})

MASS_MARGINS = frozenset(
    {"circumscribed", "obscured", "microlobulated", "indistinct", "spiculated", NOT_APPLICABLE}
)

# Composicion mamaria ACR a-d.
BREAST_DENSITIES = frozenset({"a", "b", "c", "d", NOT_APPLICABLE})

BIRADS_CATEGORIES = frozenset(
    {"0", "1", "2", "3", "4", "4a", "4b", "4c", "5", "6", NOT_APPLICABLE}
)

PATHOLOGIES = frozenset({"benign", "malignant", "benign_without_callback", "unknown", NOT_APPLICABLE})

LESION_TYPES = frozenset(
    {"mass", "calcification", "architectural_distortion", "asymmetry", "other", "normal"}
)

# Como viene delimitada la lesion. Condiciona que se puede calcular encima.
ROI_KINDS = frozenset({"mask", "contour", "circle", "bbox", "none"})

PROJECTIONS = frozenset({"CC", "MLO", NOT_APPLICABLE})
LATERALITIES = frozenset({"L", "R", NOT_APPLICABLE})


class VocabularyError(ValueError):
    """Un valor de una base de datos no esta contemplado en el vocabulario canonico."""


def _check(value: Optional[str], allowed: frozenset, field_name: str) -> Optional[str]:
    if value is None:
        return None
    if value not in allowed:
        raise VocabularyError(
            f"{field_name}={value!r} no pertenece al vocabulario canonico. "
            f"Valores admitidos: {sorted(allowed)}. "
            f"Si la base de datos usa otro termino, anadelo al mapa de esa base "
            f"en pseudomass/data/curation/, no aqui."
        )
    return value


@dataclass(frozen=True)
class LesionRecord:
    """Una lesion anotada, ya normalizada.

    Una fila por lesion, no por imagen: una mamografia con tres hallazgos produce
    tres registros que comparten `image_id`.
    """

    # --- procedencia ---
    dataset: str
    image_id: str
    lesion_id: str
    image_path: str

    # --- agrupacion clinica ---
    # `patient_id` es None cuando la base no lo publica. DMID es el caso: sin el,
    # una particion no puede garantizar que dos vistas de la misma mujer caigan
    # del mismo lado. Ver pseudomass.datos.splits.
    patient_id: Optional[str] = None
    study_id: Optional[str] = None
    laterality: Optional[str] = None
    projection: Optional[str] = None

    # --- que es la lesion ---
    lesion_type: str = "mass"

    # --- descriptores BI-RADS: el objetivo de esta tesis ---
    mass_shape: Optional[str] = None
    mass_margin: Optional[str] = None
    breast_density: Optional[str] = None
    birads: Optional[str] = None
    pathology: Optional[str] = None

    # --- geometria de la lesion ---
    roi_kind: str = "none"
    roi_ref: Optional[str] = None

    # --- trazabilidad hasta la fuente ---
    source_row: Optional[int] = None
    notes: str = ""

    def __post_init__(self) -> None:
        _check(self.lesion_type, LESION_TYPES, "lesion_type")
        _check(self.mass_shape, MASS_SHAPES, "mass_shape")
        _check(self.mass_margin, MASS_MARGINS, "mass_margin")
        _check(self.breast_density, BREAST_DENSITIES, "breast_density")
        _check(self.birads, BIRADS_CATEGORIES, "birads")
        _check(self.pathology, PATHOLOGIES, "pathology")
        _check(self.roi_kind, ROI_KINDS, "roi_kind")
        _check(self.projection, PROJECTIONS, "projection")
        _check(self.laterality, LATERALITIES, "laterality")

    @property
    def has_morphology(self) -> bool:
        """True si la lesion trae forma o margen, que es lo que la tesis predice."""
        return self.mass_shape not in (None, NOT_APPLICABLE) or self.mass_margin not in (
            None,
            NOT_APPLICABLE,
        )

    @property
    def is_delineated(self) -> bool:
        """True si hay contorno o mascara, no solo una caja o un circulo."""
        return self.roi_kind in ("mask", "contour")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DatasetCapabilities:
    """Que ofrece una base de datos frente a los requisitos del proyecto.

    Se declara una vez por base y se usa para decidir a que objetivo especifico
    puede servir, en vez de descubrirlo a mitad de un experimento.
    """

    name: str
    has_mass_shape: bool
    has_mass_margin: bool
    has_patient_id: bool
    roi_kind: str
    has_free_text_report: bool
    bit_depth: int
    has_pixel_spacing: bool
    citation_key: str
    notes: str = ""

    @property
    def supports_morphology_objective(self) -> bool:
        """OE3: comparar representaciones frente a los descriptores morfologicos."""
        return self.has_mass_shape and self.has_mass_margin

    @property
    def supports_leakfree_splits(self) -> bool:
        """Sin identificador de paciente no hay particion defendible."""
        return self.has_patient_id

    def unmet_requirements(self) -> list[str]:
        missing = []
        if not self.has_mass_shape:
            missing.append("forma de la masa")
        if not self.has_mass_margin:
            missing.append("margen de la masa")
        if not self.has_patient_id:
            missing.append("identificador de paciente")
        if self.roi_kind not in ("mask", "contour"):
            missing.append("delimitacion de la lesion (solo hay %s)" % self.roi_kind)
        return missing
