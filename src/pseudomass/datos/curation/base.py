"""Interfaz comun de los curadores de base de datos.

Un curador lee los ficheros tal como los distribuye la fuente y devuelve
`LesionRecord` normalizados mas un informe de lo que encontro por el camino.

El informe no es decorativo. Las bases publicas traen erratas, duplicados y
campos ausentes, y esas incidencias condicionan que se puede afirmar con los
resultados. Se registran aqui para que acaben citadas en el documento en vez de
descubrirse cuando alguien pregunta en la defensa.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from pseudomass.schema import DatasetCapabilities, LesionRecord


@dataclass
class CurationReport:
    """Todo lo que el curador vio y decidio, para poder auditarlo despues."""

    dataset: str
    records: int = 0
    images: int = 0
    patients: int = 0
    issues: list[str] = field(default_factory=list)
    counts: dict[str, dict[str, int]] = field(default_factory=dict)

    def issue(self, message: str) -> None:
        self.issues.append(message)

    def tally(self, name: str, values: Iterable) -> None:
        self.counts[name] = dict(Counter(values).most_common())

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "records": self.records,
            "images": self.images,
            "patients": self.patients,
            "issues": self.issues,
            "counts": self.counts,
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path


class Curator(ABC):
    """Convierte una base de datos concreta en `LesionRecord` canonicos."""

    #: Lo que la base ofrece frente a los requisitos del proyecto.
    capabilities: DatasetCapabilities

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(
                f"No existe el directorio de datos {self.root}. "
                f"Comprueba la ruta en configs/paths.yaml."
            )

    @abstractmethod
    def curate(self) -> tuple[list[LesionRecord], CurationReport]:
        """Lee la fuente y devuelve los registros normalizados y el informe."""


def records_to_dataframe(records: list[LesionRecord]):
    """Pasa los registros a un DataFrame, para escribirlos o inspeccionarlos."""
    import pandas as pd

    return pd.DataFrame([r.to_dict() for r in records])
