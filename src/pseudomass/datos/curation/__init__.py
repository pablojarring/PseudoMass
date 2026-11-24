"""Curadores por base de datos.

Cada curador traduce una fuente concreta al `LesionRecord` canonico y declara,
en `capabilities`, que ofrece frente a los requisitos del proyecto.
"""

from pseudomass.datos.curation.base import CurationReport, Curator, records_to_dataframe
from pseudomass.datos.curation.cbis_ddsm import CbisDdsmCurator
from pseudomass.datos.curation.dmid import DmidCurator

#: Curadores disponibles, por el nombre con que se les invoca desde un config.
CURATORS = {
    "cbis_ddsm": CbisDdsmCurator,
    "dmid": DmidCurator,
}

__all__ = [
    "CURATORS",
    "CurationReport",
    "Curator",
    "CbisDdsmCurator",
    "DmidCurator",
    "records_to_dataframe",
]
