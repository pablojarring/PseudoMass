"""OE3: familias de extraccion de caracteristicas visuales.

Importar este paquete registra todos los extractores disponibles, de modo que
`pseudomass.caracteristicas.build("shape_texture")` funciona sin importar nada mas.
"""

from pseudomass.caracteristicas.base import (
    FAMILIES,
    ExtractionResult,
    FeatureExtractor,
    available,
    build,
    register,
    stack,
)

# El import tiene efecto de registro; no quitar aunque parezca no usado.
from pseudomass.caracteristicas import deep, shape_texture  # noqa: F401,E402

__all__ = [
    "FAMILIES",
    "ExtractionResult",
    "FeatureExtractor",
    "available",
    "build",
    "register",
    "stack",
]
