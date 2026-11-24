"""Interfaz comun de los extractores de caracteristicas.

Esta es la abstraccion central del proyecto. El objetivo especifico 3 consiste en
comparar familias de extraccion **bajo un protocolo experimental comun**, y eso
solo es defendible si todas entran y salen por la misma puerta: misma masa
segmentada de entrada, mismo tipo de vector de salida, mismo coste medido de la
misma forma.

Cada extractor declara ademas a que familia pertenece. La comparacion del
documento se hace entre familias, no entre implementaciones sueltas.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

#: Las cuatro familias que compara el proyecto, en el mismo orden del estado del arte.
FAMILIES = (
    "handcrafted",       # descriptores explicitos de contorno y textura
    "cnn",               # activaciones de una red convolucional
    "transformer",       # transformadores de vision y modelos auto-supervisados
    "mammo_pretrained",  # codificadores preentrenados especificos de mamografia
)


@dataclass
class ExtractionResult:
    """El vector de caracteristicas de una lesion, con su procedencia y su coste."""

    lesion_id: str
    extractor: str
    family: str
    vector: np.ndarray
    feature_names: Optional[list[str]] = None
    seconds: float = 0.0
    failed: bool = False
    error: str = ""

    def __post_init__(self) -> None:
        if self.feature_names is not None and len(self.feature_names) != len(self.vector):
            raise ValueError(
                f"{self.extractor}: {len(self.feature_names)} nombres para "
                f"{len(self.vector)} valores."
            )


class FeatureExtractor(ABC):
    """Convierte una masa segmentada en un vector de caracteristicas.

    Las implementaciones definen `name`, `family` y `extract`. Todo lo demas,
    incluida la medicion de coste y el manejo de errores, lo aporta la clase base
    para que sea identico entre familias.
    """

    #: Identificador corto, el que aparece en configs y tablas.
    name: str = ""
    #: Una de `FAMILIES`.
    family: str = ""
    #: Longitud del vector. None si depende de la entrada.
    dim: Optional[int] = None

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if cls.family and cls.family not in FAMILIES:
            raise ValueError(
                f"{cls.__name__}.family={cls.family!r} no es una familia conocida. "
                f"Familias: {FAMILIES}"
            )

    @abstractmethod
    def extract(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """Devuelve el vector de caracteristicas de una lesion.

        Args:
            image: recorte de la lesion en escala de grises, 2D.
            mask: mascara booleana de la lesion, con la forma de `image`. Puede
                ser None para extractores que operan sobre el recorte entero.
        """

    def feature_names(self) -> Optional[list[str]]:
        """Nombres de cada componente, cuando son interpretables."""
        return None

    def warmup(self) -> None:
        """Carga perezosa de pesos o tablas, fuera de la medicion de coste."""

    def describe(self) -> dict:
        """Ficha del extractor para la tabla comparativa del documento."""
        return {"name": self.name, "family": self.family, "dim": self.dim}

    # -- ejecucion ---------------------------------------------------------
    def run(
        self, lesion_id: str, image: np.ndarray, mask: Optional[np.ndarray] = None
    ) -> ExtractionResult:
        """Ejecuta `extract` midiendo el tiempo y capturando el fallo si lo hay.

        Un extractor que falla sobre una lesion concreta no puede tumbar una
        corrida de miles: se marca el registro y se sigue. El recuento de fallos
        forma parte de la comparacion.
        """
        start = time.perf_counter()
        try:
            vector = np.asarray(self.extract(image, mask), dtype=np.float64).ravel()
        except Exception as exc:  # noqa: BLE001 - se reporta, no se oculta
            return ExtractionResult(
                lesion_id=lesion_id,
                extractor=self.name,
                family=self.family,
                vector=np.array([], dtype=np.float64),
                seconds=time.perf_counter() - start,
                failed=True,
                error=f"{type(exc).__name__}: {exc}",
            )
        return ExtractionResult(
            lesion_id=lesion_id,
            extractor=self.name,
            family=self.family,
            vector=vector,
            feature_names=self.feature_names(),
            seconds=time.perf_counter() - start,
        )

    def run_many(
        self, items: Sequence[tuple[str, np.ndarray, Optional[np.ndarray]]]
    ) -> list[ExtractionResult]:
        self.warmup()
        return [self.run(lesion_id, image, mask) for lesion_id, image, mask in items]


# --- registro ------------------------------------------------------------
_REGISTRY: dict[str, Callable[..., FeatureExtractor]] = {}


def register(factory: Callable[..., FeatureExtractor]) -> Callable[..., FeatureExtractor]:
    """Decorador que da de alta un extractor para poder nombrarlo desde un config."""
    name = getattr(factory, "name", None) or factory.__name__
    if name in _REGISTRY:
        raise ValueError(f"Ya hay un extractor registrado como {name!r}.")
    _REGISTRY[name] = factory
    return factory


def build(name: str, **kwargs) -> FeatureExtractor:
    """Instancia un extractor por su nombre, como lo nombra un fichero de config."""
    if name not in _REGISTRY:
        raise KeyError(
            f"No hay ningun extractor llamado {name!r}. Disponibles: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name](**kwargs)


def available() -> list[str]:
    return sorted(_REGISTRY)


def stack(results: Sequence[ExtractionResult]) -> tuple[np.ndarray, list[str]]:
    """Apila los vectores validos en una matriz y devuelve sus lesion_id.

    Descarta los fallidos y exige que los que quedan tengan la misma longitud:
    una matriz con filas de distinto tamano es un error silencioso esperando a
    ocurrir.
    """
    ok = [r for r in results if not r.failed and r.vector.size]
    if not ok:
        return np.empty((0, 0)), []
    dims = {r.vector.size for r in ok}
    if len(dims) != 1:
        raise ValueError(f"Los vectores no tienen la misma longitud: {sorted(dims)}")
    return np.vstack([r.vector for r in ok]), [r.lesion_id for r in ok]
