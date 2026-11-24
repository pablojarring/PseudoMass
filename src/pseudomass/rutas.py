"""Rutas fuera del repositorio: datos, pesos y salidas de los experimentos.

Todo el codigo pide las rutas aqui en vez de escribirlas a mano. El orden de busqueda es:

1.  variable de entorno (``PSEUDOMASS_DATOS``, ``PSEUDOMASS_SALIDAS``, ``PSEUDOMASS_CAMPEON``, ``PSEUDOMASS_ESTADO``);
2.  ``configs/paths.yaml`` (claves ``data_root``, ``outputs``, ``campeon``, ``estado``, ``diario``);
3.  un valor por defecto dentro de la carpeta de datos o de salidas.

Ninguna funcion crea carpetas ni lee datos: solo calcula rutas, asi que importar un modulo no toca el disco
salvo para leer ``configs/paths.yaml``.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pseudomass.config import PATHS_FILE, REPO_ROOT, load_yaml


@lru_cache(maxsize=1)
def _yaml() -> dict:
    return load_yaml(PATHS_FILE) if PATHS_FILE.exists() else {}


def _ruta(valor: str | Path, base: Path) -> Path:
    p = Path(valor).expanduser()
    return p if p.is_absolute() else base / p


def _buscar(env: str, clave: str, defecto: Path, base: Path = REPO_ROOT) -> Path:
    if os.environ.get(env):
        return Path(os.environ[env]).expanduser()
    if _yaml().get(clave):
        return _ruta(_yaml()[clave], base)
    return defecto


def datos() -> Path:
    """Carpeta raiz de las bases de datos (CBIS-DDSM, VinDr-Mammo, ...)."""
    viejo = os.environ.get("MASSFEAT_DATA_ROOT")  # nombre anterior de la variable
    return _buscar("PSEUDOMASS_DATOS", "data_root", Path(viejo) if viejo else Path.home() / "Datasets")


def derivados(nombre: str) -> Path:
    """Caches y parches que el propio codigo genera a partir de las bases."""
    return datos() / "derived" / nombre


def pesos(nombre: str) -> Path:
    """Pesos preentrenados descargados (Mammo-CLIP, SAM)."""
    return datos() / "weights" / nombre


def salidas() -> Path:
    """Carpeta `outputs` con los experimentos (no va en git)."""
    return _buscar("PSEUDOMASS_SALIDAS", "outputs", REPO_ROOT / "outputs")


def experimentos() -> Path:
    return salidas() / "experiments"


def experimento(nombre: str) -> Path:
    return experimentos() / nombre


def campeon() -> Path:
    """Salidas del detector campeon (conjunto heterogeneo de 12 miembros), la linea base de la tesis."""
    return _buscar("PSEUDOMASS_CAMPEON", "campeon", salidas() / "campeon")


def estado() -> Path:
    """Estado de la prueba unica: `congelado*.json` y el candado `PRUEBA_DESBLOQUEADA`."""
    return _buscar("PSEUDOMASS_ESTADO", "estado", salidas() / "estado")


def diario() -> Path:
    """Notas y figuras de control que escriben algunos pasos de preparacion."""
    return _buscar("PSEUDOMASS_DIARIO", "diario", salidas() / "diario")


def configs_experimentos() -> Path:
    return REPO_ROOT / "configs" / "experiments"
