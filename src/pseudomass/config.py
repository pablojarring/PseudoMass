"""Carga de configuracion y resolucion de rutas.

Dos reglas que este modulo hace cumplir:

1.  **Los datos nunca viven dentro del repositorio.** Las mamografias ocupan
    decenas de gigabytes y no deben acabar en git ni sincronizandose con la nube.
    Las rutas se declaran en `configs/paths.yaml`, que esta en `.gitignore`, o en
    la variable de entorno ``PSEUDOMASS_DATOS`` (antes ``MASSFEAT_DATA_ROOT``, que sigue valiendo).

2.  **Un experimento es un fichero, no una sesion.** Todo lo que cambia un
    resultado (base de datos, extractor, semilla, particion) entra por un YAML
    versionado, de modo que el experimento se puede repetir meses despues sin
    reconstruir de memoria que se hizo.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

#: Raiz del repositorio, asumiendo la ubicacion de este fichero.
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
PATHS_FILE = CONFIG_DIR / "paths.yaml"
PATHS_EXAMPLE = CONFIG_DIR / "paths.example.yaml"

ENV_DATA_ROOT = "PSEUDOMASS_DATOS"
ENV_DATA_ROOT_VIEJO = "MASSFEAT_DATA_ROOT"


class ConfigError(RuntimeError):
    """Falta configuracion o es inconsistente."""


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"No existe el fichero de configuracion {path}")
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path} no contiene un mapa en la raiz.")
    return dict(data)


@dataclass
class Paths:
    """Donde estan los datos y donde se escriben los resultados."""

    data_root: Path
    datasets: dict[str, Path] = field(default_factory=dict)
    outputs: Path = REPO_ROOT / "outputs"

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> "Paths":
        """Lee `configs/paths.yaml`, o cae a la variable de entorno."""
        path = Path(path) if path else PATHS_FILE
        if not path.exists():
            env_root = os.environ.get(ENV_DATA_ROOT) or os.environ.get(ENV_DATA_ROOT_VIEJO)
            if not env_root:
                raise ConfigError(
                    f"No existe {path} ni esta definida la variable {ENV_DATA_ROOT}.\n"
                    f"Copia {PATHS_EXAMPLE.name} a {path.name} y ajusta las rutas a esta "
                    f"maquina. El fichero esta en .gitignore a proposito: cada equipo "
                    f"guarda los datos en un sitio distinto."
                )
            return cls(data_root=Path(env_root))

        raw = load_yaml(path)
        data_root = Path(raw.get("data_root", "."))
        datasets = {
            name: (data_root / value if not Path(value).is_absolute() else Path(value))
            for name, value in (raw.get("datasets") or {}).items()
        }
        outputs = Path(raw.get("outputs", REPO_ROOT / "outputs"))
        if not outputs.is_absolute():
            outputs = REPO_ROOT / outputs
        return cls(data_root=data_root, datasets=datasets, outputs=outputs)

    def dataset(self, name: str) -> Path:
        if name not in self.datasets:
            raise ConfigError(
                f"La base {name!r} no esta declarada en paths.yaml. "
                f"Declaradas: {sorted(self.datasets) or '(ninguna)'}"
            )
        root = self.datasets[name]
        if not root.exists():
            raise ConfigError(
                f"La ruta declarada para {name!r} no existe: {root}. "
                f"Si aun no has descargado la base, ver docs/datasets.md."
            )
        return root

    def output(self, *parts: str) -> Path:
        path = self.outputs.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


@dataclass
class ExperimentConfig:
    """Un experimento reproducible, tal como lo describe su YAML."""

    name: str
    dataset: str
    extractors: list[str]
    seed: int = 20260922
    split: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)
    source: Optional[Path] = None

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        path = Path(path)
        raw = load_yaml(path)
        missing = [k for k in ("name", "dataset", "extractors") if k not in raw]
        if missing:
            raise ConfigError(f"{path} no define: {', '.join(missing)}")
        extractors = raw["extractors"]
        if isinstance(extractors, str):
            extractors = [extractors]
        return cls(
            name=str(raw["name"]),
            dataset=str(raw["dataset"]),
            extractors=list(extractors),
            seed=int(raw.get("seed", 20260922)),
            split=dict(raw.get("split") or {}),
            options=dict(raw.get("options") or {}),
            source=path,
        )

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "dataset": self.dataset,
            "extractors": self.extractors,
            "seed": self.seed,
            "split": self.split,
            "options": self.options,
            "source": str(self.source) if self.source else None,
        }
