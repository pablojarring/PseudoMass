"""Particiones de entrenamiento, validacion y prueba.

Una particion mal hecha es la forma mas silenciosa de inflar un resultado: basta
con que dos vistas de la misma mama caigan a ambos lados para que el modelo
reconozca la paciente en lugar de la lesion. Por eso este modulo agrupa por
paciente y **se niega a particionar** cuando la base no publica el identificador,
salvo que quien llama lo autorice de forma explicita.

Esa autorizacion no es una formalidad. Queda escrita en el manifiesto de la
particion, de modo que cualquier resultado producido sobre ella arrastra la
advertencia hasta el documento final.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

from pseudomass.schema import LesionRecord

DEFAULT_SEED = 20260922


class LeakageRisk(RuntimeError):
    """Se pidio una particion que no puede garantizarse libre de fuga."""


@dataclass
class Split:
    """Una particion concreta, con lo necesario para reproducirla y auditarla."""

    name: str
    seed: int
    grouping: str  # "patient" | "image"
    leak_free: bool
    train: list[str] = field(default_factory=list)
    val: list[str] = field(default_factory=list)
    test: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "seed": self.seed,
            "grouping": self.grouping,
            "leak_free": self.leak_free,
            "sizes": self.sizes,
            "warnings": self.warnings,
            "train": self.train,
            "val": self.val,
            "test": self.test,
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Split":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            name=data["name"],
            seed=data["seed"],
            grouping=data["grouping"],
            leak_free=data["leak_free"],
            train=data["train"],
            val=data["val"],
            test=data["test"],
            warnings=data.get("warnings", []),
        )


def _group_key(record: LesionRecord, grouping: str) -> str:
    if grouping == "patient":
        if not record.patient_id:
            raise LeakageRisk(
                f"El registro {record.lesion_id} no tiene patient_id y se pidio "
                f"agrupacion por paciente."
            )
        return record.patient_id
    return record.image_id


def make_split(
    records: Sequence[LesionRecord],
    *,
    name: str,
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int = DEFAULT_SEED,
    stratify_by: Optional[str] = "pathology",
    allow_image_level: bool = False,
) -> Split:
    """Reparte los registros en train, val y test agrupando por paciente.

    Args:
        records: los registros ya normalizados.
        name: nombre de la particion, va al manifiesto.
        test_size, val_size: fracciones sobre el total de grupos.
        seed: semilla fija; cambiarla cambia la particion.
        stratify_by: atributo de `LesionRecord` cuyo reparto se intenta conservar.
            Se estratifica por grupo, usando el valor mayoritario del grupo.
        allow_image_level: autoriza agrupar por imagen cuando la base no publica
            identificador de paciente. Queda registrado como advertencia.

    Raises:
        LeakageRisk: si faltan identificadores de paciente y no se autorizo
            explicitamente el reparto por imagen.
    """
    if not records:
        raise ValueError("No hay registros que repartir.")
    if not 0 < test_size < 1 or not 0 <= val_size < 1 or test_size + val_size >= 1:
        raise ValueError("test_size y val_size deben dejar una fraccion de entrenamiento.")

    warnings: list[str] = []
    missing = [r for r in records if not r.patient_id]

    if missing:
        if not allow_image_level:
            datasets = sorted({r.dataset for r in missing})
            raise LeakageRisk(
                f"{len(missing)} de {len(records)} registros no traen patient_id "
                f"(bases: {', '.join(datasets)}). Sin el no se puede garantizar que "
                f"dos vistas de la misma paciente caigan del mismo lado. "
                f"Si aun asi quieres repartir por imagen, pasa allow_image_level=True; "
                f"la particion quedara marcada como no libre de fuga."
            )
        grouping = "image"
        leak_free = False
        warnings.append(
            f"Particion agrupada por imagen porque {len(missing)} registros no traen "
            f"patient_id. Los resultados obtenidos sobre ella pueden estar inflados por "
            f"correlacion entre vistas de una misma paciente y deben reportarse con esta "
            f"salvedad."
        )
    else:
        grouping = "patient"
        leak_free = True

    groups: dict[str, list[LesionRecord]] = {}
    for record in records:
        groups.setdefault(_group_key(record, grouping), []).append(record)

    keys = sorted(groups)
    labels = None
    if stratify_by:
        labels = [
            Counter(getattr(r, stratify_by, None) for r in groups[k]).most_common(1)[0][0]
            for k in keys
        ]
        # La estratificacion necesita al menos dos grupos por clase.
        rare = {lab for lab, n in Counter(labels).items() if n < 2}
        if rare:
            warnings.append(
                f"Sin estratificar por {stratify_by}: las clases {sorted(map(str, rare))} "
                f"tienen menos de dos grupos."
            )
            labels = None

    train_keys, val_keys, test_keys = _three_way(keys, labels, test_size, val_size, seed)

    def ids(selected: Iterable[str]) -> list[str]:
        out = []
        for key in selected:
            out.extend(r.lesion_id for r in groups[key])
        return sorted(out)

    return Split(
        name=name,
        seed=seed,
        grouping=grouping,
        leak_free=leak_free,
        train=ids(train_keys),
        val=ids(val_keys),
        test=ids(test_keys),
        warnings=warnings,
    )


def _three_way(
    keys: list[str],
    labels: Optional[list],
    test_size: float,
    val_size: float,
    seed: int,
) -> tuple[list[str], list[str], list[str]]:
    """Reparte las claves de grupo en tres bloques, estratificando si se puede."""
    from sklearn.model_selection import train_test_split

    stratify = labels if labels is not None else None
    rest_keys, test_keys, rest_labels = _one_cut(keys, stratify, test_size, seed)

    if val_size <= 0:
        return sorted(rest_keys), [], sorted(test_keys)

    # val_size esta expresado sobre el total, hay que reescalarlo sobre el resto.
    val_fraction = val_size / (1.0 - test_size)
    train_keys, val_keys, _ = _one_cut(rest_keys, rest_labels, val_fraction, seed + 1)
    return sorted(train_keys), sorted(val_keys), sorted(test_keys)


def _one_cut(keys, labels, fraction, seed):
    from sklearn.model_selection import train_test_split

    if labels is not None:
        a_keys, b_keys, a_labels, _ = train_test_split(
            keys, labels, test_size=fraction, random_state=seed, stratify=labels
        )
        return a_keys, b_keys, a_labels
    a_keys, b_keys = train_test_split(keys, test_size=fraction, random_state=seed)
    return a_keys, b_keys, None


def describe(split: Split, records: Sequence[LesionRecord]) -> dict:
    """Resumen del reparto por atributo, para comprobar que no quedo sesgado."""
    by_id = {r.lesion_id: r for r in records}
    out: dict[str, dict] = {}
    for part in ("train", "val", "test"):
        subset = [by_id[i] for i in getattr(split, part) if i in by_id]
        out[part] = {
            "lesions": len(subset),
            "images": len({r.image_id for r in subset}),
            "patients": len({r.patient_id for r in subset if r.patient_id}),
            "pathology": dict(Counter(r.pathology for r in subset).most_common()),
            "mass_margin": dict(Counter(r.mass_margin for r in subset).most_common()),
            "mass_shape": dict(Counter(r.mass_shape for r in subset).most_common()),
        }
    return out
