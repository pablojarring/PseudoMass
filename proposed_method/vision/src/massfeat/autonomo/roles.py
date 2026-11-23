"""Rol activo de los datos: validacion (por defecto) o prueba. Unica puerta a la prueba de todo el paquete.

La prueba oficial de CBIS (`test`) y las pruebas externas (`test_ext`) estan bloqueadas por `REGLAS.md` (reglas 1 y 2).
Solo se pueden leer si existe el archivo `estado/PRUEBA_DESBLOQUEADA`, que crea Pablo a mano. Este modulo guarda el rol
del proceso; las guardas (`cascada_val.exigir_val`, `evaluar_campeon.exigir_val_ext`) y los lectores de datos lo consultan:

    roles.activar("test")   # lanza ErrorPruebaBloqueada si no existe el archivo
    roles.cbis()            # "val" | "test"
    roles.externo()         # "val_ext" | "test_ext"

Un proceso trabaja con UN solo rol: en modo prueba no se lee validacion (los umbrales y Platt llegan congelados en un
JSON), y en modo validacion las guardas rechazan cualquier fila de prueba, como siempre. No hay variable de entorno ni
argumento que salte la comprobacion del archivo; se vuelve a comprobar en cada consulta.
"""
from __future__ import annotations

from pathlib import Path

ARCHIVO = Path("/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/estado/PRUEBA_DESBLOQUEADA")
_ROL = "val"


class ErrorPruebaBloqueada(RuntimeError):
    """Se pidio el rol de prueba sin `estado/PRUEBA_DESBLOQUEADA`."""


def _exigir_archivo() -> None:
    if not ARCHIVO.exists():
        raise ErrorPruebaBloqueada(f"La prueba esta bloqueada (REGLAS.md, reglas 1 y 2): no existe {ARCHIVO}. Solo Pablo lo crea.")


def activar(rol: str) -> str:
    """Fija el rol del proceso (`val` o `test`). `test` exige el archivo de desbloqueo."""
    global _ROL
    if rol not in ("val", "test"):
        raise ValueError(f"rol desconocido: {rol!r} (val | test)")
    if rol == "test":
        _exigir_archivo()
    _ROL = rol
    return rol


def cbis() -> str:
    if _ROL == "test":
        _exigir_archivo()
    return _ROL


def externo() -> str:
    return cbis() + "_ext"


def en_prueba() -> bool:
    return cbis() == "test"


def carpeta_pred() -> str:
    """Subcarpeta de las predicciones por miembro: `pred` (validacion, la de siempre) o `pred_test`."""
    return "pred_test" if en_prueba() else "pred"
