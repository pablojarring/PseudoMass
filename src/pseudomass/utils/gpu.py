"""Eleccion de GPU en un servidor compartido.

El servidor lo usan varias personas y las GPU suelen estar casi llenas. Lanzar un
entrenamiento "a ver si cabe" termina en un fallo de memoria en la mitad de la
corrida, y puede tumbar tambien el trabajo de otra persona. Aqui el proceso
espera hasta que alguna GPU tenga memoria libre suficiente, la fija con
`CUDA_VISIBLE_DEVICES` y deja constancia de ello.

Debe llamarse **antes** de la primera operacion con CUDA: una vez que torch ha
inicializado el contexto, cambiar `CUDA_VISIBLE_DEVICES` ya no surte efecto.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path


def gpu_free_mib() -> dict[int, int]:
    """Memoria libre en MiB de cada GPU, segun nvidia-smi. Vacio si no hay GPU."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    free = {}
    for line in out.strip().splitlines():
        index, memory = (part.strip() for part in line.split(","))
        free[int(index)] = int(memory)
    return free


def pick_gpu(free: dict[int, int], need_mib: int) -> int | None:
    """La GPU con mas memoria libre que alcance `need_mib`, o None."""
    fitting = {i: m for i, m in free.items() if m >= need_mib}
    return max(fitting, key=fitting.get) if fitting else None


def wait_for_gpu(need_mib: int, poll_s: int = 60, timeout_s: int | None = None,
                 status_file: str | Path | None = None, label: str = "") -> int:
    """Espera una GPU con `need_mib` libres, la fija en el entorno y devuelve su indice.

    Si `status_file` existe como ruta, se escribe ahi el estado (esperando, con
    la memoria libre observada) para poder consultarlo desde fuera de la sesion.
    """
    started = time.time()
    while True:
        free = gpu_free_mib()
        chosen = pick_gpu(free, need_mib)
        if chosen is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(chosen)
            _write_status(status_file, label, "gpu_asignada", gpu=chosen, free_mib=free, need_mib=need_mib)
            print(f"[gpu] {label}: GPU {chosen} con {free[chosen]} MiB libres "
                  f"(hacen falta {need_mib}).", flush=True)
            return chosen
        _write_status(status_file, label, "esperando_gpu", free_mib=free, need_mib=need_mib,
                      waited_min=round((time.time() - started) / 60, 1))
        if timeout_s is not None and time.time() - started > timeout_s:
            raise TimeoutError(
                f"{label}: ninguna GPU tuvo {need_mib} MiB libres en {timeout_s // 60} min. "
                f"Libre ahora: {free}"
            )
        time.sleep(poll_s)


def _write_status(path, label: str, state: str, **fields) -> None:
    """Fusiona `fields` en la entrada de `label`, bajo cerrojo: dos trabajos escriben a la vez."""
    if not path:
        return
    import fcntl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            current = json.loads(path.read_text()) if path.exists() else {}
        except json.JSONDecodeError:
            current = {}
        entry = current.get(label or "job", {})
        entry.update({"state": state, "updated": time.strftime("%Y-%m-%d %H:%M:%S"), **fields})
        current[label or "job"] = entry
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(current, indent=2, default=str), encoding="utf-8")
        tmp.replace(path)


def report_status(path, label: str, state: str, **fields) -> None:
    """Anota el estado de un trabajo (corriendo, terminado, fallido) en el fichero compartido."""
    _write_status(path, label, state, **fields)


if __name__ == "__main__":
    # Uso desde shell:  python -m pseudomass.utils.gpu STATUS.json LABEL STATE ['{"clave": "valor"}']
    import sys

    extra = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
    report_status(sys.argv[1], sys.argv[2], sys.argv[3], **extra)
