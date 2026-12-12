"""Descarga los pesos preentrenados que usa el sistema en `<datos>/weights`. No baja lo que ya esta.

    mammo_clip/b5-model-best-epoch-7_image_encoder.pt   codificador de imagen de Mammo-CLIP B5 (Hugging Face, CC BY-NC-SA 4.0)
    sam/sam_l.pt                                        SAM ViT-L, el maestro de las pseudo-mascaras
    sam/sam2.1_l.pt, sam/medsam/sam_b.pt                SAM 2.1 y MedSAM, solo para la comparacion de maestros (`--todos`)

    python -m pseudomass.datos.pesos [--todos]

Comprueba el `sha256` de cada archivo contra el de los pesos con los que se hizo la tesis. El codificador se extrae del
checkpoint con `weights_only=True`; su suma no se compara porque el archivo que escribe torch cambia entre versiones.
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

from pseudomass import rutas

CLIP = "b5-model-best-epoch-7"
ULTRA = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
SAM = {  # archivo: (direccion, sha256, hace falta para el sistema)
    "sam_l.pt": (ULTRA + "sam_l.pt", "3adcc4315b642a4d2101128f611684e8734c41232a17c648ed1693702a49a622", True),
    "sam2.1_l.pt": (ULTRA + "sam2.1_l.pt", "ab7e1ac9cb9f6eb3bcf197ece044f06a707ec49129361a2b47e93e1db6989efd", False),
    "medsam/sam_b.pt": ("https://zenodo.org/records/10689643/files/medsam_vit_b.pth", "b6d0a9e703ed3c6e4d1796149e14d12257f25126e1917d6fcb5c2ffad902d263", False),
}


def sha(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for trozo in iter(lambda: f.read(1 << 20), b""):
            h.update(trozo)
    return h.hexdigest()


def mammo_clip() -> Path:
    """Baja el checkpoint de Mammo-CLIP B5 y guarda solo su codificador de imagen."""
    carpeta = rutas.pesos("mammo_clip")
    destino = carpeta / f"{CLIP}_image_encoder.pt"
    if destino.exists():
        return destino
    import collections
    import typing

    import torch
    from huggingface_hub import hf_hub_download
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.dictconfig import DictConfig
    from omegaconf.listconfig import ListConfig
    from omegaconf.nodes import AnyNode

    carpeta.mkdir(parents=True, exist_ok=True)
    origen = hf_hub_download("shawn24/Mammo-CLIP", f"Pre-trained-checkpoints/{CLIP}.tar", local_dir=carpeta)
    # el checkpoint guarda su configuracion con clases de omegaconf: se autorizan solo esas y se carga sin ejecutar codigo
    torch.serialization.add_safe_globals([ListConfig, DictConfig, AnyNode, ContainerMetadata, Metadata, typing.Any,
                                          collections.defaultdict, dict, list, int])
    modelo = torch.load(origen, map_location="cpu", weights_only=True)["model"]
    codificador = {k[len("image_encoder."):]: v for k, v in modelo.items() if k.startswith("image_encoder.")}
    torch.save({"state_dict": codificador, "source": f"shawn24/Mammo-CLIP {CLIP}", "license": "CC BY-NC-SA 4.0"}, destino)
    return destino


def sam(todos: bool = False) -> list[Path]:
    hechos = []
    for nombre, (url, suma, necesario) in SAM.items():
        if not (necesario or todos):
            continue
        destino = rutas.pesos("sam") / nombre
        if not destino.exists():
            destino.parent.mkdir(parents=True, exist_ok=True)
            parcial = destino.with_suffix(".parcial")
            urllib.request.urlretrieve(url, parcial)
            parcial.rename(destino)
        if sha(destino) != suma:
            raise RuntimeError(f"{destino}: el sha256 no es el de los pesos de la tesis ({suma})")
        hechos.append(destino)
    return hechos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--todos", action="store_true", help="tambien SAM 2.1 y MedSAM (comparacion de maestros)")
    a = ap.parse_args()
    for p in [mammo_clip(), *sam(a.todos)]:
        print(f"{p}  {p.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
