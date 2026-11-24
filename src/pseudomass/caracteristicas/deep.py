"""Familias `cnn`, `transformer` y `mammo_pretrained`: caracteristicas profundas.

Las tres comparten la misma mecanica: una red preentrenada actua como extractor
congelado y se toma una activacion intermedia o el embedding final como vector.
Lo que cambia entre familias es de donde viene el preentrenamiento, y esa es
justamente la variable que el objetivo especifico 3 pone a prueba.

Estado de cada extractor, para que nadie descubra a mitad de un experimento que
uno no esta implementado:

===================  ==========================  ===================================
Extractor            Estado                      Requiere
===================  ==========================  ===================================
``cnn_resnet50``     implementado                ``torchvision``
``dinov2``           pendiente                   pesos de Hugging Face
``mammo_clip``       pendiente                   checkpoint ``mammo_clip_b5.tar``
===================  ==========================  ===================================

Los pendientes lanzan ``NotImplementedError`` con lo que hace falta para
completarlos. No devuelven vectores vacios ni aleatorios: un extractor que
finge funcionar contamina la comparacion entera.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from pseudomass.caracteristicas.base import FeatureExtractor, register
from pseudomass import rutas

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _require_torchvision():
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depende del entorno
        raise ImportError(
            "Este extractor necesita torch y torchvision. Para la maquina local, "
            "que no tiene CUDA:\n"
            "    pip install --index-url https://download.pytorch.org/whl/cpu "
            "torch torchvision\n"
            "En el servidor con GPU, instala la build de CUDA que corresponda."
        ) from exc
    import torch
    import torchvision

    return torch, torchvision


@register
class ResNet50Extractor(FeatureExtractor):
    """Activaciones de un ResNet-50 preentrenado en ImageNet, congelado.

    Es la linea base obligatoria de la familia `cnn`: barata, reproducible y
    ampliamente usada, de modo que si una familia mas sofisticada no la supera
    bajo el mismo protocolo, conviene saberlo pronto.

    El recorte en escala de grises se replica en tres canales para encajar con el
    preentrenamiento en imagenes naturales. Es una concesion conocida y hay que
    declararla al discutir los resultados: la red nunca vio mamografias.
    """

    name = "cnn_resnet50"
    family = "cnn"
    dim = 2048

    def __init__(self, image_size: int = 224, device: str = "cpu", weights: str = "IMAGENET1K_V2"):
        self.image_size = int(image_size)
        self.device = device
        self.weights = weights
        self._model = None
        self._torch = None

    def warmup(self) -> None:
        if self._model is not None:
            return
        torch, torchvision = _require_torchvision()
        self._torch = torch
        weights = getattr(torchvision.models.ResNet50_Weights, self.weights)
        model = torchvision.models.resnet50(weights=weights)
        # Se quita la capa de clasificacion: interesa el embedding, no las 1000 clases.
        model.fc = torch.nn.Identity()
        model.eval().to(self.device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self._model = model

    def _preprocess(self, image: np.ndarray, mask: Optional[np.ndarray]):
        torch = self._torch
        img = np.asarray(image, dtype=np.float32)
        if mask is not None:
            mask = np.asarray(mask).astype(bool)
            # Fuera de la lesion se pone el minimo interior, como en la familia
            # handcrafted, para que ambas vean exactamente la misma region.
            filled = np.full_like(img, img[mask].min() if mask.any() else 0.0)
            filled[mask] = img[mask]
            img = filled

        lo, hi = float(img.min()), float(img.max())
        img = (img - lo) / (hi - lo) if hi > lo else np.zeros_like(img)

        tensor = torch.from_numpy(img)[None, None]  # (1, 1, H, W)
        tensor = torch.nn.functional.interpolate(
            tensor, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
        )
        tensor = tensor.repeat(1, 3, 1, 1)
        mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)
        return ((tensor - mean) / std).to(self.device)

    def extract(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        self.warmup()
        torch = self._torch
        with torch.no_grad():
            embedding = self._model(self._preprocess(image, mask))
        return embedding.squeeze(0).cpu().numpy()

    def describe(self) -> dict:
        return {
            "name": self.name,
            "family": self.family,
            "dim": self.dim,
            "backbone": "resnet50",
            "weights": self.weights,
            "image_size": self.image_size,
            "frozen": True,
            "needs_mask": False,
            "pretraining_domain": "natural images",
        }


class _Pending(FeatureExtractor):
    """Base de los extractores todavia no implementados."""

    requirement = ""

    def extract(self, image, mask=None):  # noqa: D102
        raise NotImplementedError(
            f"El extractor {self.name!r} de la familia {self.family!r} todavia no esta "
            f"implementado. Falta: {self.requirement}"
        )

    def describe(self) -> dict:
        return {
            "name": self.name,
            "family": self.family,
            "dim": self.dim,
            "implemented": False,
            "requirement": self.requirement,
        }


MAMMO_CLIP_DIR = str(rutas.pesos("mammo_clip"))
#: Normalizacion con la que se preentreno Mammo-CLIP (config del checkpoint).
MAMMO_CLIP_MEAN, MAMMO_CLIP_STD = 0.3089279, 0.25053555408335154


def mammo_clip_state_dict(variant: str = "b5"):
    """Pesos del codificador de imagen de Mammo-CLIP (Ghosh et al., MICCAI 2024).

    Extraidos una vez del checkpoint de shawn24/Mammo-CLIP en Hugging Face
    (preentrenado solo con UPMC, ni CBIS-DDSM ni VinDr), cargado con
    `weights_only` tras revisar que el pickle no referencia nada ejecutable.
    Licencia CC BY-NC-SA 4.0: uso academico, derivados con la misma licencia.
    """
    import os

    import torch

    name = {"b5": "b5-model-best-epoch-7", "b2": "b2-model-best-epoch-10"}[variant]
    path = os.path.join(os.environ.get("MAMMO_CLIP_DIR", MAMMO_CLIP_DIR), f"{name}_image_encoder.pt")
    return torch.load(path, map_location="cpu", weights_only=True)["state_dict"]


def _region_masks(mask: np.ndarray, band_frac: float = 0.06, sectors: int = 8):
    """Interior, banda del contorno y sectores angulares de la banda, en la resolucion de la mascara.

    La banda mide `band_frac` del lado a cada lado del borde. Los sectores parten
    la banda por angulo alrededor del centroide, empezando en el mas alejado del
    centroide para que el orden no dependa de la rotacion de la imagen.
    """
    from scipy import ndimage

    width = max(1, int(round(band_frac * mask.shape[0])))
    outer = ndimage.binary_dilation(mask, iterations=width)
    inner = ndimage.binary_erosion(mask, iterations=width)
    band = outer & ~inner
    rows, cols = np.nonzero(mask)
    cy, cx = rows.mean(), cols.mean()
    yy, xx = np.mgrid[: mask.shape[0], : mask.shape[1]]
    angle = np.arctan2(yy - cy, xx - cx)
    edge = mask & ~ndimage.binary_erosion(mask)
    ey, ex = np.nonzero(edge)
    far = np.argmax((ey - cy) ** 2 + (ex - cx) ** 2) if len(ey) else 0
    start = np.arctan2(ey[far] - cy, ex[far] - cx) if len(ey) else 0.0
    sector = (((angle - start) % (2 * np.pi)) / (2 * np.pi) * sectors).astype(int) % sectors
    return {"interior": mask, "band": band, "sectors": [band & (sector == k) for k in range(sectors)]}


def _region_pool(fmap, mask: np.ndarray, pooling: str):
    """Promedios de `fmap` por region: banda, sectores o combinaciones con el interior."""
    import torch
    import torch.nn.functional as F

    regions = _region_masks(mask)
    def avg(region):
        m = torch.from_numpy(region.astype(np.float32))[None, None].to(fmap.device)
        m = F.interpolate(m, size=fmap.shape[-2:], mode="area")
        if m.sum() == 0:
            return fmap.mean(dim=(2, 3))
        return (fmap * m).sum(dim=(2, 3)) / m.sum()
    parts = []
    if "mask" in pooling:
        parts.append(avg(regions["interior"]))
    if "band" in pooling:
        parts.append(avg(regions["band"]))
    if "sectors" in pooling:
        parts += [avg(r) for r in regions["sectors"]]
    return torch.cat(parts, dim=1)


class _FrozenMaskedExtractor(FeatureExtractor):
    """Base comun: recorte reescalado, red congelada y promedio dentro de la mascara.

    `pooling="mask"` promedia las activaciones de la ultima etapa solo donde hay
    masa (lo que la sonda de exp002 mostro que conserva mas); `"global"` promedia
    la ventana entera; `"cls"` (solo transformadores) usa el token de clase.
    """

    def __init__(self, image_size: int = 448, device: str = "cpu", pooling: str = "mask"):
        self.image_size, self.device, self.pooling = int(image_size), device, pooling
        self._model = None

    def _tensor(self, image):
        import torch

        img = np.asarray(image, dtype=np.float32)
        t = torch.from_numpy(img)[None, None]
        return torch.nn.functional.interpolate(t, size=(self.image_size, self.image_size),
                                               mode="bilinear", align_corners=False)

    def _pool(self, fmap, mask):
        import torch

        if self.pooling == "global" or mask is None or not np.asarray(mask).any():
            return fmap.mean(dim=(2, 3))
        if self.pooling in ("band", "sectors", "mask+band", "mask+band+sectors"):
            return _region_pool(fmap, np.asarray(mask, bool), self.pooling)
        m = torch.from_numpy(np.asarray(mask, dtype=np.float32))[None, None].to(fmap.device)
        m = torch.nn.functional.interpolate(m, size=fmap.shape[-2:], mode="area")
        if m.sum() == 0:
            return fmap.mean(dim=(2, 3))
        return (fmap * m).sum(dim=(2, 3)) / m.sum()


@register
class Dinov2Extractor(_FrozenMaskedExtractor):
    """Transformador de vision auto-supervisado de proposito general (DINOv2 ViT-B/14, timm).

    Decision fijada (19/10 quedaba pendiente): por defecto se promedian los
    tokens de parche que caen dentro de la mascara (`pooling="mask"`), que es lo
    comparable con las demas familias; `pooling="cls"` queda como ablacion.
    """

    name = "dinov2"
    family = "transformer"
    dim = 768

    def __init__(self, image_size: int = 448, device: str = "cpu", pooling: str = "mask",
                 layers: str = "last", size: str = "base"):
        super().__init__(image_size, device, pooling)
        self.layers, self.size = layers, size
        self.dim = {"small": 384, "base": 768, "large": 1024}[size]

    def warmup(self) -> None:
        if self._model is not None:
            return
        import timm

        model = timm.create_model(f"vit_{self.size}_patch14_dinov2.lvd142m", pretrained=True, num_classes=0,
                                  img_size=self.image_size)
        self._model = model.eval().to(self.device)
        for p in self._model.parameters():
            p.requires_grad_(False)

    def extract(self, image, mask=None):
        import torch

        self.warmup()
        x = self._tensor(image).repeat(1, 3, 1, 1)
        mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)
        x = ((x - mean) / std).to(self.device)
        side = self.image_size // 14
        with torch.no_grad():
            if self.layers == "last":
                tokens = self._model.forward_features(x)  # (1, 1 + parches, dim)
                if self.pooling == "cls":
                    return tokens[0, 0].float().cpu().numpy()
                fmaps = [tokens[:, -side * side :].float().transpose(1, 2).reshape(1, -1, side, side)]
            else:
                # Capas intermedias: 4 bloques repartidos (p. ej. 3, 6, 9, 12 en ViT-B) concatenados.
                n = len(self._model.blocks)
                idx = [n // 4 - 1, n // 2 - 1, 3 * n // 4 - 1, n - 1]
                fmaps = [f.float() for f in self._model.get_intermediate_layers(x, n=idx, reshape=True)]
        return torch.cat([self._pool(f, mask) for f in fmaps], dim=1)[0].cpu().numpy()

    def describe(self) -> dict:
        return {"name": self.name, "family": self.family, "dim": self.dim, "backbone": "vit_base_patch14_dinov2",
                "image_size": self.image_size, "pooling": self.pooling, "frozen": True,
                "pretraining_domain": "natural images (self-supervised)"}


@register
class MammoClipExtractor(_FrozenMaskedExtractor):
    """Codificador de imagen de Mammo-CLIP (EfficientNet), preentrenado con pares mamografia-informe.

    Es el unico de la comparacion cuyo espacio ya esta alineado con el lenguaje
    radiologico (Ghosh et al., MICCAI 2024). Pesos: ver `mammo_clip_state_dict`.
    """

    name = "mammo_clip"
    family = "mammo_pretrained"
    dim = 2048

    def __init__(self, image_size: int = 448, device: str = "cpu", pooling: str = "mask", variant: str = "b5"):
        super().__init__(image_size, device, pooling)
        self.variant = variant
        self.dim = {"b5": 2048, "b2": 1408}[variant]

    def warmup(self) -> None:
        if self._model is not None:
            return
        import segmentation_models_pytorch as smp

        encoder = smp.create_model("Unet", encoder_name=f"efficientnet-{self.variant}", encoder_weights=None,
                                   in_channels=3, classes=1).encoder
        encoder.load_state_dict(mammo_clip_state_dict(self.variant), strict=False)
        self._model = encoder.eval().to(self.device)
        for p in self._model.parameters():
            p.requires_grad_(False)

    def extract(self, image, mask=None):
        import torch

        self.warmup()
        x = ((self._tensor(image) - MAMMO_CLIP_MEAN) / MAMMO_CLIP_STD).repeat(1, 3, 1, 1).to(self.device)
        with torch.no_grad():
            fmap = self._model(x)[-1].float()
            fmap = self._model._swish(self._model._bn1(self._model._conv_head(fmap))) if hasattr(self._model, "_conv_head") else fmap
        return self._pool(fmap, mask)[0].cpu().numpy()

    def describe(self) -> dict:
        return {"name": self.name, "family": self.family, "dim": self.dim, "backbone": f"efficientnet-{self.variant}",
                "image_size": self.image_size, "pooling": self.pooling, "frozen": True,
                "pretraining_domain": "mammography + reports (UPMC)", "license": "CC BY-NC-SA 4.0"}
