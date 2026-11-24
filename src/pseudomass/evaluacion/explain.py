"""Explicabilidad del segmentador: en que parte de la imagen se apoya.

Se usan dos metodos que responden a la misma pregunta por caminos distintos, a
proposito. Si coinciden, la explicacion es creible; si no, al menos uno miente.

**Seg-Grad-CAM** (Vinogradova et al., AAAI 2020). Adapta Grad-CAM a
segmentacion. Grad-CAM pregunta "que mapas de activacion de esta capa empujan la
salida hacia arriba". En clasificacion la salida es la puntuacion de una clase;
aqui es la suma de las puntuaciones de los pixeles que el modelo marco como
masa. Se pondera cada mapa por el gradiente medio de esa suma y se suman. Es
barato (una pasada hacia atras) pero depende de la capa elegida y solo ve lo
que esa capa representa.

**Oclusion.** No mira dentro del modelo: tapa un cuadrado de la imagen con gris,
vuelve a predecir y mide cuanto cambia la mascara. Se repite barriendo toda la
imagen. Es lento (cientos de pasadas) pero mide un efecto real sobre la salida,
no un indicio interno, asi que sirve para contrastar el mapa anterior.

Una advertencia que hay que tener presente al leer los mapas: en un segmentador
lo esperable es que ambos se enciendan sobre la masa, porque eso es lo que la
red tiene que marcar. Lo informativo no es que el mapa caiga en la lesion, sino
**cuanto cae fuera** (uso de contexto) y **si se concentra en el borde o en el
interior**, que es lo que se cuantifica aqui con tres zonas: interior, banda del
contorno y exterior.
"""

from __future__ import annotations

import numpy as np


def seg_grad_cam(model, image, layer) -> np.ndarray:
    """Mapa Seg-Grad-CAM de `layer` para una imagen (1, 1, H, W). Devuelve (H, W) en [0, 1]."""
    import torch
    import torch.nn.functional as F

    # Los pesos estan congelados, asi que el grafo de gradientes se abre desde la entrada.
    image = image.clone().requires_grad_(True)
    store = {}
    handle = layer.register_forward_hook(lambda _m, _i, out: store.__setitem__("a", out))
    try:
        model.zero_grad(set_to_none=True)
        logits = model(image)
        activation = store["a"]
        region = (logits > 0).float()
        if region.sum() == 0:  # el modelo no marco nada: se explica la salida entera
            region = torch.ones_like(logits)
        score = (logits * region).sum()
        gradient = torch.autograd.grad(score, activation)[0]
    finally:
        handle.remove()
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().float().cpu().numpy()
    return cam / cam.max() if cam.max() > 0 else cam


def occlusion_map(model, image, window: int = 64, stride: int = 32, batch: int = 64) -> np.ndarray:
    """Cuanto cae la mascara predicha al tapar cada zona. Devuelve (H, W) en [0, 1].

    El efecto de tapar una ventana es la fraccion de probabilidad de masa que se
    pierde dentro de la mascara original. Cada pixel recibe la media de los
    efectos de las ventanas que lo cubren.
    """
    import torch

    size = image.shape[-1]
    with torch.no_grad():
        base = torch.sigmoid(model(image).float())
        region = base > 0.5
        if region.sum() == 0:
            return np.zeros((size, size), dtype=np.float32)
        reference = base[region].sum()
        fill = image.mean()
        positions = [(r, c) for r in range(0, size - window + 1, stride)
                     for c in range(0, size - window + 1, stride)]
        effect = torch.zeros((size, size), device=image.device)
        count = torch.zeros((size, size), device=image.device)
        for start in range(0, len(positions), batch):
            chunk = positions[start : start + batch]
            occluded = image.repeat(len(chunk), 1, 1, 1)
            for i, (r, c) in enumerate(chunk):
                occluded[i, :, r : r + window, c : c + window] = fill
            prob = torch.sigmoid(model(occluded).float())
            kept = (prob * region).sum(dim=(1, 2, 3))
            drop = torch.clamp(1 - kept / reference, min=0)
            for i, (r, c) in enumerate(chunk):
                effect[r : r + window, c : c + window] += drop[i]
                count[r : r + window, c : c + window] += 1
    out = (effect / count.clamp(min=1)).cpu().numpy()
    return out / out.max() if out.max() > 0 else out


def zone_shares(heatmap: np.ndarray, mask: np.ndarray, band: int = 12) -> dict:
    """Reparto del mapa entre interior, banda del contorno y exterior de la masa.

    Se da tambien la superficie de cada zona: un 30% del mapa en una banda que
    ocupa el 5% de la imagen es una concentracion fuerte; en una que ocupa el
    30% no dice nada. La columna `*_density` es ese cociente, y vale 1 cuando el
    mapa no distingue la zona del resto.
    """
    from scipy import ndimage

    mask = mask.astype(bool)
    structure = np.ones((3, 3), dtype=bool)
    outer = ndimage.binary_dilation(mask, structure, iterations=band)
    inner = ndimage.binary_erosion(mask, structure, iterations=band)
    zones = {"interior": inner, "border": outer & ~inner, "exterior": ~outer}
    total = float(heatmap.sum())
    out = {}
    for name, zone in zones.items():
        share = float(heatmap[zone].sum()) / total if total > 0 else 0.0
        area = float(zone.mean())
        out[f"{name}_share"] = share
        out[f"{name}_area"] = area
        out[f"{name}_density"] = share / area if area > 0 else 0.0
    return out
