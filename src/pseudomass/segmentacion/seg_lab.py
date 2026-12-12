"""Laboratorio de segmentacion: lineas base, ablaciones y su explicacion (exp005 en adelante).

exp002 dejo una leccion: el Dice con la ventana centrada en la masa casi no
distingue un modelo de un circulo fijo (0,811). Optimizar contra esa cifra es
optimizar contra la localizacion que se le regala al modelo. Por eso cada
corrida de este laboratorio se mide con cuatro familias de numeros, iguales para
todas, y **las decisiones se toman en validacion**; la prueba solo se informa:

1.  **Segmentacion.** Dice e IoU con ventana centrada (comparable con la
    literatura) y **Dice con la ventana desplazada al azar** (desplazamientos
    fijos por masa, los mismos para todos los modelos), que obliga a localizar.
2.  **Contorno.** HD95 y F1 de borde con tolerancia de 3 px. La tesis necesita
    forma y margen, y esos viven en el contorno; el Dice apenas lo nota.
3.  **Explicabilidad**, sobre las mismas masas de prueba para todos los modelos:
    Seg-Grad-CAM del codificador y del decodificador, oclusion, su reparto por
    zonas (interior, banda del contorno, exterior) y **fidelidad por borrado**:
    se tapan los pixeles que cada mapa marca como mas importantes y se mide
    cuanto cae la mascara predicha, frente a tapar pixeles al azar. Un mapa que
    no hace caer la salida mas que el azar no explica nada, por bonito que sea.
4.  **Embedding.** Sonda lineal de forma, margen y malignidad sobre el
    embedding del codificador agrupado dentro de la mascara predicha: cuanta
    informacion BI-RADS deja leer lo que llegaria al modelo de lenguaje.

Variables que se pueden cambiar desde el YAML, una por ablacion: arquitectura y
codificador, preentrenamiento, perdida, aumentacion, cabezas auxiliares de forma
y margen (multitarea), epocas, semilla y TTA en la evaluacion.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np

from pseudomass.segmentacion.segmentation import CROP

warnings.filterwarnings("ignore", category=UserWarning)


# --- datos ----------------------------------------------------------------
def _labels(split):
    from pseudomass.datos.curation.cbis_ddsm import MARGIN_MAP, PATHOLOGY_MAP, SHAPE_MAP
    from pseudomass.evaluacion.analysis import _first_term

    split = split.copy()
    split["shape"] = split.mass_shape.map(lambda v: _first_term(v, SHAPE_MAP))
    split["margin"] = split.mass_margin.map(lambda v: _first_term(v, MARGIN_MAP))
    split["malignant"] = split.pathology.map(
        lambda v: "malignant" if PATHOLOGY_MAP.get(v.upper()) == "malignant" else "benign")
    return split


SHAPES = ["irregular", "lobulated", "oval", "round"]
MARGINS = ["circumscribed", "indistinct", "microlobulated", "obscured", "spiculated"]


class LabDataset:
    """Parches en memoria con aumentacion configurable y etiquetas BI-RADS para la multitarea."""

    def __init__(self, images, targets, masks, shape_y, margin_y, train: bool, aug: str = "base",
                 seed: int = 0, boundary: bool = False):
        self.images, self.targets, self.masks = images, targets, masks
        self.shape_y, self.margin_y = shape_y, margin_y
        self.train, self.aug, self.seed, self.boundary = train, aug, seed, boundary
        self.epoch = 0

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        import torch

        rng = np.random.default_rng([self.seed, self.epoch, i])
        image, target, mask = self.images[i], self.targets[i], self.masks[i]
        margin = image.shape[0] - CROP
        top = left = margin // 2
        if self.train:
            top, left = rng.integers(0, margin + 1, size=2)
        image = image[top : top + CROP, left : left + CROP].astype(np.float32) / 65535.0
        target = target[top : top + CROP, left : left + CROP].astype(np.float32)
        mask = mask[top : top + CROP, left : left + CROP].astype(np.float32)
        if self.train:
            k = int(rng.integers(0, 4))
            image, target, mask = np.rot90(image, k), np.rot90(target, k), np.rot90(mask, k)
            if rng.random() < 0.5:
                image, target, mask = image[:, ::-1], target[:, ::-1], mask[:, ::-1]
            image = np.clip(image ** rng.uniform(0.7, 1.4) * rng.uniform(0.9, 1.1), 0, 1)
            if self.aug == "strong":
                image, target, mask = _strong_aug(image, target, mask, rng)
        out = {"image": torch.from_numpy(np.ascontiguousarray(image))[None],
               "target": torch.from_numpy(np.ascontiguousarray(target))[None],
               "mask": torch.from_numpy(np.ascontiguousarray(mask))[None],
               "shape": torch.tensor(self.shape_y[i]), "margin": torch.tensor(self.margin_y[i])}
        if self.boundary:
            out["sdm"] = torch.from_numpy(_signed_distance(target > 0.5))[None]
        return out


def _strong_aug(image, target, mask, rng):
    """Escala, deformacion elastica suave, desenfoque o nitidez y ruido: imitan otros equipos."""
    import cv2

    size = image.shape[0]
    scale = rng.uniform(0.85, 1.15)
    angle = rng.uniform(-20, 20)
    matrix = cv2.getRotationMatrix2D((size / 2, size / 2), angle, scale)
    warp = lambda a, interp: cv2.warpAffine(a, matrix, (size, size), flags=interp, borderValue=0)
    image = warp(np.ascontiguousarray(image), cv2.INTER_LINEAR)
    target = warp(np.ascontiguousarray(target), cv2.INTER_NEAREST)
    mask = warp(np.ascontiguousarray(mask), cv2.INTER_NEAREST)
    if rng.random() < 0.3:
        dx = cv2.GaussianBlur(rng.uniform(-1, 1, (size, size)).astype(np.float32), (0, 0), 24) * 60
        dy = cv2.GaussianBlur(rng.uniform(-1, 1, (size, size)).astype(np.float32), (0, 0), 24) * 60
        gx, gy = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32))
        mx, my = gx + dx, gy + dy
        image = cv2.remap(image, mx, my, cv2.INTER_LINEAR)
        target = cv2.remap(target, mx, my, cv2.INTER_NEAREST)
        mask = cv2.remap(mask, mx, my, cv2.INTER_NEAREST)
    r = rng.random()
    if r < 0.25:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.5, 1.5))
    elif r < 0.5:
        blur = cv2.GaussianBlur(image, (0, 0), 2.0)
        image = np.clip(image + rng.uniform(0.3, 1.0) * (image - blur), 0, 1)
    if rng.random() < 0.3:
        image = np.clip(image + rng.normal(0, rng.uniform(0.005, 0.02), image.shape).astype(np.float32), 0, 1)
    return image, target, mask


def _signed_distance(mask: np.ndarray) -> np.ndarray:
    """Distancia con signo al contorno, normalizada por el lado: negativa dentro, positiva fuera."""
    from scipy import ndimage

    if not mask.any():
        return np.ones(mask.shape, np.float32)
    outside = ndimage.distance_transform_edt(~mask)
    inside = ndimage.distance_transform_edt(mask)
    return ((outside - inside) / mask.shape[0]).astype(np.float32)


# --- modelo ---------------------------------------------------------------
def build(spec: dict):
    import segmentation_models_pytorch as smp

    weights = spec.get("weights", "imagenet")
    if str(weights).startswith("mammo_clip"):
        # Codificador EfficientNet de Mammo-CLIP (UPMC, CC BY-NC-SA 4.0): espera 3 canales normalizados.
        import torch

        from pseudomass.caracteristicas.deep import mammo_clip_state_dict

        seg = smp.create_model(spec["arch"], encoder_name=spec["encoder"], encoder_weights=None,
                               in_channels=3, classes=1)
        seg.encoder.load_state_dict(mammo_clip_state_dict(weights.split("_")[-1]), strict=False)
        return _module()(seg, multitask=float(spec.get("multitask", 0)) > 0, three_channel=True)
    seg = smp.create_model(spec["arch"], encoder_name=spec["encoder"],
                           encoder_weights=weights, in_channels=1, classes=1)
    return _module()(seg, multitask=float(spec.get("multitask", 0)) > 0)


def _masked_pool(features, weight):
    """Promedio de cada mapa de activacion dentro de `weight` (B,1,H,W), concatenado."""
    import torch
    import torch.nn.functional as F

    pooled = []
    for f in features:
        w = F.interpolate(weight, size=f.shape[-2:], mode="area")
        w = torch.where(w.sum(dim=(2, 3), keepdim=True) > 0, w, torch.ones_like(w))
        pooled.append((f * w).sum(dim=(2, 3)) / w.sum(dim=(2, 3)))
    return torch.cat(pooled, dim=1)


def _module():
    import torch.nn as nn

    class LabModelImpl(nn.Module):
        """El segmentador de smp y, si se pide, cabezas de forma y margen sobre el codificador.

        Las cabezas leen el embedding agrupado dentro de la mascara (la anotada en
        entrenamiento, la predicha en prueba): asi el embedding que llegaria al
        modelo de lenguaje se entrena para conservar justamente forma y margen.
        """

        def __init__(self, seg, multitask: bool, three_channel: bool = False):
            super().__init__()
            self.seg = seg
            self.multitask = multitask
            self.three_channel = three_channel
            self._features = None
            seg.encoder.register_forward_hook(lambda _m, _i, out: setattr(self, "_features", out))
            if multitask:
                dim = sum(seg.encoder.out_channels[-2:])
                self.shape_head = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim, len(SHAPES)))
                self.margin_head = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim, len(MARGINS)))

        def forward(self, x):
            if self.three_channel:
                from pseudomass.caracteristicas.deep import MAMMO_CLIP_MEAN, MAMMO_CLIP_STD

                x = ((x - MAMMO_CLIP_MEAN) / MAMMO_CLIP_STD).repeat(1, 3, 1, 1)
            return self.seg(x)

        def embedding(self, pool_weight):
            """Embedding de la ultima pasada, agrupado dentro de `pool_weight`."""
            return _masked_pool(list(self._features)[-2:], pool_weight)

        def heads(self, pool_weight):
            emb = self.embedding(pool_weight)
            return self.shape_head(emb), self.margin_head(emb)

    return LabModelImpl


# --- perdidas -------------------------------------------------------------
def seg_loss(logits, target, kind: str, sdm=None, boundary_weight: float = 0.3):
    import torch
    import torch.nn.functional as F

    prob = torch.sigmoid(logits)
    dims = (1, 2, 3)
    bce = F.binary_cross_entropy_with_logits(logits, target)
    if kind == "focal_tversky":
        tp = (prob * target).sum(dims)
        fp = (prob * (1 - target)).sum(dims)
        fn = ((1 - prob) * target).sum(dims)
        tversky = (tp + 1) / (tp + 0.3 * fp + 0.7 * fn + 1)
        return bce + ((1 - tversky) ** 0.75).mean()
    inter = (prob * target).sum(dims)
    dice = 1 - (2 * inter + 1) / (prob.sum(dims) + target.sum(dims) + 1)
    loss = bce + dice.mean()
    if kind == "bce_dice_boundary":
        loss = loss + boundary_weight * (prob * sdm).mean()  # Kervadec et al., MIDL 2019
    elif kind != "bce_dice":
        raise ValueError(f"Perdida desconocida: {kind}")
    return loss


# --- metricas -------------------------------------------------------------
def _boundary(mask):
    from scipy import ndimage

    return mask & ~ndimage.binary_erosion(mask)


def contour_metrics(pred: np.ndarray, target: np.ndarray, tol: float = 3.0) -> dict:
    """Dice, IoU, HD95 (px) y F1 de borde con tolerancia `tol` px."""
    from scipy import ndimage

    inter = float(np.logical_and(pred, target).sum())
    total = float(pred.sum() + target.sum())
    dice = 1.0 if total == 0 else 2 * inter / total
    iou = 1.0 if total == 0 else inter / (total - inter)
    if not pred.any() or not target.any():
        return {"dice": dice, "iou": iou, "hd95": float(np.hypot(*pred.shape)), "bf1": 0.0}
    bp, bt = _boundary(pred), _boundary(target)
    dt_t = ndimage.distance_transform_edt(~bt)
    dt_p = ndimage.distance_transform_edt(~bp)
    d_pt, d_tp = dt_t[bp], dt_p[bt]
    precision, recall = float((d_pt <= tol).mean()), float((d_tp <= tol).mean())
    bf1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"dice": dice, "iou": iou, "hd95": float(np.percentile(np.concatenate([d_pt, d_tp]), 95)), "bf1": bf1}


def predict(model, images: np.ndarray, device, batch: int = 32, tta: bool = False) -> np.ndarray:
    """Probabilidades (N, CROP, CROP) de recortes ya preparados (uint16)."""
    import torch

    out = []
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(images), batch):
            x = torch.from_numpy(images[s : s + batch].astype(np.float32) / 65535.0)[:, None].to(device)
            p = torch.sigmoid(model(x).float())
            if tta:
                p = p + torch.sigmoid(model(x.flip(-1)).float()).flip(-1)
                p = p + torch.sigmoid(model(x.flip(-2)).float()).flip(-2)
                p = p / 3
            out.append(p[:, 0].cpu().numpy())
    return np.concatenate(out)


def _crops(images, targets, offsets):
    imgs = np.stack([im[t : t + CROP, l : l + CROP] for im, (t, l) in zip(images, offsets)])
    tgts = np.stack([tg[t : t + CROP, l : l + CROP] for tg, (t, l) in zip(targets, offsets)]) > 0
    return imgs, tgts


def evaluate_part(model, images, targets, device, seed: int, tta: bool = False):
    """Metricas por masa con ventana centrada y desplazada. Devuelve (DataFrame, prob centrada)."""
    import pandas as pd

    from pseudomass.evaluacion.analysis import _central_component

    margin = images.shape[-1] - CROP
    centred = np.full((len(images), 2), margin // 2)
    shifted = np.random.default_rng(seed).integers(0, margin + 1, size=(len(images), 2))
    rows = [dict() for _ in range(len(images))]
    kept = None
    for name, offsets in (("c", centred), ("s", shifted)):
        imgs, tgts = _crops(images, targets, offsets)
        prob = predict(model, imgs, device, tta=tta)
        if name == "c":
            kept = prob
        for i, (p, t) in enumerate(zip(prob, tgts)):
            m = contour_metrics(p > 0.5, t)
            if name == "c":
                rows[i] |= m
                # El contorno que importa para forma y margen es el de la masa, no restos sueltos.
                rows[i]["bf1_main"] = contour_metrics(_central_component(p > 0.5), t)["bf1"]
            else:
                rows[i]["dice_shifted"] = m["dice"]
    return pd.DataFrame(rows), kept


def _summarise(frame, prefix: str) -> dict:
    return {f"{prefix}_dice": round(float(frame.dice.mean()), 4),
            f"{prefix}_dice_median": round(float(frame.dice.median()), 4),
            f"{prefix}_iou": round(float(frame.iou.mean()), 4),
            f"{prefix}_dice_shifted": round(float(frame.dice_shifted.mean()), 4),
            f"{prefix}_hd95": round(float(frame.hd95.median()), 2),
            f"{prefix}_bf1": round(float(frame.bf1.mean()), 4),
            f"{prefix}_bf1_main": round(float(frame.bf1_main.mean()), 4),
            f"{prefix}_dice_below_0.5": round(float((frame.dice < 0.5).mean()), 4)}


# --- explicabilidad ----------------------------------------------------------
def _gradcam(model, x, where: str):
    """Seg-Grad-CAM sobre la salida del codificador (nivel mas profundo) o del decodificador."""
    import torch
    import torch.nn.functional as F

    store = {}
    module = model.seg.encoder if where == "encoder" else model.seg.decoder
    pick = (lambda out: out[-1]) if where == "encoder" else (lambda out: out)
    handle = module.register_forward_hook(lambda _m, _i, out: store.__setitem__("a", pick(out)))
    try:
        x = x.clone().requires_grad_(True)
        logits = model(x)
        region = (logits > 0).float()
        if region.sum() == 0:
            region = torch.ones_like(logits)
        grad = torch.autograd.grad((logits * region).sum(), store["a"])[0]
    finally:
        handle.remove()
    act = store["a"]
    cam = F.relu((grad.mean(dim=(2, 3), keepdim=True) * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().float().cpu().numpy()
    return cam / cam.max() if cam.max() > 0 else cam


def deletion_curve(model, x, heatmap, fractions=(0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5), rng=None):
    """Fraccion de la mascara predicha que sobrevive al tapar los pixeles mas importantes.

    Devuelve (curva del mapa, curva de referencia). Dos decisiones para que la
    comparacion sea justa (Hooker et al., NeurIPS 2019; Petsiuk et al., BMVC 2018):

    *   Lo tapado se rellena con la **imagen muy desenfocada**, no con un gris
        plano ni con ruido: asi se quita informacion sin introducir un patron
        que la red nunca vio.
    *   La referencia es un **mapa aleatorio suavizado** (ruido filtrado con una
        gaussiana del tamano de una masa pequena), no pixeles sueltos al azar.
        Borrar pixeles sueltos crea "sal y pimienta" que hunde cualquier
        prediccion por si solo y haria parecer infiel a cualquier mapa.
    """
    import torch
    import torch.nn.functional as F
    from scipy import ndimage

    rng = rng or np.random.default_rng(0)
    with torch.no_grad():
        base = torch.sigmoid(model(x).float())
        region = base > 0.5
        if region.sum() == 0:
            return None, None
        reference = (base * region).sum()
        sigma = 21.0
        k = int(4 * sigma) | 1
        coords = torch.arange(k, device=x.device, dtype=torch.float32) - k // 2
        g = torch.exp(-(coords**2) / (2 * sigma**2))
        g = g / g.sum()
        blurred = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k))
        blurred = F.conv2d(F.pad(blurred, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1))
        n = heatmap.size
        noise = ndimage.gaussian_filter(rng.standard_normal(heatmap.shape), 16)
        curves = []
        for ranking in (heatmap, noise):
            order = torch.from_numpy(np.argsort(-ranking.ravel()).copy()).to(x.device)
            batch = x.repeat(len(fractions), 1, 1, 1)
            for i, f in enumerate(fractions):
                idx = order[: int(f * n)]
                flat = batch[i, 0].view(-1)
                flat[idx] = blurred[0, 0].reshape(-1)[idx]
            prob = torch.sigmoid(model(batch).float())
            curves.append(((prob * region).sum(dim=(1, 2, 3)) / reference).cpu().numpy())
    return curves[0], curves[1]


def explain(model, images, unions, ids, scores, device, out_dir: Path, figure_rows: int = 6):
    """Explicabilidad sobre un subconjunto fijo de prueba: zonas, fidelidad y figura de ejemplos."""
    import pandas as pd
    import torch

    from pseudomass.evaluacion.analysis import _figure
    from pseudomass.evaluacion.explain import occlusion_map, zone_shares

    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    fractions = (0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5)
    rows, kept = [], {}
    order = np.argsort(scores)
    picks = set(np.asarray(ids)[order[np.linspace(0, len(order) - 1, figure_rows).round().astype(int)]])
    rng = np.random.default_rng(0)
    for i, lesion_id in enumerate(ids):
        x = torch.from_numpy(images[i].astype(np.float32) / 65535.0)[None, None].to(device)
        maps = {"gradcam_encoder": _gradcam(model, x, "encoder"),
                "gradcam_decoder": _gradcam(model, x, "decoder"),
                "occlusion": occlusion_map(model, x)}
        row = {"lesion_id": lesion_id, "dice": float(scores[i])}
        for name, heat in maps.items():
            row |= {f"{name}_{k}": v for k, v in zone_shares(heat, unions[i] > 0).items()}
            curve, rand = deletion_curve(model, x, heat, fractions, rng)
            if curve is not None:
                auc = float(np.trapezoid(curve, fractions) / fractions[-1])
                auc_r = float(np.trapezoid(rand, fractions) / fractions[-1])
                row |= {f"{name}_deletion_auc": auc, f"{name}_deletion_auc_random": auc_r,
                        f"{name}_faithfulness": auc_r - auc}
        rows.append(row)
        if lesion_id in picks:
            with torch.no_grad():
                pred = (torch.sigmoid(model(x)) > 0.5)[0, 0].cpu().numpy()
            kept[lesion_id] = (images[i], unions[i] > 0, pred, maps)
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "explain_per_lesion.csv", index=False)
    summary = {}
    for name in ("gradcam_encoder", "gradcam_decoder", "occlusion"):
        summary[name] = {z: round(float(frame[f"{name}_{z}_share"].mean()), 3) for z in ("interior", "border", "exterior")}
        if f"{name}_faithfulness" in frame:
            summary[name] |= {"deletion_auc": round(float(frame[f"{name}_deletion_auc"].mean()), 3),
                              "deletion_auc_random": round(float(frame[f"{name}_deletion_auc_random"].mean()), 3),
                              "faithfulness": round(float(frame[f"{name}_faithfulness"].mean()), 3)}
    (out_dir / "explain_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    picks_ordered = [ids[j] for j in order if ids[j] in kept]
    _figure(kept, picks_ordered, pd.Series(scores, index=ids), out_dir / "explain_examples.png")
    for p in model.parameters():
        p.requires_grad_(True)
    return summary


# --- sonda del embedding ---------------------------------------------------
def embeddings(model, images, weights, device, batch: int = 32) -> np.ndarray:
    import torch

    out = []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(images), batch):
            x = torch.from_numpy(images[s : s + batch].astype(np.float32) / 65535.0)[:, None].to(device)
            model(x)
            w = torch.from_numpy(weights[s : s + batch].astype(np.float32))[:, None].to(device)
            out.append(model.embedding(w).float().cpu().numpy())
    return np.concatenate(out)


def probe(model, split, images, masks, test_prob, device, seed: int) -> list[dict]:
    """Sonda lineal en la prueba oficial: embedding con mascara anotada (entrenamiento) y predicha (prueba)."""
    from pseudomass.evaluacion.analysis import _central_component, _score
    from pseudomass.schema import NOT_APPLICABLE

    train = (split.split != "test").to_numpy()
    test = ~train
    centre = (images.shape[-1] - CROP) // 2
    crop = lambda a: a[:, centre : centre + CROP, centre : centre + CROP]
    imgs, gts = crop(images), crop(masks) > 0
    pred = np.stack([_central_component(p > 0.5) for p in test_prob])
    x_train = embeddings(model, imgs[train], gts[train], device)
    x_test = embeddings(model, imgs[test], pred, device)
    rows = []
    for target in ("shape", "margin", "malignant"):
        y = split[target].to_numpy()
        keep_tr, keep_te = (y[train] != NOT_APPLICABLE), (y[test] != NOT_APPLICABLE)
        rows.append({"target": target, **_score(x_train[keep_tr], y[train][keep_tr],
                                                  x_test[keep_te], y[test][keep_te], seed)})
    return rows


def head_scores(model, split, images, test_prob, device) -> list[dict]:
    """Exactitud balanceada y calibracion (ECE) de las cabezas multitarea en la prueba, con mascara predicha."""
    import torch
    from sklearn.metrics import balanced_accuracy_score

    from pseudomass.evaluacion.analysis import _central_component

    test = (split.split == "test").to_numpy()
    centre = (images.shape[-1] - CROP) // 2
    imgs = images[test][:, centre : centre + CROP, centre : centre + CROP]
    pred = np.stack([_central_component(p > 0.5) for p in test_prob])
    probs = {"shape": [], "margin": []}
    model.eval()
    with torch.no_grad():
        for s in range(0, len(imgs), 32):
            x = torch.from_numpy(imgs[s : s + 32].astype(np.float32) / 65535.0)[:, None].to(device)
            model(x)
            w = torch.from_numpy(pred[s : s + 32].astype(np.float32))[:, None].to(device)
            a, b = model.heads(w)
            probs["shape"].append(torch.softmax(a.float(), 1).cpu().numpy())
            probs["margin"].append(torch.softmax(b.float(), 1).cpu().numpy())
    rows = []
    for target, classes in (("shape", SHAPES), ("margin", MARGINS)):
        p = np.concatenate(probs[target])
        y = split[test][target].to_numpy()
        keep = np.isin(y, classes)
        y_idx = np.array([classes.index(v) for v in y[keep]])
        p = p[keep]
        guess = p.argmax(1)
        conf = p.max(1)
        bins = np.linspace(0, 1, 11)
        ece = sum(abs((guess[(conf > lo) & (conf <= hi)] == y_idx[(conf > lo) & (conf <= hi)]).mean()
                      - conf[(conf > lo) & (conf <= hi)].mean()) * ((conf > lo) & (conf <= hi)).mean()
                  for lo, hi in zip(bins[:-1], bins[1:]) if ((conf > lo) & (conf <= hi)).any())
        rows.append({"target": target, "balanced_accuracy": round(float(balanced_accuracy_score(y_idx, guess)), 3),
                     "ece": round(float(ece), 3), "n": int(keep.sum())})
    return rows


# --- una corrida ----------------------------------------------------------
def run(spec: dict, config: dict, device: str = "cuda", smoke: bool = False, sin_prueba: bool = False) -> dict:
    """Entrena una corrida del YAML. Con `sin_prueba` termina tras medir validacion: los parches de prueba ni se cargan.

    La receta de entrenamiento es identica en los dos casos (la prueba solo se lee despues de elegir la epoca); es la
    forma de reentrenar el segmentador de la linea base, que tambien reajusta las cajas de la Fase 1, sin abrir la prueba.
    """
    import pandas as pd
    import torch

    from pseudomass.config import Paths
    from pseudomass.segmentacion.segmentation import load_patches

    seed = int(spec.get("seed", config["seed"]))
    torch.manual_seed(seed)
    np.random.seed(seed)
    paths = Paths.load()
    patch_dir = paths.datasets[config["patches"]]
    exp_dir = paths.outputs / "experiments" / config["name"]
    out_dir = exp_dir / ("_smoke" if smoke else "") / spec["name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    split = pd.read_csv(paths.outputs / "experiments" / config["split_from"] / "split.csv", dtype=str, keep_default_na=False)
    split = _labels(split)
    if smoke:
        split = pd.concat([split[split.split == s].head(n) for s, n in (("train", 48), ("val", 16), ("test", 16))])
    if sin_prueba:
        split = split[split.split != "test"]
    split = split.reset_index(drop=True)
    images, unions, masks = load_patches(patch_dir, split.lesion_id)
    shape_y = np.array([SHAPES.index(v) if v in SHAPES else -100 for v in split["shape"]])
    margin_y = np.array([MARGINS.index(v) if v in MARGINS else -100 for v in split["margin"]])
    part = {s: (split.split == s).to_numpy() for s in ("train", "val", "test")}
    fraction = float(spec.get("train_fraction", 1.0))
    if fraction < 1.0:
        # Curva de aprendizaje: una fraccion de las PACIENTES de entrenamiento, fija por semilla.
        patients = np.sort(split[part["train"]].patient_id.unique())
        keep = np.random.default_rng(seed).choice(patients, size=max(1, int(round(fraction * len(patients)))), replace=False)
        part["train"] = part["train"] & split.patient_id.isin(keep).to_numpy()

    training = dict(config["training"]) | dict(spec.get("training", {}))
    epochs = 1 if smoke else int(training["epochs"])
    loss_kind = spec.get("loss", "bce_dice")
    train_ds = LabDataset(images[part["train"]], unions[part["train"]], masks[part["train"]],
                          shape_y[part["train"]], margin_y[part["train"]], train=True,
                          aug=spec.get("aug", "base"), seed=seed, boundary=loss_kind == "bce_dice_boundary")
    loader = torch.utils.data.DataLoader(train_ds, batch_size=int(training["batch_size"]), shuffle=True,
                                         drop_last=True, num_workers=int(training.get("workers", 8)),
                                         persistent_workers=False)
    model = build(spec).to(device)
    lam = float(spec.get("multitask", 0))
    optimiser = torch.optim.AdamW(model.parameters(), lr=float(training["lr"]), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=float(training["lr"]),
                                                    total_steps=epochs * len(loader), pct_start=0.1)
    ce = torch.nn.CrossEntropyLoss(ignore_index=-100)

    val_images, val_targets = images[part["val"]], unions[part["val"]]
    history, best, started = [], -1.0, time.time()
    select = spec.get("select", "dice_shifted")  # criterio de seleccion de epoca, en validacion
    for epoch in range(1, epochs + 1):
        model.train()
        train_ds.epoch = epoch
        losses = []
        for batch in loader:
            x = batch["image"].to(device)
            y = batch["target"].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                aux = None
                if lam > 0:
                    a, b = model.heads(batch["mask"].to(device))
                    aux = ce(a.float(), batch["shape"].to(device)) + ce(b.float(), batch["margin"].to(device))
            loss = seg_loss(logits.float(), y, loss_kind, batch.get("sdm", torch.zeros(1)).to(device))
            if aux is not None and torch.isfinite(aux):
                loss = loss + lam * aux
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            scheduler.step()
            losses.append(loss.item())
        val_frame, _ = evaluate_part(model, val_images, val_targets, device, seed=1, tta=False)
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "val_dice": float(val_frame.dice.mean()),
               "val_dice_shifted": float(val_frame.dice_shifted.mean()), "val_bf1": float(val_frame.bf1.mean())}
        history.append(row)
        score = row[f"val_{select}"]
        if score > best:
            best = score
            torch.save(model.state_dict(), out_dir / "best.pt")
        if epoch % 10 == 0 or epoch == 1:
            print(f"[{spec['name']}] epoca {epoch}/{epochs} perdida {row['loss']:.3f} dice val {row['val_dice']:.3f} "
                  f"desplazada {row['val_dice_shifted']:.3f} bf1 {row['val_bf1']:.3f}", flush=True)
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    train_minutes = (time.time() - started) / 60

    tta = bool(spec.get("tta", False))
    summary = {"name": spec["name"], "spec": spec, "seed": seed, "epochs": epochs,
               "train_minutes": round(train_minutes, 1),
               "best_epoch": int(max(history, key=lambda h: h[f"val_{select}"])["epoch"]),
               "parameters_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 2)}
    test_prob = None
    for name in ("val",) if sin_prueba else ("val", "test"):
        frame, prob = evaluate_part(model, images[part[name]], unions[part[name]], device, seed=1, tta=tta)
        frame.insert(0, "lesion_id", split[part[name]].lesion_id.to_numpy())
        frame.to_csv(out_dir / f"{name}_per_lesion.csv", index=False)
        summary |= _summarise(frame, name)
        if name == "test":
            test_prob, test_frame = prob, frame
            np.save(out_dir / "test_prob.npy", (prob * 255).astype(np.uint8))
    if sin_prueba:
        summary["prueba"] = "no leida"
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        return summary

    # Embedding: lo que llegaria al modelo de lenguaje.
    summary["probe"] = probe(model, split, images, masks, test_prob, device, seed)
    if lam > 0:
        summary["heads"] = head_scores(model, split, images, test_prob, device)

    # Explicabilidad, sobre las mismas masas de prueba para todos los modelos.
    test_ids = split[part["test"]].lesion_id.to_numpy()
    n_explain = 8 if smoke else int(config.get("explain_n", 64))
    pick = np.sort(np.random.default_rng(0).choice(len(test_ids), size=min(n_explain, len(test_ids)), replace=False))
    centre = (images.shape[-1] - CROP) // 2
    ex_imgs = images[part["test"]][pick][:, centre : centre + CROP, centre : centre + CROP]
    ex_unions = unions[part["test"]][pick][:, centre : centre + CROP, centre : centre + CROP]
    summary["explain"] = explain(model, ex_imgs, ex_unions, list(test_ids[pick]),
                                 test_frame.dice.to_numpy()[pick], device, out_dir)
    summary["explain_version"] = 2
    summary["total_minutes"] = round((time.time() - started) / 60, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def reexplain(config_path, name: str, device: str = "cuda") -> dict:
    """Recalcula solo la explicabilidad de una corrida terminada (mismo subconjunto de prueba)."""
    import pandas as pd
    import torch

    from pseudomass.config import Paths, load_yaml
    from pseudomass.segmentacion.segmentation import load_patches

    config = load_yaml(config_path)
    spec = next(r for r in config["runs"] if r["name"] == name)
    paths = Paths.load()
    out_dir = paths.outputs / "experiments" / config["name"] / name
    split = pd.read_csv(paths.outputs / "experiments" / config["split_from"] / "split.csv", dtype=str,
                        keep_default_na=False)
    test = split[split.split == "test"].reset_index(drop=True)
    images, unions, _ = load_patches(paths.datasets[config["patches"]], test.lesion_id)
    model = build(spec | {"weights": None} if not str(spec.get("weights", "")).startswith("mammo_clip") else spec).to(device)
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    frame = pd.read_csv(out_dir / "test_per_lesion.csv")
    ids = test.lesion_id.to_numpy()
    pick = np.sort(np.random.default_rng(0).choice(len(ids), size=min(int(config.get("explain_n", 64)), len(ids)), replace=False))
    centre = (images.shape[-1] - CROP) // 2
    crop = lambda a: a[pick][:, centre : centre + CROP, centre : centre + CROP]
    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["explain"] = explain(model, crop(images), crop(unions), list(ids[pick]),
                                 frame.set_index("lesion_id").loc[ids[pick]].dice.to_numpy(), device, out_dir)
    summary["explain_version"] = 2
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary["explain"]


def collect(config_path) -> "pd.DataFrame":
    """Tabla comparativa de todas las corridas terminadas de un experimento."""
    import pandas as pd

    from pseudomass.config import Paths, load_yaml

    config = load_yaml(config_path)
    exp_dir = Paths.load().outputs / "experiments" / config["name"]
    rows = []
    for path in sorted(exp_dir.glob("*/summary.json")):
        s = json.loads(path.read_text())
        row = {k: v for k, v in s.items() if not isinstance(v, (dict, list))}
        for p in s.get("probe", []):
            row[f"probe_{p['target']}"] = p["balanced_accuracy"]
        for h in s.get("heads", []):
            row[f"head_{h['target']}"] = h["balanced_accuracy"]
            row[f"head_{h['target']}_ece"] = h["ece"]
        for m, z in s.get("explain", {}).items():
            row[f"{m}_exterior"] = z.get("exterior")
            row[f"{m}_faithfulness"] = z.get("faithfulness")
        rows.append(row)
    table = pd.DataFrame(rows)
    if len(table):
        table.to_csv(exp_dir / "summary.csv", index=False)
    return table


# --- despacho a GPU ---------------------------------------------------------
def dispatch(config_path, gpus=(0, 1, 2, 3), per_gpu: int = 2, need_mib: int = 12000,
             poll_s: int = 30, retries: int = 2, status=None):
    """Reparte las corridas pendientes del YAML entre las GPU con memoria libre.

    Relee el YAML en cada vuelta: anadir corridas mientras el despachador corre
    basta para que se ejecuten. Una corrida esta hecha cuando existe su
    summary.json; si falla se reintenta `retries` veces y luego se marca FALLIDA.
    """
    import os
    import subprocess
    import sys

    from pseudomass.config import Paths, load_yaml
    from pseudomass.utils.gpu import gpu_free_mib, report_status

    exp_dir = Paths.load().outputs / "experiments" / load_yaml(config_path)["name"]
    logs = exp_dir / "_logs"
    logs.mkdir(parents=True, exist_ok=True)
    running: dict[str, tuple] = {}
    failures: dict[str, int] = {}
    while True:
        config = load_yaml(config_path)
        for name, (proc, gpu, started) in list(running.items()):
            code = proc.poll()
            if code is None:
                continue
            del running[name]
            if code == 0:
                report_status(status, name, "terminada", gpu=gpu, minutes=round((time.time() - started) / 60, 1))
            else:
                failures[name] = failures.get(name, 0) + 1
                report_status(status, name, "fallo" if failures[name] <= retries else "FALLIDA",
                              exit_code=code, attempts=failures[name], log=str(logs / f"{name}.log"))
        pending = [r["name"] for r in config["runs"]
                   if not (exp_dir / r["name"] / "summary.json").exists()
                   and r["name"] not in running and failures.get(r["name"], 0) <= retries]
        if not pending and not running:
            report_status(status, "_despachador", "sin_pendientes")
            return
        free = gpu_free_mib()
        load = {g: sum(1 for _, gg, _ in running.values() if gg == g) for g in gpus}
        for name in pending:
            options = [g for g in gpus if free.get(g, 0) >= need_mib and load[g] < per_gpu]
            if not options:
                break
            gpu = max(options, key=lambda g: (free[g] - load[g] * need_mib))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4",
                       PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            log = open(logs / f"{name}.log", "a")
            runner = config.get("runner", "lab-run")
            proc = subprocess.Popen([sys.executable, "-m", "pseudomass.cli", runner, str(config_path), "--only", name],
                                    env=env, stdout=log, stderr=subprocess.STDOUT)
            running[name] = (proc, gpu, time.time())
            load[gpu] += 1
            free[gpu] -= need_mib
            report_status(status, name, "corriendo", gpu=gpu, started=time.strftime("%F %T"))
        report_status(status, "_despachador", "activo", running=sorted(running), pending=len(pending),
                      free_mib={g: free.get(g) for g in gpus})
        time.sleep(poll_s)
