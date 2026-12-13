"""Codificador de atributos BI-RADS: DINOv2 ajustado para forma, margen y malignidad (exp008).

exp006 y exp007 dejaron el techo del embedding congelado en ~0,44 (forma) y
~0,47-0,49 (margen), sin que el agrupamiento lo moviera. Aqui se entrena la
representacion con supervision de esos atributos, que es lo que el informe
necesita decir.

Protocolo (comparable con la sonda de exp005, no con la validacion cruzada de
exp006):

*   Particion oficial de CBIS-DDSM con la validacion de exp002 (por paciente).
    La epoca y la temperatura se eligen en validacion; la prueba solo se informa.
*   Linea base en la MISMA particion: DINOv2 congelado + sonda lineal.
*   Prueba con dos mascaras: la anotada (techo) y la **predicha** por el
    segmentador de referencia (r1_base de exp005), que es el escenario real.
*   Calibracion por *temperature scaling* en validacion: el LLM recibira
    probabilidades, y una probabilidad mal calibrada es una afirmacion falsa.
*   Explicabilidad: oclusion sobre la probabilidad de la clase predicha de forma
    y de margen, repartida en interior, banda del contorno y exterior, mas su
    fidelidad por borrado. Responde si la cabeza de margen mira el borde.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np

from pseudomass.segmentacion.segmentation import CROP

warnings.filterwarnings("ignore", category=UserWarning)

TARGETS = {"shape": ["irregular", "lobulated", "oval", "round"],
           "margin": ["circumscribed", "indistinct", "microlobulated", "obscured", "spiculated"],
           "malignant": ["benign", "malignant"]}
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def _model_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class AttributeModel(nn.Module):
        """DINOv2 + promedio de tokens dentro de la mascara + una cabeza lineal por atributo."""

        def __init__(self, size: str = "base", image_size: int = 448, train_blocks: int = 4, dropout: float = 0.1):
            super().__init__()
            import timm

            self.backbone = timm.create_model(f"vit_{size}_patch14_dinov2.lvd142m", pretrained=True,
                                              num_classes=0, img_size=image_size)
            self.image_size = image_size
            self.side = image_size // 14
            dim = self.backbone.num_features
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            if train_blocks:
                for block in self.backbone.blocks[-train_blocks:]:
                    for p in block.parameters():
                        p.requires_grad_(True)
                for p in self.backbone.norm.parameters():
                    p.requires_grad_(True)
            self.drop = nn.Dropout(dropout)
            self.heads = nn.ModuleDict({t: nn.Linear(dim, len(c)) for t, c in TARGETS.items()})
            self.register_buffer("mean", torch.tensor(_MEAN).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(_STD).view(1, 3, 1, 1))
            self.temperature = nn.ParameterDict({t: nn.Parameter(torch.ones(1), requires_grad=False) for t in TARGETS})

        def embed(self, x, mask):
            """x (B,1,H,W) en [0,1]; mask (B,1,H,W). Devuelve el embedding agrupado en la mascara."""
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
            x = (x.repeat(1, 3, 1, 1) - self.mean) / self.std
            tokens = self.backbone.forward_features(x)[:, -self.side * self.side :]
            fmap = tokens.transpose(1, 2).reshape(x.shape[0], -1, self.side, self.side)
            w = F.interpolate(mask, size=(self.side, self.side), mode="area")
            w = torch.where(w.sum(dim=(2, 3), keepdim=True) > 0, w, torch.ones_like(w))
            return (fmap * w).sum(dim=(2, 3)) / w.sum(dim=(2, 3))

        def forward(self, x, mask, calibrated: bool = False):
            emb = self.drop(self.embed(x, mask))
            out = {t: h(emb) for t, h in self.heads.items()}
            if calibrated:
                out = {t: v / self.temperature[t] for t, v in out.items()}
            return out

    return AttributeModel


def _augment(image, mask, rng):
    k = int(rng.integers(0, 4))
    image, mask = np.rot90(image, k), np.rot90(mask, k)
    if rng.random() < 0.5:
        image, mask = image[:, ::-1], mask[:, ::-1]
    image = np.clip(image ** rng.uniform(0.7, 1.4) * rng.uniform(0.9, 1.1), 0, 1)
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


def _labels(split):
    from pseudomass.segmentacion.seg_lab import _labels as lab_labels

    split = lab_labels(split)
    out = {}
    for t, classes in TARGETS.items():
        out[t] = np.array([classes.index(v) if v in classes else -100 for v in split[t]])
    return split, out


def _logits(model, images, masks, device, batch: int = 32, calibrated: bool = False):
    import torch

    out = {t: [] for t in TARGETS}
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(images), batch):
            x = torch.from_numpy(images[s : s + batch].astype(np.float32) / 65535.0)[:, None].to(device)
            m = torch.from_numpy(masks[s : s + batch].astype(np.float32))[:, None].to(device)
            for t, v in model(x, m, calibrated=calibrated).items():
                out[t].append(v.float().cpu().numpy())
    return {t: np.concatenate(v) for t, v in out.items()}


def _ece(prob, y, bins: int = 10) -> float:
    conf, guess = prob.max(1), prob.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            total += abs((guess[sel] == y[sel]).mean() - conf[sel].mean()) * sel.mean()
    return float(total)


def _metrics(logits, y, seed: int) -> dict:
    from scipy.special import softmax
    from sklearn.metrics import balanced_accuracy_score, f1_score

    keep = y != -100
    prob = softmax(logits[keep], axis=1)
    pred = prob.argmax(1)
    rng = np.random.default_rng(seed)
    yy = y[keep]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        boot = [balanced_accuracy_score(yy[i], pred[i]) for i in (rng.integers(0, len(yy), len(yy)) for _ in range(1000))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"balanced_accuracy": round(float(balanced_accuracy_score(yy, pred)), 4), "ci95_low": round(float(lo), 4),
            "ci95_high": round(float(hi), 4), "macro_f1": round(float(f1_score(yy, pred, average="macro")), 4),
            "ece": round(_ece(prob, yy), 4), "n": int(keep.sum())}


def _fit_temperature(logits, y) -> float:
    """Temperatura que minimiza la log-verosimilitud en validacion (busqueda en rejilla)."""
    from scipy.special import log_softmax

    keep = y != -100
    best, best_t = np.inf, 1.0
    for t in np.exp(np.linspace(np.log(0.25), np.log(8), 80)):
        nll = -log_softmax(logits[keep] / t, axis=1)[np.arange(keep.sum()), y[keep]].mean()
        if nll < best:
            best, best_t = nll, float(t)
    return best_t


def _linear_baseline(model, imgs, masks, ys, part, pred_masks, device, seed):
    """DINOv2 congelado + sonda lineal en la misma particion (la linea base justa)."""
    import torch

    from pseudomass.evaluacion.analysis import _score

    def emb(images, ms):
        out = []
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(images), 32):
                x = torch.from_numpy(images[s : s + 32].astype(np.float32) / 65535.0)[:, None].to(device)
                m = torch.from_numpy(ms[s : s + 32].astype(np.float32))[:, None].to(device)
                out.append(model.embed(x, m).float().cpu().numpy())
        return np.concatenate(out)

    train = part["train"] | part["val"]
    x_train = emb(imgs[train], masks[train])
    x_gt = emb(imgs[part["test"]], masks[part["test"]])
    x_pred = emb(imgs[part["test"]], pred_masks)
    rows = []
    for t in TARGETS:
        y_tr, y_te = ys[t][train], ys[t][part["test"]]
        k_tr, k_te = y_tr != -100, y_te != -100
        for source, x_te in (("anotada", x_gt), ("predicha", x_pred)):
            rows.append({"target": t, "test_mask": source,
                         **_score(x_train[k_tr], y_tr[k_tr], x_te[k_te], y_te[k_te], seed)})
    return rows


def explain_attributes(model, imgs, masks, device, out_dir: Path, n: int = 48) -> dict:
    """Oclusion sobre la probabilidad de la clase predicha de forma y de margen, por zonas."""
    import torch

    from pseudomass.evaluacion.explain import zone_shares

    model.eval()
    rows = []
    window, stride = 64, 32
    size = imgs.shape[-1]
    positions = [(r, c) for r in range(0, size - window + 1, stride) for c in range(0, size - window + 1, stride)]
    for i in range(min(n, len(imgs))):
        x = torch.from_numpy(imgs[i].astype(np.float32) / 65535.0)[None, None].to(device)
        m = torch.from_numpy(masks[i].astype(np.float32))[None, None].to(device)
        with torch.no_grad():
            base = {t: torch.softmax(v.float(), 1)[0] for t, v in model(x, m).items()}
            classes = {t: int(v.argmax()) for t, v in base.items()}
            effect = {t: torch.zeros((size, size), device=device) for t in ("shape", "margin")}
            count = torch.zeros((size, size), device=device)
            fill = x.mean()
            for s in range(0, len(positions), 64):
                chunk = positions[s : s + 64]
                occl = x.repeat(len(chunk), 1, 1, 1)
                for j, (r, c) in enumerate(chunk):
                    occl[j, :, r : r + window, c : c + window] = fill
                out = model(occl, m.repeat(len(chunk), 1, 1, 1))
                for t in effect:
                    drop = (base[t][classes[t]] - torch.softmax(out[t].float(), 1)[:, classes[t]]).clamp(min=0)
                    for j, (r, c) in enumerate(chunk):
                        effect[t][r : r + window, c : c + window] += drop[j]
                for j, (r, c) in enumerate(chunk):
                    count[r : r + window, c : c + window] += 1
        row = {}
        for t, e in effect.items():
            heat = (e / count.clamp(min=1)).cpu().numpy()
            if heat.max() > 0:
                heat = heat / heat.max()
            row |= {f"{t}_{k}": v for k, v in zone_shares(heat, masks[i] > 0).items()}
        rows.append(row)
    import pandas as pd

    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "explain_attributes.csv", index=False)
    return {t: {z: round(float(frame[f"{t}_{z}_share"].mean()), 3) for z in ("interior", "border", "exterior")}
            | {f"{z}_density": round(float(frame[f"{t}_{z}_density"].mean()), 2) for z in ("interior", "border", "exterior")}
            for t in ("shape", "margin")}


def run(spec: dict, config: dict, device: str = "cuda", smoke: bool = False) -> dict:
    import pandas as pd
    import torch

    from pseudomass.config import Paths
    from pseudomass.evaluacion.analysis import _central_component
    from pseudomass.segmentacion.segmentation import load_patches

    seed = int(spec.get("seed", config["seed"]))
    torch.manual_seed(seed)
    np.random.seed(seed)
    paths = Paths.load()
    exp_dir = paths.outputs / "experiments" / config["name"]
    out_dir = exp_dir / ("_smoke" if smoke else "") / spec["name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    split = pd.read_csv(paths.outputs / "experiments" / config["split_from"] / "split.csv", dtype=str, keep_default_na=False)
    if smoke:
        split = pd.concat([split[split.split == s].head(n) for s, n in (("train", 64), ("val", 24), ("test", 24))])
    split = split.reset_index(drop=True)
    split, ys = _labels(split)
    images, _, masks = load_patches(paths.datasets[config["patches"]], split.lesion_id)
    c = (images.shape[-1] - CROP) // 2
    imgs, msks = images[:, c : c + CROP, c : c + CROP], masks[:, c : c + CROP, c : c + CROP] > 0
    part = {s: (split.split == s).to_numpy() for s in ("train", "val", "test")}

    # Mascaras predichas por el segmentador de referencia, en el mismo orden que la prueba.
    seg_dir = paths.outputs / "experiments" / config["segmenter"]["experiment"] / config["segmenter"]["run"]
    seg_ids = pd.read_csv(seg_dir / "test_per_lesion.csv").lesion_id.tolist()
    seg_prob = np.load(seg_dir / "test_prob.npy")
    lookup = dict(zip(seg_ids, seg_prob))
    test_ids = split[part["test"]].lesion_id.tolist()
    pred_masks = np.stack([_central_component(lookup[i] > 127) for i in test_ids])

    model = _model_class()(size=spec.get("size", "base"), image_size=int(spec.get("image_size", 448)),
                           train_blocks=int(spec.get("train_blocks", 4))).to(device)
    summary = {"name": spec["name"], "spec": spec, "seed": seed}
    if spec.get("baseline"):
        summary["linear_baseline"] = _linear_baseline(model, imgs, msks, ys, part, pred_masks, device, seed)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        return summary

    training = dict(config["training"]) | dict(spec.get("training", {}))
    epochs = 1 if smoke else int(training["epochs"])
    batch = int(training["batch_size"])
    weights = {}
    for t, classes in TARGETS.items():
        y = ys[t][part["train"]]
        counts = np.bincount(y[y != -100], minlength=len(classes)).astype(float)
        weights[t] = torch.tensor(len(y[y != -100]) / (len(classes) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_w = {"shape": 1.0, "margin": 1.0, "malignant": float(spec.get("malignant_weight", 0.5))}
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = list(model.heads.parameters())
    optimiser = torch.optim.AdamW([{"params": backbone_params, "lr": float(training["lr_backbone"])},
                                   {"params": head_params, "lr": float(training["lr_heads"])}], weight_decay=0.05)
    train_idx = np.flatnonzero(part["train"])
    steps = epochs * (len(train_idx) // batch)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=[float(training["lr_backbone"]), float(training["lr_heads"])],
                                                    total_steps=max(steps, 1), pct_start=0.1)
    rng = np.random.default_rng(seed)
    history, best, started = [], -1.0, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(train_idx)
        losses = []
        for s in range(0, len(order) - batch + 1, batch):
            idx = order[s : s + batch]
            pairs = [_augment(imgs[i].astype(np.float32) / 65535.0, msks[i].astype(np.float32), rng) for i in idx]
            x = torch.from_numpy(np.stack([p[0] for p in pairs]))[:, None].to(device)
            m = torch.from_numpy(np.stack([p[1] for p in pairs]))[:, None].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x, m)
            loss = 0
            for t in TARGETS:
                y = torch.from_numpy(ys[t][idx]).to(device)
                if (y != -100).any():
                    loss = loss + loss_w[t] * torch.nn.functional.cross_entropy(out[t].float(), y, weight=weights[t],
                                                                                ignore_index=-100, label_smoothing=0.05)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            scheduler.step()
            losses.append(float(loss))
        val = _logits(model, imgs[part["val"]], msks[part["val"]], device)
        val_m = {t: _metrics(val[t], ys[t][part["val"]], seed)["balanced_accuracy"] for t in TARGETS}
        score = (val_m["shape"] + val_m["margin"]) / 2  # eleccion por forma y margen, lo que el informe necesita
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **{f"val_{t}": v for t, v in val_m.items()}, "val_score": score})
        if score > best:
            best = score
            torch.save(model.state_dict(), out_dir / "best.pt")
        print(f"[{spec['name']}] epoca {epoch}/{epochs} perdida {np.mean(losses):.3f} forma {val_m['shape']:.3f} "
              f"margen {val_m['margin']:.3f} malig {val_m['malignant']:.3f}", flush=True)
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))

    # Calibracion en validacion.
    val = _logits(model, imgs[part["val"]], msks[part["val"]], device)
    for t in TARGETS:
        model.temperature[t].data.fill_(_fit_temperature(val[t], ys[t][part["val"]]))
    summary |= {"train_minutes": round((time.time() - started) / 60, 1),
                "best_epoch": int(max(history, key=lambda h: h["val_score"])["epoch"]),
                "temperature": {t: round(float(model.temperature[t]), 3) for t in TARGETS},
                "val": {t: _metrics(val[t], ys[t][part["val"]], seed) for t in TARGETS}}
    for source, ms in (("anotada", msks[part["test"]]), ("predicha", pred_masks)):
        raw = _logits(model, imgs[part["test"]], ms, device)
        cal = _logits(model, imgs[part["test"]], ms, device, calibrated=True)
        summary[f"test_{source}"] = {t: _metrics(raw[t], ys[t][part["test"]], seed) | {
            "ece_calibrated": _metrics(cal[t], ys[t][part["test"]], seed)["ece"]} for t in TARGETS}
        np.savez_compressed(out_dir / f"test_logits_{source}.npz", ids=np.array(test_ids), **{t: cal[t] for t in TARGETS})
    torch.save(model.state_dict(), out_dir / "best.pt")  # con la temperatura ajustada
    summary["explain"] = explain_attributes(model, imgs[part["test"]][: 8 if smoke else 48],
                                            msks[part["test"]][: 8 if smoke else 48], device, out_dir)
    summary["total_minutes"] = round((time.time() - started) / 60, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary
