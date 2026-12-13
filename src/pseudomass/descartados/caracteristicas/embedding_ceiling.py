"""Cuanto puede mejorar el embedding de la masa, y cuando (bucle 3, exp019).

El embedding que recibira el modelo de lenguaje es DINOv2 ViT-B/14 congelado,
promedio de tokens dentro de la mascara y cabezas lineales de forma, margen y
malignidad (exp008, a1). Aqui no se busca otro extractor sino las condiciones
que mueven su resultado:

1.  **Datos.** Curva de aprendizaje de las cabezas con 12,5-100 % de las
    pacientes de entrenamiento (5 repeticiones) y ajuste log-lineal: cuanto
    subiria con el doble o el cuadruple de masas anotadas.
2.  **Techo de las etiquetas.** En CBIS-DDSM la misma masa aparece en CC y MLO
    con etiquetas anotadas por vista; su acuerdo (forma 0,85, margen 0,86,
    kappa 0,81) acota la exactitud alcanzable por vista.
3.  **Dos vistas.** El radiologo describe la masa mirando CC y MLO. Se promedian
    las probabilidades calibradas de las dos vistas de la misma masa.
4.  **Etiquetas ordinales (idea de Trujillo, 2026).** SORD (Diaz y Marathe,
    CVPR 2019): objetivos blandos que castigan menos confundir categorias
    vecinas. El orden de cada atributo se toma de la tasa de malignidad de cada
    categoria en el entrenamiento (Liberman et al., AJR 1998: el valor predictivo
    crece de circunscrito a espiculado y de oval a irregular).
5.  **Mascara.** Anotada, predicha desde la caja anotada, predicha desde la caja
    del detector (cascada) y sin mascara (ventana entera): cuanto depende el
    embedding de la segmentacion.

Toda eleccion (epoca, temperatura) se hace en validacion; la prueba es la oficial.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TARGETS = {"shape": ["irregular", "lobulated", "oval", "round"],
           "margin": ["circumscribed", "indistinct", "microlobulated", "obscured", "spiculated"],
           "malignant": ["benign", "malignant"]}
# Errores graves: decir lo tipicamente benigno de una masa tipicamente maligna, o al reves.
SEVERE = {"shape": ({"irregular"}, {"oval", "round"}), "margin": ({"spiculated"}, {"circumscribed"})}


# --- embeddings ------------------------------------------------------------------------
def _embed(model, images, masks, device, batch: int = 32):
    import torch

    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(images), batch):
            x = torch.from_numpy(np.asarray(images[s : s + batch], np.float32))[:, None].to(device)
            m = torch.from_numpy(np.asarray(masks[s : s + batch], np.float32))[:, None].to(device)
            out.append(model.embed(x, m).float().cpu().numpy())
    return np.concatenate(out)


def compute_embeddings(device: str = "cuda", views: int = 4, seed: int = 0,
                       windows: Path | None = None) -> dict:
    """Embeddings de todas las masas con la mascara anotada, vistas aumentadas del
    entrenamiento y, en la prueba, con la mascara predicha, sin mascara y de la cascada."""
    import pandas as pd

    from pseudomass.config import Paths
    from pseudomass.evaluacion.analysis import _central_component
    from pseudomass.segmentacion.segmentation import CROP, load_patches
    from pseudomass.descartados.caracteristicas.attribute_finetune import _augment, _labels, _model_class

    paths = Paths.load()
    split = pd.read_csv(paths.outputs / "experiments" / "exp002_segmentacion_roi_cbis" / "split.csv", dtype=str,
                        keep_default_na=False)
    split, ys = _labels(split)
    images, _, masks = load_patches(paths.datasets["cbis_ddsm_patches"], split.lesion_id)
    c = (images.shape[-1] - CROP) // 2
    imgs = images[:, c : c + CROP, c : c + CROP].astype(np.float32) / 65535.0
    msks = (masks[:, c : c + CROP, c : c + CROP] > 0).astype(np.float32)
    model = _model_class()(train_blocks=0).to(device).eval()
    out = {"lesion_id": split.lesion_id.to_numpy(), "split": split.split.to_numpy(),
           "patient": split.patient_id.to_numpy(),
           "pair_key": (split.patient_id + "_" + split.laterality + "_" + split.abnormality_id).to_numpy(),
           "view": split.view.to_numpy(), "y": ys}
    out["annotated"] = _embed(model, imgs, msks, device)
    rng = np.random.default_rng(seed)
    train = np.flatnonzero(split.split.to_numpy() == "train")
    aug_x, aug_idx = [], []
    for _ in range(views):
        pairs = [_augment(imgs[i], msks[i], rng) for i in train]
        aug_x.append(_embed(model, np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs]), device))
        aug_idx.append(train)
    out["train_aug"], out["train_aug_idx"] = np.concatenate(aug_x), np.concatenate(aug_idx)
    test = np.flatnonzero(split.split.to_numpy() == "test")
    out["test_idx"] = test
    out["no_mask"] = _embed(model, imgs[test], np.ones_like(msks[test]), device)
    seg_dir = paths.outputs / "experiments" / "exp005_lab_segmentacion" / "r1_enc_convnext_t"
    lookup = dict(zip(pd.read_csv(seg_dir / "test_per_lesion.csv").lesion_id, np.load(seg_dir / "test_prob.npy")))
    pred = np.stack([_central_component(lookup[i] > 127) for i in split.lesion_id.to_numpy()[test]]).astype(np.float32)
    out["predicted"] = _embed(model, imgs[test], pred, device)
    if windows is not None and Path(windows).exists():
        w = np.load(windows)
        sel = w["kind"] == "cascade"
        cimg = w["image"][sel].astype(np.float32) / 65535.0
        cmask = np.stack([_central_component(p > 127) for p in w["prob"][sel]]).astype(np.float32)
        out["cascade"] = _embed(model, cimg, cmask, device)
        out["cascade_ids"] = w["lesion_id"][sel]
    return out


# --- cabezas ---------------------------------------------------------------------------
def _ranks(y_train: np.ndarray, malignant: np.ndarray, k: int) -> np.ndarray:
    """Posicion ordinal de cada categoria: su tasa de malignidad en el entrenamiento, convertida a rango."""
    rates = np.array([malignant[y_train == c].mean() if (y_train == c).any() else 0.5 for c in range(k)])
    return np.argsort(np.argsort(rates)).astype(float)


def train_heads(x_tr, y_tr: dict, x_va, y_va: dict, loss: str = "ce", seed: int = 0, epochs: int = 300,
                device: str = "cuda") -> dict:
    """Una cabeza lineal por atributo sobre el embedding fijo. Devuelve una funcion de probabilidades calibradas."""
    import torch
    import torch.nn.functional as F

    from pseudomass.descartados.caracteristicas.attribute_finetune import _fit_temperature

    torch.manual_seed(seed)
    mean, std = x_tr.mean(0), x_tr.std(0) + 1e-6
    xt = torch.tensor((x_tr - mean) / std, dtype=torch.float32, device=device)
    xv = torch.tensor((x_va - mean) / std, dtype=torch.float32, device=device)
    heads = torch.nn.ModuleDict({t: torch.nn.Linear(x_tr.shape[1], len(c)) for t, c in TARGETS.items()}).to(device)
    opt = torch.optim.AdamW(heads.parameters(), lr=1e-3, weight_decay=0.05)
    targets, weights = {}, {}
    for t, classes in TARGETS.items():
        y = y_tr[t]
        valid = y >= 0
        k = len(classes)
        counts = np.bincount(y[valid], minlength=k).astype(float)
        weights[t] = torch.tensor(valid.sum() / (k * np.maximum(counts, 1)), dtype=torch.float32, device=device)
        if loss == "sord" and t != "malignant":
            ranks = _ranks(y[valid], y_tr["malignant"][valid] == 1, k)
            soft = np.zeros((len(y), k), np.float32)
            phi = (ranks[None, :] - ranks[np.clip(y, 0, None)][:, None]) ** 2
            soft[:] = np.exp(-phi) / np.exp(-phi).sum(1, keepdims=True)
        else:
            soft = np.eye(k, dtype=np.float32)[np.clip(y, 0, None)] * 0.95 + 0.05 / k
        targets[t] = (torch.tensor(soft, device=device), torch.tensor(valid, device=device),
                      torch.tensor(np.clip(y, 0, None), device=device))
    rng = np.random.default_rng(seed)
    best, best_state = -1.0, None
    for epoch in range(epochs):
        heads.train()
        for idx in np.array_split(rng.permutation(len(xt)), max(1, len(xt) // 256)):
            idx_t = torch.as_tensor(idx, device=device)
            x = F.dropout(xt[idx_t], 0.1, True)
            total = 0
            for t in TARGETS:
                soft, valid, hard = (v[idx_t] for v in targets[t])
                if valid.any():
                    logp = F.log_softmax(heads[t](x[valid]), -1)
                    w = weights[t][hard[valid]]
                    total = total + (-(soft[valid] * logp).sum(-1) * w).sum() / w.sum() * (0.5 if t == "malignant" else 1.0)
            opt.zero_grad()
            total.backward()
            opt.step()
        if epoch % 5 == 4:
            heads.eval()
            with torch.no_grad():
                score = np.mean([balanced_accuracy(heads[t](xv).argmax(-1).cpu().numpy(), y_va[t]) for t in ("shape", "margin")])
            if score > best:
                best, best_state = score, {k: v.detach().clone() for k, v in heads.state_dict().items()}
    heads.load_state_dict(best_state)
    heads.eval()
    with torch.no_grad():
        val_logits = {t: heads[t](xv).float().cpu().numpy() for t in TARGETS}
    temps = {t: _fit_temperature(val_logits[t], y_va[t]) for t in TARGETS}

    def predict(x):
        with torch.no_grad():
            z = torch.tensor((x - mean) / std, dtype=torch.float32, device=device)
            return {t: torch.softmax(heads[t](z) / temps[t], -1).cpu().numpy() for t in TARGETS}

    return {"predict": predict, "val_score": best, "temperature": temps}


# --- metricas --------------------------------------------------------------------------
def balanced_accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    valid = y >= 0
    pred, y = pred[valid], y[valid]
    return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))


def metrics(prob: np.ndarray, y: np.ndarray, target: str, ranks: np.ndarray | None = None) -> dict:
    from sklearn.metrics import cohen_kappa_score, f1_score

    valid = y >= 0
    p, yy = prob[valid].argmax(-1), y[valid]
    out = {"n": int(valid.sum()), "balanced_accuracy": round(balanced_accuracy(p, yy), 4),
           "macro_f1": round(float(f1_score(yy, p, average="macro")), 4)}
    if target in SEVERE:
        classes = TARGETS[target]
        bad, good = ([classes.index(c) for c in s] for s in SEVERE[target])
        severe = (np.isin(yy, bad) & np.isin(p, good)) | (np.isin(yy, good) & np.isin(p, bad))
        out["severe_error_rate"] = round(float(severe.mean()), 4)
        if ranks is not None:
            out["qwk_ordinal"] = round(float(cohen_kappa_score(ranks[yy].astype(int), ranks[p].astype(int),
                                                               weights="quadratic")), 4)
    return out


def _bootstrap_diff(a: np.ndarray, b: np.ndarray, y: np.ndarray, n: int = 1000, seed: int = 0):
    """IC del 95 % de la diferencia de exactitud balanceada (b - a) remuestreando masas."""
    rng = np.random.default_rng(seed)
    valid = np.flatnonzero(y >= 0)
    diffs = []
    for _ in range(n):
        idx = rng.choice(valid, len(valid))
        diffs.append(balanced_accuracy(b[idx], y[idx]) - balanced_accuracy(a[idx], y[idx]))
    return [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)]


# --- experimento -----------------------------------------------------------------------
def run(device: str = "cuda", out_name: str = "exp019_techo_embedding", seeds=(0, 1, 2),
        windows: str | None = "exp009_cascada_cbis/cascade/windows_r1_enc_convnext_t_ventanas_fp1.npz") -> dict:
    import pandas as pd

    from pseudomass.config import Paths

    paths = Paths.load()
    out_dir = paths.outputs / "experiments" / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    data = compute_embeddings(device, windows=paths.outputs / "experiments" / windows if windows else None)
    split, y = data["split"], data["y"]
    tr, va, te = (np.flatnonzero(split == s) for s in ("train", "val", "test"))
    ytr_aug = {t: y[t][data["train_aug_idx"]] for t in TARGETS}
    x_tr = np.concatenate([data["annotated"][tr], data["train_aug"]])
    y_tr = {t: np.concatenate([y[t][tr], ytr_aug[t]]) for t in TARGETS}
    yva = {t: y[t][va] for t in TARGETS}
    yte = {t: y[t][te] for t in TARGETS}
    ranks = {t: _ranks(y[t][tr][y[t][tr] >= 0], y["malignant"][tr][y[t][tr] >= 0] == 1, len(TARGETS[t]))
             for t in ("shape", "margin")}
    summary = {"ranks": {t: dict(zip(TARGETS[t], ranks[t].astype(int).tolist())) for t in ranks}}

    # 1) CE frente a SORD, varias mascaras de prueba, 3 semillas.
    sources = {"anotada": data["annotated"][te], "predicha": data["predicted"], "sin_mascara": data["no_mask"]}
    probs = {}
    for loss in ("ce", "sord"):
        acc = {s: {t: [] for t in TARGETS} for s in sources}
        for seed in seeds:
            heads = train_heads(x_tr, y_tr, data["annotated"][va], yva, loss=loss, seed=seed, device=device)
            for s, x in sources.items():
                p = heads["predict"](x)
                probs[(loss, s, seed)] = p
                for t in TARGETS:
                    acc[s][t].append(metrics(p[t], yte[t], t, ranks.get(t)))
            if "cascade" in data:
                probs[(loss, "cascada", seed)] = heads["predict"](data["cascade"])
        summary[loss] = {s: {t: {k: round(float(np.mean([m[k] for m in v])), 4) for k in v[0]}
                             for t, v in per.items()} for s, per in acc.items()}
    # Diferencia SORD - CE (semilla 0, mascara predicha).
    summary["sord_minus_ce_ci95"] = {t: _bootstrap_diff(probs[("ce", "predicha", 0)][t].argmax(-1),
                                                        probs[("sord", "predicha", 0)][t].argmax(-1), yte[t])
                                     for t in ("shape", "margin")}

    # 2) Dos vistas: promedio de las probabilidades de CC y MLO de la misma masa (mascara predicha, CE).
    keys = data["pair_key"][te]
    groups = pd.Series(np.arange(len(te))).groupby(keys).apply(list)
    paired = [g for g in groups if len(g) == 2]
    idx = np.array([i for g in paired for i in g])
    fused_res, single_res = {t: [] for t in TARGETS}, {t: [] for t in TARGETS}
    for seed in seeds:
        p = probs[("ce", "predicha", seed)]
        for t in TARGETS:
            fused = p[t].copy()
            for g in paired:
                fused[g] = p[t][g].mean(0)
            single_res[t].append(balanced_accuracy(p[t][idx].argmax(-1), yte[t][idx]))
            fused_res[t].append(balanced_accuracy(fused[idx].argmax(-1), yte[t][idx]))
    p0 = probs[("ce", "predicha", 0)]
    fused0 = {t: p0[t].copy() for t in TARGETS}
    for t in TARGETS:
        for g in paired:
            fused0[t][g] = p0[t][g].mean(0)
    summary["dos_vistas"] = {"masas_con_las_dos_vistas": int(len(idx)),
                             "una_vista": {t: round(float(np.mean(v)), 4) for t, v in single_res.items()},
                             "dos_vistas": {t: round(float(np.mean(v)), 4) for t, v in fused_res.items()},
                             "diferencia_ci95": {t: _bootstrap_diff(p0[t][idx].argmax(-1), fused0[t][idx].argmax(-1),
                                                                    yte[t][idx]) for t in ("shape", "margin")}}

    # 3) Curva de aprendizaje (CE, mascara anotada en prueba), por pacientes.
    patients = np.unique(data["patient"][tr])
    curve = []
    for frac in (0.125, 0.25, 0.5, 0.75, 1.0):
        for rep in range(5 if frac < 1 else 3):
            rng = np.random.default_rng(100 + rep)
            keep = set(rng.choice(patients, max(2, int(round(frac * len(patients)))), replace=False))
            m_tr = np.isin(data["patient"][tr], list(keep))
            m_aug = np.isin(data["patient"][data["train_aug_idx"]], list(keep))
            xs = np.concatenate([data["annotated"][tr][m_tr], data["train_aug"][m_aug]])
            ys_ = {t: np.concatenate([y[t][tr][m_tr], ytr_aug[t][m_aug]]) for t in TARGETS}
            heads = train_heads(xs, ys_, data["annotated"][va], yva, seed=rep, device=device)
            p = heads["predict"](data["annotated"][te])
            curve.append({"fraction": frac, "rep": rep, "masses": int(m_tr.sum()),
                          **{t: balanced_accuracy(p[t].argmax(-1), yte[t]) for t in TARGETS}})
    curve = pd.DataFrame(curve)
    curve.to_csv(out_dir / "curva_aprendizaje.csv", index=False)
    fit = {}
    for t in TARGETS:
        b, a = np.polyfit(np.log2(curve.masses), curve[t], 1)
        n100 = curve[curve.fraction == 1.0].masses.mean()
        fit[t] = {"por_duplicacion": round(float(b), 4), "al_100": round(float(curve[curve.fraction == 1.0][t].mean()), 4),
                  "prediccion_x2": round(float(a + b * np.log2(2 * n100)), 4),
                  "prediccion_x4": round(float(a + b * np.log2(4 * n100)), 4),
                  "masas_para_0_60": int(2 ** ((0.60 - a) / b)) if b > 0 else None}
    summary["curva_aprendizaje"] = fit

    # 4) De extremo a extremo: masas de prueba descritas bien (encontrada y forma y margen correctos).
    if "cascade" in data:
        ids_te = data["lesion_id"][te]
        pos = {lid: k for k, lid in enumerate(data["cascade_ids"])}
        e2e = {}
        for name, src in (("oraculo_mascara_anotada", ("ce", "anotada")), ("caja_anotada_mascara_predicha", ("ce", "predicha"))):
            p = probs[src + (0,)]
            ok = (p["shape"].argmax(-1) == yte["shape"]) & (p["margin"].argmax(-1) == yte["margin"])
            e2e[name] = round(float(ok.mean()), 4)
        pc = probs[("ce", "cascada", 0)]
        ok = np.zeros(len(te), bool)
        for k, lid in enumerate(ids_te):
            if lid in pos:
                j = pos[lid]
                ok[k] = (pc["shape"][j].argmax() == yte["shape"][k]) & (pc["margin"][j].argmax() == yte["margin"][k])
        e2e["cascada_exp009"] = round(float(ok.mean()), 4)
        e2e["cascada_solo_detectadas"] = round(float(ok[np.isin(ids_te, list(pos))].mean()), 4)
        e2e["detectadas"] = round(float(np.isin(ids_te, list(pos)).mean()), 4)
        acc_c = {t: [] for t in TARGETS}
        sel = np.array([k for k, lid in enumerate(ids_te) if lid in pos])
        for seed in seeds:
            pcs = probs[("ce", "cascada", seed)]
            order = [pos[ids_te[k]] for k in sel]
            for t in TARGETS:
                acc_c[t].append(balanced_accuracy(pcs[t][order].argmax(-1), yte[t][sel]))
        e2e["exactitud_cascada_detectadas"] = {t: round(float(np.mean(v)), 4) for t, v in acc_c.items()}
        acc_o = {t: round(float(np.mean([balanced_accuracy(probs[("ce", "predicha", s)][t][sel].argmax(-1), yte[t][sel])
                                         for s in seeds])), 4) for t in TARGETS}
        e2e["exactitud_caja_anotada_mismas_masas"] = acc_o
        summary["extremo_a_extremo"] = e2e
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    return summary
