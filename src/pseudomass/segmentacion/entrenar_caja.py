"""Adaptacion del segmentador a mamografia DIGITAL usando solo CAJAS (VinDr-Mammo), sin ninguna mascara digital.

Idea: el segmentador se entrena con las mascaras de CBIS-DDSM (pelicula) y, en el mismo lote, con ventanas de
masas de VinDr-Mammo (digital) de las que solo se conoce la caja del radiologo. De la caja salen tres senales:

*   `fuera`      (cierta): ningun pixel fuera de la caja es masa -> entropia cruzada con objetivo 0 fuera.
*   `proyeccion` (cierta si la caja es ajustada): la proyeccion maxima de la mascara sobre cada eje debe coincidir
                 con la de la caja (termino de proyeccion de BoxInst, Tian et al., CVPR 2021,
                 DOI 10.1109/cvpr46437.2021.00540): la mascara toca los cuatro lados y no se sale.
*   `pseudo`     (ruidosa): dentro de la caja, la mascara de un maestro (el segmentador con fluctuacion de escala
                 entrenado solo en CBIS) recortada a la caja, usada solo si su caja coincide con la anotada
                 (IoU >= `q_min`); esquema maestro-alumno con filtro de calidad (BoxTeacher, Cheng et al., CVPR 2023,
                 DOI 10.1109/cvpr52729.2023.00307).

Brazos (`--brazo`): `P` = fuera + proyeccion; `S` = fuera + pseudo; `PS` = las tres. El control es `entrenar_seg
--aug escala` (misma receta, sin VinDr). La epoca se elige SOLO con la validacion de CBIS (mismo criterio que el
control), de modo que en ningun punto del entrenamiento ni de la seleccion entra una mascara digital.

Datos de VinDr: solo `official_split == training` (989 cajas de masa); la prueba oficial de VinDr no se lee.
Ventana de 1.536 px con 4,5 veces el lado mayor de la caja (misma geometria que los parches `hd` de CBIS de
`entrenar_seg`: un solo remuestreo al recortar a cualquier escala).

Uso:  python -m pseudomass.segmentacion.entrenar_caja preparar --maestro <best.pt> --gpu 2
      python -m pseudomass.segmentacion.entrenar_caja entrenar --nombre ps_s1 --brazo PS --semilla 1 --gpu 0 --out <exp_dir>
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pseudomass.segmentacion import entrenar_seg as T
from pseudomass import rutas

CROP = 512
PARCHES_VINDR = rutas.derivados("vindr_parches_1536_c45")
F_HD = T.factor(T.HD_SIZE, T.HD_CONTEXT)


# --- piezas puras ---------------------------------------------------------------------------------
def mascara_de_caja(caja, lado: int = T.HD_SIZE) -> np.ndarray:
    """Rectangulo relleno uint8 de la caja (r0, c0, r1, c1) recortada a la ventana."""
    r0, c0, r1, c1 = (int(np.clip(v, 0, lado)) for v in caja)
    m = np.zeros((lado, lado), np.uint8)
    m[r0:r1, c0:c1] = 1
    return m


def calidad_pseudo(pseudo: np.ndarray, caja: np.ndarray) -> float:
    """IoU entre la caja que encierra la pseudo-mascara y la caja anotada (0 si la pseudo-mascara esta vacia)."""
    if not pseudo.any() or not caja.any():
        return 0.0
    def bb(m):
        f, c = np.where(m.any(1))[0], np.where(m.any(0))[0]
        return f[0], c[0], f[-1] + 1, c[-1] + 1
    a, b = bb(pseudo), bb(caja)
    ih, iw = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(ih, 0) * max(iw, 0)
    return float(inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter))


def perdida_proyeccion(logits, caja):
    """Dice entre las proyecciones maximas (por filas y por columnas) de la probabilidad y de la caja. [B,1,H,W]."""
    import torch

    p = torch.sigmoid(logits)
    total = 0.0
    for eje in (2, 3):
        a, b = p.amax(eje), caja.amax(eje)
        total = total + 1 - (2 * (a * b).sum(-1) + 1e-5) / ((a * a).sum(-1) + (b * b).sum(-1) + 1e-5)
    return total.mean() / 2


def perdida_debil(logits, caja, pseudo, buena, brazo: str):
    """Perdida de las ventanas con solo caja. `buena` [B] = 1 si la pseudo-mascara pasa el filtro de calidad.

    fuera: BCE con objetivo 0 fuera de la caja (siempre). proyeccion (P, PS). pseudo (S, PS): BCE + Dice dentro de
    la caja contra la pseudo-mascara, solo en las muestras `buena`.
    """
    import torch
    import torch.nn.functional as F

    bce = F.binary_cross_entropy_with_logits(logits, pseudo, reduction="none")
    fuera = (bce * (1 - caja)).sum((1, 2, 3)) / (1 - caja).sum((1, 2, 3)).clamp(min=1)
    partes = {"fuera": fuera.mean()}
    if "P" in brazo:
        partes["proyeccion"] = perdida_proyeccion(logits, caja)
    if "S" in brazo:
        p = torch.sigmoid(logits) * caja
        dentro = (bce * caja).sum((1, 2, 3)) / caja.sum((1, 2, 3)).clamp(min=1)
        dice = 1 - (2 * (p * pseudo).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + pseudo.sum((1, 2, 3)) + 1)
        partes["pseudo"] = ((dentro + dice) * buena).sum() / buena.sum().clamp(min=1)
    return sum(partes.values()), {k: float(v) for k, v in partes.items()}


# --- datos de VinDr -------------------------------------------------------------------------------
def trabajos_vindr():
    """[(ruta DICOM, (r0, c0, r1, c1) en px originales, 768, 3.0)] + filas, solo `official_split == training`."""
    import pandas as pd

    from pseudomass.config import Paths

    paths = Paths.load()
    idx = pd.read_csv(paths.datasets["vindr_detection_1280"] / "index.csv", keep_default_na=False)
    idx = idx[(idx.official_split == "training") & (idx.n_masses > 0)]
    if (idx.official_split == "test").any():
        raise RuntimeError("la prueba de VinDr no se lee")
    raiz = paths.datasets["vindr_mammo"] / "images"
    jobs, filas = [], []
    for r in idx.itertuples():
        for j, m in enumerate(json.loads(r.masses)):
            x0, y0, x1, y1 = m["box"]
            jobs.append((str(raiz / r.study_id / f"{r.image_id}.dicom"), (int(round(y0)), int(round(x0)), int(round(y1)), int(round(x1))),
                         T.HD_SIZE, T.HD_CONTEXT))
            filas.append({"study_id": r.study_id, "image_id": r.image_id, "masa": j, "role": r.role, "density": r.breast_density})
    return jobs, filas


def pseudo_mascaras(modelo, images: np.ndarray, device: str, lote: int = 4, f: float = F_HD) -> np.ndarray:
    """Mascara binaria [N,H,W] del maestro sobre la ventana completa, con volteos.

    La ventana se reduce por area a H/f (1.152 px para los parches `hd`), donde la masa mide 256 px como en el
    entrenamiento del maestro; la probabilidad se amplia de vuelta y se umbraliza en 0,5.
    """
    import torch
    import torch.nn.functional as F

    lado = int(round(images.shape[1] / f / 32)) * 32
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(images), lote):
            x = torch.from_numpy(images[s:s + lote].astype(np.float32) / 65535.0)[:, None].to(device)
            x = F.interpolate(x, size=(lado, lado), mode="area")
            p = torch.sigmoid(modelo(x).float()) + torch.sigmoid(modelo(x.flip(3)).float()).flip(3) \
                + torch.sigmoid(modelo(x.flip(2)).float()).flip(2)
            p = F.interpolate(p / 3, size=images.shape[1:], mode="bilinear", align_corners=False)
            out.append((p > 0.5).cpu().numpy()[:, 0])
    return np.concatenate(out)


def preparar(maestro: Path | None, device: str = "cuda:0", workers: int = 24, salida: Path = PARCHES_VINDR) -> dict:
    """Recorta las ventanas de VinDr (una vez) y, si se da un maestro, calcula sus pseudo-mascaras.

    El sistema final solo usa los recortes (`parches.npz`): sus pseudo-mascaras las dibuja SAM (`pseudo_sam.py`)."""
    import pandas as pd

    from pseudomass.evaluacion.analysis import _central_component, _vindr_patch

    salida.mkdir(parents=True, exist_ok=True)
    if not (salida / "parches.npz").exists():
        jobs, filas = trabajos_vindr()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            res = list(pool.map(_vindr_patch, jobs, chunksize=4))
        np.savez(salida / "parches.npz", images=np.stack([r[0] for r in res]), cajas=np.array([r[1] for r in res], np.int32))
        pd.DataFrame(filas).to_csv(salida / "index.csv", index=False)
    with np.load(salida / "parches.npz") as d:
        images, cajas = d["images"], d["cajas"]
    if maestro is None:
        print(f"TERMINADO preparar {len(images)} recortes en {salida / 'parches.npz'}", flush=True)
        return {"n": int(len(images))}
    from pseudomass.evaluacion.evaluar_seg import cargar_modelo

    binaria = pseudo_mascaras(cargar_modelo(maestro, device), images, device)
    cm = np.stack([mascara_de_caja(c) for c in cajas])
    libre = np.stack([_central_component(b) for b in binaria])  # sin recortar a la caja: para medir cuanto se sale
    q = np.array([calidad_pseudo(p, c) for p, c in zip(libre, cm)])
    dentro = (libre & (cm > 0)).sum((1, 2)) / libre.sum((1, 2)).clip(min=1)
    pseudo = libre & (cm > 0)
    llenado = pseudo.sum((1, 2)) / cm.sum((1, 2)).clip(min=1)
    np.savez_compressed(salida / "pseudo.npz", pseudo=pseudo, calidad=q, llenado=llenado, dentro=dentro)
    res = {"n": int(len(images)), "maestro": str(maestro), "calidad_media": float(q.mean()), "frac_q>=0.5": float((q >= 0.5).mean()),
           "frac_q>=0.7": float((q >= 0.7).mean()), "frac_vacia": float((q == 0).mean()), "llenado_mediana": float(np.median(llenado)),
           "fraccion_de_mascara_dentro_de_la_caja_mediana": float(np.median(dentro))}
    (salida / "preparar.json").write_text(json.dumps(res, indent=1))
    print("TERMINADO preparar", json.dumps(res), flush=True)
    return res


class DatasetCaja:
    """Ventanas de VinDr con caja y pseudo-mascara; mismo recorte con fluctuacion de escala y aumento que `DatasetEscala`."""

    def __init__(self, images, cajas, pseudo, calidad, seed: int = 0, q_min: float = 0.5, k_min: float = 0.72, k_max: float = 1.39,
                 f: float = F_HD):
        self.images, self.cajas, self.pseudo, self.calidad = images, cajas, pseudo, calidad
        self.seed, self.q_min, self.k_min, self.k_max, self.epoch, self.f = seed, q_min, k_min, k_max, 0, f

    def __len__(self):
        return len(self.images)

    def muestra(self, i: int, epoch: int):
        import cv2

        rng = np.random.default_rng([self.seed + 7919, epoch, i])
        k = float(np.exp(rng.uniform(np.log(self.k_min), np.log(self.k_max))))
        total = self.images[i].shape[0]
        lado = min(int(round(CROP * k * self.f)), total)
        lo, hi = T.limites_desplazamiento(lado, total, T.caja_central(total, self.f))
        top, left = (int(v) for v in rng.integers(lo, hi + 1, size=2))
        im, cj = T.recortar(self.images[i], mascara_de_caja(self.cajas[i], total), top, left, lado)
        ps = self.pseudo[i][top:top + lado, left:left + lado].astype(np.uint8)
        if lado != CROP:
            ps = cv2.resize(ps, (CROP, CROP), interpolation=cv2.INTER_NEAREST)
        ps = ps.astype(np.float32) * cj
        r = int(rng.integers(0, 4))
        im, cj, ps = np.rot90(im, r), np.rot90(cj, r), np.rot90(ps, r)
        if rng.random() < 0.5:
            im, cj, ps = im[:, ::-1], cj[:, ::-1], ps[:, ::-1]
        im = np.clip(im ** rng.uniform(0.7, 1.4) * rng.uniform(0.9, 1.1), 0, 1)
        return tuple(np.ascontiguousarray(a, np.float32) for a in (im, cj, ps))

    def __getitem__(self, i):
        import torch

        im, cj, ps = self.muestra(i, self.epoch)
        return {"image": torch.from_numpy(im)[None], "caja": torch.from_numpy(cj)[None], "pseudo": torch.from_numpy(ps)[None],
                "buena": torch.tensor(float(self.calidad[i] >= self.q_min))}


def entrenar(nombre: str, brazo: str, semilla: int, out: Path, device: str = "cuda:0", epochs: int = 60, lam: float = 0.5,
             rampa: int = 10, q_min: float = 0.5, lote_caja: int = 8, encoder: str = "tu-convnext_tiny", lr: float = 3e-4,
             batch: int = 16, workers: int = 8, parches: Path = PARCHES_VINDR, k_min: float = 0.72, k_max: float = 1.39) -> dict:
    import pandas as pd
    import torch

    from pseudomass.segmentacion import seg_lab

    torch.manual_seed(semilla)
    np.random.seed(semilla)
    carpeta = out / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    split, images, unions, f = T.cargar_train_val("hd")
    tr, va = (split.split == "train").to_numpy(), (split.split == "val").to_numpy()
    ds = T.DatasetEscala(images[tr], unions[tr], "escala", semilla, k_min, k_max, f)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, drop_last=True, num_workers=workers)
    with np.load(parches / "parches.npz") as d, np.load(parches / "pseudo.npz") as p:
        dc = DatasetCaja(d["images"], d["cajas"], p["pseudo"], p["calidad"], semilla, q_min, k_min, k_max, f)
    loader_c = torch.utils.data.DataLoader(dc, batch_size=lote_caja, shuffle=True, drop_last=True, num_workers=workers)
    spec = {"name": nombre, "arch": "Unet", "encoder": encoder}
    model = seg_lab.build(spec).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader), pct_start=0.1)
    vv = T.ventanas_val(images[va], unions[va], f=f)
    hist, mejor, t0 = [], -1.0, time.time()
    it_c = iter(loader_c)
    for epoch in range(1, epochs + 1):
        model.train()
        ds.epoch = epoch
        peso = lam * min(1.0, epoch / rampa)
        perdidas, debiles = [], []
        for b in loader:
            try:
                c = next(it_c)
            except StopIteration:
                dc.epoch += 1
                it_c = iter(loader_c)
                c = next(it_c)
            x = torch.cat([b["image"], c["image"]]).to(device)
            y = b["target"].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x).float()
            sup = seg_lab.seg_loss(logits[:len(y)], y, "bce_dice", torch.zeros(1).to(device))
            deb, partes = perdida_debil(logits[len(y):], c["caja"].to(device), c["pseudo"].to(device), c["buena"].to(device), brazo)
            loss = sup + peso * deb
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            perdidas.append(sup.item())
            debiles.append(partes)
        dv = T.dice_val(model, vv, device)
        fila = {"epoch": epoch, "loss": float(np.mean(perdidas))} | {f"deb_{k}": float(np.mean([d[k] for d in debiles])) for k in debiles[0]} \
            | {f"val_dice_k{k:g}": v for k, v in dv.items()}
        fila["val_sel"] = float(np.mean(list(dv.values())))
        hist.append(fila)
        if fila["val_sel"] > mejor:
            mejor = fila["val_sel"]
            torch.save(model.state_dict(), carpeta / "best.pt")
        if epoch % 5 == 0 or epoch == 1:
            print(f"[{nombre}] epoca {epoch}/{epochs} sup {fila['loss']:.3f} " + " ".join(f"{k[4:]} {v:.3f}" for k, v in fila.items() if k.startswith("deb_"))
                  + " | " + " ".join(f"k{k:g} {v:.3f}" for k, v in dv.items()) + f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
    torch.save(model.state_dict(), carpeta / "last.pt")
    pd.DataFrame(hist).to_csv(carpeta / "history.csv", index=False)
    best = max(hist, key=lambda h: h["val_sel"])
    resumen = {"nombre": nombre, "spec": spec, "brazo": brazo, "semilla": semilla, "epochs": epochs, "lam": lam, "rampa": rampa, "q_min": q_min, "k": [k_min, k_max], "fuente": "hd",
               "mejor_epoca": best["epoch"], "val": {k: v for k, v in best.items() if k.startswith("val_")}, "n_train": int(tr.sum()),
               "n_caja": len(dc), "n_caja_buenas": int((dc.calidad >= q_min).sum()), "minutos": round((time.time() - t0) / 60, 1),
               "prueba": "no leida", "mascaras_digitales": "ninguna"}
    (carpeta / "summary.json").write_text(json.dumps(resumen, indent=1))
    print(f"TERMINADO {nombre} {json.dumps(resumen['val'])}", flush=True)
    return resumen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preparar")
    p.add_argument("--maestro", type=Path, default=None, help="sin maestro solo se guardan los recortes, que es lo que usa el sistema final")
    p.add_argument("--gpu", type=int, default=2)
    e = sub.add_parser("entrenar")
    e.add_argument("--nombre", required=True)
    e.add_argument("--brazo", choices=["P", "S", "PS"], required=True)
    e.add_argument("--semilla", type=int, default=1)
    e.add_argument("--gpu", type=int, default=0)
    e.add_argument("--epochs", type=int, default=60)
    e.add_argument("--lam", type=float, default=0.5)
    e.add_argument("--q-min", type=float, default=0.5)
    e.add_argument("--k-min", type=float, default=0.72)
    e.add_argument("--k-max", type=float, default=1.39)
    e.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    if a.cmd == "preparar":
        preparar(a.maestro)
    else:
        entrenar(a.nombre, a.brazo, a.semilla, a.out, epochs=a.epochs, lam=a.lam, q_min=a.q_min, k_min=a.k_min, k_max=a.k_max)


if __name__ == "__main__":
    main()
