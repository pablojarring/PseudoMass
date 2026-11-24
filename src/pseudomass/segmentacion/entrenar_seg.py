"""Entrenamiento del segmentador de la cascada SIN tocar la prueba, con fluctuacion de escala de la ventana.

`seg_lab.run` (laboratorio de exp005) evalua `test` al terminar, asi que no se puede usar con la prueba
bloqueada. Este entrenador reutiliza sus piezas (arquitectura, perdida, prediccion) y solo carga los parches
`train` y `val` de la particion de exp002 (los `test` ni se leen).

Aumento `escala` (lo nuevo): los parches son ventanas de 768 px con 3 veces el lado de la mascara. El
entrenamiento del campeon recorta siempre 512 px (la masa ocupa siempre la mitad del recorte, solo cambia su
posicion). Aqui el recorte mide `512 * k` px con `k ~ logU[k_min, k_max]` y se reescala a 512: equivale a que
la caja que llega del detector sea `k` veces mas grande (k > 1) o mas pequena (k < 1) que la masa. La masa
queda siempre entera dentro del recorte, igual que en el aumento base.

Fuente `--fuente hd` (correccion del 12/11, exp033): con los parches de 768 el recorte a escala k se REMUESTREA
por segunda vez (el parche ya venia reescalado de la mamografia) y el modelo se acostumbra a imagenes suavizadas:
`esc_s1` perdia 0,03 de Dice con ventanas nitidas (caja anotada 3x) y ganaba 0,07 con ventanas de 3,6x. Los parches
`hd` miden 1.536 px con 4,5 veces el lado de la mascara (la masa ocupa 341 px en vez de 256, factor f = 4/3), de modo
que cualquier recorte con k en [0,5; 1,5] se obtiene con UN solo remuestreo por area, como en la cascada.

Seleccion de epoca en validacion: media del Dice con ventana centrada a k = 0,8, 1,0 y 1,25 (para el control
sin aumento se usa el mismo criterio, de modo que la comparacion es justa).

Uso:  python -m pseudomass.segmentacion.entrenar_seg --nombre esc_s1 --aug escala --semilla 1 --gpu 0 --out <exp_dir>
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pseudomass import rutas

CROP = 512
K_VAL = (0.8, 1.0, 1.25)
PARCHES_HD = rutas.derivados("cbis_ddsm_patches_1536_c45")
HD_SIZE, HD_CONTEXT = 1536, 4.5


def factor(total: int, contexto: float) -> float:
    """Pixeles del parche por cada pixel de la ventana estandar (768 px para 3 veces el lado): 1 para 768/3, 4/3 para 1536/4,5."""
    return (total / contexto) / 256.0


def caja_central(total: int, f: float) -> tuple[int, int]:
    """[lo, hi) que ocupa el lado mayor de la masa en un parche centrado."""
    return int(round(total / 2 - 128 * f)), int(round(total / 2 + 128 * f))


def limites_desplazamiento(lado: int, total: int = 768, caja: tuple[int, int] = (256, 512)) -> tuple[int, int]:
    """Rango [lo, hi] del origen de un recorte de `lado` px que contiene entera la caja central de la masa."""
    lo, hi = max(0, caja[1] - lado), min(caja[0], total - lado)
    if hi < lo:  # recorte mas pequeno que la caja: centrado
        lo = hi = (total - lado) // 2
    return lo, hi


def recortar(imagen: np.ndarray, objetivo: np.ndarray, top: int, left: int, lado: int):
    """Recorte cuadrado de `lado` px reescalado a 512 (imagen float32 en [0, 1]; objetivo con vecino mas cercano)."""
    import cv2

    im = imagen[top:top + lado, left:left + lado].astype(np.float32) / 65535.0
    tg = objetivo[top:top + lado, left:left + lado]
    if lado != CROP:
        im = cv2.resize(im, (CROP, CROP), interpolation=cv2.INTER_AREA if lado > CROP else cv2.INTER_LINEAR)
        tg = cv2.resize(tg.astype(np.uint8), (CROP, CROP), interpolation=cv2.INTER_NEAREST)
    return im, (tg > 0).astype(np.float32)


def atenuar(im: np.ndarray, tg: np.ndarray, alfa: float, sigma_fondo: float = 48.0, sigma_borde: float = 6.0,
            sigma_textura: float = 0.0) -> np.ndarray:
    """Reduce a `alfa` el contraste de la masa con su entorno (imagen y mascara float32 del mismo tamano).

    El fondo que habria sin la masa se estima con un promedio gaussiano de los pixeles de FUERA de la mascara
    (convolucion normalizada); dentro de la mascara (con borde suave) la imagen se acerca a ese fondo:
    im' = im - (1 - alfa) * suave(mascara) * (im - fondo). alfa = 1 no cambia nada; alfa -> 0 borra la masa.
    `sigma_textura` > 0 atenua solo la componente de BAJA frecuencia de la masa (im suavizada con ese sigma) y deja
    intacta la textura fina: im' = im - (1 - alfa) * suave * (LP(im) - fondo). Con 0 (variante original) tambien se
    aplana la textura dentro de la mascara, lo que puede ensenar el atajo "zona lisa = masa" (con p = 1 la perdida de
    entrenamiento baja a 0,12 frente a 0,25 del control; exp038).
    Motivo (exp031/exp035): en digital (TOMPEI) el Dice con caja anotada cae de 0,83 a 0,72 del cuartil de mas
    contraste al de menos; en CBIS casi no depende del contraste. Simula masas tenues u ocultas por tejido denso.
    """
    import cv2

    if not tg.any():
        return im
    libre = 1.0 - tg
    num = cv2.GaussianBlur(im * libre, (0, 0), sigma_fondo)
    den = cv2.GaussianBlur(libre, (0, 0), sigma_fondo)
    fondo = np.where(den > 0.02, num / np.maximum(den, 0.02), im)
    suave = cv2.GaussianBlur(tg, (0, 0), sigma_borde)
    base = cv2.GaussianBlur(im, (0, 0), sigma_textura) if sigma_textura > 0 else im
    return np.clip(im - (1.0 - alfa) * suave * (base - fondo), 0.0, 1.0).astype(np.float32)


class DatasetEscala:
    """Parches de 768 en memoria; recorte aleatorio con o sin fluctuacion de escala + aumento base del laboratorio."""

    def __init__(self, images, targets, aug: str = "base", seed: int = 0, k_min: float = 0.72, k_max: float = 1.39,
                 f: float = 1.0, p_atenuar: float = 0.0, alfa_min: float = 0.3, sigma_textura: float = 0.0):
        self.p_atenuar, self.alfa_min, self.sigma_textura = p_atenuar, alfa_min, sigma_textura
        self.images, self.targets, self.aug, self.seed = images, targets, aug, seed
        self.k_min, self.k_max, self.epoch, self.f = k_min, k_max, 0, f

    def __len__(self):
        return len(self.images)

    def muestra(self, i: int, epoch: int):
        rng = np.random.default_rng([self.seed, epoch, i])
        k = float(np.exp(rng.uniform(np.log(self.k_min), np.log(self.k_max)))) if self.aug == "escala" else 1.0
        total = self.images[i].shape[0]
        lado = min(int(round(CROP * k * self.f)), total)
        lo, hi = limites_desplazamiento(lado, total, caja_central(total, self.f))
        top, left = (int(v) for v in rng.integers(lo, hi + 1, size=2))
        im, tg = recortar(self.images[i], self.targets[i], top, left, lado)
        r = int(rng.integers(0, 4))
        im, tg = np.rot90(im, r), np.rot90(tg, r)
        if rng.random() < 0.5:
            im, tg = im[:, ::-1], tg[:, ::-1]
        im = np.clip(im ** rng.uniform(0.7, 1.4) * rng.uniform(0.9, 1.1), 0, 1)
        im, tg = np.ascontiguousarray(im, np.float32), np.ascontiguousarray(tg, np.float32)
        if self.p_atenuar > 0 and rng.random() < self.p_atenuar:
            im = atenuar(im, tg, float(rng.uniform(self.alfa_min, 1.0)), sigma_textura=self.sigma_textura)
        return im, tg, k

    def __getitem__(self, i):
        import torch

        im, tg, _ = self.muestra(i, self.epoch)
        return {"image": torch.from_numpy(im)[None], "target": torch.from_numpy(tg)[None]}


def ventanas_val(images, targets, ks=K_VAL, f: float = 1.0):
    """{k: (imgs uint16 [N,512,512], tgts bool)} con ventana centrada de 512*k*f px."""
    out = {}
    for k in ks:
        lado = int(round(CROP * k * f))
        o = (images.shape[1] - lado) // 2
        par = [recortar(im, tg, o, o, lado) for im, tg in zip(images, targets)]
        out[k] = (np.stack([np.round(p[0] * 65535).astype(np.uint16) for p in par]), np.stack([p[1] > 0 for p in par]))
    return out


def dice_val(model, vv: dict, device: str) -> dict:
    from pseudomass.evaluacion.cascada_val import dice_binario
    from pseudomass.segmentacion import seg_lab
    from pseudomass.evaluacion.analysis import _central_component

    out = {}
    for k, (x, t) in vv.items():
        p = seg_lab.predict(model, x, device, tta=False)
        out[k] = float(np.mean([dice_binario(_central_component(pi > 0.5), ti) for pi, ti in zip(p, t)]))
    return out


def filas_train_val():
    """Filas `train`/`val` de la particion de exp002 (las `test` se descartan antes de leer nada)."""
    import pandas as pd

    from pseudomass.config import Paths

    split = pd.read_csv(Paths.load().outputs / "experiments" / "exp002_segmentacion_roi_cbis" / "split.csv", dtype=str,
                        keep_default_na=False)
    split = split[split.split.isin(["train", "val"])].reset_index(drop=True)
    if (split.split == "test").any():
        raise RuntimeError("la prueba esta bloqueada")
    return split


def preparar_hd(workers: int = 24, salida: Path = PARCHES_HD) -> dict:
    """Parches de 1.536 px con 4,5 veces el lado de la mascara, SOLO de las lesiones `train` y `val`."""
    import pandas as pd

    from pseudomass.config import Paths
    from pseudomass.datos.patches import _build_image

    split = filas_train_val()
    idx = pd.read_csv(Paths.load().datasets["cbis_ddsm_patches"] / "index.csv", dtype=str, keep_default_na=False)
    idx = idx[idx.lesion_id.isin(set(split.lesion_id))]
    if len(idx) != len(split):
        raise RuntimeError(f"{len(idx)} lesiones en el indice de parches y {len(split)} en la particion")
    salida.mkdir(parents=True, exist_ok=True)
    jobs = [(g.image_path.iloc[0], g[["lesion_id", "mask_path"]].to_dict("records"), str(salida), HD_SIZE, HD_CONTEXT)
            for _, g in idx.groupby("image_id")]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fichas = [f for fs in pool.map(_build_image, jobs, chunksize=2) for f in fs]
    hechos = sum((salida / f"{l}.npz").exists() for l in split.lesion_id)
    res = {"n_lesiones": int(len(split)), "n_parches": int(hechos), "problemas": [f for f in fichas if f.get("problem")][:10]}
    (salida / "preparar.json").write_text(json.dumps(res, indent=1))
    print("TERMINADO preparar_hd", json.dumps(res)[:400], flush=True)
    return res


def cargar_train_val(fuente: str = "768"):
    """(split train+val, images, unions, f) de la particion de exp002; las filas `test` se descartan ANTES de leer parches."""
    if fuente == "hd":
        from pseudomass.segmentacion.segmentation import load_patches

        split = filas_train_val()
        images, unions, _ = load_patches(PARCHES_HD, split.lesion_id)
        return split, images, unions, factor(HD_SIZE, HD_CONTEXT)
    return (*_cargar_768(), 1.0)


def _cargar_768():
    from pseudomass.config import Paths
    from pseudomass.segmentacion.segmentation import load_patches

    split = filas_train_val()
    images, unions, _ = load_patches(Paths.load().datasets["cbis_ddsm_patches"], split.lesion_id)
    return split, images, unions


def anadir_extra(images: np.ndarray, unions: np.ndarray, extra: Path) -> tuple[np.ndarray, np.ndarray]:
    """Concatena los parches de `extra` (npz con `images` uint16 y `unions`, mismo tamano) a los de entrenamiento."""
    with np.load(extra) as z:
        im, un = z["images"], z["unions"]
    if im.shape[1:] != images.shape[1:] or un.shape != im.shape:
        raise ValueError(f"parches extra de {im.shape[1:]} y de entrenamiento de {images.shape[1:]}")
    return np.concatenate([images, im.astype(images.dtype)]), np.concatenate([unions, un.astype(unions.dtype)])


ETAPAS_B5 = (3, 5, 5, 7, 7, 9, 3)  # bloques por etapa de EfficientNet-B5 (39 en total)


def especificacion_pesos(pesos: str) -> dict:
    """Parte de `spec` que fija el origen de los pesos del codificador (A13).

    `imagenet`; `mammo_clip_b5` / `mammo_clip_b2` (preentrenado con mamografia digital); `detector:<best.pt>`
    (codificador de un Faster R-CNN EfficientNet de este proyecto, p. ej. uno entrenado con pelicula + cajas de
    VinDr). Los dos ultimos usan la entrada de 3 canales con la normalizacion de Mammo-CLIP, la misma del detector.
    """
    if pesos == "imagenet":
        return {}
    if pesos.startswith("mammo_clip"):
        return {"weights": pesos}
    if pesos.startswith("detector:"):
        return {"weights": "mammo_clip_b5"}
    raise ValueError(f"pesos desconocidos: {pesos}")


def cargar_codificador_detector(model, ruta: Path) -> int:
    """Copia `backbone.body.*` del Faster R-CNN al codificador del U-Net. Devuelve cuantos tensores copio."""
    import torch

    sd = torch.load(ruta, map_location="cpu")
    cuerpo = {k[len("backbone.body."):]: v for k, v in sd.items() if k.startswith("backbone.body.")}
    if not cuerpo:
        raise ValueError(f"{ruta} no trae `backbone.body.*`")
    propio = model.seg.encoder.state_dict()
    falta = [k for k in cuerpo if k not in propio or propio[k].shape != cuerpo[k].shape]
    if falta:
        raise ValueError(f"el codificador no coincide con el del detector: {falta[:3]}")
    model.seg.encoder.load_state_dict(cuerpo, strict=False)
    return len(cuerpo)


def _prefijos_congelados(encoder, etapas: int) -> tuple[str, ...]:
    """Nombres de los modulos del codificador EfficientNet (smp) que caen en las primeras `etapas` etapas."""
    limites = np.cumsum(ETAPAS_B5)
    if len(encoder._blocks) != limites[-1]:
        raise ValueError("solo EfficientNet-B5")
    n = int(limites[min(etapas, len(limites)) - 1])
    pre = ["_conv_stem", "_bn0"] + [f"_blocks.{i}." for i in range(n)]
    if etapas >= len(limites):
        pre += ["_conv_head", "_bn1"]
    return tuple(pre)


def congelar_codificador(model, etapas: int) -> int:
    """Congela el tallo y las primeras `etapas` etapas (7 = todo el codificador). Devuelve los tensores congelados."""
    if etapas <= 0:
        return 0
    pre, n = _prefijos_congelados(model.seg.encoder, etapas), 0
    for nombre, p in model.seg.encoder.named_parameters():
        if nombre.startswith(pre):
            p.requires_grad_(False)
            n += 1
    return n


def modo_eval_congelado(model, etapas: int) -> None:
    """Deja en modo evaluacion la parte congelada: sus BatchNorm no deben re-estimarse con parches de pelicula."""
    enc = model.seg.encoder
    pre = _prefijos_congelados(enc, etapas)
    for nombre, m in enc.named_modules():
        if nombre and (nombre + ".").startswith(pre):
            m.eval()


def entrenar(nombre: str, aug: str, semilla: int, out: Path, device: str = "cuda:0", epochs: int = 60,
             encoder: str = "tu-convnext_tiny", lr: float = 3e-4, batch: int = 16, workers: int = 8,
             k_min: float = 0.72, k_max: float = 1.39, fuente: str = "768", p_atenuar: float = 0.0,
             alfa_min: float = 0.3, sigma_textura: float = 0.0, p_trasplante: float = 0.0, modo_trasplante: str = "aditivo", p_negativo: float = 0.0,
             pesos: str = "imagenet", congelar: int = 0, extra: Path | None = None) -> dict:
    import pandas as pd
    import torch

    from pseudomass.segmentacion import seg_lab

    torch.manual_seed(semilla)
    np.random.seed(semilla)
    carpeta = out / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    split, images, unions, f = cargar_train_val(fuente)
    tr, va = (split.split == "train").to_numpy(), (split.split == "val").to_numpy()
    im_tr, un_tr = images[tr], unions[tr]
    if extra is not None:  # parches adicionales con el mismo formato (p. ej. `techo_digital`: mascaras digitales por pliegues)
        im_tr, un_tr = anadir_extra(im_tr, un_tr, extra)
        print(f"[{nombre}] {len(im_tr) - int(tr.sum())} parches extra de {extra}", flush=True)
    ds = DatasetEscala(im_tr, un_tr, aug, semilla, k_min, k_max, f, p_atenuar, alfa_min, sigma_textura)
    if p_trasplante > 0 or p_negativo > 0:  # A10: masa de pelicula sobre fondo digital normal de VinDr
        from pseudomass.segmentacion import trasplante as X

        ds = X.DatasetTrasplante(images[tr], unions[tr], X.cargar_fondos(), p=p_trasplante, modo=modo_trasplante, aug=aug, seed=semilla,
                                 k_min=k_min, k_max=k_max, f=f, p_atenuar=0.0, p_negativo=p_negativo)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, drop_last=True, num_workers=workers)
    spec = {"name": nombre, "arch": "Unet", "encoder": encoder} | especificacion_pesos(pesos)
    model = seg_lab.build(spec)
    if pesos.startswith("detector:"):
        print(f"[{nombre}] codificador del detector: {cargar_codificador_detector(model, Path(pesos.split(':', 1)[1]))} tensores", flush=True)
    n_congelados = congelar_codificador(model, congelar)
    model = model.to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader), pct_start=0.1)
    vv = ventanas_val(images[va], unions[va], f=f)
    hist, mejor, t0 = [], -1.0, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        if n_congelados:
            modo_eval_congelado(model, congelar)
        ds.epoch = epoch
        perdidas = []
        for b in loader:
            x, y = b["image"].to(device), b["target"].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = seg_lab.seg_loss(logits.float(), y, "bce_dice", torch.zeros(1).to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            perdidas.append(loss.item())
        dv = dice_val(model, vv, device)
        fila = {"epoch": epoch, "loss": float(np.mean(perdidas))} | {f"val_dice_k{k:g}": v for k, v in dv.items()}
        fila["val_sel"] = float(np.mean(list(dv.values())))
        hist.append(fila)
        if fila["val_sel"] > mejor:
            mejor = fila["val_sel"]
            torch.save(model.state_dict(), carpeta / "best.pt")
        if epoch % 5 == 0 or epoch == 1:
            print(f"[{nombre}] epoca {epoch}/{epochs} perdida {fila['loss']:.3f} " +
                  " ".join(f"k{k:g} {v:.3f}" for k, v in dv.items()) + f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
    pd.DataFrame(hist).to_csv(carpeta / "history.csv", index=False)
    best = max(hist, key=lambda h: h["val_sel"])
    resumen = {"nombre": nombre, "spec": spec, "aug": aug, "semilla": semilla, "epochs": epochs, "k": [k_min, k_max], "fuente": fuente, "pesos": pesos, "congelar": congelar, "p_atenuar": p_atenuar, "alfa_min": alfa_min, "sigma_textura": sigma_textura, "p_trasplante": p_trasplante, "modo_trasplante": modo_trasplante, "p_negativo": p_negativo, "mejor_epoca": best["epoch"],
               "extra": str(extra) if extra else None, "val": {k: v for k, v in best.items() if k.startswith("val_")}, "n_train": int(len(im_tr)), "n_val": int(va.sum()),
               "minutos": round((time.time() - t0) / 60, 1), "prueba": "no leida"}
    (carpeta / "summary.json").write_text(json.dumps(resumen, indent=1))
    print(f"TERMINADO {nombre} {json.dumps(resumen['val'])}", flush=True)
    return resumen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nombre", help="nombre de la corrida (o `--preparar-hd` para generar los parches de 1.536 px)")
    ap.add_argument("--preparar-hd", action="store_true")
    ap.add_argument("--fuente", choices=["768", "hd"], default="768")
    ap.add_argument("--aug", choices=["base", "escala"], default="escala")
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--p-atenuar", type=float, default=0.0, help="probabilidad de atenuar el contraste de la masa")
    ap.add_argument("--alfa-min", type=float, default=0.3)
    ap.add_argument("--sigma-textura", type=float, default=0.0, help="> 0: atenua solo la baja frecuencia (conserva la textura)")
    ap.add_argument("--p-trasplante", type=float, default=0.0, help="probabilidad de poner la masa sobre un fondo digital de VinDr (A10)")
    ap.add_argument("--p-negativo", type=float, default=0.0, help="probabilidad de un parche digital normal de VinDr con objetivo vacio")
    ap.add_argument("--modo-trasplante", choices=["aditivo", "ingenuo"], default="aditivo")
    ap.add_argument("--encoder", default="tu-convnext_tiny")
    ap.add_argument("--pesos", default="imagenet", help="imagenet | mammo_clip_b5 | detector:<best.pt de un Faster R-CNN EfficientNet-B5> (A13)")
    ap.add_argument("--congelar", type=int, default=0, help="etapas del codificador EfficientNet-B5 que se congelan (7 = todo)")
    ap.add_argument("--extra", type=Path, help="npz con parches adicionales de entrenamiento (`images`, `unions`)")
    ap.add_argument("--k-min", type=float, default=0.72)
    ap.add_argument("--k-max", type=float, default=1.39, help="maximo 1.5 (el parche mide 768)")
    a = ap.parse_args(argv)
    if a.preparar_hd:
        preparar_hd()
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    entrenar(a.nombre, a.aug, a.semilla, a.out, epochs=a.epochs, k_min=a.k_min, k_max=a.k_max, fuente=a.fuente,
             p_atenuar=a.p_atenuar, alfa_min=a.alfa_min, sigma_textura=a.sigma_textura, p_trasplante=a.p_trasplante,
             modo_trasplante=a.modo_trasplante, p_negativo=a.p_negativo, encoder=a.encoder, pesos=a.pesos, congelar=a.congelar, extra=a.extra)


if __name__ == "__main__":
    main()
