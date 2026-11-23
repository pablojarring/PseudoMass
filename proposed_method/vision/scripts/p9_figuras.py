"""P9: dos figuras para la presentacion, SOLO con validacion (CBIS `val`, TOMPEI `val_ext`, CDD-CESM `val_ext`).

  p9_gradcam.png     HiResCAM de UN miembro de E_V10 (Faster R-CNN EfficientNet-B5 Mammo-CLIP) en 6 imagenes.
  p9_lado_a_lado.png campeon (`conjunto_heterogeneo_26oct`) frente a candidato (E_V10 + `c_saml`) en las mismas 6 imagenes.

HiResCAM (Draelos y Carin 2020, arXiv:2011.08891) a mano con `autograd.grad`, sin paquetes nuevos. NO es el Grad-CAM clasico (Selvaraju et al.,
ICCV 2017): el clasico aplica la MEDIA espacial del gradiente a todo el mapa de activacion, y con un objetivo en la cabeza de caja (que solo
ve el RoIAlign) pintaria calor fuera de la propuesta, donde el gradiente es 0. HiResCAM multiplica elemento a elemento, asi que fuera de la
caja el mapa es exactamente 0:
  * detector: `exp017_g2_05_5a29ab1d`, el primer miembro de E_V10 (regla fija, no elegido por su aspecto); sin TTA, vista original, float32.
  * capa: salidas del FPN '0', '1' y '2' (strides 8, 16, 32), la ultima capa de la columna + FPN que alimenta la cabeza de caja. Se usa el
    nivel que `MultiScaleRoIAlign` asigna a la caja objetivo (es el unico con gradiente); se informa cual.
  * objetivo: log-odds de masa (logit masa - logit fondo) de la propuesta de mayor puntuacion = la deteccion de mayor puntuacion del miembro.
    La puntuacion mostrada es la cruda del miembro (softmax), sin Platt ni fusion.
  * mapa = ReLU(sum_k dY/dA_k * A_k) (producto elemento a elemento), reescalado a la imagen y normalizado por su maximo a [0, 1].
  * aparte (`p9_rpn.png`): mapa de objectness del RPN (sigmoide, maximo sobre anclas) en el mismo nivel del FPN; ese si cubre toda la imagen.

Seleccion de imagenes (regla fija, `elegir`): por base, masas de imagenes con UNA sola masa anotada; de ellas, una hallada y una no hallada por
el candidato (E_V10 con su umbral de 1 FP/img) con `np.random.default_rng(0).choice` sobre las elegibles en orden del indice. Nunca se
leen filas `test` ni `test_ext`: `elegir` lanza error si alguna fila tiene ese rol.

Lado a lado: se reconstruyen las detecciones de cada sistema como en `evaluar_seg` (campeon: sus predicciones guardadas, umbral de CBIS val;
candidato: Platt congelado + WBF de los 10 miembros + caja reajustada, umbral de su base), solo para las 6 imagenes; la mascara es la
componente central del segmentador (campeon: U-Net ConvNeXt-T; candidato: conjunto `saml_s1..s4`) con TTA en la ventana de 3x la caja. El Dice del titulo
sale de `dice_por_masa_*.npz` de `exp057_prueba_unica_saml/val` (el reportado); el recalculado aqui se imprime para comprobarlo.

    PYTHONPATH=src:../DETECTOR/src .venv/bin/python scripts/p9_figuras.py --out <carpeta> [--gpu N]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

BMFE = Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction")
EXP = BMFE / "outputs" / "experiments"
VAL = EXP / "exp057_prueba_unica_saml" / "val"
CONGELADO = Path("/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/estado/congelado.json")
DET = EXP / "exp048_ultra_digital"
SAML = EXP / "exp054_pseudo_sam"
MIEMBROS = ("exp017_g2_05_5a29ab1d exp017_g3_07_db1f1c00 exp022_top3_s2 exp022_top3_s3 exp042_vd_cut_s11 exp042_vd_cut_s12 "
            "exp042_vd_cut_s13 exp042_vd_top3_s4 exp042_vd_top3_s5 exp042_vd_top3_s6").split()
MIEMBRO_CAM = MIEMBROS[0]
BASES = ("cbis", "tompei", "cesm")
NOMBRE_BASE = {"cbis": "CBIS-DDSM val", "tompei": "TOMPEI-CMMD val_ext", "cesm": "CDD-CESM val_ext"}
ROLES_PROHIBIDOS = {"test", "test_ext"}
SEMILLA = 0
STRIDE_FPN = {"0": 8, "1": 16, "2": 32}


CAUSA_DIFERENCIA = ("`reajustar` fija la caja del candidato con la mascara del segmentador del campeon (bf16, TTA, lotes de 32); la mascara de una "
                    "ventana cambia ~1e-3 con la composicion del lote y a veces mueve su caja 1 px: hay que reajustar todas las imagenes en el orden oficial")


# --- seleccion (pura, sin GPU) ------------------------------------------------------------------
def elegir(roles, n_masas_por_img, hallada, semilla: int = SEMILLA) -> dict:
    """Una masa hallada y una no hallada de la base, por una regla fija.

    `roles`: rol de cada imagen (solo `val` / `val_ext`); `n_masas_por_img`: masas anotadas por imagen; `hallada`: bool por masa en el
    orden del indice (imagen por imagen). Devuelve {"hallada": (imagen, masa, k), "no_hallada": (...)}, donde k es la posicion de la masa
    en `hallada`. Elegibles: masas de imagenes con exactamente una masa anotada.
    """
    roles = {str(r) for r in roles}
    if roles & ROLES_PROHIBIDOS or not roles:
        raise ValueError(f"Solo se permiten filas de validacion; recibido {sorted(roles)}")
    hallada = np.asarray(hallada, bool)
    if hallada.size != int(np.sum(n_masas_por_img)):
        raise ValueError("`hallada` no cuadra con el numero de masas")
    img_de_masa = np.repeat(np.arange(len(n_masas_por_img)), n_masas_por_img)
    elegibles = np.flatnonzero(np.asarray(n_masas_por_img)[img_de_masa] == 1)
    out = {}
    for nombre, quiere in (("hallada", True), ("no_hallada", False)):
        cand = elegibles[hallada[elegibles] == quiere]
        if not len(cand):
            raise ValueError(f"no hay masas elegibles '{nombre}'")
        k = int(np.random.default_rng(semilla).choice(cand))
        out[nombre] = (int(img_de_masa[k]), 0, k)
    return out


def cam_de_gradiente(activacion, gradiente):
    """HiResCAM: ReLU(sum_k dY/dA_k * A_k), elemento a elemento, para tensores (1, K, h, w) -> (h, w) normalizado por su maximo a [0, 1].

    Donde el gradiente es 0 (fuera de la propuesta, que es lo unico que ve el RoIAlign) el mapa es 0."""
    import torch

    cam = torch.relu((gradiente * activacion).sum(dim=1))[0]
    m = cam.max()
    return cam / m if m > 0 else cam


# --- HiResCAM de Faster R-CNN ------------------------------------------------------------------------
def gradcam_frcnn(modelo, imagen, device, niveles=("0", "1", "2")) -> dict:
    """HiResCAM de la deteccion de mayor puntuacion (y mapa de objectness del RPN en el mismo nivel). `imagen`: tensor (3, H, W) en [0, 1] (cache de 1536 px).

    Devuelve {"cam": (H, W) en [0, 1], "obj": (H, W) en [0, 1] (sigmoide del RPN), "nivel": str, "caja": [x0, y0, x1, y1], "score": softmax crudo, "logodds": float}.
    """
    import torch
    import torch.nn.functional as F

    modelo.eval()
    with torch.enable_grad():
        # los pesos estan congelados: el grafo de gradientes se abre desde la entrada
        il, _ = modelo.transform([imagen.to(device).clone().requires_grad_(True)])
        escala = il.image_sizes[0][0] / imagen.shape[-2]
        if abs(escala - 1.0) > 1e-6:
            raise RuntimeError(f"el detector reescala la imagen ({escala}); no se esperaba con la cache de 1536 px")
        feats = modelo.backbone(il.tensors)
        props, _ = modelo.rpn(il, feats)
        obj_niveles, _ = modelo.rpn.head(list(feats.values()))
        rh = modelo.roi_heads
        logits, reg = rh.box_predictor(rh.box_head(rh.box_roi_pool(feats, props, il.image_sizes)))
        prob = torch.softmax(logits, -1)[:, 1]
        k = int(prob.argmax())
        objetivo = logits[k, 1] - logits[k, 0]
        caja = rh.box_coder.decode(reg.detach(), props)[k, 1]
        h, w = il.image_sizes[0]
        caja = torch.stack([caja[0].clamp(0, w), caja[1].clamp(0, h), caja[2].clamp(0, w), caja[3].clamp(0, h)])
        grads = torch.autograd.grad(objetivo, [feats[n] for n in niveles], allow_unused=True)
        normas = [float(g.abs().sum()) if g is not None else 0.0 for g in grads]
        j = int(np.argmax(normas))
        cam = cam_de_gradiente(feats[niveles[j]].detach(), grads[j])
        cam = F.interpolate(cam[None, None], size=tuple(il.tensors.shape[-2:]), mode="bilinear", align_corners=False)[0, 0]
        cam = cam[:h, :w]
        cam = cam / cam.max().clamp_min(1e-12)
        obj = torch.sigmoid(obj_niveles[list(feats.keys()).index(niveles[j])].detach()).amax(dim=1, keepdim=True)
        obj = F.interpolate(obj, size=tuple(il.tensors.shape[-2:]), mode="bilinear", align_corners=False)[0, 0, :h, :w]
        obj = obj / obj.max().clamp_min(1e-12)
    return {"cam": cam.cpu().numpy(), "obj": obj.cpu().numpy(), "nivel": niveles[j], "caja": caja.detach().cpu().numpy(), "score": float(prob[k]),
            "logodds": float(objetivo)}


# --- datos de cada base ------------------------------------------------------------------------------
def gpu_mas_libre(entre=(0, 1, 2, 3)) -> int:
    s = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    libres = {int(a): int(b) for a, b in (l.split(",") for l in s.strip().splitlines())}
    return max(entre, key=lambda g: libres.get(g, -1))


def cargar_bases(device: str):
    """{base: dict(cv, cache, ids, gts, pred_campeon, umbral_campeon, umbral_ev10, platt, rol, carpeta_ev10)} con filas de validacion."""
    from massfeat.autonomo import cascada_val as C
    from massfeat.autonomo import roles as R
    from massfeat.autonomo.externas import cdd_cesm
    from massfeat.autonomo.externas import evaluar_campeon as E

    campeon = json.loads((VAL / "campeon_cbis" / "evaluar_seg.json").read_text())
    ev10 = json.loads((VAL / "ev10_propio" / "evaluar_seg.json").read_text())
    platt = ev10["congelado"]["platt"]
    from massfeat.config import Paths

    cbis = C.CascadaVal(device)
    boxes, scores = C.cargar_npz_val(E.NPZ_CAMPEON)
    pc = [{"boxes": np.asarray(b, np.float32).reshape(-1, 4), "scores": np.asarray(s, np.float32)} for b, s in zip(boxes, scores)]
    filas = E.cargar_filas()
    tompei = E.CascadaExterna(filas, E.CACHE, json.loads(E.ruta_rutas(E.SALIDA).read_text()), device=device)
    cv_c, pc_c, _, _ = cdd_cesm.cargar(EXP / "exp047_cdd_cesm", device)
    rc, rx = R.cbis(), R.externo()
    out = {}
    for base, cv, preds, cache, rol, carpeta in (
            ("cbis", cbis, pc, Paths.load().datasets["cbis_detection_1536"], rc, DET),
            ("tompei", tompei, E.cargar_preds(E.ruta_pred(E.SALIDA)), E.CACHE, rx, DET),
            ("cesm", cv_c, pc_c, cdd_cesm.SALIDA, rx, DET / "cesm")):
        d = cv.datos
        out[base] = {"cv": cv, "cache": Path(cache), "ids": d["val"].image_id.tolist(), "roles": d["val"].role.tolist(), "gts": d["gts"],
                     "pred_campeon": preds, "umbral_campeon": campeon[f"umbral_{base}_{rol}"], "umbral_ev10": ev10[f"umbral_{base}_{rol}"],
                     "platt": platt[base], "rol": rol, "carpeta": carpeta, "filas": d["val"]}
    return out


def dice_guardado(base: str, rol: str) -> dict:
    z = {}
    for corrida, claves in (("campeon_cbis", ("campeon",)), ("ev10_propio", ("c_saml", "hallada"))):
        f = np.load(VAL / corrida / f"dice_por_masa_{base}_{rol}.npz", allow_pickle=True)
        for c in claves:
            z[(corrida, c)] = f["hallada"] if c == "hallada" else f[f"cascada_top__{c}"]
    return {"hallada": z[("ev10_propio", "hallada")], "campeon": z[("campeon_cbis", "campeon")], "candidato": z[("ev10_propio", "c_saml")]}


# --- detecciones y mascaras de cada sistema ----------------------------------------------------------------
def deteccion_mayor(pred_img: dict, gt: np.ndarray, umbral: float):
    """(caja, puntuacion, acierta) de la deteccion >= umbral de mayor puntuacion que acierta la masa; si ninguna, la de mayor puntuacion (FP) o None."""
    from massfeat.autonomo import cascada_val as C

    dets = C.asignar_detecciones([pred_img], [gt], umbral)
    hit = [d for d in dets if d["masa"] == 0]
    if hit:
        d = max(hit, key=lambda x: x["score"])
        return d["box"], d["score"], True
    if dets:
        d = max(dets, key=lambda x: x["score"])
        return d["box"], d["score"], False
    return None, None, False


def mascara_de_caja(cv, i: int, caja, modelo, device: str) -> dict:
    """Componente central del segmentador en la ventana de 3x la caja (mismo recorrido que `evaluar_seg`) y su geometria en px de la cache."""
    from massfeat.autonomo import cascada_val as C
    from massfeat.autonomo import evaluar_seg as S
    from massfeat.detection import seg_lab
    from massfeat.detection.analysis import _central_component

    xg, tg = S.ventanas(cv, [(i, caja)], C.CONTEXTO_REPORTE, workers=1)
    p = seg_lab.predict(modelo, xg, device, tta=True)[0]
    m = _central_component(p > 0.5)
    esc = float(cv.datos["escala"][i])
    x0, y0, x1, y1 = np.round(np.asarray(caja, np.float64) / esc, C.REDONDEO)
    lado = max(int(round(max(y1 - y0, x1 - x0) * C.CONTEXTO_REPORTE)), 64)
    top, left = int((y0 + y1) // 2 - lado // 2), int((x0 + x1) // 2 - lado // 2)
    f, c0 = lado / C.VENTANA, (C.VENTANA - m.shape[0]) // 2
    xs = (left + (c0 + np.arange(m.shape[1]) + 0.5) * f) * esc
    ys = (top + (c0 + np.arange(m.shape[0]) + 0.5) * f) * esc
    return {"mascara": m, "gt": tg[0], "x": xs, "y": ys, "dice": C.dice_binario(m, tg[0])}


# --- dibujo ------------------------------------------------------------------------------------------------
def _vista(imagen: np.ndarray):
    lo, hi = np.percentile(imagen[imagen > 0], [1, 99.5]) if (imagen > 0).any() else (0, 1)
    return np.clip((imagen - lo) / max(hi - lo, 1e-6), 0, 1)


def _caja(ax, b, color, ls="-", lw=2.0):
    from matplotlib.patches import Rectangle

    ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=color, lw=lw, ls=ls))


def _recorte(gt, forma, margen: float = 2.2, minimo: float = 240.0):
    cx, cy = (gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2
    lado = max(max(gt[2] - gt[0], gt[3] - gt[1]) * margen, minimo)
    h, w = forma
    x0, y0 = np.clip(cx - lado / 2, 0, max(w - lado, 0)), np.clip(cy - lado / 2, 0, max(h - lado, 0))
    return x0, x0 + lado, y0, y0 + lado


def _recorte_caja(caja, gt, forma, factor: float = 3.0, minimo: float = 240.0):
    """Recorte cuadrado de `factor` veces el lado de la caja de la propuesta (o de la union con la anotada, si es mayor), centrado en ella."""
    x0, y0 = min(caja[0], gt[0]), min(caja[1], gt[1])
    x1, y1 = max(caja[2], gt[2]), max(caja[3], gt[3])
    return _recorte([x0, y0, x1, y1], forma, margen=factor, minimo=minimo)


def _capa_calor(ax, mapa, vmax=1.0, alpha=0.6):
    """Superpone `mapa` (0 = transparente): lo que vale 0 no se pinta, para que no parezca que hay contribucion donde no la hay."""
    import numpy.ma as ma

    ax.imshow(ma.masked_less_equal(mapa, 0.0), cmap="jet", alpha=alpha, vmin=0, vmax=vmax, interpolation="bilinear")


def _miniatura(ax, it):
    """Imagen completa en la esquina superior izquierda con el recorte marcado."""
    from matplotlib.patches import Rectangle

    ins = ax.inset_axes([0.0, 0.70, 0.30, 0.30])
    h, w = it["imagen"].shape
    ins.imshow(_vista(it["imagen"]), cmap="gray", interpolation="bilinear")
    r = it["rec_cam"]
    ins.add_patch(Rectangle((r[0], r[2]), r[1] - r[0], r[3] - r[2], fill=False, ec="#ffd000", lw=1.6))
    ins.set_xlim(0, w)
    ins.set_ylim(h, 0)
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_edgecolor("white")
        sp.set_linewidth(1.2)


def figura_gradcam(items: list[dict], ruta: Path) -> None:
    """2 x 3: filas hallada / no hallada, columnas CBIS / TOMPEI / CDD-CESM; recorte de ~3 veces la caja con HiResCAM y miniatura de la imagen."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axs = plt.subplots(2, 3, figsize=(17, 12.5))
    for it in items:
        ax = axs[0 if it["tipo"] == "hallada" else 1, BASES.index(it["base"])]
        r = it["rec_cam"]
        ax.imshow(_vista(it["imagen"]), cmap="gray", interpolation="bilinear")
        _capa_calor(ax, it["cam"])
        _caja(ax, it["gt"], "#00ff00", lw=3.2)
        _caja(ax, it["caja"], "#ff1010", lw=3.2)
        ax.text(min(max(it["caja"][0], r[0] + 5), r[1] - 95), max(it["caja"][3] + 0.06 * (r[3] - r[2]), r[2] + 30), f"{it['score']:.2f}", color="white",
                fontsize=17, weight="bold", bbox=dict(facecolor="#ff1010", alpha=0.95, pad=2, lw=0), clip_on=True)
        ax.set_xlim(r[0], r[1])
        ax.set_ylim(r[3], r[2])
        ax.set_xticks([])
        ax.set_yticks([])
        _miniatura(ax, it)
        estado = "masa hallada" if it["tipo"] == "hallada" else "masa no hallada"
        acierto = "acierta la masa" if it["acierta"] else "falso positivo"
        ax.set_title(f"{NOMBRE_BASE[it['base']]} | {estado}\n{it['id']} | mayor puntuación: {it['score']:.2f} ({acierto})", fontsize=12)
    fig.legend(handles=[Line2D([], [], color="#00ff00", lw=3, label="caja anotada"),
                        Line2D([], [], color="#ff1010", lw=3, label="detección de mayor puntuación del miembro (puntuación cruda, sin Platt)"),
                        Line2D([], [], color="#d02020", marker="s", ls="", ms=11, label="calor: píxeles que empujan la puntuación a favor de masa")],
               loc="lower center", ncol=3, fontsize=12, frameon=False)
    niveles = sorted({it["nivel"] for it in items})
    nivel = ", ".join(f"nivel {n} (stride {STRIDE_FPN.get(n, '?')})" for n in niveles)
    fig.suptitle(f"HiResCAM sobre el nivel FPN de la caja: muestra qué píxeles dentro de la propuesta empujan la puntuación; fuera de la caja el gradiente es 0\n"
                 f"Faster R-CNN EfficientNet-B5 Mammo-CLIP ({MIEMBRO_CAM}), {nivel}; recorte de unas 3 veces la caja, miniatura = imagen completa; solo validación",
                 fontsize=13)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.07, wspace=0.04, hspace=0.18)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def figura_rpn(items: list[dict], ruta: Path) -> None:
    """Panel aparte: objectness del RPN (sigmoide, maximo sobre anclas) en el mismo nivel del FPN; este mapa SI cubre toda la imagen."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 3, figsize=(17, 19.5))
    for ax in axs.ravel():
        ax.set_anchor("N")
    for it in items:
        ax = axs[0 if it["tipo"] == "hallada" else 1, BASES.index(it["base"])]
        h, w = it["imagen"].shape
        ax.imshow(_vista(it["imagen"]), cmap="gray", interpolation="bilinear")
        ax.imshow(it["obj"], cmap="jet", alpha=0.45, vmin=0, vmax=1, interpolation="bilinear")
        _caja(ax, it["gt"], "#00ff00", lw=3.0)
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{NOMBRE_BASE[it['base']]} | {'masa hallada' if it['tipo'] == 'hallada' else 'masa no hallada'} | {it['id']}", fontsize=12)
    fig.suptitle(f"Objectness del RPN (máximo de la sigmoide sobre las anclas, normalizado por su máximo), nivel FPN {items[0]['nivel']}: panel aparte, no es HiResCAM; "
                 f"verde = caja anotada ({MIEMBRO_CAM}, validación)", fontsize=13)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.01, wspace=0.04, hspace=0.12)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def figura_lado_a_lado(items: list[dict], ruta: Path) -> None:
    import textwrap

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    orden = [(b, t) for t in ("hallada", "no_hallada") for b in BASES]
    fig, axs = plt.subplots(2, 6, figsize=(27, 11.5))
    for col, (b, t) in enumerate(orden):
        it = next(x for x in items if x["base"] == b and x["tipo"] == t)
        for fila, (sis, etiqueta) in enumerate((("campeon", "Campeón"), ("candidato", "Candidato (E_V10 + c_saml)"))):
            ax = axs[fila, col]
            s = it[sis]
            ax.imshow(_vista(it["imagen"]), cmap="gray", interpolation="bilinear")
            if s["caja"] is not None:
                if s["mascara"].any():
                    ax.contourf(s["x"], s["y"], s["mascara"].astype(float), levels=[0.5, 1.5], colors=["#ffd000"], alpha=0.40)
                    ax.contour(s["x"], s["y"], s["mascara"].astype(float), levels=[0.5], colors=["#ffd000"], linewidths=2.0)
                if s["gt_mask"].any():
                    ax.contour(s["x"], s["y"], s["gt_mask"].astype(float), levels=[0.5], colors=["#00ff00"], linewidths=1.4, linestyles="--")
            _caja(ax, it["gt"], "#00ff00", lw=2.4)
            dentro = s["caja"] is not None and (s["caja"][0] < it["rec"][1] and s["caja"][2] > it["rec"][0]
                                                 and s["caja"][1] < it["rec"][3] and s["caja"][3] > it["rec"][2])  # la caja corta el recorte
            if dentro:
                _caja(ax, s["caja"], "#ff1010", lw=2.4, ls="-" if s["acierta"] else "--")
            ax.set_xlim(it["rec"][0], it["rec"][1])
            ax.set_ylim(it["rec"][3], it["rec"][2])
            ax.set_xticks([])
            ax.set_yticks([])
            if s["caja"] is None:
                nota = "sin detección sobre el umbral"
            elif not s["acierta"]:
                nota = f"no hallada; falso positivo de mayor puntuación {s['score']:.2f}" + (" (discontinuo rojo)" if dentro else " (cae fuera del recorte)")
            else:
                nota = f"detección de mayor puntuación: {s['score']:.2f}"
            ax.set_title(f"{etiqueta}\nDice de esta masa = {s['dice_guardado']:.3f}\n" + "\n".join(textwrap.wrap(nota, 40)), fontsize=11.5)
            if fila == 0:
                ax.text(0.5, 1.33, f"{NOMBRE_BASE[b]}\n{'masa hallada' if t == 'hallada' else 'masa no hallada'} por E_V10\n{it['id']}",
                        transform=ax.transAxes, ha="center", va="bottom", fontsize=12.5, weight="bold")
    fig.legend(handles=[Line2D([], [], color="#00ff00", lw=3, label="caja y contorno anotados (verde)"),
                        Line2D([], [], color="#ff1010", lw=3, label="detección de mayor puntuación que acierta la masa (discontinua: falso positivo)"),
                        Line2D([], [], color="#ffd000", lw=6, alpha=0.6, label="máscara del sistema (componente central)")],
               loc="lower center", ncol=3, fontsize=12.5, frameon=False)
    fig.suptitle("Campeón frente a candidato en las mismas 6 imágenes de validación (cada uno con su umbral de 1 FP/img; Dice con la detección de mayor puntuación, 0 si no hallada)",
                 fontsize=15, y=0.995)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.07, wspace=0.08, hspace=0.50)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


# --- principal ---------------------------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=None, help="por defecto, la de mas memoria libre entre 0 y 3")
    a = ap.parse_args(argv)
    t0 = time.time()
    gpu = a.gpu if a.gpu is not None else gpu_mas_libre()
    if gpu not in (0, 1, 2, 3):
        raise SystemExit("solo las GPU 0-3")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    print(f"GPU {gpu}", flush=True)
    import torch

    from massfeat.autonomo import cascada_val as C
    from massfeat.autonomo import evaluar_seg as S
    from massfeat.autonomo import factores_digital as F
    from massfeat.config import load_yaml
    from massfeat.detection import detector

    device = "cuda:0"
    bases = cargar_bases(device)
    campeon_seg = bases["cbis"]["cv"].modelo
    cand_seg = S.conjunto([S.cargar_modelo(SAML / f"saml_s{k}" / "best.pt", device) for k in (1, 2, 3, 4)])
    # 1) seleccion (solo validacion)
    elegidas = []
    for base in BASES:
        b = bases[base]
        g = dice_guardado(base, b["rol"])
        sel = elegir(b["roles"], [len(x) for x in b["gts"]], g["hallada"])
        for tipo, (i, j, k) in sel.items():
            elegidas.append({"base": base, "tipo": tipo, "i": i, "k": k, "id": b["ids"][i], "gt": b["gts"][i][j].copy(),
                             "dice_campeon": float(g["campeon"][k]), "dice_candidato": float(g["candidato"][k])})
            print(f"elegida {base:7s} {tipo:10s} {b['ids'][i]} (imagen {i}, masa {k}) Dice campeon {g['campeon'][k]:.3f} candidato {g['candidato'][k]:.3f}", flush=True)
    # 2) Grad-CAM de un miembro
    cfg = json.loads(CONGELADO.read_text())["sha256"][f"ev10/{MIEMBRO_CAM}/config"]["ruta"]
    pesos = str(EXP / MIEMBRO_CAM / "faster_rcnn_r50_fpn" / "best.pt")
    miembro = F._modelo({"cfg": cfg, "pesos": pesos}, device)
    for p in miembro.parameters():
        p.requires_grad_(False)
    for it in elegidas:
        b = bases[it["base"]]
        ds = detector.DetectionDataset(b["cache"], b["filas"].to_dict("records"), train=False)
        img = ds[it["i"]][0]
        it["imagen"] = img[0].numpy()
        r = gradcam_frcnn(miembro, img, device)
        it.update(cam=r["cam"], obj=r["obj"], nivel=r["nivel"], caja=r["caja"], score=r["score"])
        it["acierta"] = bool(detector.hit_matrix(r["caja"][None], it["gt"][None], "center")[0, 0])
        it["rec"] = _recorte(it["gt"], it["imagen"].shape)
        it["rec_cam"] = _recorte_caja(it["caja"], it["gt"], it["imagen"].shape)
        print(f"gradcam {it['base']:7s} {it['tipo']:10s} nivel {r['nivel']} score {r['score']:.3f} log-odds {r['logodds']:.2f} acierta {it['acierta']}", flush=True)
    del miembro
    torch.cuda.empty_cache()
    # 3) sistemas: detecciones y mascaras de las 6 imagenes
    ev10_full = {}
    for base in BASES:
        b = bases[base]
        full = F.fundir_conjunto(MIEMBROS, b["carpeta"], b["rol"], None, platt=b["platt"])
        # Se reajustan TODAS las imagenes de la base, en el mismo orden que `evaluar_seg`: las cajas reajustadas salen de un segmentador en bf16 por
        # lotes de 32 y la composicion del lote mueve a veces el borde de la mascara 1 px (ver `CAUSA_DIFERENCIA`); con un subconjunto la caja
        # de `P_01556_LEFT_CC` cambiaba en 0,3 px y el Dice del candidato pasaba de 0,849 a 0,860.
        ev10_full[base] = C.reajustar(full, b["cv"], 0.5, 1.0, C.CONTEXTO_REPORTE, True, 0.5)
    for it in elegidas:
        b = bases[it["base"]]
        for sis, preds, umbral, modelo, guardado in (("campeon", b["pred_campeon"], b["umbral_campeon"], campeon_seg, it["dice_campeon"]),
                                                      ("candidato", ev10_full[it["base"]], b["umbral_ev10"], cand_seg, it["dice_candidato"])):
            caja, score, acierta = deteccion_mayor(preds[it["i"]], b["gts"][it["i"]], umbral)
            s = {"caja": caja, "score": score, "acierta": acierta, "dice_guardado": guardado}
            if caja is not None:
                m = mascara_de_caja(b["cv"], it["i"], caja, modelo, device)
                s |= {"mascara": m["mascara"], "gt_mask": m["gt"], "x": m["x"], "y": m["y"], "dice_calculado": m["dice"]}
                print(f"{sis:9s} {it['base']:7s} {it['tipo']:10s} acierta {acierta} score {score:.3f} Dice guardado {guardado:.4f} recalculado "
                      f"{m['dice'] if acierta else 0.0:.4f}", flush=True)
            else:
                print(f"{sis:9s} {it['base']:7s} {it['tipo']:10s} sin deteccion sobre el umbral; Dice guardado {guardado:.4f}", flush=True)
            it[sis] = s
    a.out.mkdir(parents=True, exist_ok=True)
    figura_gradcam(elegidas, a.out / "p9_gradcam.png")
    figura_rpn(elegidas, a.out / "p9_rpn.png")
    figura_lado_a_lado(elegidas, a.out / "p9_lado_a_lado.png")
    resumen = [{"base": it["base"], "tipo": it["tipo"], "image_id": it["id"], "dice_campeon": it["dice_campeon"],
                "dice_candidato": it["dice_candidato"], "gradcam_nivel": it["nivel"], "gradcam_score": it["score"]} for it in elegidas]
    (a.out / "p9_seleccion.json").write_text(json.dumps({"miembro": MIEMBRO_CAM, "semilla": SEMILLA, "imagenes": resumen}, indent=1))
    print(f"TERMINADO en {time.time() - t0:.0f} s; PNG en {a.out}", flush=True)


if __name__ == "__main__":
    main()
