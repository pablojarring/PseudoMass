"""Documento final: tiempo del reajuste de caja (seccion de huella computacional). Solo imagenes de validacion.

Mide la version de diez detectores, E_V10 (10 Faster R-CNN) + c_saml (4 U-Net, TTA de 3 vistas) + reajuste de caja con el
segmentador de la cascada de referencia, sobre las mismas 30 imagenes `val_ext` de TOMPEI que `e3_huella.py`
(que mide E_4 sin reajuste). Fases por mamografia:
  fase 1   : N detectores x 2 vistas (original + espejo, bf16) + Platt por miembro + WBF (CPU);
  reajuste : `cascada_val.reajustar` tal como lo llama `evaluar_seg.py` (top-10 cajas fundidas -> ventana 768 del DICOM con
             contexto 3x, centro 512 = 2x la caja -> U-Net ConvNeXt-T con TTA de 3 vistas -> caja de mascara); incluye leer el
             DICOM y cortar las ventanas;
  fase 2   : por masa aceptada, 4 U-Net `saml` x 3 vistas (ventana 512 sintetica, como en e3_huella.py).
El documento cita `gpu_s.reajuste_por_mamografia.mediana` (0,98 s) y `gpu_s.reajuste_solo_segmentador_GPU.mediana` (0,05 s) de
exp067_n4_huella_ev10/huella.json. Es una medida de tiempo: al repetirla cambia con la carga de la maquina; el verificador
compara la cifra del documento con el resultado guardado.

    PYTHONPATH=src python scripts/documento/e3_huella_reajuste.py --gpu 1 --out <carpeta nueva>

(Antes `scripts/n4_huella_ev10.py`, con los paquetes `massfeat` y `detmax`; solo cambian los nombres de modulo y las rutas.)
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from pseudomass import rutas

EXP = rutas.experimentos()
CONGELADO = rutas.estado() / "congelado.json"
VAL_EV10 = EXP / "exp057_prueba_unica_saml" / "val" / "ev10_cbis" / "evaluar_seg.json"  # solo los parametros de Platt (validacion)


def estadisticos(v):
    v = np.asarray(v, float)
    return {"mediana": float(np.median(v)), "p90": float(np.percentile(v, 90)), "media": float(v.mean()), "max": float(v.max()), "n": int(len(v))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--n-cpu", type=int, default=5)
    ap.add_argument("--calentamiento", type=int, default=3)
    ap.add_argument("--miembros", nargs="*", default=None, help="por defecto, los 10 de E_V10 en congelado.json")
    ap.add_argument("--saml", nargs="*", default=["saml_s1", "saml_s2", "saml_s3", "saml_s4"])
    ap.add_argument("--gpu", type=int, default=None, help="GPU a usar (fija CUDA_VISIBLE_DEVICES); por defecto, la visible")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import torch

    from pseudomass.deteccion import detector
    from pseudomass.deteccion import factores_digital as F
    from pseudomass.deteccion import wbf as fuse
    from pseudomass.evaluacion import campeon as EC
    from pseudomass.evaluacion import cascada_val as C
    from pseudomass.evaluacion import evaluar_seg as S
    from pseudomass.segmentacion import seg_lab

    cong = json.loads(CONGELADO.read_text())
    sha = cong["sha256"]
    miembros = a.miembros or sorted({k.split("/")[1] for k in sha if k.startswith("ev10/")})
    umbral = cong["umbrales"]["ev10_cbis"]["tompei"]
    platt = json.loads(VAL_EV10.read_text())["congelado"]["platt"]["tompei"] if VAL_EV10.exists() else {}
    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda:0"
    res = {"gpu": torch.cuda.get_device_name(0), "miembros": miembros, "saml": a.saml, "umbral_cbis_ev10": umbral,
           "platt_de_validacion": bool(platt)}

    filas = EC.cargar_filas()
    filas = filas[filas.role.astype(str) == "val_ext"].reset_index(drop=True).iloc[: a.n]
    ds = detector.DetectionDataset(EC.CACHE, filas.to_dict("records"), train=False)
    imgs = [ds[i][0] for i in range(len(ds))]
    print("tamano de entrada", tuple(imgs[0].shape), "imagenes", len(imgs), flush=True)

    dets = [F._modelo({"cfg": sha[f"ev10/{n}/config"]["ruta"], "pesos": str(EXP / n / "faster_rcnn_r50_fpn" / "best.pt")}, dev) for n in miembros]
    segs = [S.cargar_modelo(EXP / "exp054_pseudo_sam" / n / "best.pt", dev) for n in a.saml]
    seg = S.conjunto(segs).eval()
    cv = EC.CascadaExterna(filas, EC.CACHE, json.loads(EC.ruta_rutas(EC.SALIDA).read_text()), device=dev)
    campeon = cv.modelo  # U-Net ConvNeXt-T de la cascada de referencia (reajuste de caja)
    npar = lambda ms: sum(sum(p.numel() for p in m.parameters()) for m in ms) / 1e6  # noqa: E731
    res["parametros_M"] = {"detector_uno": npar(dets[:1]), "detectores_total": npar(dets), "saml_uno": npar(segs[:1]), "saml_total": npar(segs),
                           "segmentador_campeon": npar([campeon])}
    res["parametros_M"]["sistema_total"] = res["parametros_M"]["detectores_total"] + res["parametros_M"]["saml_total"] + res["parametros_M"]["segmentador_campeon"]

    tiempos_gpu_seg: list[float] = []   # tiempo de seg_lab.predict (GPU) acumulado, para separarlo del coste de DICOM/ventanas
    predict_orig = seg_lab.predict

    def predict_cronometrado(*args, **kw):
        torch.cuda.synchronize() if torch.cuda.is_available() and str(args[2]).startswith("cuda") else None
        t = time.perf_counter()
        r = predict_orig(*args, **kw)
        torch.cuda.synchronize() if torch.cuda.is_available() and str(args[2]).startswith("cuda") else None
        tiempos_gpu_seg.append(time.perf_counter() - t)
        return r

    seg_lab.predict = predict_cronometrado
    vacio = {"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32)}

    def fase1(x, dispositivo, autocast):
        """10 detectores x 2 vistas + Platt + WBF. Devuelve la prediccion fundida de la imagen."""
        vistas = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            for n, m in zip(miembros, dets):
                b, f = m([x])[0], m([x.flip(-1)])[0]
                bf = f["boxes"].float().cpu().numpy().copy()
                bf[:, [0, 2]] = x.shape[-1] - bf[:, [2, 0]]
                vistas[n] = [{"boxes": b["boxes"].float().cpu().numpy(), "scores": b["scores"].float().cpu().numpy()},
                             {"boxes": bf, "scores": f["scores"].float().cpu().numpy()}]
        cal = {n: fuse.calibrate({"val_ext": [v]}, tuple(platt[n]) if n in platt else (1.0, 0.0)) for n, v in vistas.items()}
        p = fuse.fuse(cal, miembros, {}, "val_ext", 0.55)[0]
        return {"boxes": np.asarray(p["boxes"], np.float32).reshape(-1, 4), "scores": np.asarray(p["scores"], np.float32).reshape(-1)}

    def reajuste(i, p):
        """`C.reajustar` como en evaluar_seg.py, para la imagen i (las demas, vacias)."""
        preds = [p if j == i else vacio for j in range(len(imgs))]
        return C.reajustar(preds, cv, 0.5, 1.0, C.CONTEXTO_REPORTE, True, 0.5)[i]

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    ventanas = np.random.default_rng(0).integers(0, 65535, (len(imgs), 512, 512), dtype=np.uint16)
    xs = [x.to(dev) for x in imgs]

    # ---- GPU: calentamiento ----
    for i in range(a.calentamiento):
        reajuste(i, fase1(xs[i], dev, True))
        seg_lab.predict(seg, ventanas[i:i + 1], dev, tta=True)
    sync()
    cv._prob.clear()
    cv._tgt.clear()
    # ---- GPU: medida ----
    t1, tr, tr_gpu, t2, kk = [], [], [], [], []
    torch.cuda.reset_peak_memory_stats()
    pico = {}
    for i, x in enumerate(xs):
        sync()
        t = time.perf_counter()
        p = fase1(x, dev, True)
        sync()
        t1.append(time.perf_counter() - t)
        tiempos_gpu_seg.clear()
        t = time.perf_counter()
        q = reajuste(i, p)
        sync()
        tr.append(time.perf_counter() - t)
        tr_gpu.append(sum(tiempos_gpu_seg))
        kk.append(int((q["scores"] >= umbral).sum()))
    pico["fase1_y_reajuste_GB"] = torch.cuda.max_memory_allocated() / 1e9
    torch.cuda.reset_peak_memory_stats()
    for i in range(len(ventanas)):
        sync()
        t = time.perf_counter()
        seg_lab.predict(seg, ventanas[i:i + 1], dev, tta=True)
        t2.append(time.perf_counter() - t)
    pico["fase2_GB"] = torch.cuda.max_memory_allocated() / 1e9
    pico["maximo_allocated_GB"] = max(pico["fase1_y_reajuste_GB"], pico["fase2_GB"])
    pico["reservada_GB"] = torch.cuda.max_memory_reserved() / 1e9
    total = [a_ + b_ + k * float(np.median(t2)) for a_, b_, k in zip(t1, tr, kk)]
    res["gpu_s"] = {"fase1_por_mamografia": estadisticos(t1), "reajuste_por_mamografia": estadisticos(tr),
                    "reajuste_solo_segmentador_GPU": estadisticos(tr_gpu), "fase2_por_masa": estadisticos(t2),
                    "total_por_mamografia_con_k_masas": estadisticos(total),
                    "total_por_mamografia_con_1_masa": estadisticos([a_ + b_ + float(np.median(t2)) for a_, b_ in zip(t1, tr)])}
    res["masas_aceptadas_por_mamografia"] = {"media": float(np.mean(kk)), "mediana": float(np.median(kk)), "max": int(np.max(kk))}
    res["pico_memoria_gpu_GB"] = pico
    res["n_imagenes_gpu"] = len(xs)
    res["calentamiento"] = a.calentamiento
    print(json.dumps(res, indent=1), flush=True)
    (a.out / "huella.json").write_text(json.dumps(res, indent=1))

    # ---- CPU (8 hilos, fp32): solo n_cpu imagenes, sin calentamiento ----
    torch.set_num_threads(8)
    for m in dets + segs:
        m.to("cpu")
    seg_c = S.conjunto(segs).eval()
    campeon.to("cpu")
    cv.device = "cpu"
    cv._prob.clear()
    cv._tgt.clear()
    xc = [x.cpu() for x in imgs[: a.n_cpu]]
    c1, cr, c2 = [], [], []
    for i, x in enumerate(xc):
        t = time.perf_counter()
        p = fase1(x, "cpu", False)
        c1.append(time.perf_counter() - t)
        t = time.perf_counter()
        reajuste(i, p)
        cr.append(time.perf_counter() - t)
        w = torch.from_numpy(ventanas[i:i + 1].astype(np.float32) / 65535.0)[:, None]
        t = time.perf_counter()
        with torch.no_grad():
            seg_c(w), seg_c(w.flip(-1)), seg_c(w.flip(-2))
        c2.append(time.perf_counter() - t)
    res["cpu8_fp32_s"] = {"n_imagenes": len(xc), "nota": "sin calentamiento; ventanas del reajuste preparadas por hasta 16 procesos",
                          "fase1_por_mamografia": estadisticos(c1), "reajuste_por_mamografia": estadisticos(cr), "fase2_por_masa": estadisticos(c2)}
    print(json.dumps(res["cpu8_fp32_s"], indent=1), flush=True)
    (a.out / "huella.json").write_text(json.dumps(res, indent=1))
    print("TERMINADO", flush=True)


if __name__ == "__main__":
    main()
