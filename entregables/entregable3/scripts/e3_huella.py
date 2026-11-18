"""Entregable 3: huella computacional del sistema propuesto (E_4 + c_saml), medida en esta maquina. Solo imagenes de validacion.

Mide: parametros de un detector y de un segmentador; tiempo por mamografia de la Fase 1 (4 detectores x 2 vistas, bf16) y de la Fase 2
(4 U-Net x 3 vistas por masa, bf16) en una H200, con 1, 4 y 10 detectores; pico de memoria de GPU; y tiempo en CPU (8 hilos, fp32).
Escribe exp064_e4_saml/huella.json.

    PYTHONPATH=src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src .venv/bin/python scripts/e3_huella.py --gpu 1
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

EXP = Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments")
CONGELADO = Path("/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/estado/congelado.json")
E4 = ["exp042_vd_cut_s11", "exp042_vd_cut_s13", "exp042_vd_cut_s12", "exp042_vd_top3_s4"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import torch

    from massfeat.autonomo import evaluar_seg as S
    from massfeat.autonomo import factores_digital as F
    from massfeat.autonomo.externas import evaluar_campeon as EC
    from massfeat.detection import detector

    cong = json.loads(CONGELADO.read_text())["sha256"]
    filas = EC.cargar_filas()
    filas = filas[filas.role.astype(str) == "val_ext"].reset_index(drop=True).iloc[: a.n]
    ds = detector.DetectionDataset(EC.CACHE, filas.to_dict("records"), train=False)
    imgs = [ds[i][0] for i in range(len(ds))]
    print("tamano de entrada", tuple(imgs[0].shape), flush=True)

    def det(nombre, dev):
        return F._modelo({"cfg": cong[f"ev10/{nombre}/config"]["ruta"], "pesos": str(EXP / nombre / "faster_rcnn_r50_fpn" / "best.pt")}, dev)

    res = {}
    dev = "cuda:0"
    dets = [det(n, dev) for n in E4]
    res["parametros_detector_M"] = sum(p.numel() for p in dets[0].parameters()) / 1e6
    segs = [S.cargar_modelo(EXP / "exp054_pseudo_sam" / f"saml_s{k}" / "best.pt", dev) for k in (1, 2, 3, 4)]
    res["parametros_segmentador_M"] = sum(p.numel() for p in segs[0].parameters()) / 1e6
    seg = S.conjunto(segs).eval()

    def fase1(modelos, xs, autocast=True):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            for x in xs:
                for m in modelos:
                    m([x])
                    m([x.flip(-1)])

    xs = [x.to(dev) for x in imgs]
    fase1(dets, xs[:3])  # calentamiento
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for k in (1, 4):
        t = time.perf_counter()
        fase1(dets[:k], xs)
        torch.cuda.synchronize()
        res[f"fase1_gpu_s_por_mamografia_{k}det"] = (time.perf_counter() - t) / len(xs)
    res["fase1_gpu_s_por_mamografia_10det_estimado"] = res["fase1_gpu_s_por_mamografia_1det"] * 10
    ventanas = np.random.default_rng(0).integers(0, 65535, (len(xs), 512, 512), dtype=np.uint16)
    from massfeat.detection import seg_lab

    seg_lab.predict(seg, ventanas[:4], dev, tta=True)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for i in range(len(ventanas)):
        seg_lab.predict(seg, ventanas[i:i + 1], dev, tta=True)
    torch.cuda.synchronize()
    res["fase2_gpu_s_por_masa"] = (time.perf_counter() - t) / len(ventanas)
    res["pico_memoria_gpu_GB"] = torch.cuda.max_memory_allocated() / 1e9
    # CPU, 8 hilos, fp32
    torch.set_num_threads(8)
    dets_c = [d.to("cpu") for d in dets]
    xc = [x.cpu() for x in imgs[:2]]
    t = time.perf_counter()
    with torch.no_grad():
        for x in xc:
            for m in dets_c:
                m([x])
                m([x.flip(-1)])
    res["fase1_cpu8_s_por_mamografia_4det"] = (time.perf_counter() - t) / len(xc)
    seg_c = seg.to("cpu")
    w = torch.from_numpy(ventanas[:2].astype(np.float32) / 65535.0)[:, None]
    t = time.perf_counter()
    with torch.no_grad():
        for i in range(2):
            x = w[i:i + 1]
            seg_c(x), seg_c(x.flip(-1)), seg_c(x.flip(-2))
    res["fase2_cpu8_s_por_masa"] = (time.perf_counter() - t) / 2
    res["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    res["n_imagenes"] = len(xs)
    print(json.dumps(res, indent=1), flush=True)
    (EXP / "exp064_e4_saml" / "huella.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
