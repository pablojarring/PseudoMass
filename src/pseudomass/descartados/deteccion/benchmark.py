"""Costo de inferencia por mamografia: parametros, latencia en GPU y en CPU, memoria pico.

La CPU se limita a `--threads` hilos para aproximar una estacion de trabajo de radiologia
(no un servidor de 224 nucleos). Se mide con la imagen de 1.536 px y lote 1, tras 3
pasadas de calentamiento; se informa la mediana de `--reps` pasadas.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
from pseudomass import rutas

BMFE = rutas.REPO_ROOT  # configs/ (YAML); los pesos se leen de rutas.experimentos()


def _time(fn, reps: int, sync=None) -> float:
    for _ in range(3):
        fn()
    ts = []
    for _ in range(reps):
        if sync:
            sync()
        t = time.perf_counter()
        fn()
        if sync:
            sync()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def frcnn(name: str, device: str):
    import torch

    from pseudomass.config import load_yaml
    from pseudomass.deteccion import detector

    cfg_path = next((BMFE / "configs" / "experiments").glob(f"**/{name}.yaml"))
    cfg = load_yaml(cfg_path)
    model = detector.build_detector(cfg["model"], 1536)
    model.load_state_dict(torch.load(rutas.experimentos() / name / "faster_rcnn_r50_fpn" / "best.pt", map_location="cpu"))
    model = model.eval().to(device)
    x = [torch.rand(3, 1536, 1000, device=device)]

    def run():
        with torch.no_grad(), torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            model(x)
    return model, run


def ultra(run_name: str, device: str):
    import torch

    w = ROOT / "outputs" / "members" / run_name / "weights" / "best.pt"
    if "rtdetr" in run_name:
        from ultralytics import RTDETR as Model
    else:
        from ultralytics import YOLO as Model
    model = Model(str(w))
    im = (np.random.rand(1536, 1000, 3) * 255).astype(np.uint8)
    dev = "cpu" if device == "cpu" else device.split(":")[-1]

    def run():
        model.predict(im, imgsz=1536, conf=0.001, max_det=100, device=dev, half=device != "cpu", verbose=False)
    return model.model, run


def segmenter(device: str):
    import torch

    from pseudomass.deteccion.reajuste import load_segmenter

    seg = load_segmenter("cpu").to(device)
    x = torch.rand(10, 1, 512, 512, device=device)  # 10 cajas por imagen, como en el reajuste

    def run():
        with torch.no_grad(), torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            for flip in (None, -1, -2):  # TTA de 3 vistas
                seg(x if flip is None else x.flip(flip))
    return seg, run


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--members", nargs="+", required=True, help="frcnn:<exp> | ultra:<run> | seg")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "benchmark.json"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = json.loads(Path(args.out).read_text()) if Path(args.out).exists() else {}
    for m in args.members:
        kind, _, name = m.partition(":")
        model, run = frcnn(name, args.device) if kind == "frcnn" else ultra(name, args.device) if kind == "ultra" else segmenter(args.device)
        sync = (lambda: torch.cuda.synchronize(args.device)) if args.device.startswith("cuda") else None
        if sync:
            torch.cuda.reset_peak_memory_stats(args.device)
        sec = _time(run, args.reps, sync)
        rec = {"params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1), "sec_per_image": round(sec, 3)}
        if sync:
            rec["peak_mem_GB"] = round(torch.cuda.max_memory_allocated(args.device) / 2**30, 2)
        key = f"{m}@{'gpu' if sync else f'cpu{args.threads}'}"
        out[key] = rec
        print(key, rec, flush=True)
        del model
        if sync:
            torch.cuda.empty_cache()
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
