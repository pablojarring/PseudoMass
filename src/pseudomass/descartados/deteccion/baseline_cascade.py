"""exp023: los dos mejores casos base de segmentacion (exp002) dentro de la cascada realista.

Linea base de la literatura completa: un Faster R-CNN ResNet-50 (exp009) y el segmentador base,
sin volteo en prueba, con el umbral fijado en validacion a 1 FP/img. Se compara con la cascada
propuesta (conjunto de detectores + ConvNeXt-T con volteo), que ya esta en exp009_cascada_cbis/cascade/.

Uso:  python -m pseudomass.descartados.deteccion.baseline_cascade
"""

from __future__ import annotations

import json
from pathlib import Path

RUNS = ("b4_unetpp_r34", "b4_unet_r34_scratch")


def run(root: Path = Path("."), runs=RUNS, fp: float = 1.0) -> dict:
    import yaml

    from pseudomass.deteccion import cbis_cascade

    cfg_dir = Path(root).resolve() / "configs" / "experiments"
    config = yaml.safe_load((cfg_dir / "exp009_cascada_cbis.yaml").read_text())
    out = {}
    for name in runs:
        config["segmenter"] = {"config": "exp005_lab_segmentacion.yaml", "run": name, "tta": False}
        tmp = cfg_dir / f".exp023_{name}.yaml"
        tmp.write_text(yaml.safe_dump(config, sort_keys=False))
        try:
            out[name] = cbis_cascade.evaluate(tmp, fp_per_image=fp, tag="_exp023")
        finally:
            tmp.unlink()
        print(f"[exp023] {name}: {json.dumps(out[name])}", flush=True)
    return out


if __name__ == "__main__":
    run()
