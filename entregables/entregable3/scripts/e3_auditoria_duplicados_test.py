"""Auditoria de casi-duplicados entre las imagenes de PRUEBA y las de entrenamiento (misma medida que e3_auditoria_fuga.py), tras la apertura."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
src = open(Path(__file__).resolve().parent / "e3_auditoria_fuga.py").read()
D = Path("/home/pdjarrin/Datasets/derived")
exec(src.split("# 5. casi duplicados entre bases")[1].split("ent = [")[0])
ent = [miniaturas("cbis_detection_1536", lambda x: x.role == "train"), miniaturas("vindr_detection_1280", lambda x: x.role.isin(["train", "val"]))]
tr = np.concatenate([e[0] for e in ent]); ids_tr = ent[0][1] + ent[1][1]
res = {}
for base, filtro in (("cbis_detection_1536", lambda x: x.role == "test"), ("tompei_cmmd_1536", lambda x: x.role == "test_ext"),
                     ("cdd_cesm_1536", lambda x: x.role == "test_ext"), ("inbreast_1536", lambda x: x.role == "test_ext")):
    ev, ids = miniaturas(base, filtro)
    c = ev @ tr.T; m = c.max(1); j = int(m.argmax())
    res[base] = {"n": len(ids), "max": float(m.max()), "mediana": float(np.median(m)), "par_max": [ids[j], ids_tr[int(c[j].argmax())]]}
    print(base, res[base], flush=True)
Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments/exp064_e4_saml/auditoria_duplicados_test.json").write_text(json.dumps(res, indent=1))
