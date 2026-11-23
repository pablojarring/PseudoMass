"""Entregable 3 v2: auditoria de fuga de datos del sistema propuesto (E_4 + c_saml). Solo lee indices, resumenes y miniaturas.

Comprobaciones:
  1. Particiones por paciente sin solape: CBIS (train / val / test), TOMPEI-CMMD, CDD-CESM e INbreast (val_ext / test_ext).
  2. VinDr-Mammo: todo lo que entra al entrenamiento sale de su `training` oficial (nada de su `test`).
  3. Los 4 detectores: `skip_test` en el YAML y sin metricas de prueba en `summary.json`; ninguno de los 3 expuestos en octubre.
  4. Segmentadores saml_s1..s4: 2.061 parches = 1.116 de CBIS train + 945 de VinDr; `summary.json` dice que la prueba no se leyo;
     los parches de CBIS solo de pacientes de train.
  5. Imagenes casi duplicadas entre bases: miniatura 32x32 normalizada de cada imagen; correlacion maxima de cada imagen de
     evaluacion (CBIS val, TOMPEI/CDD-CESM/INbreast val_ext) con todas las de entrenamiento (CBIS train, VinDr train/val).
Escribe exp064_e4_saml/auditoria_fuga.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("/home/pdjarrin/Datasets/derived")
EXP = Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments")
REPO = Path("/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/repo")
E4 = ["exp042_vd_cut_s11", "exp042_vd_cut_s13", "exp042_vd_cut_s12", "exp042_vd_top3_s4"]
EXPUESTOS = {"exp017_g2_05_5a29ab1d", "exp022_top3_s2", "exp022_top3_s3"}
r, ok = {}, True


def chk(nombre, cond, detalle=""):
    global ok
    r[nombre] = {"ok": bool(cond), "detalle": detalle}
    ok &= bool(cond)
    print(("OK   " if cond else "FALLO") + f" {nombre}: {detalle}", flush=True)


# 1. particiones por paciente
cb = pd.read_csv(D / "cbis_detection_1536" / "index.csv")
g = {k: set(v.study_id) for k, v in cb.groupby("role")}
chk("cbis_pacientes_disjuntos", not (g["train"] & g["val"] or g["train"] & g["test"] or g["val"] & g["test"]),
    f"pacientes train {len(g['train'])}, val {len(g['val'])}, test {len(g['test'])}; imagenes {cb.role.value_counts().to_dict()}")
sp = pd.read_csv(EXP / "exp002_segmentacion_roi_cbis" / "split.csv")
s = {k: set(v.patient_id) for k, v in sp.groupby("split")}
chk("cbis_split_segmentacion_igual_deteccion", s.get("val", set()) == g["val"] and s.get("test", set()) == g["test"],
    f"masas por particion {sp.split.value_counts().to_dict()}")
for base in ("tompei_cmmd_1536", "cdd_cesm_1536", "inbreast_1536"):
    ix = pd.read_csv(D / base / "index.csv")
    gg = {k: set(v.study_id) for k, v in ix.groupby("role")}
    roles = sorted(gg)
    sol = set.intersection(*[gg[k] for k in roles if k in ("val_ext", "test_ext")]) if {"val_ext", "test_ext"} <= set(roles) else set()
    chk(f"{base}_val_test_disjuntos", not sol, f"roles {ix.role.value_counts().to_dict()}; pacientes val_ext {len(gg.get('val_ext', []))}")
# 2. VinDr
vd = pd.read_csv(D / "vindr_detection_1280" / "index.csv")
usado = vd[vd.role.isin(["train", "val"])]
chk("vindr_solo_training_oficial", (usado.official_split == "training").all(),
    f"{len(usado)} imagenes usadas, official_split {usado.official_split.value_counts().to_dict()}; {int(usado.n_masses.gt(0).sum())} con masa")
# 3. detectores
for n in E4:
    sm = json.loads((EXP / n / "faster_rcnn_r50_fpn" / "summary.json").read_text())
    yml = (REPO / "configs" / "experiments" / "exp042_det_digital" / f"{n}.yaml").read_text()
    chk(f"detector_{n}_sin_prueba", "skip_test: true" in yml and (not sm.get("test") or str(sm.get("test")).startswith("no medida")), f"test en summary = {sm.get('test')!r}")
chk("detectores_no_expuestos", not (set(E4) & EXPUESTOS), "ninguno de los 3 que midieron CBIS test en octubre")
# 4. segmentadores
for k in (1, 2, 3, 4):
    sm = json.loads((EXP / "exp054_pseudo_sam" / f"saml_s{k}" / "summary.json").read_text())
    chk(f"saml_s{k}_prueba_no_leida", str(sm.get("prueba", "")).startswith("no") and sm["n_train"] == 2061 and sm["n_val"] == 202,
        f"prueba={sm.get('prueba')!r}, n_train={sm['n_train']}, n_val={sm['n_val']}")
pp = pd.read_csv(D / "cbis_ddsm_patches_1536_c45" / "index.csv") if (D / "cbis_ddsm_patches_1536_c45" / "index.csv").exists() else None
if pp is not None and "split" in pp:
    chk("parches_cbis_sin_test", not (set(pp.loc[pp.split == "test", "lesion_id"]) if "lesion_id" in pp else set()), f"{pp.split.value_counts().to_dict()}")
else:
    pac = {p.name.split("_LEFT")[0].split("_RIGHT")[0] for p in (D / "cbis_ddsm_patches_1536_c45").glob("*.npz")}
    chk("parches_cbis_sin_test", not (pac & g["test"]), f"{len(pac)} pacientes con parche; en test {len(pac & g['test'])}; en val {len(pac & g['val'])} (solo eleccion de epoca)")
vp = np.load(D / "vindr_parches_1536_c45" / "parches.npz", allow_pickle=True)
chk("parches_vindr_989", len(vp["cajas"]) == 989, f"{len(vp['cajas'])} cajas de masa de VinDr training")


# 5. casi duplicados entre bases
def miniaturas(base, filtro):
    ix = pd.read_csv(D / base / "index.csv")
    ix = ix[filtro(ix)]
    out = []
    for iid in ix.image_id:
        a = np.load(D / base / f"{iid}.npy", mmap_mode="r")
        a = np.asarray(a[0] if a.ndim == 3 else a, np.float32)
        h, w = a.shape
        L = 64
        t = a[: h - h % L, : w - w % L].reshape(L, (h - h % L) // L, L, (w - w % L) // L).mean((1, 3))
        # quitar la forma global de la mama (pasa-altos): dos imagenes distintas de la misma vista se parecen a baja frecuencia,
        # una copia de la misma imagen coincide tambien en el detalle
        k = np.ones(9) / 9
        bl = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 0, np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 1, t))
        t = (t - bl).ravel()
        t = (t - t.mean()) / (t.std() + 1e-6)
        out.append(t / np.sqrt(len(t)))
    return np.stack(out), list(ix.image_id)


ent = [miniaturas("cbis_detection_1536", lambda x: x.role == "train"), miniaturas("vindr_detection_1280", lambda x: x.role.isin(["train", "val"]))]
tr = np.concatenate([e[0] for e in ent])
for base, filtro in (("cbis_detection_1536", lambda x: x.role == "val"), ("tompei_cmmd_1536", lambda x: x.role == "val_ext"),
                     ("cdd_cesm_1536", lambda x: x.role == "val_ext"), ("inbreast_1536", lambda x: x.role == "val_ext")):
    ev, ids = miniaturas(base, filtro)
    c = ev @ tr.T
    m = c.max(1)
    chk(f"sin_duplicados_{base}", (m < 0.9).all(), f"{len(ids)} imagenes; correlacion maxima con entrenamiento {m.max():.3f} (mediana {np.median(m):.3f})")
r["todo_ok"] = bool(ok)
(EXP / "exp064_e4_saml" / "auditoria_fuga.json").write_text(json.dumps(r, indent=1))
print("TODO OK" if ok else "HAY FALLOS")
