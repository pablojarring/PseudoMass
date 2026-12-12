"""Entregable 3: evaluacion de la Fase 2 (segmentacion) como ente propio, con IC 95 % por paciente. Solo validacion.

Tres niveles, de mas a menos aislado del detector (linea base = segmentador del campeon, U-Net ConvNeXt-T de solo pelicula;
propuesto = `c_saml`, U-Net EfficientNet-B5 con pseudo-mascaras de SAM ViT-L):
  A. `caja_anotada`: los dos segmentadores con la caja ANOTADA (ventana 3x), todas las masas. No depende del detector.
  B. `fase2_mismas_cajas`: los dos segmentadores con las MISMAS cajas de la Fase 1 propuesta (E_4), en las masas que esa Fase 1 halla
     (Dice condicionado a la deteccion). Aisla el segmentador en condiciones reales.
  C. `sistema_ambos`: cada sistema con su propio detector, en las masas que hallan los dos (comparacion de sistemas, no de fases).
IC: bootstrap percentil remuestreando pacientes (5.000 replicas, semilla 0). Lee los npz de exp064_e4_saml; no lee test.

    PYTHONPATH=src python scripts/documento/e3_dice_condicionado.py
"""
import json
from pathlib import Path

import numpy as np
from pseudomass import rutas

E4 = rutas.experimento("exp064_e4_saml")
def bases(rol: str = "val") -> dict:
    """Carpeta y clave de cada base; con `test`, las salidas de la prueba unica (enmienda 4 del protocolo, seccion 9.7)."""
    ext = "val_ext" if rol == "val" else "test_ext"
    return {"CBIS-DDSM": (E4 / rol, f"cbis_{rol}"), "TOMPEI-CMMD": (E4 / rol, f"tompei_{ext}"),
            "CDD-CESM": (E4 / rol, f"cesm_{ext}"), "INbreast": (E4 / "inbreast" / rol, f"cesm_{ext}")}
REPLICAS = 5000


def boot(f, grupos, n=REPLICAS, semilla=0):
    rng = np.random.default_rng(semilla)
    pac = np.unique(grupos)
    idx = {p: np.flatnonzero(grupos == p) for p in pac}
    vals = [f(np.concatenate([idx[p] for p in rng.choice(pac, len(pac), replace=True)])) for _ in range(n)]
    vals = [v for v in vals if np.isfinite(v)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def media(d, h):
    return lambda s: d[s][h[s]].mean() if h[s].any() else np.nan


def bloque(db, dp, h, g, hdb=None, hdp=None):
    r = {"n": int(h.sum()), "base": float(db[h].mean()), "ic_base": boot(media(db, h), g), "prop": float(dp[h].mean()),
         "ic_prop": boot(media(dp, h), g), "dif": float((dp - db)[h].mean()), "ic_dif": boot(media(dp - db, h), g)}
    if hdb is not None:
        r |= {"hd95_base": float(hdb[h].mean()), "hd95_prop": float(hdp[h].mean()), "dif_hd95": float((hdp - hdb)[h].mean()),
              "ic_dif_hd95": boot(media(hdp - hdb, h), g)}
    return r


def condicionado(b, p) -> dict:
    """Los tres niveles de una base. `b` y `p`: series por masa de la linea base y del sistema propuesto."""
    g = np.asarray(p["grupos_cascada"]).astype(str)
    go = np.asarray(p["grupos_oraculo"]).astype(str)
    hp, hb = p["hallada"].astype(bool), b["hallada"].astype(bool)
    r = {"n_masas": int(len(g)), "halladas_base": int(hb.sum()), "halladas_prop": int(hp.sum())}
    r["caja_anotada"] = bloque(p["oraculo_3__campeon"].astype(float), p["oraculo_3__c_saml"].astype(float),
                               np.ones(len(go), bool), go)
    r["fase2_mismas_cajas"] = bloque(p["cascada_top__campeon"].astype(float), p["cascada_top__c_saml"].astype(float), hp, g,
                                     p["hd95_top__campeon"].astype(float), p["hd95_top__c_saml"].astype(float))
    r["sistema_ambos"] = bloque(b["cascada_top__campeon"].astype(float), p["cascada_top__c_saml"].astype(float), hb & hp, g,
                                b["hd95_top__campeon"].astype(float), p["hd95_top__c_saml"].astype(float))
    r["sistema_cond_base"] = {"dice": float(b["cascada_top__campeon"][hb].mean()), "ic": boot(media(b["cascada_top__campeon"].astype(float), hb), g)}
    r["sistema_cond_prop"] = {"dice": float(p["cascada_top__c_saml"][hp].mean()), "ic": boot(media(p["cascada_top__c_saml"].astype(float), hp), g)}
    return r


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--rol", choices=["val", "test"], default="val")
    rol = ap.parse_args().rol
    res = {}
    for nombre, (carpeta, clave) in bases(rol).items():
        b = np.load(carpeta / "campeon_propio" / f"dice_por_masa_{clave}.npz")
        p = np.load(carpeta / "ev10_propio" / f"dice_por_masa_{clave}.npz")
        r = condicionado(b, p)
        res[nombre] = r
        a, f, s = r["caja_anotada"], r["fase2_mismas_cajas"], r["sistema_ambos"]
        print(f"{nombre:12s} | caja anotada {a['base']:.3f}->{a['prop']:.3f} {a['dif']:+.3f} {np.round(a['ic_dif'],3)} | "
              f"Fase 2 mismas cajas (n={f['n']}) {f['base']:.3f}->{f['prop']:.3f} {f['dif']:+.3f} {np.round(f['ic_dif'],3)} "
              f"HD95 {f['hd95_base']:.1f}->{f['hd95_prop']:.1f} {f['dif_hd95']:+.1f} {np.round(f['ic_dif_hd95'],1)} | "
              f"sistema ambos (n={s['n']}) {s['dif']:+.3f} HD95 {s['dif_hd95']:+.1f}", flush=True)
    (E4 / ("dice_condicionado.json" if rol == "val" else "dice_condicionado_test.json")).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
