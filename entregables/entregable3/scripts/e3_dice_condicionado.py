"""Entregable 3: Dice condicionado a la deteccion (solo masas halladas), con IC 95 % por paciente. Solo validacion.

Para cada base (CBIS val, TOMPEI-CMMD, CDD-CESM, INbreast val_ext) y cada sistema (campeon = linea base, ev10 = E_4 + c_saml, regla `propio`):
  * Dice condicionado: media del Dice de cascada sobre las masas que ese sistema halla (la masa no hallada NO cuenta).
  * Diferencia pareada en las masas que hallan LOS DOS sistemas (mismas masas), y HD95 en ese mismo subconjunto.
IC: bootstrap percentil remuestreando pacientes (5.000 replicas, semilla 0). Lee los npz de exp064_e4_saml; no lee test.

    .venv/bin/python scripts/e3_dice_condicionado.py
"""
import json
from pathlib import Path

import numpy as np

E4 = Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments/exp064_e4_saml")
BASES = {"CBIS-DDSM": (E4 / "val", "cbis_val"), "TOMPEI-CMMD": (E4 / "val", "tompei_val_ext"),
         "CDD-CESM": (E4 / "val", "cesm_val_ext"), "INbreast": (E4 / "inbreast" / "val", "cesm_val_ext")}
REPLICAS = 5000


def boot(f, grupos, n=REPLICAS, semilla=0):
    rng = np.random.default_rng(semilla)
    pac = np.unique(grupos)
    idx = {p: np.flatnonzero(grupos == p) for p in pac}
    vals = []
    for _ in range(n):
        sel = np.concatenate([idx[p] for p in rng.choice(pac, len(pac), replace=True)])
        v = f(sel)
        if np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    res = {}
    for nombre, (carpeta, clave) in BASES.items():
        b = np.load(carpeta / "campeon_propio" / f"dice_por_masa_{clave}.npz")
        p = np.load(carpeta / "ev10_propio" / f"dice_por_masa_{clave}.npz")
        g = np.asarray(b["grupos_cascada"]).astype(str)
        assert (g == np.asarray(p["grupos_cascada"]).astype(str)).all()
        hb, hp = b["hallada"].astype(bool), p["hallada"].astype(bool)
        db, dp = b["cascada_top__campeon"].astype(float), p["cascada_top__c_saml"].astype(float)
        hdb, hdp = b["hd95_top__campeon"].astype(float), p["hd95_top__c_saml"].astype(float)
        ambos = hb & hp

        def media(d, h):
            return lambda s: d[s][h[s]].mean() if h[s].any() else np.nan

        r = {"n_masas": int(len(g)), "halladas_base": int(hb.sum()), "halladas_prop": int(hp.sum()), "halladas_ambos": int(ambos.sum()),
             "dice_cond_base": float(db[hb].mean()), "ic_base": boot(media(db, hb), g),
             "dice_cond_prop": float(dp[hp].mean()), "ic_prop": boot(media(dp, hp), g),
             "dif_ambos": float((dp - db)[ambos].mean()), "ic_dif_ambos": boot(media(dp - db, ambos), g),
             "dice_ambos_base": float(db[ambos].mean()), "dice_ambos_prop": float(dp[ambos].mean()),
             "hd95_ambos_base": float(hdb[ambos].mean()), "hd95_ambos_prop": float(hdp[ambos].mean()),
             "dif_hd95_ambos": float((hdp - hdb)[ambos].mean()), "ic_dif_hd95_ambos": boot(media(hdp - hdb, ambos), g)}
        res[nombre] = r
        print(f"{nombre:12s} halladas {r['halladas_base']}/{r['halladas_prop']}/{r['halladas_ambos']} de {r['n_masas']} | "
              f"Dice cond {r['dice_cond_base']:.3f} {r['ic_base']} -> {r['dice_cond_prop']:.3f} {r['ic_prop']} | "
              f"ambos {r['dice_ambos_base']:.3f}->{r['dice_ambos_prop']:.3f} dif {r['dif_ambos']:+.3f} {r['ic_dif_ambos']} | "
              f"HD95 ambos {r['hd95_ambos_base']:.1f}->{r['hd95_ambos_prop']:.1f} dif {r['dif_hd95_ambos']:+.1f} {r['ic_dif_hd95_ambos']}", flush=True)
    (E4 / "dice_condicionado.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
