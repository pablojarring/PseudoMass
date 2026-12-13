"""Auditoria exp022 (16/11/2026): E_V8 (E_V10 sin `exp022_top3_s2` y `exp022_top3_s3`) frente a E_V10, con el segmentador `c_saml`.

    python -m pseudomass.descartados.autonomo.auditoria_exp022 --ref <exp057_prueba_unica_saml/val> --out <exp058_auditoria_exp022>

Lee los `dice_por_masa_<base>.npz` de `<ref>/ev10_{propio,cbis}` (E_V10, ya calculados en validacion) y de `<out>/val/ev8_{propio,cbis}`
(E_V8, de `scripts/auditoria_exp022.sh`). Solo validacion: no abre ningun archivo de prueba. Las series van en el orden de las masas
anotadas, asi que todas las diferencias son pareadas masa a masa; IC 95 % por bootstrap de pacientes (5.000 replicas; FROC 2.000, con los
mismos pacientes remuestreados en E_V8 y E_V10). Escribe `<out>/val/auditoria.json` y `auditoria.md`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BASES = {"cbis_val": "CBIS val", "tompei_val_ext": "TOMPEI val_ext", "cesm_val_ext": "CDD-CESM val_ext"}
REGLAS = ("propio", "cbis")
PUNTO = 1.0  # FP/img


def _ic_dif(dif, grupos, n=5000) -> dict:
    from pseudomass.deteccion.diagnostico_digital import ic_pareado

    d, lo, hi = ic_pareado(dif, grupos, n=n)
    return {"dif": d, "ic95": [lo, hi]}


def _froc_dif(a: dict, b: dict, n: int = 2000, semilla: int = 0) -> dict:
    """Sensibilidad a 1 FP/img (acierto por centro) de `a` y de `b` y su diferencia pareada; mismos pacientes en cada replica."""
    from pseudomass.deteccion.detector import froc_ponderado

    g_img = np.asarray(a["grupos_imagen"]).astype(str)
    assert (g_img == np.asarray(b["grupos_imagen"]).astype(str)).all()
    pac, inv_img = np.unique(g_img, return_inverse=True)
    k = len(pac)
    prep = []
    for z in (a, b):
        inv_masa = np.searchsorted(pac, np.asarray(z["grupos_cascada"]).astype(str))
        prep.append((np.asarray(z["froc_gt_best_center"], float), np.asarray(z["froc_fp_center"], float), inv_masa,
                     inv_img[np.asarray(z["froc_fp_img_center"], int)]))

    def uno(p, w):
        gt, fp, im, ifp = p
        return froc_ponderado(gt, fp, w[im], w[ifp], float(w[inv_img].sum()), (PUNTO,))["sens"][PUNTO]

    w0 = np.ones(k)
    pa, pb = uno(prep[0], w0), uno(prep[1], w0)
    rng, ra, rb = np.random.default_rng(semilla), [], []
    for _ in range(n):
        w = np.bincount(rng.integers(0, k, k), minlength=k).astype(float)
        ra.append(uno(prep[0], w)), rb.append(uno(prep[1], w))
    ra, rb = np.array(ra), np.array(rb)
    cola = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]  # noqa: E731
    return {"a": pa, "b": pb, "ic_a": cola(ra), "ic_b": cola(rb), "dif": pa - pb, "ic95_dif": cola(ra - rb)}


def calcular(ref: Path, out: Path, sis: str = "ev8") -> dict:
    res: dict = {}
    for regla in REGLAS:
        for base in BASES:
            za = dict(np.load(out / "val" / f"{sis}_{regla}" / f"dice_por_masa_{base}.npz"))
            zb = dict(np.load(ref / f"ev10_{regla}" / f"dice_por_masa_{base}.npz"))
            g = np.asarray(zb["grupos_cascada"]).astype(str)
            assert (g == np.asarray(za["grupos_cascada"]).astype(str)).all(), "orden de masas distinto"
            ha, hb = np.asarray(za["hallada"], bool), np.asarray(zb["hallada"], bool)
            ca, cb = np.asarray(za["cascada_top__c_saml"], float), np.asarray(zb["cascada_top__c_saml"], float)
            ma, mb = np.asarray(za["cascada__c_saml"], float), np.asarray(zb["cascada__c_saml"], float)
            r = {"n_masas": int(len(g)), "n_pacientes": int(len(set(g))),
                 "E_V8": {"dice_top": float(ca.mean()), "dice_mejor": float(ma.mean()), "sens_umbral": float(ha.mean())},
                 "E_V10": {"dice_top": float(cb.mean()), "dice_mejor": float(mb.mean()), "sens_umbral": float(hb.mean())},
                 "dif_dice_top": _ic_dif(ca - cb, g), "dif_dice_mejor": _ic_dif(ma - mb, g),
                 "dif_sens_umbral": _ic_dif(ha.astype(float) - hb.astype(float), g),
                 "froc_1fp": _froc_dif(za, zb)}
            # masas que dejan de hallarse / que se ganan al quitar los dos detectores
            r["halladas_solo_E_V10"], r["halladas_solo_E_V8"] = int((hb & ~ha).sum()), int((ha & ~hb).sum())
            res.setdefault(regla, {})[base] = r
    return res


def a_markdown(res: dict) -> str:
    f3 = lambda x: f"{x:.3f}".replace(".", ",")  # noqa: E731
    fd = lambda v: f"{v['dif']:+.3f} [{v['ic95'][0]:+.3f}; {v['ic95'][1]:+.3f}]".replace(".", ",")  # noqa: E731
    fdf = lambda v: f"{v['dif']:+.3f} [{v['ic95_dif'][0]:+.3f}; {v['ic95_dif'][1]:+.3f}]".replace(".", ",")  # noqa: E731
    L = []
    for regla in REGLAS:
        L += [f"### Regla `{regla}` ({'umbral propio de cada base, 1 FP/img' if regla == 'propio' else 'umbral de 1 FP/img de CBIS val trasladado'})", "",
              "| Base (masas, pacientes) | Dice mayor punt. E_V8 | Dice mayor punt. E_V10 | E_V8 - E_V10 [IC 95 %] | Sens. al umbral E_V8 / E_V10 | E_V8 - E_V10 [IC 95 %] | "
              "FROC sens. 1 FP/img E_V8 / E_V10 | E_V8 - E_V10 [IC 95 %] |", "|---|---|---|---|---|---|---|---|"]
        for base, nombre in BASES.items():
            r = res[regla][base]
            L.append(f"| {nombre} ({r['n_masas']}, {r['n_pacientes']}) | {f3(r['E_V8']['dice_top'])} | {f3(r['E_V10']['dice_top'])} | {fd(r['dif_dice_top'])} | "
                     f"{f3(r['E_V8']['sens_umbral'])} / {f3(r['E_V10']['sens_umbral'])} | {fd(r['dif_sens_umbral'])} | "
                     f"{f3(r['froc_1fp']['a'])} / {f3(r['froc_1fp']['b'])} | {fdf(r['froc_1fp'])} |")
        L.append("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sis", choices=["ev8", "ev7"], default="ev8", help="ev8 = E_V10 sin exp022_top3_s2/s3; ev7 = ademas sin exp017_g2_05 (tercer miembro con prueba medida)")
    a = ap.parse_args(argv)
    res = calcular(a.ref, a.out, a.sis)
    suf = "" if a.sis == "ev8" else f"_{a.sis}"
    (a.out / "val" / f"auditoria{suf}.json").write_text(json.dumps(res, indent=1))
    md = a_markdown(res).replace("E_V8", a.sis.upper().replace("EV", "E_V"))
    (a.out / "val" / f"auditoria{suf}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
