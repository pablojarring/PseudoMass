"""N5: validacion cruzada anidada de la regla de umbral (b) con el candidato, el intermedio y el campeon. Solo validacion, sin GPU.

    PYTHONPATH=src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src python scripts/n5_cv_regla_b.py

Reusa las salidas guardadas de la prueba unica en validacion (`exp057_prueba_unica_saml/val`, `exp059_inbreast/val`): por imagen las
puntuaciones de los FP (`froc_fp_center`, `froc_fp_img_center`), por masa la mayor puntuacion que la acierta (`froc_gt_best_center`) y el
Dice de la deteccion de mayor puntuacion (`cascada_top__<seg>`). Nunca se lee `test`, `test_ext` ni VinDr `test`.

Por que se puede recalcular el Dice de mayor puntuacion con otro umbral `u` sin GPU: la deteccion de mayor puntuacion que acierta una masa
es la misma sea cual sea el umbral (solo cambia si pasa o no). Si la masa se hallo en la corrida de referencia (la de umbral mas bajo
entre las reglas `cbis` y `propio`), su Dice esta guardado y vale para todo `u` en [u_ref, gt_best]; para `u > gt_best` es 0.
Limite: con `u < u_ref`, una masa cuya mejor deteccion tiene puntuacion en [u, u_ref) no tiene Dice guardado ("desconocida"). Se cuentan y
se acotan: cota inferior (0), central (Dice medio de las halladas del mismo sistema) y cota superior (1).

Procedimiento (por base y sistema): 5 pliegues por paciente (todas las imagenes de un paciente en el mismo pliegue; pacientes sin masa
incluidos) x 20 repeticiones (semilla `[0, rep]`). El umbral de 1 FP/img se elige con los pliegues de entrenamiento (FP de todas las
imagenes de entrenamiento, con y sin masa: puntuacion del FP numero floor(n_img) en orden descendente, como `cascada_val.umbral_a_fp`) y se
aplica al pliegue reservado (acepta `score >= u`). Los tres sistemas usan los mismos pliegues en cada repeticion.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EXP = Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments")
SALIDA = EXP / "exp068_n5_cv_regla_b"
K, REPS, SEMILLA = 5, 20, 0
TOLERANCIA = 5e-4
SISTEMAS = {"campeon": ("campeon", "campeon"), "intermedio": ("ev10", "campeon"), "candidato": ("ev10", "c_saml")}
# etiqueta -> (carpeta de la prueba unica, base en el npz, regla que se valida)
BASES = {
    "TOMPEI val_ext": ("exp057_prueba_unica_saml", "tompei_val_ext", "b"),
    "CDD-CESM val_ext": ("exp057_prueba_unica_saml", "cesm_val_ext", "b"),
    "INbreast val_ext": ("exp059_inbreast", "cesm_val_ext", "b"),  # en exp059 la clave `cesm_val_ext` ES INbreast
    "CBIS val (regla a)": ("exp057_prueba_unica_saml", "cbis_val", "a"),
}
RESERVADO = ("test", "test_ext")


# --- piezas puras ---------------------------------------------------------------------------------
def umbral_1fp(fp: np.ndarray, n_img: int, fp_img: float = 1.0) -> float:
    """Puntuacion del FP numero floor(fp_img * n_img) (0-indexado) en orden descendente; 0.0 si hay menos (`cascada_val.umbral_a_fp`)."""
    k = int(np.floor(fp_img * n_img))
    orden = np.sort(np.asarray(fp, float))[::-1]
    return float(orden[k]) if k < len(orden) else 0.0


def pliegues_por_paciente(pacientes, k: int = K, rep: int = 0, semilla: int = SEMILLA) -> dict[str, int]:
    """paciente -> pliegue (0..k-1): reparto aleatorio (semilla `[semilla, rep]`) en tandas de igual tamano; ningun paciente en dos pliegues."""
    unicos = sorted(set(map(str, pacientes)))
    perm = np.random.default_rng([semilla, rep]).permutation(len(unicos))
    return {unicos[j]: i % k for i, j in enumerate(perm)}


@dataclass
class Fuente:
    """Insumos guardados de un sistema en una base (en orden de imagenes / masas de `evaluar_seg`)."""
    gt_best: np.ndarray       # (M,) mayor puntuacion que acierta cada masa (-inf si ninguna)
    pac_masa: np.ndarray      # (M,) paciente de cada masa
    pac_img: np.ndarray       # (N,) paciente de cada imagen
    fp: np.ndarray            # puntuaciones de los FP (criterio de centro), de todas las imagenes
    fp_img: np.ndarray        # (len(fp),) imagen de cada FP
    u_ref: float              # umbral de la corrida de la que sale `dice_ref`
    dice_ref: np.ndarray      # (M,) Dice de mayor puntuacion en `u_ref` (0 si no hallada)
    hallada_ref: np.ndarray   # (M,) bool, hallada en `u_ref`

    def dice_en(self, u: float, idx: np.ndarray | None = None):
        """(Dice de mayor puntuacion con umbral `u`, desconocida) por masa de `idx`; desconocida solo si u < u_ref y no se puede saber."""
        i = np.arange(len(self.gt_best)) if idx is None else idx
        gb, h, d = self.gt_best[i], self.hallada_ref[i], self.dice_ref[i]
        d_u = np.where(h & (gb >= u), d, 0.0)
        # desconocida: su mejor deteccion tiene puntuacion en [u, u_ref) y su Dice no se guardo. Una masa que solo tocan detecciones ya
        # asignadas a otra masa (gt_best >= u_ref sin hallar) sigue en 0, como en la cifra oficial.
        desconocida = (u < self.u_ref) & (gb >= u) & (gb < self.u_ref)
        return d_u, desconocida

    def sens_en(self, u: float, idx: np.ndarray | None = None) -> np.ndarray:
        """Masa hallada con umbral `u` (misma definicion que `sens_umbral` de la tabla oficial); las desconocidas cuentan como halladas."""
        i = np.arange(len(self.gt_best)) if idx is None else idx
        gb, h = self.gt_best[i], self.hallada_ref[i]
        return ((h & (gb >= u)) | ((u < self.u_ref) & (gb >= u) & (gb < self.u_ref))).astype(float)

    def dice_medio_halladas(self) -> float:
        return float(self.dice_ref[self.hallada_ref].mean()) if self.hallada_ref.any() else 0.0


def validar_cv(fuentes: dict[str, Fuente], k: int = K, reps: int = REPS, semilla: int = SEMILLA, fp_img: float = 1.0) -> dict:
    """Validacion cruzada anidada del umbral: `fuentes` = {sistema: Fuente}, todas con las mismas imagenes y masas (mismas particiones).

    Devuelve por sistema los arrays: umbral (reps, k), fp_img_reservado (reps, k), y por repeticion y masa el Dice (cotas lo / central / hi),
    la sensibilidad y si fue desconocida; ademas la cifra en muestra (umbral con todas las imagenes)."""
    ref = next(iter(fuentes.values()))
    pac_img = np.asarray(ref.pac_img).astype(str)
    pac_masa = np.asarray(ref.pac_masa).astype(str)
    M, N = len(pac_masa), len(pac_img)
    out = {}
    for s, f in fuentes.items():
        assert np.array_equal(f.pac_img, ref.pac_img) and np.array_equal(f.pac_masa, ref.pac_masa), "mismas imagenes y masas en todos los sistemas"
        out[s] = {"umbral": np.zeros((reps, k)), "fp_img_reservado": np.zeros((reps, k)), "dice": {c: np.zeros((reps, M)) for c in ("lo", "mid", "hi")},
                  "sens": np.zeros((reps, M)), "desconocida": np.zeros((reps, M), bool)}
    for r in range(reps):
        de = pliegues_por_paciente(pac_img, k, r, semilla)
        f_img = np.array([de[p] for p in pac_img])
        f_masa = np.array([de[p] for p in pac_masa])
        for j in range(k):
            tr, ho = f_img != j, f_img == j
            idx = np.where(f_masa == j)[0]
            for s, f in fuentes.items():
                u = umbral_1fp(f.fp[tr[f.fp_img]], int(tr.sum()), fp_img)  # SOLO imagenes de entrenamiento
                o = out[s]
                o["umbral"][r, j] = u
                o["fp_img_reservado"][r, j] = (f.fp[ho[f.fp_img]] >= u).sum() / max(int(ho.sum()), 1)
                d, desc = f.dice_en(u, idx)
                mid = f.dice_medio_halladas()
                o["dice"]["lo"][r, idx] = d
                o["dice"]["mid"][r, idx] = np.where(desc, mid, d)
                o["dice"]["hi"][r, idx] = np.where(desc, 1.0, d)
                o["sens"][r, idx] = f.sens_en(u, idx)
                o["desconocida"][r, idx] = desc
    for s, f in fuentes.items():
        u = umbral_1fp(f.fp, N, fp_img)
        d, _ = f.dice_en(u)
        out[s]["en_muestra"] = {"umbral": u, "dice": d, "sens": f.sens_en(u), "fp_img": float((f.fp >= u).sum() / N)}
    return out


def resumen(o: dict) -> dict:
    """Cifras de un sistema a partir de `validar_cv`: en muestra, fuera de pliegue (media de repeticiones y rango), optimismo, FP/img del reservado."""
    em = o["en_muestra"]
    r = lambda v: {"media": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}  # noqa: E731
    por_rep = {c: o["dice"][c].mean(1) for c in ("lo", "mid", "hi")}
    return {"umbral_en_muestra": em["umbral"], "en_muestra": {"dice_top": float(em["dice"].mean()), "sens": float(em["sens"].mean()), "fp_img": em["fp_img"]},
            "fuera_de_pliegue": {"dice_top": r(por_rep["mid"]), "dice_top_cota_inferior": r(por_rep["lo"]), "dice_top_cota_superior": r(por_rep["hi"]),
                                 "sens": r(o["sens"].mean(1))},
            "optimismo": {"dice_top": r(float(em["dice"].mean()) - por_rep["mid"]), "sens": r(float(em["sens"].mean()) - o["sens"].mean(1))},
            "umbral_por_pliegue": r(o["umbral"]), "fp_img_reservado": r(o["fp_img_reservado"]),
            "masas_desconocidas_por_repeticion": r(o["desconocida"].sum(1))}


def diferencia(oa: dict, ob: dict, grupos: np.ndarray, n_boot: int = 5000) -> dict:
    """a - b: en muestra, fuera de pliegue por repeticion (pareada masa a masa, mismos pliegues) y optimismo; IC 95 % por bootstrap de pacientes."""
    from massfeat.autonomo.diagnostico_digital import ic_pareado

    r = lambda v: {"media": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}  # noqa: E731
    em = float((oa["en_muestra"]["dice"] - ob["en_muestra"]["dice"]).mean())
    dif = {c: oa["dice"][c] - ob["dice"][c] for c in ("lo", "mid", "hi")}
    por_rep = dif["mid"].mean(1)
    d_em, lo_em, hi_em = ic_pareado(oa["en_muestra"]["dice"] - ob["en_muestra"]["dice"], grupos, n=n_boot)
    d_of, lo_of, hi_of = ic_pareado(dif["mid"].mean(0), grupos, n=n_boot)  # serie por masa promediada sobre repeticiones
    return {"en_muestra": {"dif": d_em, "ic95": [lo_em, hi_em]}, "fuera_de_pliegue": {"dif": d_of, "ic95": [lo_of, hi_of], "por_repeticion": r(por_rep),
            "cota_inferior": r(dif["lo"].mean(1)), "cota_superior": r(dif["hi"].mean(1))},
            "optimismo_de_la_diferencia": r(em - por_rep),
            "cambia_de_signo_fuera_de_pliegue": bool(np.sign(em) != np.sign(d_of) and abs(d_of) > 0), "dif_en_muestra_menos_fuera": float(em - d_of)}


# --- carga ----------------------------------------------------------------------------------------
def _npz(ex: str, det: str, regla: str, base: str) -> dict:
    ruta = EXP / ex / "val" / f"{det}_{regla}" / f"dice_por_masa_{base}.npz"
    assert not any(x in ruta.name for x in RESERVADO) and "/test/" not in str(ruta), f"nunca se lee prueba: {ruta}"
    return dict(np.load(ruta))


def _umbral(ex: str, det: str, regla: str, base: str) -> float:
    return float(json.loads((EXP / ex / "val" / f"{det}_{regla}" / "evaluar_seg.json").read_text())["umbral_" + base])


def cargar(ex: str, base: str, regla: str) -> tuple[dict[str, Fuente], dict]:
    """Fuentes por sistema y las cifras oficiales (corrida con la regla vigente: `propio` = (b), `cbis` = (a))."""
    fuentes, oficial = {}, {}
    for s, (det, seg) in SISTEMAS.items():
        u_c, u_p = _umbral(ex, det, "cbis", base), _umbral(ex, det, "propio", base)
        ref = "cbis" if u_c <= u_p else "propio"  # la de umbral mas bajo guarda el Dice de mas masas
        z = _npz(ex, det, ref, base)
        zo = _npz(ex, det, "propio" if regla == "b" else "cbis", base)
        fuentes[s] = Fuente(gt_best=z["froc_gt_best_center"], pac_masa=z["grupos_cascada"].astype(str), pac_img=z["grupos_imagen"].astype(str),
                            fp=z["froc_fp_center"].astype(float), fp_img=z["froc_fp_img_center"], u_ref=min(u_c, u_p),
                            dice_ref=z[f"cascada_top__{seg}"], hallada_ref=z["hallada"].astype(bool))
        oficial[s] = {"umbral": _umbral(ex, det, "propio" if regla == "b" else "cbis", base), "dice_top": float(zo[f"cascada_top__{seg}"].mean()),
                      "sens_umbral": float(zo["hallada"].mean()), "dice_por_masa": zo[f"cascada_top__{seg}"], "ref": ref}
    return fuentes, oficial


def tabla_oficial(ex: str, base: str, regla: str) -> dict[str, float]:
    t = json.loads((EXP / ex / "val" / "tabla.json").read_text())["bases"][base]["sistemas"]
    return {s: t[f"{s}|{'propio' if regla == 'b' else 'cbis'}"]["dice_top"] for s in SISTEMAS}


def correr() -> dict:
    SALIDA.mkdir(parents=True, exist_ok=True)
    res = {"metodo": {"pliegues": K, "repeticiones": REPS, "semilla": f"[{SEMILLA}, rep]", "solo_validacion": True}, "bases": {}}
    for etiqueta, (ex, base, regla) in BASES.items():
        fuentes, oficial = cargar(ex, base, regla)
        ver = validar_cv(fuentes)
        t_of = tabla_oficial(ex, base, regla)
        pac = fuentes["campeon"].pac_masa
        b = {"n_masas": int(len(pac)), "n_pacientes_con_masa": int(len(set(pac))), "n_imagenes": int(len(fuentes["campeon"].pac_img)),
             "regla": regla, "sistemas": {}, "reproduccion": {}}
        for s in SISTEMAS:
            b["sistemas"][s] = resumen(ver[s])
            rec = float(ver[s]["en_muestra"]["dice"].mean())
            b["reproduccion"][s] = {"recalculado": rec, "tabla_json": t_of[s], "dif_tabla": rec - t_of[s], "dif_max_por_masa_vs_npz_oficial":
                                    float(np.abs(ver[s]["en_muestra"]["dice"] - oficial[s]["dice_por_masa"]).max()),
                                    "umbral_recalculado": ver[s]["en_muestra"]["umbral"], "umbral_oficial": oficial[s]["umbral"],
                                    "sens_umbral_oficial": oficial[s]["sens_umbral"], "sens_recalculada": float(ver[s]["en_muestra"]["sens"].mean()), "dentro_de_tolerancia": bool(abs(rec - t_of[s]) <= TOLERANCIA)}
            assert abs(b["reproduccion"][s]["sens_recalculada"] - oficial[s]["sens_umbral"]) < 1e-9, f"sensibilidad en muestra distinta en {etiqueta}/{s}"
            assert abs(rec - t_of[s]) <= TOLERANCIA, f"no se reproduce la cifra oficial en {etiqueta}/{s}: {rec:.4f} vs {t_of[s]:.4f}"
        b["diferencias"] = {"candidato - campeon": diferencia(ver["candidato"], ver["campeon"], pac),
                            "intermedio - campeon": diferencia(ver["intermedio"], ver["campeon"], pac)}
        res["bases"][etiqueta] = b
        print(etiqueta, {s: round(b["reproduccion"][s]["recalculado"], 4) for s in SISTEMAS}, flush=True)
    (SALIDA / "n5.json").write_text(json.dumps(res, indent=1))
    (SALIDA / "n5_tablas.md").write_text(a_markdown(res))
    return res


def a_markdown(res: dict) -> str:
    f3 = lambda x: f"{x:.3f}".replace(".", ",")  # noqa: E731
    fs = lambda x: f"{x:+.3f}".replace(".", ",")  # noqa: E731
    f2 = lambda x: f"{x:.2f}".replace(".", ",")  # noqa: E731
    L = ["| Base | Sistema | En muestra | Fuera de pliegue (media [min; max]) | Optimismo | Sens. en muestra / fuera | FP/img reservado (media [min; max]) | Masas desconocidas por rep. |",
         "|---|---|---|---|---|---|---|---|"]
    for e, b in res["bases"].items():
        for s, v in b["sistemas"].items():
            o, a = v["fuera_de_pliegue"]["dice_top"], v["optimismo"]["dice_top"]
            q = v["fp_img_reservado"]
            L.append(f"| {e} | {s} | {f3(v['en_muestra']['dice_top'])} | {f3(o['media'])} [{f3(o['min'])}; {f3(o['max'])}] | {fs(a['media'])} | "
                     f"{f3(v['en_muestra']['sens'])} / {f3(v['fuera_de_pliegue']['sens']['media'])} | {f2(q['media'])} [{f2(q['min'])}; {f2(q['max'])}] | "
                     f"{v['masas_desconocidas_por_repeticion']['media']:.1f} |".replace("-0,000", "0,000"))
    L += ["", "| Base | Diferencia | En muestra [IC 95 %] | Fuera de pliegue [IC 95 %] | Por repeticion (media [min; max]) | Optimismo de la diferencia |", "|---|---|---|---|---|---|"]
    ic = lambda d: f"{fs(d['dif'])} [{fs(d['ic95'][0])}; {fs(d['ic95'][1])}]"  # noqa: E731
    for e, b in res["bases"].items():
        for n, d in b["diferencias"].items():
            p, op = d["fuera_de_pliegue"]["por_repeticion"], d["optimismo_de_la_diferencia"]
            L.append(f"| {e} | {n} | {ic(d['en_muestra'])} | {ic(d['fuera_de_pliegue'])} | {fs(p['media'])} [{fs(p['min'])}; {fs(p['max'])}] | {fs(op['media'])} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(0 if correr() else 1)
