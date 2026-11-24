"""Umbral del detector con garantia estadistica de sensibilidad (control de riesgo conforme). SOLO validacion.

Idea. El campeon devuelve cajas con puntuacion; se acepta toda caja con `puntuacion >= lambda`. La
perdida de un paciente es la fraccion de sus masas que NINGUNA caja aceptada acierta (criterio de acierto
"centro de la caja dentro de la masa", el mismo de `cascada_val`/`detector.froc_inputs`):

    L_p(lambda) = (masas del paciente p con mejor puntuacion acertante < lambda) / (masas de p)  en [0, 1]

es monotona no decreciente en lambda. "Sensibilidad >= 1 - alfa" equivale a riesgo <= alfa. La unidad
intercambiable es el PACIENTE (las vistas CC/MLO y las mamas de una misma mujer estan correlacionadas),
por eso se calibra y se evalua con particiones por paciente. Las imagenes sin masa no aportan a la
perdida pero si a FP/img (en la validacion de CBIS todas las imagenes tienen masa). Con esta perdida el
riesgo que se controla es la sensibilidad PROMEDIADA POR PACIENTE (macro); la sensibilidad agrupada por masa
(la que reporta la tesis) se mide tambien en evaluacion, pero no es lo que la garantia cubre.

Metodos para elegir lambda con n pacientes de calibracion (R^ = riesgo empirico medio):

* ingenuo: mayor lambda con R^(lambda) <= alfa (sin margen; sin garantia).
* CRC (Angelopoulos et al., Conformal Risk Control, ICLR 2024, sin DOI): mayor lambda con
  n/(n+1) R^(lambda) + B/(n+1) <= alfa, B = 1. Garantia EN ESPERANZA: E[L(lambda^)] <= alfa.
* RCPS (Bates et al., J. ACM 68(6), 2021, doi 10.1145/3478535) con cota superior de confianza de
  Hoeffding-Bentkus: mayor lambda tal que p(lambda') <= delta para todo lambda' <= lambda;
  P(R(lambda^) <= alfa) >= 1 - delta. Es igual a Learn then Test (Angelopoulos et al., Ann. Appl. Stat.
  19(2), 2025, doi 10.1214/24-aoas1998) con p-valores de Hoeffding-Bentkus y pruebas secuenciales
  fijas desde el extremo conservador (con perdida monotona ambas coinciden).

Seguridad: solo se leen filas `role == "val"` y claves `val_*` del npz; cualquier otra cosa lanza
`ErrorPrueba` (reutilizado de `cascada_val`).

Uso:  python -m massfeat.autonomo.conforme --npz <final_predictions.npz> [--salida <dir>] [--figura <png>]
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from massfeat.autonomo.cascada_val import ErrorPrueba, cargar_npz_val, exigir_val

ALFAS = (0.05, 0.075, 0.10)
PARTICIONES = {"50/50": 0.5, "70/30": 0.7}  # fraccion de pacientes en calibracion
DELTA = 0.1
N_LAMBDA = 1500
METODOS = ("ingenuo", "crc", "rcps")


# --- datos (solo validacion) --------------------------------------------------------------------
@dataclass
class Datos:
    """Detector precalculado sobre las imagenes de validacion, indexado por paciente y por lambda."""

    lambdas: np.ndarray     # (L,) creciente
    pacientes: list         # (P,) identificadores
    n_masas: np.ndarray     # (P,) masas por paciente
    perdidas: np.ndarray    # (P, L) fraccion de masas no halladas (la perdida)
    fallos: np.ndarray      # (P, L) conteo de masas no halladas
    fp: np.ndarray          # (P, L) falsos positivos de las imagenes del paciente con puntuacion >= lambda
    n_img: np.ndarray       # (P,) imagenes por paciente

    @property
    def n_pacientes(self) -> int:
        return len(self.pacientes)


def rejilla_lambda(n: int = N_LAMBDA) -> np.ndarray:
    """Rejilla FIJA (independiente de los datos, como exige LTT) de umbrales, densa cerca de 0 y de 1."""
    return 1.0 / (1.0 + np.exp(-np.linspace(-11.0, 9.0, n)))


def construir_datos(preds: list[dict], gts: list[np.ndarray], paciente_de_imagen, roles,
                    lambdas: np.ndarray | None = None) -> Datos:
    """Perdida y FP por paciente y umbral. `preds[i]` = {'boxes','scores'}, `gts[i]` = cajas anotadas (M,4)."""
    exigir_val([{"role": r} for r in roles])
    from massfeat.detection import detector

    if not (len(preds) == len(gts) == len(paciente_de_imagen) == len(roles)):
        raise ValueError("preds, gts, pacientes y roles deben tener la misma longitud")
    lam = rejilla_lambda() if lambdas is None else np.asarray(lambdas, np.float64)
    gt_best, fp_scores = detector.froc_inputs(preds, gts, "center")
    pacientes = list(dict.fromkeys(paciente_de_imagen))
    pos = {p: k for k, p in enumerate(pacientes)}
    P, L = len(pacientes), len(lam)
    fallos, n_masas, fp, n_img = np.zeros((P, L)), np.zeros(P), np.zeros((P, L)), np.zeros(P)
    j = 0
    for i, (g, f) in enumerate(zip(gts, fp_scores)):
        k = pos[paciente_de_imagen[i]]
        n_img[k] += 1
        n_masas[k] += len(g)
        for b in gt_best[j:j + len(g)]:  # hallada si la mejor puntuacion acertante >= lambda (-inf: nunca)
            fallos[k] += b < lam
        j += len(g)
        fs = np.sort(np.asarray(f, np.float64))
        fp[k] += len(fs) - np.searchsorted(fs, lam, side="left")
    if j != len(gt_best):
        raise ValueError("desajuste entre masas y gt_best")
    perd = np.divide(fallos, n_masas[:, None], out=np.zeros_like(fallos), where=n_masas[:, None] > 0)
    return Datos(lam, pacientes, n_masas, perd, fallos, fp, n_img)


def cargar_datos_val(npz) -> tuple[Datos, list, list]:
    """Datos reales: cajas del campeon en validacion (188 imagenes `role == "val"` de la cache de CBIS)."""
    import pandas as pd

    from massfeat.config import Paths
    from massfeat.detection import detector

    cache = Paths.load().datasets["cbis_detection_1536"]
    index = pd.read_csv(cache / "index.csv", keep_default_na=False)
    val = index[index.role == "val"].reset_index(drop=True)
    exigir_val(val.to_dict("records"))
    boxes, scores = cargar_npz_val(npz)  # solo claves val_*
    if len(boxes) != len(val):
        raise ErrorPrueba(f"El npz trae {len(boxes)} imagenes de validacion y el indice {len(val)}: no se mezclan particiones.")
    ds = detector.DetectionDataset(cache, val.to_dict("records"), train=False)
    gts = [ds.boxes(i) for i in range(len(val))]
    preds = [{"boxes": np.asarray(b, np.float32).reshape(-1, 4), "scores": np.asarray(s, np.float32).reshape(-1)}
             for b, s in zip(boxes, scores)]
    return construir_datos(preds, gts, val.study_id.tolist(), val.role.tolist()), preds, gts


# --- riesgo, cotas y reglas de eleccion ----------------------------------------------------------
def p_hoeffding_bentkus(rhat: np.ndarray, n: int, alfa: float) -> np.ndarray:
    """p-valor de H0: R(lambda) > alfa para perdidas en [0,1] (Bates et al. 2021, sec. 3.1; LTT, sec. 3).

    min( exp(-n h1(min(R^, alfa), alfa)),  e * P(Binomial(n, alfa) <= ceil(n R^)) ), con h1 la divergencia
    de Kullback-Leibler de Bernoulli. Es creciente en R^, por lo que la monotonia se conserva.
    """
    from scipy.stats import binom

    r = np.asarray(rhat, np.float64)
    a = np.minimum(r, alfa)
    with np.errstate(divide="ignore", invalid="ignore"):
        h1 = np.where(a > 0, a * np.log(a / alfa), 0.0) + np.where(a < 1, (1 - a) * np.log((1 - a) / (1 - alfa)), 0.0)
    p_h = np.exp(-n * h1)
    p_b = np.minimum(1.0, math.e * binom.cdf(np.ceil(n * r - 1e-9), n, alfa))
    return np.minimum(p_h, p_b)


def p_hoeffding(rhat: np.ndarray, n: int, alfa: float) -> np.ndarray:
    a = np.minimum(np.asarray(rhat, np.float64), alfa)
    with np.errstate(divide="ignore", invalid="ignore"):
        h1 = np.where(a > 0, a * np.log(a / alfa), 0.0) + np.where(a < 1, (1 - a) * np.log((1 - a) / (1 - alfa)), 0.0)
    return np.exp(-n * h1)


def elegir(metodo: str, rhat: np.ndarray, n: int, alfa: float, delta: float = DELTA, cota: str = "hb") -> int:
    """Indice del mayor lambda admisible. `rhat` (L,) es no decreciente en lambda. Devuelve 0 (el umbral
    minimo = todas las cajas) si ninguno es admisible; en ese caso la regla es trivial."""
    if metodo == "ingenuo":
        ok = rhat <= alfa
    elif metodo == "crc":
        ok = n / (n + 1) * rhat + 1.0 / (n + 1) <= alfa
    elif metodo == "rcps":
        p = p_hoeffding_bentkus(rhat, n, alfa) if cota == "hb" else p_hoeffding(rhat, n, alfa)
        ok = np.cumprod(p <= delta).astype(bool)  # pruebas secuenciales desde el extremo conservador
    else:
        raise ValueError(f"metodo desconocido: {metodo}")
    idx = np.flatnonzero(ok)
    return int(idx.max()) if len(idx) else 0


def evaluar_umbral(d: Datos, idx_eval: np.ndarray, k: int) -> dict:
    """Sensibilidad (por paciente y agrupada por masa) y FP/img de `lambdas[k]` en los pacientes `idx_eval`."""
    return {"sens_pac": float(1.0 - d.perdidas[idx_eval, k].mean()),
            "sens_masa": float(1.0 - d.fallos[idx_eval, k].sum() / d.n_masas[idx_eval].sum()),
            "fp_img": float(d.fp[idx_eval, k].sum() / d.n_img[idx_eval].sum())}


def remuestrear(d: Datos, alfa: float, frac_cal: float, n_particiones: int = 1000, delta: float = DELTA,
                semilla: int = 0, cota: str = "hb") -> dict:
    """Particiones aleatorias por paciente; en cada una elige lambda por metodo y mide en evaluacion."""
    rng = np.random.default_rng(semilla)
    P = d.n_pacientes
    n_cal = int(round(frac_cal * P))
    out = {m: {"sens_pac": [], "sens_masa": [], "fp_img": [], "trivial": [], "lambda": []} for m in METODOS}
    for _ in range(n_particiones):
        perm = rng.permutation(P)
        cal, ev = perm[:n_cal], perm[n_cal:]
        rhat = d.perdidas[cal].mean(axis=0)
        for m in METODOS:
            k = elegir(m, rhat, n_cal, alfa, delta, cota)
            r = evaluar_umbral(d, ev, k)
            for key in ("sens_pac", "sens_masa", "fp_img"):
                out[m][key].append(r[key])
            out[m]["trivial"].append(k == 0)
            out[m]["lambda"].append(float(d.lambdas[k]))
    return {"n_cal": n_cal, "n_eval": P - n_cal, "alfa": alfa, "datos": {m: {k: np.asarray(v) for k, v in out[m].items()} for m in METODOS}}


def resumen_particion(res: dict) -> dict:
    """Medias, fraccion de particiones que cumplen 1 - alfa y percentiles 5/95 de FP/img."""
    alfa, objetivo = res["alfa"], 1.0 - res["alfa"]
    s = {}
    for m, v in res["datos"].items():
        fp = v["fp_img"]
        s[m] = {"sens_pac_media": float(v["sens_pac"].mean()), "sens_masa_media": float(v["sens_masa"].mean()),
                "frac_pac_cumple": float((v["sens_pac"] >= objetivo - 1e-12).mean()),
                "frac_masa_cumple": float((v["sens_masa"] >= objetivo - 1e-12).mean()),
                "riesgo_pac_medio": float(1.0 - v["sens_pac"].mean()),
                "fp_img_media": float(fp.mean()), "fp_img_p5": float(np.percentile(fp, 5)),
                "fp_img_p95": float(np.percentile(fp, 95)), "frac_trivial": float(v["trivial"].mean()),
                "lambda_mediana": float(np.median(v["lambda"]))}
    return {"alfa": alfa, "n_cal": res["n_cal"], "n_eval": res["n_eval"], "metodos": s}


# --- techo y n necesario ------------------------------------------------------------------------
def techo(preds: list[dict], gts: list[np.ndarray], puntos_fp=(1, 2, 4, 8, 16, 32, 64, 128)) -> dict:
    """Sensibilidad maxima con TODAS las cajas del npz (umbral minimo) y los FP/img que implica."""
    from massfeat.detection import detector

    gt_best, fp = detector.froc_inputs(preds, gts, "center")
    fp_all = np.concatenate(fp)
    n = len(preds)
    return {"sens_maxima": float(np.isfinite(gt_best).mean()), "masas": int(len(gt_best)),
            "masas_sin_caja": int((~np.isfinite(gt_best)).sum()), "fp_img_con_todas": float(len(fp_all) / n),
            "cajas_por_imagen": float(np.mean([len(p["scores"]) for p in preds])),
            "puntuacion_minima": float(min(p["scores"].min() for p in preds if len(p["scores"]))),
            "froc": {str(f): float(detector.sensitivity_at(gt_best, fp_all, n, f)) for f in puntos_fp}}


def n_necesario(d: Datos, alfa: float = 0.05, delta: float = DELTA, ns=(25, 50, 52, 75, 100, 150, 200, 300, 500,
                1000, 2000, 5000, 10000, 20000, 50000), fp_objetivo=(4.0, 10.0)) -> dict:
    """Con la curva de riesgo de toda la validacion como si fuera la poblacional (aproximacion de enchufe),
    umbral que elegirian CRC y RCPS-HB con n pacientes de calibracion y los FP/img de ese umbral.

    Una regla es 'trivial' si elige el umbral minimo (todas las cajas). Se busca ademas el menor n para
    el que el umbral da <= `fp_objetivo` FP/img (en toda la validacion)."""
    rhat = d.perdidas.mean(axis=0)
    fp_img = d.fp.sum(axis=0) / d.n_img.sum()

    def fila(n):
        r = {"n": int(n)}
        for m in ("crc", "rcps"):
            k = elegir(m, rhat, n, alfa, delta)
            r[m] = {"trivial": k == 0, "fp_img": float(fp_img[k]), "sens_pac": float(1 - rhat[k])}
        return r

    tabla = [fila(n) for n in ns]
    minimo = {}
    for m in ("crc", "rcps"):
        for f in fp_objetivo:
            hallado = None
            for n in np.unique(np.round(np.geomspace(10, 2e6, 400)).astype(int)):
                k = elegir(m, rhat, int(n), alfa, delta)
                if k > 0 and fp_img[k] <= f:
                    hallado = int(n)
                    break
            minimo[f"{m}_fp<={f:g}"] = hallado
    n_h = math.ceil(math.log(1 / delta) / -math.log(1 - alfa))
    n_hb = math.ceil((1 + math.log(1 / delta)) / -math.log(1 - alfa))
    r_inf = int(elegir("ingenuo", rhat, 10**9, alfa))
    return {"alfa": alfa, "delta": delta, "tabla": tabla, "n_minimo_por_fp": minimo,
            "n_minimo_cualquier_umbral_hoeffding_riesgo0": n_h, "n_minimo_cualquier_umbral_bentkus_riesgo0": n_hb,
            "n_minimo_crc_riesgo0": math.ceil(1 / alfa - 1),
            "ingenuo_limite": {"fp_img": float(fp_img[r_inf]), "sens_pac": float(1 - rhat[r_inf])}}


# --- figura y CLI --------------------------------------------------------------------------------
def figura(resultados: dict, ruta, alfa: float = 0.05) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nombres = {"ingenuo": "Ingenuo", "crc": "CRC (esperanza)", "rcps": "RCPS-HB (δ=0,1)"}
    colores = {"ingenuo": "#c0504d", "crc": "#2a78b5", "rcps": "#3a9a5b"}
    parts = list(PARTICIONES)
    fig, ax = plt.subplots(len(parts), 2, figsize=(11, 4.6 * len(parts)), squeeze=False)
    for r, p in enumerate(parts):
        datos = resultados[p][alfa]["datos"]
        for c, (clave, tit, etq) in enumerate((("sens_pac", "Sensibilidad en evaluación (por paciente)", "Sensibilidad"),
                                                ("fp_img", "Falsos positivos por imagen en evaluación", "FP/img"))):
            a = ax[r, c]
            vals = [datos[m][clave] for m in METODOS]
            bp = a.boxplot(vals, tick_labels=[nombres[m] for m in METODOS], patch_artist=True, showfliers=False,
                           whis=(5, 95), medianprops={"color": "k"})
            for patch, m in zip(bp["boxes"], METODOS):
                patch.set_facecolor(colores[m]); patch.set_alpha(0.75)
            for i, (m, v) in enumerate(zip(METODOS, vals), 1):
                a.plot([i], [v.mean()], "D", color="white", mec="k", ms=6, zorder=5)
            a.set_title(f"{tit}\npartición {p} (n cal = {resultados[p][alfa]['n_cal']}, n eval = {resultados[p][alfa]['n_eval']})", fontsize=10)
            a.set_ylabel(etq)
            a.set_xlabel("Método para elegir el umbral")
            if clave == "sens_pac":
                a.axhline(1 - alfa, color="k", ls="--", lw=1)
                a.text(0.55, 1 - alfa, f" objetivo {100 * (1 - alfa):.0f} %", va="bottom", fontsize=8)
            else:
                a.set_yscale("log")
            a.grid(alpha=0.3)
    a_txt = f"{alfa:g}".replace(".", ",")
    fig.suptitle(f"Control de riesgo conforme del umbral del detector (α = {a_txt}, 1000 particiones por paciente, validación CBIS)\n"
                 "Caja = percentiles 25–75, bigotes = 5–95, rombo = media", fontsize=11)
    fig.tight_layout()
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=140)
    plt.close(fig)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Umbral con control de riesgo conforme (SOLO validacion).")
    ap.add_argument("--npz", default="/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/outputs/conjunto_heterogeneo/final_predictions.npz")
    ap.add_argument("--salida", default="/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments/exp029_conforme")
    ap.add_argument("--figura", default="/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/diario/2026-11-12/t4_conforme.png")
    ap.add_argument("--particiones", type=int, default=1000)
    a = ap.parse_args(argv)

    from massfeat.autonomo.cascada_val import umbral_a_fp

    d, preds, gts = cargar_datos_val(a.npz)
    _, sens, n_masas = umbral_a_fp(preds, gts, 1.0)
    base = {"sens_1fp": sens[1.0], "sens_4fp": sens[4.0], "n_masas": n_masas, "n_imagenes": len(preds), "n_pacientes": d.n_pacientes}
    print("linea base:", base)
    tc = techo(preds, gts)
    print("techo:", tc)
    res, resumen = {}, {}
    for p, fr in PARTICIONES.items():
        res[p], resumen[p] = {}, {}
        for al in ALFAS:
            res[p][al] = remuestrear(d, al, fr, a.particiones)
            resumen[p][f"{al:g}"] = resumen_particion(res[p][al])
            for m, v in resumen[p][f"{al:g}"]["metodos"].items():
                print(f"{p} a={al:g} {m:8s} sens_pac {v['sens_pac_media']:.4f} (>=obj {v['frac_pac_cumple']:.3f}) "
                      f"sens_masa {v['sens_masa_media']:.4f} FP/img {v['fp_img_media']:.1f} [{v['fp_img_p5']:.1f}-{v['fp_img_p95']:.1f}] triv {v['frac_trivial']:.2f}")
    nn = {f"{al:g}": n_necesario(d, al) for al in ALFAS}
    salida = {"linea_base": base, "techo": tc, "delta": DELTA, "n_lambda": N_LAMBDA, "particiones": a.particiones,
              "n_pacientes": d.n_pacientes, "masas_por_paciente_media": float(d.n_masas.mean()),
              "perdida": "fraccion de masas del paciente sin caja acertante con puntuacion >= lambda (criterio de centro)",
              "remuestreo": resumen, "n_necesario": nn,
              "advertencia": "calibracion y evaluacion salen de los mismos pacientes de validacion (particiones aleatorias); "
                             "la evaluacion de ~half de los pacientes es ruidosa"}
    out = Path(a.salida)
    out.mkdir(parents=True, exist_ok=True)
    (out / "resultados.json").write_text(json.dumps(salida, indent=2, ensure_ascii=False))
    np.savez_compressed(out / "particiones.npz", **{f"{p}_{al:g}_{m}_{k}": v for p in res for al in res[p]
                                                    for m in METODOS for k, v in res[p][al]["datos"][m].items()})
    figura(res, a.figura)
    return salida


if __name__ == "__main__":
    main()
