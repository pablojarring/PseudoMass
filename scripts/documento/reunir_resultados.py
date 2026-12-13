"""Junta en `resultados/` las salidas pequenas que sostienen cada cifra del documento final.

Copia los JSON, CSV y tablas que el documento cita y una version reducida de las series por masa de la evaluacion final
(Dice, HD95 y FROC por masa y por imagen). Con eso, `verificar_documento.py` recalcula las tablas y sus intervalos sin
imagenes, pesos ni GPU. No evalua nada: solo lee salidas que ya existen.

- Los identificadores de paciente se cambian por numeros que conservan el orden, asi el bootstrap da lo mismo.
- De las falsas alarmas se guardan las de mayor puntuacion (10 por imagen); la FROC del documento llega a 4 por imagen.

    python scripts/documento/reunir_resultados.py            # escribe resultados/ y resultados/origen.csv
"""
from __future__ import annotations

import csv
import hashlib
import shutil
from pathlib import Path

import numpy as np

from pseudomass import rutas
from pseudomass.config import REPO_ROOT

DESTINO = REPO_ROOT / "resultados"
FP_POR_IMAGEN = 10
SERIES = ("hallada", "bf1_top", "iou_top", "hd95_top", "cascada", "cascada_top", "oraculo_3")
DETECTORES = ["exp042_vd_top3_s4", "exp042_vd_cut_s11", "exp042_vd_cut_s12", "exp042_vd_cut_s13"]
SUELTOS = [
    "exp005_lab_segmentacion/summary.csv",
    *(f"exp005_lab_segmentacion/{n}/summary.json" for n in ("r1_enc_convnext_t", "r2_convnext_t_s2", "r2_convnext_t_s3",
                                                            "b4_unetpp_r34", "b4_unetpp_r34_s2", "b4_unetpp_r34_s3")),
    "exp041_factores_digital/tabla.csv",
    "exp041_factores_digital/conjuntos_v10.json",
    "exp043_apuestas_dominio/tabla.json",
    "exp048_ultra_digital/tabla_ultra.json",
    "exp048_ultra_digital/conjuntos.json",
    "exp048_ultra_digital/p4_subconjuntos.json",
    "exp050_codificador/eval4_ev10/incertidumbre_ev4_in.json",
    "exp051_sam_control/sam_control.json",
    "exp052_techo_digital/techo.json",
    "exp054_pseudo_sam/saml/pseudo_sam.json",
    "exp054_pseudo_sam/eval4_ev10/evaluar_seg.json",
    "exp054_pseudo_sam/eval6b_ev10/evaluar_seg.json",
    "exp054_pseudo_sam/eval7_ev10/incertidumbre_elipse_ev4.json",
    "exp064_e4_saml/huella.json",
    "exp064_e4_saml/auditoria_fuga.json",
    "exp064_e4_saml/auditoria_duplicados_test.json",
    "exp064_e4_saml/dice_condicionado.json",
    "exp064_e4_saml/dice_condicionado_test.json",
    "exp068_n5_cv_regla_b/n5.json",
    "exp070_n7_sin_vindr_cascada/n7.json",
    "exp072_calibracion/calibracion.json",
    "exp067_n4_huella_ev10/huella.json",
    *(f"exp042_vd_{n[10:]}/faster_rcnn_r50_fpn/summary.json" for n in DETECTORES),
    *(f"exp054_pseudo_sam/saml_s{i}/summary.json" for i in (1, 2, 3, 4)),
    *(f"{e}/{r}/tabla.{x}" for e in ("exp057_prueba_unica_saml", "exp059_inbreast", "exp064_e4_saml", "exp064_e4_saml/inbreast")
      for r in ("val", "test") for x in ("json", "md")),
]


def sha(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for trozo in iter(lambda: f.read(1 << 20), b""):
            h.update(trozo)
    return h.hexdigest()


def reducir(z: dict[str, np.ndarray], con_froc: bool) -> dict[str, np.ndarray]:
    """Series por masa que usan las tablas, con los pacientes numerados y las falsas alarmas recortadas."""
    pacientes = np.unique(np.concatenate([np.unique(z[k]).astype(str) for k in ("grupos_imagen", "grupos_cascada", "grupos_oraculo")]))
    ancho = len(str(len(pacientes)))
    codigo = np.array([str(i).zfill(ancho) for i in range(len(pacientes))])
    r = {k: codigo[np.searchsorted(pacientes, z[k].astype(str))] for k in ("grupos_imagen", "grupos_cascada", "grupos_oraculo")}
    for k, v in z.items():
        if k.split("__")[0] in SERIES:
            r[k] = v
    if con_froc:
        tope = FP_POR_IMAGEN * len(z["grupos_imagen"])
        for c in ("center", "iou10", "iou50"):
            orden = np.sort(np.argsort(-z[f"froc_fp_{c}"], kind="stable")[:tope])
            r[f"froc_gt_best_{c}"] = z[f"froc_gt_best_{c}"]
            r[f"froc_fp_{c}"], r[f"froc_fp_img_{c}"] = z[f"froc_fp_{c}"][orden], z[f"froc_fp_img_{c}"][orden].astype(np.int32)
    return r


def main() -> None:
    exp, filas = rutas.experimentos(), []

    def anotar(origen: Path, destino: Path, nota: str) -> None:
        filas.append({"archivo": str(destino.relative_to(DESTINO)), "origen": str(origen.relative_to(exp)), "sha256_origen": sha(origen), "nota": nota})

    for s in SUELTOS:
        origen, destino = exp / s, DESTINO / "experiments" / s
        if not origen.exists():
            print(f"falta {s}")
            continue
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origen, destino)
        anotar(origen, destino, "copia")
    e4 = exp / "exp064_e4_saml"
    for carpeta, bases in ((e4, ("cbis", "tompei", "cesm")), (e4 / "inbreast", ("cesm",))):  # INbreast se guarda en el hueco `cesm`
        for rol in ("val", "test"):
            for det in ("campeon", "ev10"):
                for regla in ("cbis", "propio"):
                    corrida = carpeta / rol / f"{det}_{regla}"
                    destino = DESTINO / "experiments" / corrida.relative_to(exp)
                    destino.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(corrida / "evaluar_seg.json", destino / "evaluar_seg.json")
                    anotar(corrida / "evaluar_seg.json", destino / "evaluar_seg.json", "copia")
                    for b in bases:
                        nombre = f"dice_por_masa_{b}_{rol}{'' if b == 'cbis' else '_ext'}.npz"
                        with np.load(corrida / nombre) as z:
                            np.savez_compressed(destino / nombre, **reducir(dict(z), regla == "propio"))
                        anotar(corrida / nombre, destino / nombre, "reducida: sin identificadores de paciente ni falsas alarmas de puntuacion baja")
    for f in ("congelado_e4.json", "congelado_e4_inbreast.json"):
        origen = rutas.estado() / f
        if origen.exists():
            (DESTINO / "estado").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origen, DESTINO / "estado" / f)
    with open(DESTINO / "origen.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    total = sum(p.stat().st_size for p in DESTINO.rglob("*") if p.is_file())
    print(f"{len(filas)} archivos, {total / 1e6:.1f} MB en {DESTINO}")


if __name__ == "__main__":
    main()
