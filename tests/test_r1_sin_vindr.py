import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("r1_sin_vindr", Path(__file__).resolve().parents[1] / "scripts" / "estudios" / "r1_sin_vindr.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def test_conjuntos_al_azar_distintos_tamano_y_reproducibles():
    m = [f"d{i}" for i in range(13)]
    a, b = R.conjuntos_al_azar(m, 30, 10), R.conjuntos_al_azar(m, 30, 10)
    assert a == b and len(a) == 30
    assert all(len(v) == 10 and len(set(v)) == 10 for v in a.values())
    assert len({tuple(v) for v in a.values()}) == 30


def test_conjuntos_al_azar_tamano_maximo_y_pocos():
    m = [f"d{i}" for i in range(6)]
    assert len(R.conjuntos_al_azar(m, 30, 10)) == 1  # solo hay un conjunto de 6
    assert len(R.conjuntos_al_azar(m, 30, 5)) == 6


def test_sin_vindr_son_effb5_mammoclip_sin_vindr():
    import csv

    sv = R.sin_vindr()
    filas = {r["nombre"]: r for r in csv.DictReader(open(R.EXP041 / "tabla.csv"))}
    assert len(sv) == 13 and all(filas[n]["arch"] == "effb5_mc" and filas[n]["vindr"] == "0" for n in sv)


def test_dif_bootstrap_identicos_da_cero():
    gts = [np.array([[0, 0, 10, 10]]), np.zeros((0, 4)), np.array([[0, 0, 10, 10]])]
    ent = {"gt_best_center": np.array([0.9, 0.5]), "fp_center": np.array([0.7, 0.2]), "fp_img_center": np.array([0, 1]),
           "gt_best_iou10": np.array([0.9, 0.5]), "fp_iou10": np.array([0.7, 0.2]), "fp_img_iou10": np.array([0, 1])}
    r = R.dif_bootstrap(ent, ent, gts, np.array(["a", "b", "c"]), n=50)
    assert all(v["dif"] == 0 and v["ic95"] == [0.0, 0.0] for v in r.values())
