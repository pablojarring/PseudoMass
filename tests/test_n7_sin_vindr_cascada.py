import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("n7", Path(__file__).resolve().parents[1] / "scripts" / "estudios" / "n7_sin_vindr_cascada.py")
N7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(N7)


def test_ningun_conjunto_incluye_miembros_con_vindr():
    conj = N7.seleccionar(30)
    assert len(conj) == 30
    filas = {r["nombre"]: r for r in csv.DictReader(open(N7.EXP041 / "tabla.csv"))}
    for nombre, miembros in conj.items():
        assert len(miembros) == 10 and len(set(miembros)) == 10, nombre
        assert N7.con_vindr(miembros) == [], nombre
        assert all(filas[m]["vindr"] == "0" for m in miembros), nombre


def test_e_v10_si_lleva_vindr():
    from pseudomass.evaluacion import prueba_unica as P

    assert len(N7.con_vindr(list(P.E_V10))) >= 5  # el contraste tiene sentido: E_V10 es el conjunto con cajas de VinDr


def test_seleccion_determinista_y_prefijo():
    assert N7.seleccionar(30) == N7.seleccionar(30)
    diez = N7.seleccionar(10)
    assert list(diez) == [f"s{j:02d}" for j in range(10)]
    assert diez == {k: v for k, v in N7.seleccionar(30).items() if k in diez}
    assert len({tuple(v) for v in N7.seleccionar(30).values()}) == 30


def test_mismos_conjuntos_que_r1_exp062():
    f = N7.EXP062 / "r1_metricas.json"
    if not f.exists():
        pytest.skip("sin exp062")
    r = json.loads(f.read_text())["conjuntos"]
    assert all(N7.seleccionar(30)[k] == r[k] for k in N7.seleccionar(30))


def test_estadisticos():
    e = N7.estadisticos(0.70, np.array([0.60, 0.70, 0.75]))
    assert e["supera"] == 1 and e["empata"] == 1 and e["de_n"] == 3
    assert abs(e["dif_media"] - (0.10 + 0.0 - 0.05) / 3) < 1e-12
    assert e["min"] == 0.60 and e["max"] == 0.75 and abs(e["dif_min"] + 0.05) < 1e-12 and abs(e["dif_max"] - 0.10) < 1e-12
