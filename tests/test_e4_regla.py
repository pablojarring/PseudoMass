import csv
import importlib.util
from pathlib import Path

import pytest

_p = Path(__file__).resolve().parents[1] / "scripts" / "sistema" / "e4_regla.py"
_s = importlib.util.spec_from_file_location("e4_regla", _p)
R = importlib.util.module_from_spec(_s)
_s.loader.exec_module(R)


def _tabla(tmp_path, filas):
    f = tmp_path / "t.csv"
    cols = ["nombre", "vindr", *R.COLUMNAS, "cbis_test"]
    with open(f, "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(cols)
        for n, v, s, extra in filas:
            w.writerow([n, v, s, s, s, s, extra])
    return f


def test_filtra_expuestos_y_sin_vindr_y_ordena(tmp_path):
    f = _tabla(tmp_path, [("a", 1, 0.5, 0), ("b", 1, 0.9, 0), ("exp022_top3_s2", 1, 0.99, 0),
                          ("exp017_g2_05_abc", 1, 0.98, 0), ("sin", 0, 0.97, 0), ("c", 1, 0.7, 0)])
    r = R.elegir_e4(f, R.EXPUESTOS, k=2)
    assert [n for n, _ in r] == ["b", "c"] and abs(r[0][1] - 0.9) < 1e-12
    assert [n for n, _ in R.elegir_e4(f, R.EXPUESTOS, k=10)] == ["b", "c", "a"]


def test_desempate_por_nombre_y_k(tmp_path):
    f = _tabla(tmp_path, [("z", 1, 0.8, 0), ("m", 1, 0.8, 0), ("b", 1, 0.8, 0), ("x", 1, 0.1, 0)])
    assert [n for n, _ in R.elegir_e4(f, (), k=3)] == ["b", "m", "z"]
    assert len(R.elegir_e4(f, (), k=1)) == 1


def test_ignora_columnas_de_test(tmp_path):
    f = _tabla(tmp_path, [("a", 1, 0.5, 0.99), ("b", 1, 0.6, 0.0)])
    assert [n for n, _ in R.elegir_e4(f, (), k=2)] == ["b", "a"]


def test_reproduce_e4_con_la_tabla_real():
    if not R.TABLA.exists():
        pytest.skip("no existe la tabla de exp041")
    r = R.elegir_e4(R.TABLA)
    assert [n for n, _ in r] == ["exp042_vd_cut_s11", "exp042_vd_cut_s13", "exp042_vd_cut_s12", "exp042_vd_top3_s4"]
    assert [n for n, _ in r] == R.lista_sh()
    assert R.main([]) == 0
