import importlib.util
from pathlib import Path

import numpy as np
import pytest

_RAIZ = Path(__file__).resolve().parents[1] / "scripts"


def _cargar(nombre):
    spec = importlib.util.spec_from_file_location(nombre, _RAIZ / f"{nombre}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


N1 = _cargar("n1_potencia_ni")
R1 = _cargar("r1_contrastes")


def _indice(tmp_path):
    f = tmp_path / "index.csv"
    f.write_text("image_id,study_id,role,n_masses,masses\n"
                 "a1,P1,val,1,SECRETO\na2,P1,val,1,SECRETO\na3,P2,val,0,SECRETO\n"
                 "b1,P7,test,2,SECRETO\nb2,P8,test,1,SECRETO\nb3,P9,test,0,SECRETO\n")
    return f


def test_contar_prueba_solo_cuenta(tmp_path):
    c = N1.contar_prueba(_indice(tmp_path))
    assert c["test"] == {"n_imagenes": 3, "n_masas": 3, "n_pacientes": 3, "n_pacientes_con_masa": 2}
    assert c["val"]["n_masas"] == 2 and c["val"]["n_pacientes_con_masa"] == 1
    assert all(isinstance(v, int) for rol in c.values() for v in rol.values())


def test_pacientes_de_prueba_se_rechazan(tmp_path):
    f = _indice(tmp_path)
    N1.exigir_pacientes_val(["P1", "P2"], f)  # val: pasa
    with pytest.raises(N1.ErrorPrueba):
        N1.exigir_pacientes_val(["P1", "P7"], f)
    with pytest.raises(N1.ErrorPrueba):
        N1.exigir_pacientes_val(["P1", "P404"], f)  # sin fila en el indice


def test_simulacion_no_lee_archivos(monkeypatch):
    """`simular_ic` y los desenlaces trabajan solo con arrays: cualquier lectura de archivos falla la prueba."""
    import builtins

    def prohibido(*a, **k):
        raise AssertionError("la simulacion no debe abrir archivos")

    monkeypatch.setattr(builtins, "open", prohibido)
    monkeypatch.setattr(np, "load", prohibido)
    rng = np.random.default_rng(0)
    n = rng.integers(1, 3, 30).astype(float)
    suma = rng.normal(0, 0.1, 30) * n
    sim = N1.simular_ic(suma, n, 40, 5, 200, rng)
    assert sim["lo"]["masa"].shape == (5,)


def test_ic_boot_coincide_con_r1_contrastes():
    rng = np.random.default_rng(3)
    g = np.repeat(np.arange(25), rng.integers(1, 4, 25)).astype(str)
    dif = rng.normal(0.0, 0.2, len(g))
    pac, suma, n = R1.por_paciente(dif, g)
    ref = R1.contraste(dif, g, n_boot=500, semilla=0)
    mio = N1.ic_boot(suma, n, np.random.default_rng(0), 500)
    assert np.allclose(mio["masa"], ref["ic95_masa"]) and np.allclose(mio["paciente"], ref["ic95_pac"])


def test_confirmacion_tiende_a_uno_con_diferencia_cero_y_n_grande():
    rng = np.random.default_rng(1)
    k = 120
    n = rng.integers(1, 3, k).astype(float)
    suma = rng.normal(0.0, 0.15, k) * n
    pob = N1.media_poblacional(suma, n)
    sim = N1.simular_ic(suma, n, 4000, 60, 400, rng)  # prueba simulada con muchisimos mas pacientes
    for a in N1.ANALISIS:
        o = N1.desenlaces(sim["lo"][a], sim["hi"][a], 0.0 - pob[a], 0.02)
        assert o["confirmada"] > 0.99 and o["refutada"] == 0.0
    # con diferencia real = -delta la confirmacion no es posible (mediana del IC = -delta) y las probabilidades suman 1
    o = N1.desenlaces(sim["lo"]["masa"], sim["hi"]["masa"], -0.02 - pob["masa"], 0.02)
    assert o["confirmada"] < 0.1 and abs(sum(o.values()) - 1.0) < 1e-12


def test_potencia_decrece_con_la_diferencia_real():
    rng = np.random.default_rng(2)
    n = np.ones(80)
    suma = rng.normal(0.0, 0.2, 80)
    pob = N1.media_poblacional(suma, n)
    sim = N1.simular_ic(suma, n, 100, 80, 300, rng)
    p = [N1.desenlaces(sim["lo"]["paciente"], sim["hi"]["paciente"], d - pob["paciente"], 0.03)["confirmada"] for d in (0.0, -0.01, -0.02, -0.03)]
    assert all(x >= y for x, y in zip(p, p[1:])) and p[0] > p[-1]
