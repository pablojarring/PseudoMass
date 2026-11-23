"""Pruebas rapidas (sin datos) de TOMPEI-CMMD: rasterizacion, particion por paciente y lateralidad."""
import numpy as np

from massfeat.autonomo.externas import tompei_cmmd as T


def test_rasterizar_cuadrado_y_caja_exclusiva():
    cuadrado = np.array([[10, 20], [29, 20], [29, 39], [10, 39]], float)  # x 10..29, y 20..39
    m = T.rasterizar([cuadrado], (100, 80))
    assert m.shape == (100, 80) and m.dtype == bool
    assert m.sum() == 20 * 20  # fillPoly incluye los bordes
    assert T.cajas_de_mascara(m) == [[10.0, 20.0, 30.0, 40.0]]  # [x0, y0, x1, y1] con x1, y1 exclusivos


def test_cajas_una_por_componente_y_solapes_se_unen():
    a = np.array([[5, 5], [20, 5], [20, 20], [5, 20]], float)
    b = np.array([[15, 15], [30, 15], [30, 30], [15, 30]], float)  # solapa con a: una sola masa
    c = np.array([[60, 60], [70, 60], [70, 70], [60, 70]], float)
    assert len(T.cajas_de_mascara(T.rasterizar([a, b, c], (100, 100)))) == 2
    assert T.cajas_de_mascara(T.rasterizar([], (50, 50))) == []
    caja = T.cajas_de_mascara(T.rasterizar([a, b], (100, 100)))[0]
    assert caja == [5.0, 5.0, 31.0, 31.0]


def _pacientes(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return {f"D1-{i:04d}": bool(rng.random() < 0.7) for i in range(n)}


def test_particion_sin_solapes_estratificada_y_reproducible():
    pac = _pacientes()
    rol = T.particionar(pac, pares_duplicados=())
    assert set(rol) == set(pac) and set(rol.values()) == {"val_ext", "test_ext"}
    assert rol == T.particionar(pac, pares_duplicados=())  # semilla fija
    assert rol != T.particionar(pac, pares_duplicados=(), semilla=1)
    for con_masa in (True, False):
        ps = [p for p, m in pac.items() if m == con_masa]
        frac = sum(rol[p] == "val_ext" for p in ps) / len(ps)
        assert abs(frac - T.FRACCION_VAL) < 0.01


def test_duplicados_juntos_para_cualquier_semilla():
    pac = _pacientes(200)
    pares = (("D1-0003", "D1-0150"), ("D1-0150", "D1-0090"), ("D1-0010", "D1-0011"))
    for semilla in range(30):
        rol = T.particionar(pac, pares, semilla=semilla)
        T.comprobar_particion(rol, pares)
        assert rol["D1-0003"] == rol["D1-0150"] == rol["D1-0090"]  # cadena de duplicados = un grupo
        assert rol["D1-0010"] == rol["D1-0011"]


def test_comprobar_particion_detecta_duplicado_partido():
    import pytest

    with pytest.raises(RuntimeError):
        T.comprobar_particion({"a": "val_ext", "b": "test_ext"}, (("a", "b"),))


def test_lateralidad_cruzada_se_corrige_por_tejido():
    cruzadas = [{"lado": "L", "tejido": "R"}, {"lado": "R", "tejido": "L"}]
    T.asignar_lateralidad(cruzadas)
    assert [c["lado_ef"] for c in cruzadas] == ["R", "L"] and all(c["corregida"] for c in cruzadas)
    normales = [{"lado": "L", "tejido": "L"}, {"lado": "R", "tejido": "R"}]
    T.asignar_lateralidad(normales)
    assert [c["lado_ef"] for c in normales] == ["L", "R"] and not any(c["corregida"] for c in normales)
    una_mala = [{"lado": "L", "tejido": "L"}, {"lado": "R", "tejido": "L"}]
    T.asignar_lateralidad(una_mala)
    assert una_mala[1]["lado_ef"] == "" and una_mala[0]["lado_ef"] == "L"  # incoherente: no se usa


def test_lado_del_tejido():
    img = np.zeros((800, 600), np.float32)
    img[:, :200] = 100.0
    assert T.lado_del_tejido(img) == "L"
    assert T.lado_del_tejido(img[:, ::-1]) == "R"
