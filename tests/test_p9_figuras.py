"""P9: la regla de seleccion de imagenes de las figuras es determinista, solo toma masas de imagenes con una masa y nunca filas de prueba."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_RUTA = Path(__file__).resolve().parents[1] / "scripts" / "documento" / "p9_figuras.py"
_spec = importlib.util.spec_from_file_location("p9_figuras", _RUTA)
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)


def _datos(n=40, semilla=3):
    rng = np.random.default_rng(semilla)
    n_masas = rng.choice([0, 1, 1, 1, 2], n)
    hallada = rng.random(int(n_masas.sum())) < 0.6
    return ["val"] * n, n_masas, hallada


def test_eleccion_determinista_y_solo_imagenes_con_una_masa():
    roles, n_masas, hallada = _datos()
    a, b = P.elegir(roles, n_masas, hallada), P.elegir(roles, n_masas, hallada)
    assert a == b
    assert set(a) == {"hallada", "no_hallada"}
    for tipo, (i, j, k) in a.items():
        assert n_masas[i] == 1 and j == 0              # imagen con una sola masa
        assert bool(hallada[k]) == (tipo == "hallada")  # k indexa la masa en el orden del indice
        assert k == int(np.sum(n_masas[:i]))            # y corresponde a esa imagen


def test_eleccion_cambia_con_la_semilla_pero_no_entre_llamadas():
    roles, n_masas, hallada = _datos(200)
    assert P.elegir(roles, n_masas, hallada, semilla=0) == P.elegir(roles, n_masas, hallada, semilla=0)
    assert any(P.elegir(roles, n_masas, hallada, semilla=s) != P.elegir(roles, n_masas, hallada, semilla=0) for s in range(1, 6))


@pytest.mark.parametrize("prohibido", ["test", "test_ext"])
def test_nunca_toma_filas_de_prueba(prohibido):
    roles, n_masas, hallada = _datos()
    roles[5] = prohibido
    with pytest.raises(ValueError, match="validacion"):
        P.elegir(roles, n_masas, hallada)


def test_sin_elegibles_o_desalineado_falla():
    with pytest.raises(ValueError):
        P.elegir(["val"] * 3, [1, 1, 2], np.array([True, True, True, True]))  # ninguna no hallada
    with pytest.raises(ValueError):
        P.elegir(["val"] * 2, [1, 1], np.array([True]))                        # `hallada` no cuadra


def test_hirescam_formula_producto_elemento_a_elemento():
    torch = pytest.importorskip("torch")
    act = torch.zeros(1, 2, 2, 2)
    act[0, 0] = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    act[0, 1] = torch.tensor([[0.0, 3.0], [1.0, 0.0]])
    grad = torch.zeros_like(act)
    grad[0, 0], grad[0, 1] = 1.0, -1.0
    cam = P.cam_de_gradiente(act, grad)
    esperado = torch.tensor([[1.0, 0.0], [0.0, 2.0]]) / 2.0   # ReLU(1*a0 - 1*a1) normalizado por su maximo
    assert torch.allclose(cam, esperado)
    assert float(P.cam_de_gradiente(act, torch.zeros_like(act)).max()) == 0.0  # sin gradiente no hay mapa ni division por cero


def test_hirescam_es_cero_donde_el_gradiente_es_cero():
    """Con el gradiente solo dentro de la caja (RoIAlign), el mapa es 0 fuera de ella; el Grad-CAM clasico (media espacial) pintaria calor ahi."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    act = torch.rand(1, 4, 6, 6) + 0.1
    grad = torch.zeros_like(act)
    grad[:, :, 1:4, 2:5] = torch.randn(1, 4, 3, 3).abs() + 0.1   # propuesta: filas 1-3, columnas 2-4
    cam = P.cam_de_gradiente(act, grad)
    fuera = torch.ones(6, 6, dtype=torch.bool)
    fuera[1:4, 2:5] = False
    assert float(cam[fuera].abs().max()) == 0.0
    assert float(cam.max()) == pytest.approx(1.0)
    clasico = torch.relu((grad.mean(dim=(2, 3), keepdim=True) * act).sum(1))[0]
    assert float(clasico[fuera].max()) > 0.0                   # el clasico si dejaria calor fuera de la caja
