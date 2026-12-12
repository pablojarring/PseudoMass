import numpy as np
import pytest

from pseudomass.estudios import apuestas_dominio as D


def _img(seed=0, h=96, w=64):
    rng = np.random.default_rng(seed)
    x = rng.random((h, w)).astype(np.float32)
    x[:, w // 2:] = 0  # fondo a la derecha: mama a la izquierda
    return x


def test_curva_s_identidad_y_extremos():
    x = np.linspace(0, 1, 101, dtype=np.float32)
    assert np.allclose(D.curva_s(x, 1.0, 0.5), x, atol=1e-5)
    y = D.curva_s(x, 2.0, 0.3)
    assert y[0] == 0 and y[-1] == pytest.approx(1.0) and np.all(np.diff(y) >= 0)
    assert D.curva_s(np.array([0.3], np.float32), 2.0, 0.3)[0] == pytest.approx(0.5, abs=1e-5)


def test_igualar_lleva_cuantiles_a_la_referencia_y_respeta_el_fondo():
    x = _img()
    ref = np.linspace(0.2, 0.4, 512, dtype=np.float32)
    y = D.igualar(x, ref)
    assert np.all(y[x == 0] == 0)
    assert y[x > 0].min() >= 0.2 - 1e-4 and y[x > 0].max() <= 0.4 + 1e-4
    assert np.corrcoef(x[x > 0], y[x > 0])[0, 1] > 0.99  # monotona


def test_fda_con_la_misma_imagen_no_cambia_y_con_otra_cambia_solo_lo_grueso():
    x = _img(0)
    assert np.allclose(D.fda(x, x, 0.05), x, atol=1e-4)
    y = D.fda(x, _img(1)[:, ::-1] * 0.3, 0.02)  # fuente con la mama al otro lado: se voltea
    assert y.shape == x.shape and not np.allclose(y, x, atol=1e-3)
    alta = lambda a: a - D.desenfocar(a, 8.0)  # noqa: E731
    assert np.abs(alta(y) - alta(x))[8:-8, 8:24].mean() < 0.5 * np.abs(y - x)[8:-8, 8:24].mean()


def test_adabn_reestima_estadisticas_y_mezcla():
    torch = pytest.importorskip("torch")
    from torch import nn

    torch.manual_seed(0)
    m = nn.Sequential(nn.Conv2d(1, 4, 1, bias=False), nn.BatchNorm2d(4))
    nn.init.constant_(m[0].weight, 1.0)
    lotes = [torch.randn(8, 1, 16, 16) * 3 + 5 for _ in range(4)]
    assert D.adabn(m, lotes) == 1
    assert not m[1].training and m[1].momentum == pytest.approx(0.1)
    assert torch.allclose(m[1].running_mean, torch.full((4,), 5.0), atol=0.3)
    assert torch.allclose(m[1].running_var, torch.full((4,), 9.0), atol=1.0)
    m[1].reset_running_stats()
    D.adabn(m, lotes, mezcla=0.5)
    assert torch.allclose(m[1].running_mean, torch.full((4,), 2.5), atol=0.2)
