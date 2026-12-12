import numpy as np
import pytest

from pseudomass.estudios import techo_digital as T


def test_pliegues_por_paciente_fijos_y_equilibrados():
    pac = [f"p{i % 23}" for i in range(100)]
    a, b = T.asignar_pliegues(pac), T.asignar_pliegues(list(reversed(pac)))
    assert a == b and len(a) == 23 and set(a.values()) == set(range(T.PLIEGUES))
    cuenta = np.bincount(list(a.values()))
    assert cuenta.max() - cuenta.min() <= 1


def test_fuera_de_pliegue_usa_solo_el_modelo_que_no_vio_al_paciente():
    pliegues = {"a": 0, "b": 1}
    grupos = np.array(["a", "b", "a"])
    pm = {"dig_f0_s1": np.array([0.2, 9.0, 0.4]), "dig_f0_s2": np.array([0.4, 9.0, 0.6]), "dig_f1_s1": np.array([9.0, 0.8, 9.0]),
          "ref_s1": np.array([0.0, 0.0, 0.0]), "campeon": np.array([1.0, 1.0, 1.0])}
    assert np.allclose(T.fuera_de_pliegue(pm, grupos, pliegues), [0.3, 0.8, 0.5])
    with pytest.raises(ValueError):
        T.fuera_de_pliegue({"dig_f0_s1": pm["dig_f0_s1"]}, grupos, pliegues)


def test_cortar_parches_centra_la_masa_en_el_tercio_central():
    im = np.zeros((600, 500), np.float32)
    un = np.zeros((600, 500), np.uint8)
    un[200:260, 100:190] = 1  # caja x0=100, y0=200, x1=190, y1=260
    im[200:260, 100:190] = 1.0
    (p, t), = T.cortar_parches(im, un, [(100, 200, 190, 260)], lado=768, contexto=3.0)
    assert p.shape == (768, 768) and p.dtype == np.uint16 and t.dtype == bool
    ys, xs = np.nonzero(t)
    assert abs(xs.min() - 256) <= 4 and abs(xs.max() - 512) <= 4  # el lado mayor (90 px) ocupa 768 / 3
    assert abs((ys.min() + ys.max()) / 2 - 384) <= 4
    assert p[384, 384] == 65535 and p[10, 10] == 0


def test_anadir_extra(tmp_path):
    from pseudomass.segmentacion import entrenar_seg as E

    im, un = np.zeros((3, 8, 8), np.uint16), np.zeros((3, 8, 8), np.uint8)
    np.savez(tmp_path / "x.npz", images=np.ones((2, 8, 8), np.uint16), unions=np.ones((2, 8, 8), bool))
    a, b = E.anadir_extra(im, un, tmp_path / "x.npz")
    assert a.shape == (5, 8, 8) and b.dtype == np.uint8 and b[3:].all() and not b[:3].any()
    np.savez(tmp_path / "y.npz", images=np.ones((2, 4, 4), np.uint16), unions=np.ones((2, 4, 4), bool))
    with pytest.raises(ValueError):
        E.anadir_extra(im, un, tmp_path / "y.npz")
