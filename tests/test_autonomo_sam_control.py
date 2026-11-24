import numpy as np

from pseudomass.segmentacion import sam_control as S


def test_a_gris8_usa_el_rango_de_la_ventana():
    x = np.array([[1000, 2000], [3000, 5000]], np.uint16)
    g = S.a_gris8(x)
    assert g.dtype == np.uint8 and g.min() == 0 and g.max() == 255
    assert S.a_gris8(np.full((2, 2), 7, np.uint16)).max() == 0  # ventana plana: sin division por cero


def test_elipse_inscrita():
    e = S.elipse((10, 20, 50, 100), (64, 128))
    ys, xs = np.nonzero(e)
    assert ys.min() >= 10 and ys.max() < 50 and xs.min() >= 20 and xs.max() < 100
    assert abs(e.sum() / (40 * 80) - np.pi / 4) < 0.02  # area de la elipse / area de la caja
    assert e[30, 60] and not e[11, 21]


def test_agregar_mejor_y_top():
    # imagen 0 con 2 masas, imagen 1 con 1; la masa (0, 0) tiene dos detecciones, la (1, 0) ninguna
    r = S.agregar([(0, 0), (0, 0), (0, 1)], [0.9, 0.5, 0.7], [0.6, 0.8, 0.4], [2, 1])
    assert np.allclose(r["mejor"], [0.8, 0.4, 0.0])
    assert np.allclose(r["top"], [0.6, 0.4, 0.0])
    assert r["img"].tolist() == [0, 0, 1]
