import numpy as np

from pseudomass.segmentacion import recorte_caja as R


def test_caja_y_recorte():
    t = np.zeros((20, 20), bool)
    t[5:10, 4:12] = True
    assert R.caja_de(t) == (5, 4, 10, 12)
    assert R.caja_de(np.zeros((4, 4), bool)) is None
    p = np.ones((20, 20), bool)
    assert R.recortar(p, R.caja_de(t), 0.0).sum() == 5 * 8
    r = R.recortar(p, R.caja_de(t), 0.2)  # 1 fila y 1,6 -> 2 columnas por lado
    assert r[4:11, 2:14].all() and r.sum() == 7 * 12
    assert R.recortar(p, None, 0.1) is p
    assert R.recortar(p, (0, 0, 20, 20), 0.5).all()  # la dilatacion se corta en el borde de la ventana


def test_caja_en_ventana_centrada():
    # caja de 100 x 50 px: ventana de 300 px -> 768; la caja ocupa 256 x 128 px centrada en el recorte de 512
    y0, x0, y1, x1 = R.caja_en_ventana([10, 20, 110, 70])
    assert (round(x0), round(x1), round(y0), round(y1)) == (128, 384, 192, 320)
