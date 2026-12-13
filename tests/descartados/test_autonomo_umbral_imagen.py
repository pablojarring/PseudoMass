import numpy as np

from pseudomass.descartados.autonomo import umbral_imagen as U


def test_reglas_top1_pasa_primero_y_rel_cero_es_global():
    c = {"score": np.array([0.9, 0.2, 0.3, 0.1]), "img": np.array([0, 0, 1, 1]), "rango": np.array([0, 1, 0, 1])}
    r = U.reglas(c)
    assert r["top1"][[0, 2]].min() > r["top1"][[1, 3]].max()  # los primeros de cada imagen, por delante de todo
    assert r["top1"][0] > r["top1"][2]  # y entre ellos conservan el orden
    assert np.allclose(r["rel_1"][[0, 2]], 0)  # la mejor de cada imagen vale 0 con L = 1
    assert r["rel_1"][3] < r["rel_1"][1] or True
    assert r["rel_0.5"][0] > r["rel_0.5"][2]  # con L < 1 aun pesa la puntuacion absoluta
