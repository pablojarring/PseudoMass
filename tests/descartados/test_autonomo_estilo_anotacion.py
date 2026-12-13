import numpy as np

from pseudomass.descartados.autonomo import estilo_anotacion as A


def test_mover_borde_y_dice():
    m = np.zeros((64, 64), bool)
    m[20:40, 20:40] = True
    assert A.mover_borde(m, 0).sum() == 400
    assert A.mover_borde(m, 2).sum() > 400 > A.mover_borde(m, -2).sum() == 16 * 16
    assert A.dice(m, m) == 1.0 and A.dice(m, ~m) == 0.0


def test_elegir_cv_no_mira_el_pliegue_reservado():
    rng = np.random.default_rng(0)
    tabla = np.column_stack([np.full(100, 0.5), np.full(100, 0.6), rng.uniform(0, 0.4, 100)])
    out, elegidos = A.elegir_cv(tabla, np.arange(100) // 2)
    assert elegidos == [1] * 5 and np.allclose(out, 0.6)
    # ruido puro: la ganancia en muestra es positiva; la de CV, no sistematicamente
    ruido = rng.normal(0.5, 0.1, (200, 15))
    cv, _ = A.elegir_cv(ruido, np.arange(200))
    assert ruido.mean(0).max() > 0.5 and abs(cv.mean() - 0.5) < 0.02
