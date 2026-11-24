import numpy as np

from pseudomass.evaluacion import verificador as V


def _preds():
    # imagen 0: masa en (10..30); el candidato correcto es el SEGUNDO por puntuacion. imagen 1: sin masa.
    p = [{"boxes": np.array([[100, 100, 120, 120], [12, 12, 28, 28], [50, 50, 60, 60]], np.float32), "scores": np.array([0.9, 0.5, 0.1], np.float32)},
         {"boxes": np.array([[5, 5, 9, 9]], np.float32), "scores": np.array([0.3], np.float32)}]
    g = [np.array([[10, 10, 30, 30]], np.float32), np.zeros((0, 4), np.float32)]
    return p, g


def test_candidatos_etiqueta_y_orden():
    p, g = _preds()
    c = V.candidatos(p, g, k=2)
    assert c["img"].tolist() == [0, 0, 1] and c["rango"].tolist() == [0, 1, 0]
    assert c["y"].tolist() == [0, 1, 0] and c["masa"].tolist() == [-1, 0, -1]


def test_sens_a_fp_y_reordenar():
    p, g = _preds()
    c = V.candidatos(p, g, k=3)
    n = [len(x) for x in g]
    antes = V.sens_a_fp(V.por_imagen(c, c["score"], n), fps=(0.0, 1.0))
    # a 0 FP/img el umbral es la mayor falsa alarma (0.9): la masa (0.5) se pierde; a 1 FP/img (tercera FA, 0.1) se halla
    assert antes.tolist() == [0.0, 1.0]
    nueva = np.where(c["y"] == 1, 0.99, c["score"] * 0.1)
    assert V.sens_a_fp(V.por_imagen(c, nueva, n), fps=(0.0,)).tolist() == [1.0]
    comp = V.comparar_froc(V.por_imagen(c, nueva, n), V.por_imagen(c, c["score"], n), np.array(["a", "b"]), reps=50, fps=(0.0,))
    assert comp["0"]["dif"] == 1.0


def test_rasgos_de_prob():
    prob = np.zeros((90, 90), np.float32)
    assert V.rasgos_de_prob(prob, 3.0)["seg_conf"] == 0.0
    prob[30:60, 30:60] = 0.9  # mascara exactamente sobre la caja (lado = 90 / 3)
    r = V.rasgos_de_prob(prob, 3.0)
    assert r["seg_centro"] == 1.0 and abs(r["seg_iou_caja"] - 1.0) < 1e-6 and abs(r["seg_area"] - 1.0) < 1e-6
    assert abs(r["seg_conf"] - 0.9) < 1e-4 and r["seg_fuera"] < 1e-6


def test_puntuar_cv_no_usa_el_paciente_propio():
    rng = np.random.default_rng(0)
    n = 400
    grupos = np.repeat(np.arange(40), 10).astype(str)
    y = rng.integers(0, 2, n)
    x = np.stack([y + rng.normal(0, 1, n), rng.normal(0, 1, n)], 1)
    s = V.puntuar_cv(x, y, grupos, k=5, reps=2)
    assert s.shape == (n,) and s[y == 1].mean() > s[y == 0].mean()
    # rasgo que identifica al paciente y coincide con la etiqueta solo dentro de cada paciente: no debe ayudar fuera de pliegue
    y2 = np.tile([0, 1], n // 2)
    x2 = rng.normal(0, 1, (n, 1))
    assert abs(V.puntuar_cv(x2, y2, grupos, k=5, reps=1)[y2 == 1].mean() - 0.5) < 0.1
