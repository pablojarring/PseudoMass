"""Metricas del laboratorio de segmentacion: contorno y fidelidad de los mapas."""

import numpy as np
import pytest

from pseudomass.segmentacion.seg_lab import _signed_distance, contour_metrics


def _disc(size, radius, centre=None):
    rows, cols = np.ogrid[:size, :size]
    cy, cx = centre or (size // 2, size // 2)
    return (rows - cy) ** 2 + (cols - cx) ** 2 <= radius**2


def test_contorno_identico_tiene_hd95_cero_y_f1_de_borde_uno():
    m = _disc(128, 30)
    out = contour_metrics(m, m)
    assert out["dice"] == 1.0 and out["hd95"] == 0.0 and out["bf1"] == 1.0


def test_un_desplazamiento_de_dos_pixeles_cabe_en_la_tolerancia_y_uno_de_diez_no():
    m = _disc(128, 30)
    assert contour_metrics(np.roll(m, 2, axis=1), m)["bf1"] > 0.9
    far = contour_metrics(np.roll(m, 10, axis=1), m)
    assert far["bf1"] < 0.5 and far["hd95"] >= 9


def test_un_borde_espiculado_baja_el_f1_de_borde_mas_que_el_dice():
    m = _disc(256, 60)
    rows, cols = np.ogrid[:256, :256]
    angle = np.arctan2(rows - 128, cols - 128)
    radius = np.hypot(rows - 128, cols - 128)
    spiky = radius <= 60 + 8 * np.sign(np.sin(16 * angle))
    out = contour_metrics(m, spiky)
    assert out["dice"] > 0.85 and out["bf1"] < out["dice"]


def test_prediccion_vacia_se_penaliza_con_la_diagonal():
    out = contour_metrics(np.zeros((64, 64), bool), _disc(64, 10))
    assert out["dice"] == 0.0 and out["bf1"] == 0.0 and out["hd95"] == pytest.approx(np.hypot(64, 64))


def test_distancia_con_signo_es_negativa_dentro_y_positiva_fuera():
    m = _disc(64, 10)
    sdm = _signed_distance(m)
    assert sdm[32, 32] < 0 and sdm[0, 0] > 0
