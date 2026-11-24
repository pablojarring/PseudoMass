"""Metricas del detector y de la validacion cruzada: piezas sin datos ni GPU."""

import numpy as np
import pytest

from pseudomass.deteccion.detector import (
    average_precision,
    box_iou,
    froc_table,
    hit_matrix,
    sensitivity_at,
)
from pseudomass.evaluacion.families import cv_splits
from pseudomass.utils.gpu import pick_gpu


def _pred(boxes, scores):
    return {"boxes": np.array(boxes, np.float32).reshape(-1, 4), "scores": np.array(scores, np.float32)}


def _gt(*boxes):
    return np.array(boxes, np.float32).reshape(-1, 4)


def test_iou_de_cajas_identicas_y_disjuntas():
    a = _gt([0, 0, 10, 10])
    assert box_iou(a, a)[0, 0] == pytest.approx(1.0)
    assert box_iou(a, _gt([20, 20, 30, 30]))[0, 0] == 0.0


def test_el_criterio_de_centro_acepta_cajas_con_poco_iou():
    gt = _gt([0, 0, 100, 100])
    pred = _gt([40, 40, 60, 60])  # IoU 0,04 pero el centro cae dentro
    assert hit_matrix(pred, gt, "center")[0, 0]
    assert not hit_matrix(pred, gt, "iou50")[0, 0]


def test_froc_perfecto_alcanza_sensibilidad_uno_sin_falsos_positivos():
    gts = [_gt([0, 0, 10, 10]), _gt()]
    preds = [_pred([[0, 0, 10, 10]], [0.9]), _pred([], [])]
    assert froc_table(preds, gts, "iou50", points=(0.25, 1.0)) == {0.25: 1.0, 1.0: 1.0}


def test_los_falsos_positivos_por_imagen_limitan_la_sensibilidad():
    # Dos imagenes: una con masa que solo se encuentra con puntuacion baja,
    # detras de dos falsos positivos (uno por imagen) de puntuacion alta.
    gts = [_gt([0, 0, 10, 10]), _gt()]
    preds = [_pred([[50, 50, 60, 60], [0, 0, 10, 10]], [0.9, 0.2]), _pred([[5, 5, 9, 9]], [0.8])]
    table = froc_table(preds, gts, "iou50", points=(0.5, 1.0, 2.0))
    assert table[0.5] == 0.0   # se permite 1 FP en total y hay 2 por delante de la masa
    assert table[1.0] == 1.0   # se permiten 2 FP: ya se llega a la masa
    assert table[2.0] == 1.0
    assert sensitivity_at(np.array([0.2]), np.array([0.9, 0.8]), n_images=2, fp_per_image=1.5) == 1.0


def test_varias_detecciones_sobre_una_masa_cuentan_un_solo_acierto_y_ningun_fp():
    gts = [_gt([0, 0, 10, 10])]
    preds = [_pred([[0, 0, 10, 10], [1, 1, 9, 9]], [0.9, 0.8])]
    assert froc_table(preds, gts, "iou50", points=(0.0,))[0.0] == 1.0


def test_ap_de_un_detector_perfecto_es_uno_y_el_de_uno_ciego_cero():
    gts = [_gt([0, 0, 10, 10])]
    assert average_precision([_pred([[0, 0, 10, 10]], [0.9])], gts) == pytest.approx(1.0)
    assert average_precision([_pred([[50, 50, 60, 60]], [0.9])], gts) == 0.0


def test_la_validacion_cruzada_nunca_parte_a_una_paciente():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(60), 3)  # 60 pacientes, 3 masas cada una
    y = rng.integers(0, 3, len(groups))
    seen = 0
    for _, _, train, test in cv_splits(y, groups, folds=5, repeats=2, seed=1):
        assert not set(groups[train]) & set(groups[test])
        seen += 1
    assert seen == 10


def test_la_eleccion_de_gpu_exige_memoria_suficiente():
    assert pick_gpu({0: 1000, 1: 7000, 2: 6000}, 5000) == 1
    assert pick_gpu({0: 1000, 1: 2000}, 5000) is None


def test_una_masa_sin_ninguna_deteccion_nunca_cuenta_como_encontrada():
    # Regresion: con menos FP que los permitidos el umbral es -inf, y una masa
    # perdida llevaba -1, que es mayor que -inf. Daba sensibilidad 1,0 con masas sin detectar.
    gts = [_gt([0, 0, 10, 10]), _gt([0, 0, 10, 10]), _gt()]
    preds = [_pred([[0, 0, 10, 10]], [0.9]), _pred([], []), _pred([], [])]
    table = froc_table(preds, gts, "iou50", points=(0.25, 1.0, 4.0))
    assert table == {0.25: 0.5, 1.0: 0.5, 4.0: 0.5}
