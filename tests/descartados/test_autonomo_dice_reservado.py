"""Pruebas rapidas (sin GPU ni datos) del Dice en el pliegue reservado del motor."""
import numpy as np

from pseudomass.descartados.autonomo import dice_reservado as D
from pseudomass.descartados.autonomo import genome as G


class _PoolFalso:
    """Dos detectores, 6 imagenes en 3 pliegues; cada imagen tiene una masa en [0,0,10,10]."""

    names = ["a", "b"]
    n_images = 6
    folds = 3
    fold = np.array([0, 1, 2, 0, 1, 2])

    def __init__(self):
        vista = {"boxes": np.array([[0, 0, 10, 10], [50, 50, 60, 60]], np.float32), "scores": np.array([0.9, 0.3], np.float32)}
        self.preds = {n: [[vista, vista] for _ in range(6)] for n in self.names}
        self.gts = [np.array([[0, 0, 10, 10]], np.float32) for _ in range(6)]

    def platt(self, name, idx):
        self.platt_idx = idx
        return 1.0, 0.0


def test_iou_ampliado_hasta_030():
    assert min(G.STAGE1["iou"]) == 0.30 and 0.45 in G.STAGE1["iou"] and len(G.STAGE1["iou"]) == 9


def test_cajas_fusionadas_solo_en_el_pliegue_y_platt_en_los_otros():
    pool = _PoolFalso()
    g = {"iou": 0.3, "calib": "platt", "flip": True, "agg": "sum_total", "top": 20, "w": [1, 1]}
    boxes, scores, test = D.cajas_fusionadas(pool, g, 1)
    assert test == (1, 4) and len(boxes) == 6
    assert pool.platt_idx == (0, 2, 3, 5)  # Platt ajustado solo en los pliegues de busqueda
    for i in range(6):
        assert (len(boxes[i]) > 0) == (i in test) and len(boxes[i]) == len(scores[i])


def test_bootstrap_pareado_por_paciente():
    a = np.array([0.9, 0.8, 0.7, 0.9, 0.6, 0.8])
    pac = np.array([0, 0, 1, 1, 2, 2])
    r = D.bootstrap_pareado(a, a - 0.1, pac, reps=300, seed=1)
    assert abs(r["dif"] - 0.1) < 1e-9 and r["n_pacientes"] == 3
    assert abs(r["ic95"][0] - 0.1) < 1e-9 and abs(r["ic95"][1] - 0.1) < 1e-9  # diferencia constante
    assert r == D.bootstrap_pareado(a, a - 0.1, pac, reps=300, seed=1)  # semilla fija
    r0 = D.bootstrap_pareado(a, a, pac, reps=100, seed=0)
    assert r0["dif"] == 0 and r0["ic95"] == [0.0, 0.0]


def test_figura_se_escribe(tmp_path):
    res = {m: {"por_pliegue": [0.7, 0.72, 0.68], "dice_todas": 0.7} for m in ("motor_x", "campeon_real")}
    D.figura(res, tmp_path / "f.png", {})
    assert (tmp_path / "f.png").stat().st_size > 1000
