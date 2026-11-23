import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("n8_dice_imagen", Path(__file__).resolve().parents[1] / "scripts" / "n8_dice_imagen.py")
N8 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(N8)

FORMA = (2000, 2000)


def _disco512(radio, centro=(256, 256)):
    yy, xx = np.mgrid[:512, :512]
    return (yy - centro[0]) ** 2 + (xx - centro[1]) ** 2 <= radio ** 2


def _gt_de(pred, box):
    return N8.union_pegada(FORMA, [(pred, box)])


def test_union_pegada_coincide_con_el_pegado_de_n6():
    box = [900.0, 900.0, 1100.0, 1100.0]
    p = _disco512(50)
    u = _gt_de(p, box)
    pegada, _, (y0, y1, x0, x1) = N8.N6.pegar(p, box)
    assert u.sum() == pegada.sum() > 0
    assert np.array_equal(u[y0:y1, x0:x1], pegada)


def test_imagen_sin_detecciones_tiene_dice_cero():
    gt = _gt_de(_disco512(50), [900.0, 900.0, 1100.0, 1100.0])
    m = N8.metricas_imagen([], gt)
    for v in N8.VARIANTES:
        assert m[v]["dice"] == 0.0 and m[v]["n"] == 0 and m[v]["area"] == 0.0


def test_falsa_alarma_lejos_baja_el_dice_por_imagen_y_no_el_de_mayor_puntuacion():
    box_masa, box_fa = [900.0, 900.0, 1100.0, 1100.0], [100.0, 100.0, 300.0, 300.0]
    pred = _disco512(50)
    gt = _gt_de(pred, box_masa)
    acierto = (pred, box_masa, 0.9, 0)      # mayor puntuacion, acierta la masa exacta
    falsa = (pred, box_fa, 0.4, -1)         # falsa alarma lejos de la masa, del mismo tamano
    m = N8.metricas_imagen([acierto, falsa], gt)
    assert abs(m["top"]["dice"] - 1.0) < 1e-12 and m["top"]["n"] == 1
    assert abs(m["sin_fp"]["dice"] - 1.0) < 1e-12 and m["sin_fp"]["n"] == 1
    # la falsa alarma tiene el area de la masa: Dice = 2 A / (2 A + A) = 2/3
    assert m["todas"]["n"] == 2
    assert abs(m["todas"]["dice"] - 2 / 3) < 1e-9
    assert m["todas"]["area"] == 2 * m["top"]["area"]
    # la metrica oficial (dice_top por masa) no cambia: solo mira la deteccion que acierta
    from massfeat.autonomo import evaluar_seg as ES

    golpes = [{"i": 0, "masa": 0, "score": 0.9}]   # las falsas alarmas (masa -1) no estan entre los golpes
    assert ES.dice_top([1], golpes, [1.0])[0] == 1.0


def test_si_la_falsa_alarma_es_la_de_mayor_puntuacion_la_variante_top_la_castiga():
    box_masa, box_fa = [900.0, 900.0, 1100.0, 1100.0], [100.0, 100.0, 300.0, 300.0]
    pred = _disco512(50)
    gt = _gt_de(pred, box_masa)
    m = N8.metricas_imagen([(pred, box_masa, 0.4, 0), (pred, box_fa, 0.9, -1)], gt)
    assert m["top"]["dice"] == 0.0 and m["top"]["n"] == 1      # la unica detecciones de la variante es la falsa
    assert abs(m["sin_fp"]["dice"] - 1.0) < 1e-12              # el diagnostico la ignora


def test_imagen_sin_masa_con_deteccion_cuenta_como_falsa_alarma():
    gt = np.zeros(FORMA, bool)
    pred = _disco512(50)
    m = N8.metricas_imagen([(pred, [900.0, 900.0, 1100.0, 1100.0], 0.5, -1)], gt)
    assert m["todas"]["n"] == 1 and m["todas"]["area"] > 0 and np.isnan(m["todas"]["dice"])
    vacia = N8.metricas_imagen([], gt)
    assert vacia["todas"]["n"] == 0 and vacia["todas"]["area"] == 0.0
    # la fraccion de imagenes con falsa alarma sale de `n > 0`: una imagen con y otra sin deteccion -> 0,5
    n = np.array([m["todas"]["n"], vacia["todas"]["n"]])
    assert (n > 0).mean() == 0.5
    # una deteccion cuya mascara sale vacia sigue contando como deteccion
    vac = N8.metricas_imagen([(np.zeros((512, 512), bool), [900.0, 900.0, 1100.0, 1100.0], 0.5, -1)], gt)
    assert vac["todas"]["n"] == 1 and vac["todas"]["area"] == 0.0


def test_pegado_recorta_en_el_borde_de_la_imagen():
    u = N8.union_pegada((300, 300), [(_disco512(250), [-100.0, -100.0, 100.0, 100.0])])   # ventana que se sale por arriba y por la izquierda
    assert u.shape == (300, 300) and u.any()


def test_ic_media_y_dif_usan_pacientes():
    x = np.array([0.5, 0.7, 0.9, 0.3])
    g = np.array(["a", "a", "b", "c"])
    r = N8.ic_media(x, g)
    assert abs(r["media"] - x.mean()) < 1e-12 and r["ic95"][0] <= r["media"] <= r["ic95"][1]
    d = N8.ic_dif(x + 0.1, x, g)
    assert abs(d["dif"] - 0.1) < 1e-12 and abs(d["ic95"][0] - 0.1) < 1e-9 and abs(d["ic95"][1] - 0.1) < 1e-9
    assert np.isnan(N8.ic_media(np.array([]), np.array([]))["media"])
