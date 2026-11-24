"""Piezas de la segmentacion que no necesitan datos ni GPU."""

import numpy as np

from pseudomass.evaluacion.explain import zone_shares
from pseudomass.datos.patches import _crop, _window
from pseudomass.segmentacion.segmentation import dice_iou


def _disc(size: int, radius: int) -> np.ndarray:
    rows, cols = np.ogrid[:size, :size]
    return (rows - size // 2) ** 2 + (cols - size // 2) ** 2 <= radius**2


def test_dice_de_mascaras_identicas_es_uno():
    mask = _disc(64, 10)
    assert dice_iou(mask, mask) == (1.0, 1.0)


def test_dice_de_mascaras_disjuntas_es_cero():
    a = np.zeros((8, 8), bool)
    b = np.zeros((8, 8), bool)
    a[:2], b[-2:] = True, True
    assert dice_iou(a, b) == (0.0, 0.0)


def test_dice_e_iou_guardan_su_relacion():
    a, b = _disc(64, 12), np.roll(_disc(64, 12), 6, axis=1)
    dice, iou = dice_iou(a, b)
    assert abs(dice - 2 * iou / (1 + iou)) < 1e-9


def test_dos_mascaras_vacias_cuentan_como_acierto():
    empty = np.zeros((8, 8), bool)
    assert dice_iou(empty, empty) == (1.0, 1.0)


def test_la_ventana_queda_centrada_y_con_el_contexto_pedido():
    mask = np.zeros((500, 400), bool)
    mask[200:260, 100:140] = True  # caja de 60 x 40
    top, left, side = _window(mask, context=3.0)
    assert side == 180
    assert (top + side // 2, left + side // 2) == (230, 120)


def test_el_recorte_rellena_con_cero_fuera_de_la_imagen():
    image = np.ones((10, 10), np.uint16)
    patch = _crop(image, top=-4, left=6, side=8)
    assert patch.shape == (8, 8)
    assert patch[:4].sum() == 0 and patch[:, 4:].sum() == 0
    assert patch[4:, :4].sum() == 16


def test_un_mapa_uniforme_no_distingue_zonas():
    shares = zone_shares(np.ones((128, 128)), _disc(128, 30), band=6)
    for zone in ("interior", "border", "exterior"):
        assert abs(shares[f"{zone}_density"] - 1.0) < 1e-6


def test_un_mapa_solo_en_el_contorno_cae_en_la_banda():
    from scipy import ndimage

    mask = _disc(128, 30)
    edge = mask & ~ndimage.binary_erosion(mask)
    shares = zone_shares(edge.astype(float), mask, band=6)
    assert shares["border_share"] == 1.0
