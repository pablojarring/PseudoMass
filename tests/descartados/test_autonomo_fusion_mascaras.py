import numpy as np

from pseudomass.descartados.autonomo import fusion_mascaras as F


def _ventana(caja, punto_orig, contexto=3.0):
    """Probabilidad 512 con un disco centrado en `punto_orig` (px originales) de radio 30 px originales."""
    top, left, f = F.geometria(caja, contexto)
    yy, xx = np.mgrid[0:512, 0:512]
    oy, ox = top + (yy + F.CENTRO) * f, left + (xx + F.CENTRO) * f
    return ((oy - punto_orig[1]) ** 2 + (ox - punto_orig[0]) ** 2 <= 30**2).astype(np.float32), (top, left, f)


def test_afin_lleva_el_mismo_punto_original():
    a, b = (400, 400, 520, 520), (380, 420, 600, 560)
    pa, ga = _ventana(a, (470, 480))
    pb, gb = _ventana(b, (470, 480))
    llevada, cubre = F.llevar(pa, ga, gb)
    assert F.iou(llevada > 0.5, pb > 0.5) > 0.9 and cubre.max() == 1
    assert np.allclose(F.afin(ga, ga), [[1, 0, 0], [0, 1, 0]])


def test_agrupar_une_duplicados_y_separa_lesiones():
    a, b, c = (400, 400, 520, 520), (380, 420, 600, 560), (900, 900, 1000, 1000)
    pa, ga = _ventana(a, (470, 480))
    pb, gb = _ventana(b, (474, 478))
    pc, gc = _ventana(c, (950, 950))
    grupos = F.agrupar([pb, pa, pc], [gb, ga, gc], [0.4, 0.9, 0.6])
    assert [(g["lider"], g["miembros"]) for g in grupos] == [(1, [1, 0]), (2, [2])]
    assert F.iou(grupos[0]["prob"] > 0.5, pa > 0.5) > 0.8  # la fusion se parece al lider (peso 0,9 frente a 0,4)
    assert grupos[1]["prob"].shape == (512, 512)
    v = grupos[0]["variantes"]
    assert set(v) == set(F.VARIANTES) and (v["union"] > 0.5).sum() >= (v["mayor_mascara"] > 0.5).sum() >= (v["menor_mascara"] > 0.5).sum() > 0
