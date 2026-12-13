import numpy as np

from pseudomass.descartados.autonomo import seg_detector as S


def _predecir_brillo(x):
    """Segmentador de juguete: probabilidad = 1 donde la tesela es brillante."""
    return (x > 40000).astype(np.float32)


def test_mapa_localiza_un_blob_y_da_un_candidato_que_lo_cubre():
    img = np.full((640, 400), 10000, np.uint16)
    img[:, 300:] = 0  # fondo
    img[200:280, 100:180] = 60000  # "masa"
    m = S.mapa(img, _predecir_brillo)
    assert m.shape == (len(S.ESCALAS), 640 // S.RED + 1, 400 // S.RED + 1)
    c = S.candidatos_mapa(m)
    assert len(c["scores"]) == 1
    x0, y0, x1, y1 = c["boxes"][0]
    assert abs(x0 - 100) <= 12 and abs(y0 - 200) <= 12 and abs(x1 - 180) <= 12 and abs(y1 - 280) <= 12
    dentro, fuera = S.media_en_cajas(m, np.array([[100, 200, 180, 280], [10, 500, 90, 580]], np.float32))
    assert dentro > 0.8 and fuera < 0.05


def test_teselas_descarta_fondo_y_cubre_bordes():
    img = np.zeros((320, 320), np.uint16)
    img[:, :160] = 1000
    ts, pos = S.teselas(img, 160)
    assert all(t.shape == (160, 160) for t in ts)
    assert min(x for _, x in pos) < 0 and max(x for _, x in pos) <= 160  # empieza fuera (relleno) y no entra en el fondo puro
