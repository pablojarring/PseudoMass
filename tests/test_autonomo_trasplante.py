import numpy as np

from pseudomass.segmentacion import trasplante as X


def _caso(n=128):
    yy, xx = np.mgrid[:n, :n]
    tg = (((yy - n / 2) ** 2 + (xx - n / 2) ** 2) < (n / 5) ** 2).astype(np.float32)
    im = (0.3 + 0.001 * xx + 0.3 * tg).astype(np.float32)  # rampa de tejido + masa de contraste 0,3
    return im, tg


def test_fondo_sin_masa_recupera_la_rampa_bajo_la_masa():
    im, tg = _caso()
    f = X.fondo_sin_masa(im, tg)
    centro = (slice(54, 74), slice(54, 74))
    assert abs(float((im - f)[centro].mean()) - 0.3) < 0.03  # el exceso es el contraste de la masa
    assert abs(float((im - f)[:20, :20].mean())) < 0.02  # lejos de la masa no cambia


def test_trasplantar_pone_la_masa_con_su_contraste_y_no_toca_lejos():
    im, tg = _caso()
    fondo = np.full_like(im, 0.2)
    out = X.trasplantar(im, tg, fondo, gamma=0.5, sigma_lp=0.0)
    assert abs(float(out[60:68, 60:68].mean()) - (0.2 + 0.15)) < 0.02
    assert np.allclose(out[:16, :16], 0.2, atol=1e-3)
    ingenuo = X.trasplantar(im, tg, fondo, modo="ingenuo")
    assert np.allclose(ingenuo[tg > 0], im[tg > 0]) and np.allclose(ingenuo[tg == 0], 0.2)
    assert np.allclose(X.trasplantar(im, np.zeros_like(tg), fondo), fondo)


def test_dataset_trasplante_conserva_objetivo_y_es_determinista():
    rng = np.random.default_rng(0)
    images = (rng.random((3, 768, 768)) * 65535).astype(np.uint16)
    targets = np.zeros((3, 768, 768), np.uint8)
    targets[:, 300:460, 300:460] = 1
    images[:, 300:460, 300:460] = 65000  # masa visible: se trasplanta
    fondos = (6000 + rng.random((2, 768, 768)) * 14000).astype(np.uint16)
    con = X.DatasetTrasplante(images, targets, fondos, p=1.0, aug="base", seed=3)
    sin = X.DatasetTrasplante(images, targets, fondos, p=0.0, aug="base", seed=3)
    a, ta, _ = con.muestra(1, 2)
    b, tb, _ = sin.muestra(1, 2)
    assert a.shape == (512, 512) and a.dtype == np.float32 and np.array_equal(ta, tb)  # misma geometria y mascara
    assert not np.allclose(a, b) and np.array_equal(a, con.muestra(1, 2)[0])
    assert a[ta == 0].mean() < b[tb == 0].mean()  # fuera de la masa manda el fondo (mas oscuro en este caso)


def test_gamma_visible_escala_con_el_tejido_y_descarta_masas_invisibles():
    rng = np.random.default_rng(0)
    im, tg = _caso()
    im = im + rng.normal(0, 0.02, im.shape).astype(np.float32)
    suave, rugoso = (0.2 + rng.normal(0, s, im.shape).astype(np.float32) for s in (0.02, 0.06))
    g1, g2 = X.gamma_visible(im, tg, suave, 1.0), X.gamma_visible(im, tg, rugoso, 1.0)
    assert g1 is not None and g2 > 1.5 * g1  # mas textura en el fondo -> mas ganancia
    plano = (im - 0.3 * tg).astype(np.float32)  # sin masa bajo la mascara
    assert X.gamma_visible(plano, tg, suave, 1.0) is None


def test_negativo_digital_devuelve_fondo_con_objetivo_vacio():
    rng = np.random.default_rng(0)
    images = (rng.random((2, 768, 768)) * 65535).astype(np.uint16)
    targets = np.ones((2, 768, 768), np.uint8)
    fondos = (6000 + rng.random((2, 768, 768)) * 14000).astype(np.uint16)
    ds = X.DatasetTrasplante(images, targets, fondos, p=0.0, p_negativo=1.0, aug="base", seed=3)
    im, tg, _ = ds.muestra(0, 1)
    assert im.shape == (512, 512) and tg.shape == (512, 512) and not tg.any() and im.max() < 0.45
