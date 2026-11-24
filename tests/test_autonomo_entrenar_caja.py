import numpy as np
import torch

from pseudomass.segmentacion import entrenar_caja as B


def _logits(m):
    return torch.from_numpy(np.where(m > 0, 12.0, -12.0).astype(np.float32))[None, None]


def test_calidad_pseudo():
    caja = B.mascara_de_caja((256, 256, 512, 512), 768)
    assert B.calidad_pseudo(caja, caja) == 1.0
    assert B.calidad_pseudo(np.zeros_like(caja), caja) == 0.0
    media = B.mascara_de_caja((256, 256, 512, 384), 768)
    assert abs(B.calidad_pseudo(media, caja) - 0.5) < 1e-6


def test_proyeccion_cero_si_toca_los_cuatro_lados_y_crece_si_no():
    caja = np.zeros((64, 64), np.float32)
    caja[16:48, 8:40] = 1
    rombo = np.zeros_like(caja)  # toca los cuatro lados sin llenar la caja
    for r in range(16, 48):
        ancho = 16 - abs(r - 31.5)
        rombo[r, int(24 - ancho):int(24 + ancho) + 1] = 1
    rombo[16:48, 8:40] = np.maximum(rombo[16:48, 8:40], 0)
    rombo[31, 8:40] = 1
    rombo[16:48, 24] = 1
    c = torch.from_numpy(caja)[None, None]
    assert B.perdida_proyeccion(_logits(rombo), c).item() < 1e-3
    chica = np.zeros_like(caja)
    chica[24:40, 16:32] = 1
    fuera = caja.copy()
    fuera[10:54, 4:50] = 1
    assert B.perdida_proyeccion(_logits(chica), c).item() > 0.2
    assert B.perdida_proyeccion(_logits(fuera), c).item() > 0.05


def test_perdida_debil_brazos_y_filtro():
    caja = np.zeros((32, 32), np.float32)
    caja[8:24, 8:24] = 1
    pseudo = np.zeros_like(caja)
    pseudo[10:22, 10:22] = 1
    c, p = torch.from_numpy(caja)[None, None], torch.from_numpy(pseudo)[None, None]
    perfecta, partes = B.perdida_debil(_logits(pseudo), c, p, torch.ones(1), "S")
    assert perfecta.item() < 0.01 and set(partes) == {"fuera", "pseudo"}
    todo = np.ones_like(caja)
    _, partes = B.perdida_debil(_logits(todo), c, p, torch.ones(1), "PS")
    assert partes["fuera"] > 5 and partes["proyeccion"] > 0.1 and set(partes) == {"fuera", "proyeccion", "pseudo"}
    # con la pseudo-mascara descartada, llenar la caja no cuesta nada en el brazo S
    llena, partes = B.perdida_debil(_logits(caja), c, p, torch.zeros(1), "S")
    assert llena.item() < 0.01
    assert set(B.perdida_debil(_logits(caja), c, p, torch.ones(1), "P")[1]) == {"fuera", "proyeccion"}


def test_dataset_caja_alineado():
    img = np.full((768, 768), 20000, np.uint16)
    cajas = np.array([[256, 300, 512, 470]])
    pseudo = np.zeros((1, 768, 768), bool)
    pseudo[0, 280:480, 320:450] = True
    ds = B.DatasetCaja([img], cajas, pseudo, np.array([0.8]), seed=1, f=1.0)
    for epoch in range(10):
        im, cj, ps = ds.muestra(0, epoch)
        assert im.shape == cj.shape == ps.shape == (512, 512)
        assert ps.sum() > 0 and (ps * (1 - cj)).sum() == 0  # la pseudo-mascara queda dentro de la caja
        assert abs(ps.sum() / cj.sum() - (200 * 130) / (256 * 170)) < 0.03
    assert ds[0]["buena"].item() == 1.0


def test_dataset_caja_hd_contiene_la_caja():
    img = np.full((1536, 1536), 20000, np.uint16)
    lo, hi = B.T.caja_central(1536, B.F_HD)
    assert (lo, hi) == (597, 939)
    cajas = np.array([[lo, lo + 40, hi, hi - 60]])
    pseudo = np.zeros((1, 1536, 1536), bool)
    pseudo[0, lo + 20:hi - 20, lo + 60:hi - 80] = True
    ds = B.DatasetCaja([img], cajas, pseudo, np.array([0.8]), seed=2, k_min=0.5, k_max=1.5)
    area = (hi - lo) * (hi - lo - 100)
    for epoch in range(12):
        im, cj, ps = ds.muestra(0, epoch)
        k = cj.sum() / area  # = (512 / lado)^2: la caja entera cabe en el recorte
        lado = 512 / np.sqrt(k)
        assert 0.49 * 512 * B.F_HD <= lado <= 1.51 * 512 * B.F_HD
