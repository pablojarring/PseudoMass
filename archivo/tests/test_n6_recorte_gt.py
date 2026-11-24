import importlib.util
from pathlib import Path

import numpy as np

_RAIZ = Path(__file__).resolve().parents[1] / "scripts"


def _cargar(nombre):
    spec = importlib.util.spec_from_file_location(nombre, _RAIZ / f"{nombre}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


N6 = _cargar("n6_recorte_gt")
R1 = _cargar("r1_contrastes")


def _disco(forma, centro, radio):
    yy, xx = np.mgrid[:forma[0], :forma[1]]
    return (yy - centro[0]) ** 2 + (xx - centro[1]) ** 2 <= radio ** 2


def _ventana_oficial(union, box):
    """Mascara anotada de la ventana 512 tal como la recorta `cascada_val.cortar_ventanas` (la imagen no importa aqui)."""
    from massfeat.autonomo import cascada_val as C

    imagen = np.zeros(union.shape, np.float32)
    return C.cortar_ventanas(imagen, union.astype(np.uint8), [box], 768, 3.0)[0][1]


def test_geometria_igual_que_cortar_ventanas():
    # con lado 768 (caja de 256 px) la ventana es 1:1 con la imagen: el pegado de la mascara oficial reproduce la mascara original
    forma, box = (1500, 1700), [700.0, 600.0, 956.0, 856.0]
    masa = _disco(forma, (728, 828), 90)
    tgt = _ventana_oficial(masa, box)
    pegada, dentro, (y0, y1, x0, x1) = N6.pegar(tgt, box)
    assert N6.geometria(box)[2] == 768
    assert pegada.sum() == tgt.sum() == masa.sum()          # conserva los pixeles
    assert np.array_equal(pegada, N6._en_lienzo(masa, (y0, y1, x0, x1)))  # y en el mismo sitio
    assert dentro.sum() == 512 * 512


def test_pegado_conserva_pixeles_en_escala_entera():
    rng = np.random.default_rng(0)
    pred = rng.random((512, 512)) > 0.7
    # lado 768 (f = 1): identidad; lado 1536 (f = 2): cada pixel de la ventana ocupa un bloque 2 x 2
    for caja, f in (([100.0, 100.0, 356.0, 356.0], 1), ([100.0, 100.0, 612.0, 612.0], 2)):
        pegada, dentro, _ = N6.pegar(pred, caja)
        assert pegada.sum() == pred.sum() * f * f
        assert dentro.sum() == (512 * f) ** 2
        # al volver a muestrear la ventana (un pixel de cada bloque) sale la prediccion original
        filas, cols = np.nonzero(dentro.any(1))[0], np.nonzero(dentro.any(0))[0]
        sub = pegada[np.ix_(filas, cols)]
        assert np.array_equal(sub[::f, ::f], pred)
    # fuera del cuadro la prediccion vale 0
    assert not (pegada & ~dentro).any()


def test_mascara_dentro_mismo_dice():
    forma, box = (1500, 1700), [700.0, 600.0, 956.0, 856.0]
    masa = _disco(forma, (728, 828), 90)
    tgt = _ventana_oficial(masa, box)
    pred = np.roll(tgt, (7, -5), axis=(0, 1))   # prediccion imperfecta
    from massfeat.autonomo.cascada_val import dice_binario

    oficial = dice_binario(pred, tgt)
    m = N6.medir_ventana(pred, masa, masa, box)
    assert 0.5 < oficial < 1.0
    assert m["fuera_masa"] == 0.0 and m["fuera_union"] == 0.0
    for k in ("dice_masa_sin", "dice_masa_rec", "dice_union_sin", "dice_union_rec"):
        assert abs(m[k] - oficial) < 1e-12


def test_mascara_que_se_sale_baja_el_dice():
    # caja pequena (128 px) dentro de una masa de radio 400: el cuadro de 512 px solo cubre 256 x 256 px originales
    forma = (2000, 2000)
    masa = _disco(forma, (1000, 1000), 400)
    box = [936.0, 936.0, 1064.0, 1064.0]
    tgt = _ventana_oficial(masa, box)
    assert tgt.all()                              # dentro del cuadro la masa lo llena: el Dice oficial de esta prediccion es 1
    m = N6.medir_ventana(tgt, masa, masa, box)
    assert m["dice_masa_rec"] > 0.99              # recortada al cuadro (como hoy) sale casi perfecta
    assert m["dice_masa_sin"] < m["dice_masa_rec"] and m["dice_masa_sin"] < 0.4
    assert m["dice_union_sin"] <= m["dice_union_rec"]
    assert 0.8 < m["fuera_masa"] < 0.95           # 256^2 / (pi * 400^2) ~ 13 % dentro
    # monotonia: sin recortar nunca supera al recortado con la misma prediccion
    rng = np.random.default_rng(1)
    for _ in range(5):
        pred = rng.random((512, 512)) > 0.5
        mm = N6.medir_ventana(pred, masa, masa, box)
        assert mm["dice_masa_sin"] <= mm["dice_masa_rec"] + 1e-12


def test_union_incluye_las_otras_masas():
    forma, box = (1500, 1700), [700.0, 600.0, 956.0, 856.0]
    a, b = _disco(forma, (728, 828), 60), _disco(forma, (800, 900), 25)
    union = a | b
    pred = _ventana_oficial(a, box)               # prediccion perfecta de la masa A
    m = N6.medir_ventana(pred, a, union, box)
    assert abs(m["dice_masa_sin"] - 1.0) < 1e-12 and m["dice_union_sin"] < 1.0


def test_componentes_como_las_cajas_del_indice():
    from massfeat.autonomo.externas import tompei_cmmd as T

    m = np.zeros((300, 400), bool)
    m[200:240, 50:90] = True
    m[20:60, 300:340] = True
    m[22:50, 100:130] = True
    piezas = N6.componentes(m)
    assert [N6.caja_de(p) for p in piezas] == T.cajas_de_mascara(m)
    assert sum(p.sum() for p in piezas) == m.sum()


def test_ic_boot_igual_que_r1():
    rng = np.random.default_rng(2)
    dif, g = rng.normal(0.02, 0.1, 60), np.repeat([f"P{i}" for i in range(20)], 3)
    a = N6.ic_boot(dif, g, n_boot=2000)
    b = R1.contraste(dif, g, n_boot=2000)
    assert abs(a["dif"] - b["dif_masa"]) < 1e-12 and np.allclose(a["ic95"], b["ic95_masa"], atol=1e-12)
