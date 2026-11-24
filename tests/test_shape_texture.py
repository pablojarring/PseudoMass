"""El extractor de descriptores explicitos tiene que medir forma, no tamano.

La invariancia a la escala no es un capricho: DMID no publica pixel spacing, asi
que un descriptor que dependa del numero de pixeles no seria comparable entre
bases. Estas pruebas fijan esa propiedad.
"""

import numpy as np
import pytest

from pseudomass.caracteristicas import build
from pseudomass.caracteristicas.base import stack


def disco(size: int, radius: int, noise: float = 0.0, seed: int = 0):
    """Una masa circular sintetica sobre un fondo mas oscuro."""
    yy, xx = np.mgrid[:size, :size]
    centre = size / 2.0
    mask = (yy - centre) ** 2 + (xx - centre) ** 2 <= radius**2
    image = np.where(mask, 200.0, 60.0)
    if noise:
        image = image + np.random.default_rng(seed).normal(0, noise, image.shape)
    return image, mask


def estrella(size: int, radius: int, spikes: int = 12, depth: float = 0.45):
    """Una masa espiculada: el borde oscila alrededor del radio medio."""
    yy, xx = np.mgrid[:size, :size]
    centre = size / 2.0
    dy, dx = yy - centre, xx - centre
    angle = np.arctan2(dy, dx)
    distance = np.sqrt(dy**2 + dx**2)
    mask = distance <= radius * (1.0 + depth * np.cos(spikes * angle))
    image = np.where(mask, 200.0, 60.0)
    return image, mask


def test_produce_un_nombre_por_valor():
    extractor = build("shape_texture")
    image, mask = disco(96, 28)
    vector = extractor.extract(image, mask)
    nombres = extractor.feature_names()
    assert len(nombres) == len(vector)
    assert len(set(nombres)) == len(nombres), "hay nombres de caracteristica repetidos"


def test_cubre_forma_margen_intensidad_y_textura():
    extractor = build("shape_texture")
    extractor.extract(*disco(96, 28))
    nombres = extractor.feature_names()
    for prefijo in ("shape_", "margin_", "int_", "glcm_"):
        assert any(n.startswith(prefijo) for n in nombres), f"falta el bloque {prefijo}"


def test_los_descriptores_de_forma_son_invariantes_a_la_escala():
    extractor = build("shape_texture")
    pequeno = extractor.extract(*disco(96, 24))
    grande = extractor.extract(*disco(192, 48))
    nombres = extractor.feature_names()
    forma = [i for i, n in enumerate(nombres) if n.startswith("shape_")]
    assert np.allclose(pequeno[forma], grande[forma], atol=0.05), (
        "un descriptor de forma cambio al duplicar el tamano; dejaria de ser "
        "comparable entre bases con resoluciones distintas"
    )


def test_distingue_un_borde_circunscrito_de_uno_espiculado():
    extractor = build("shape_texture")
    liso = extractor.extract(*disco(160, 48))
    rugoso = extractor.extract(*estrella(160, 40))
    nombres = extractor.feature_names()
    i_std = nombres.index("margin_radial_std")
    i_circ = nombres.index("shape_circularity")
    assert rugoso[i_std] > liso[i_std], "la rugosidad radial deberia crecer con la espiculacion"
    assert rugoso[i_circ] < liso[i_circ], "la circularidad deberia caer con la espiculacion"


def test_sin_mascara_solo_calcula_intensidad_y_textura():
    extractor = build("shape_texture")
    image, _ = disco(96, 28)
    vector = extractor.extract(image, None)
    nombres = extractor.feature_names()
    assert not any(n.startswith(("shape_", "margin_")) for n in nombres)
    assert len(vector) == len(nombres)


def test_nunca_devuelve_nan():
    extractor = build("shape_texture")
    # Una region degenerada de un solo pixel es el peor caso realista.
    image = np.zeros((32, 32), dtype=float)
    mask = np.zeros((32, 32), dtype=bool)
    mask[16, 16] = True
    image[16, 16] = 255.0
    vector = extractor.extract(image, mask)
    assert np.isfinite(vector).all()


def test_una_mascara_vacia_falla_de_forma_controlada():
    extractor = build("shape_texture")
    image = np.zeros((32, 32), dtype=float)
    with pytest.raises(ValueError):
        extractor.extract(image, np.zeros((32, 32), dtype=bool))


def test_run_captura_el_fallo_en_lugar_de_propagarlo():
    # Una lesion mala no puede tumbar una corrida de miles.
    extractor = build("shape_texture")
    resultado = extractor.run("L001", np.zeros((8, 8)), np.zeros((8, 8), dtype=bool))
    assert resultado.failed
    assert resultado.error
    assert resultado.seconds >= 0.0


def test_stack_rechaza_vectores_de_distinta_longitud():
    from pseudomass.caracteristicas.base import ExtractionResult

    resultados = [
        ExtractionResult("a", "x", "handcrafted", np.ones(3)),
        ExtractionResult("b", "x", "handcrafted", np.ones(4)),
    ]
    with pytest.raises(ValueError):
        stack(resultados)


def test_stack_descarta_los_fallidos_y_conserva_el_orden():
    from pseudomass.caracteristicas.base import ExtractionResult

    resultados = [
        ExtractionResult("a", "x", "handcrafted", np.ones(3)),
        ExtractionResult("b", "x", "handcrafted", np.array([]), failed=True, error="boom"),
        ExtractionResult("c", "x", "handcrafted", np.zeros(3)),
    ]
    matriz, ids = stack(resultados)
    assert matriz.shape == (2, 3)
    assert ids == ["a", "c"]
