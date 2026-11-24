"""Reglas de normalizacion de DMID que no pueden cambiar sin darse cuenta."""

import pytest

from pseudomass.datos.curation.dmid import (
    MARGIN_FROM_TOKEN,
    MARGIN_PRIORITY,
    normalise_abnormality,
    parse_view,
)


@pytest.mark.parametrize(
    "crudo, esperado",
    [
        ("CIRC", ["CIRC"]),
        ("MISC + CALC", ["CALC", "MISC"]),      # separador con espacios
        ("CALC+MISC", ["CALC", "MISC"]),        # orden invertido en la fuente
        ("CIRC + CALC", ["CALC", "CIRC"]),
        ("ARCH+CLAC", ["ARCH", "CALC"]),        # transposicion en la fuente
        ("", []),
    ],
)
def test_las_grafias_de_la_fuente_colapsan_a_tokens_canonicos(crudo, esperado):
    assert normalise_abnormality(crudo) == esperado


def test_las_veinte_grafias_dan_catorce_categorias():
    crudas = [
        "NORM", "CIRC", "CALC", "MISC", "SPIC", "CIRC+CALC", "CALC+MISC",
        "SPIC+CALC", "ARCH+CALC", "ASYM", "ARCH+SPIC", "ARCH", "CIRC+SPIC",
        "MISC+SPIC", "MISC + CALC", "CIRC + CALC", "CALC+CIRC", "ARCH+CLAC",
        "ARCH + CALC", "MISC + SPIC",
    ]
    canonicas = {"+".join(normalise_abnormality(c)) for c in crudas}
    assert len(crudas) == 20
    assert len(canonicas) == 14


@pytest.mark.parametrize(
    "vista, esperado",
    [
        ("MLOLT", ("MLO", "L")),
        ("MLORT", ("MLO", "R")),
        ("CCLT", ("CC", "L")),
        ("CCRT", ("CC", "R")),
        ("CCLRT", ("CC", "n/a")),   # codigo mal formado en la fuente
        ("", ("n/a", "n/a")),
    ],
)
def test_la_vista_se_descompone_en_proyeccion_y_lateralidad(vista, esperado):
    assert parse_view(vista) == esperado


def test_ante_varios_margenes_gana_el_mas_sospechoso():
    # Una lesion CIRC+SPIC no puede quedar etiquetada como circunscrita: el
    # criterio es clinico, no alfabetico.
    tokens = normalise_abnormality("CIRC+SPIC")
    elegido = [t for t in MARGIN_PRIORITY if t in tokens][0]
    assert MARGIN_FROM_TOKEN[elegido] == "spiculated"

    tokens = normalise_abnormality("MISC + SPIC")
    elegido = [t for t in MARGIN_PRIORITY if t in tokens][0]
    assert MARGIN_FROM_TOKEN[elegido] == "spiculated"


def test_la_prioridad_cubre_todos_los_margenes():
    assert set(MARGIN_PRIORITY) == set(MARGIN_FROM_TOKEN)
