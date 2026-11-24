"""La comparacion entre familias tiene que corregir por comparaciones multiples."""

import pytest

from pseudomass.evaluacion.statistics import compare_all, compare_pair, holm_bonferroni


def test_holm_es_monotono_y_acotado():
    ajustados = holm_bonferroni([0.01, 0.02, 0.03, 0.04])
    assert ajustados == sorted(ajustados)
    assert all(0.0 <= p <= 1.0 for p in ajustados)


def test_holm_castiga_menos_que_bonferroni():
    crudos = [0.01, 0.04, 0.05]
    ajustados = holm_bonferroni(crudos)
    bonferroni = [min(p * len(crudos), 1.0) for p in crudos]
    assert ajustados[-1] <= bonferroni[-1]


def test_muestras_identicas_no_son_significativas():
    prueba, _, p, efecto = compare_pair("a", [0.8] * 6, "b", [0.8] * 6)
    assert prueba == "wilcoxon"
    assert p == 1.0
    assert efecto == 0.0


def test_pareado_exige_el_mismo_numero_de_pliegues():
    with pytest.raises(ValueError) as excinfo:
        compare_pair("a", [0.1, 0.2, 0.3], "b", [0.1, 0.2])
    assert "paired=False" in str(excinfo.value)


def test_una_diferencia_consistente_se_detecta():
    a = [0.90, 0.91, 0.89, 0.92, 0.90, 0.91, 0.93, 0.90]
    b = [0.80, 0.81, 0.79, 0.82, 0.80, 0.81, 0.83, 0.80]
    resultados = compare_all({"handcrafted": a, "cnn": b})
    assert len(resultados) == 1
    assert resultados[0].significant
    assert resultados[0].winner == "handcrafted"


def test_con_mas_familias_hay_mas_comparaciones_y_mas_correccion():
    datos = {
        "handcrafted": [0.80, 0.81, 0.79, 0.82, 0.80, 0.81],
        "cnn": [0.82, 0.83, 0.81, 0.84, 0.82, 0.83],
        "transformer": [0.84, 0.85, 0.83, 0.86, 0.84, 0.85],
        "mammo_pretrained": [0.86, 0.87, 0.85, 0.88, 0.86, 0.87],
    }
    resultados = compare_all(datos)
    assert len(resultados) == 6  # cuatro familias, seis pares
    assert all(r.p_adjusted >= r.p_value for r in resultados)


def test_hacen_falta_al_menos_dos_familias():
    with pytest.raises(ValueError):
        compare_all({"handcrafted": [0.8, 0.9]})
