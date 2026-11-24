import numpy as np

from pseudomass.evaluacion.incertidumbre_semillas import bootstrap_jerarquico


def _datos(ruido_semilla, s=4, n=400, efecto=0.02, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.random(n) * 0.5 + 0.3
    a = np.stack([base + efecto + ruido_semilla * rng.standard_normal() + 0.01 * rng.standard_normal(n) for _ in range(s)])
    b = np.stack([base + ruido_semilla * rng.standard_normal() + 0.01 * rng.standard_normal(n) for _ in range(s)])
    return a, b, np.arange(n) // 2


def test_sin_ruido_entre_semillas_el_jerarquico_es_el_de_pacientes():
    a, b, g = _datos(0.0)
    r = bootstrap_jerarquico(a, b, g, n=2000)
    assert abs(r["dif"] - 0.02) < 0.002 and r["n_pacientes"] == 200
    ancho = lambda v: v[1] - v[0]  # noqa: E731
    assert ancho(r["ic95_jerarquico"]) < 1.5 * ancho(r["ic95_pacientes"]) + 1e-3
    assert r["ic95_jerarquico"][0] > 0 and r["ic95_analitico"][0] > 0


def test_con_ruido_entre_semillas_el_intervalo_se_ensancha_y_cruza_cero():
    a, b, g = _datos(0.03)
    r = bootstrap_jerarquico(a, b, g, n=2000)
    ancho = lambda v: v[1] - v[0]  # noqa: E731
    assert ancho(r["ic95_jerarquico"]) > 3 * ancho(r["ic95_pacientes"])
    assert ancho(r["ic95_analitico"]) >= ancho(r["ic95_jerarquico"])  # el t con 6 gl es mas ancho que el bootstrap de 4 semillas
    assert r["de_semillas"] > r["de_pacientes"]
    assert r["ic95_analitico"][0] < 0 < r["ic95_analitico"][1]


def test_identidad_y_una_sola_masa_por_paciente():
    a, b, g = _datos(0.0, efecto=0.0)
    r = bootstrap_jerarquico(a, a, np.arange(a.shape[1]), n=500)
    assert r["dif"] == 0.0 and r["ic95_pacientes"] == [0.0, 0.0]
