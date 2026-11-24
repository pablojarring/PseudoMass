import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("r1_contrastes", Path(__file__).resolve().parents[1] / "scripts" / "r1_contrastes.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def test_permutacion_exacta_todos_positivos():
    # 6 pacientes con v = 1: solo los 2 cambios de signo extremos (todo + y todo -) alcanzan |T| = 6 -> p = 2/64
    r = R.perm_signos(np.ones(6))
    assert r["exacta"] and r["k"] == 6 and abs(r["p"] - 2 / 64) < 1e-12


def test_permutacion_exacta_ignora_ceros_y_es_simetrica():
    a = R.perm_signos(np.array([0.3, -0.2, 0.0, 0.5, 0.0]))
    b = R.perm_signos(-np.array([0.3, -0.2, 0.0, 0.5, 0.0]))
    assert a["k"] == 3 and abs(a["p"] - b["p"]) < 1e-12
    # enumeracion a mano: signos de (0.3, 0.2, 0.5) -> |T| >= 0.6 (observado |0.3-0.2+0.5|) en los patrones +++ (1.0), ++- (0.0)...
    v = np.array([0.3, -0.2, 0.5])
    cuenta = sum(abs(sum(s * x for s, x in zip(sg, v))) >= abs(v.sum()) - 1e-12 for sg in np.array(np.meshgrid(*[[1, -1]] * 3)).reshape(3, -1).T)
    assert abs(a["p"] - cuenta / 8) < 1e-12


def test_permutacion_montecarlo_coincide_con_la_exacta_y_detecta_efecto():
    rng = np.random.default_rng(1)
    v = rng.normal(0.0, 1.0, 14)
    ex = R.perm_signos(v)["p"]
    mc = R.perm_signos(v, n_perm=200_000, exacto_hasta=0)
    assert not mc["exacta"] and abs(mc["p"] - ex) < 0.01
    fuerte = R.perm_signos(np.full(60, 0.1) + rng.normal(0, 0.02, 60), n_perm=20_000, exacto_hasta=0)
    assert fuerte["p"] <= 1.5 / 20_001  # ninguna permutacion alcanza el efecto observado: p minimo = 1/(1 + N)
    nulo = R.perm_signos(rng.normal(0, 1, 80), n_perm=20_000, exacto_hasta=0)
    assert nulo["p"] > 0.01


def test_permutacion_datos_sinteticos_nulos_uniformes():
    # bajo H0 (diferencias simetricas) los p son aproximadamente uniformes: la fraccion con p < 0,05 debe rondar 5 %
    rng = np.random.default_rng(7)
    p = [R.perm_signos(rng.normal(0, 1, 12))["p"] for _ in range(400)]
    assert 0.02 < np.mean(np.array(p) < 0.05) < 0.09


def test_holm():
    aj = R.holm([0.01, 0.04, 0.03])
    assert np.allclose(aj, [0.03, 0.06, 0.06])  # 3*0.01; max(2*0.03, 0.03) = 0.06; max(1*0.04, 0.06) = 0.06
    assert np.allclose(R.holm([0.5, 0.0001]), [0.5, 0.0002])
    assert max(R.holm([0.9, 0.8, 0.7])) <= 1.0
    # monotonia: el ajustado nunca es menor que el p crudo y respeta el orden
    p = np.random.default_rng(0).random(9)
    a = np.array(R.holm(p.tolist()))
    assert (a >= p - 1e-12).all() and (np.diff(a[np.argsort(p)]) >= -1e-12).all()


def test_contraste_pareado_por_paciente():
    g = np.repeat(np.arange(30), 2).astype(str)
    dif = np.repeat(np.linspace(0.05, 0.15, 30), 2)  # todos los pacientes a favor del primero
    c = R.contraste(dif, g, n_boot=500)
    assert abs(c["dif_masa"] - dif.mean()) < 1e-12 and abs(c["dif_pac"] - dif.mean()) < 1e-12
    assert c["gana_primero"] == 30 and c["gana_segundo"] == 0 and c["empates"] == 0
    assert c["ic95_masa"][0] > 0 and c["ic95_t_pac"][0] > 0 and c["p_perm_masa"]["p"] < 1e-3
    # masa y paciente difieren con pacientes de distinto tamano: un paciente con 3 masas pesa 3 en la media por masa
    g2 = np.array(["a", "a", "a", "b"])
    c2 = R.contraste(np.array([0.3, 0.3, 0.3, -0.1]), g2, n_boot=200)
    assert abs(c2["dif_masa"] - 0.2) < 1e-12 and abs(c2["dif_pac"] - 0.1) < 1e-12 and c2["gana_primero"] == 1 and c2["gana_segundo"] == 1
