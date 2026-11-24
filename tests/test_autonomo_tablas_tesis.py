import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("tablas_tesis", Path(__file__).resolve().parents[1] / "scripts" / "documento" / "tablas_tesis.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)


def test_ic_por_paciente_media_y_pareado():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(100), 2).astype(str)
    a = rng.random(200)
    b = a + 0.05
    m = np.ones(200, bool)
    (ma, lo, hi), (mb, _, _), (md, dlo, dhi) = T._ic_por_paciente([a, b, b - a], g, m, n=500)
    assert abs(ma - a.mean()) < 1e-12 and lo < ma < hi
    assert abs(md - 0.05) < 1e-12 and dhi - dlo < 1e-9  # la diferencia es constante: IC de ancho cero


def test_ic_por_paciente_respeta_la_mascara():
    g = np.repeat(np.arange(60), 2).astype(str)
    x = np.where(np.arange(120) < 60, 1.0, 0.0)  # la primera mitad de los pacientes vale 1; la segunda, 0
    m = np.arange(120) < 60  # solo se promedian las masas de la primera mitad
    (media, lo, hi), = T._ic_por_paciente([x], g, m, n=300)
    assert media == 1.0 and lo == 1.0 and hi == 1.0


def test_boot_dif_signo():
    rng = np.random.default_rng(1)
    d, lo, hi = T._boot_dif(np.array([0.9, 0.88, 0.92]), np.array([0.6, 0.65, 0.7, 0.62]), rng)
    assert d > 0.2 and lo > 0
