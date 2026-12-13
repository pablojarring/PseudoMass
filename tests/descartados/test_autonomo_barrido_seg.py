"""Pruebas rapidas (sin GPU ni datos) del barrido de genes de segmentacion."""
import numpy as np
import pytest

from pseudomass.descartados.autonomo import barrido_seg as B


def test_rejilla_completa_y_defecto_primero():
    r = B.rejilla("exp005")
    assert len(r) == len(B.CONTEXTOS) * len(B.UMBRALES) * len(B.TTAS) * len(B.fuentes()) == 400
    assert B.clave(r[0]) == B.clave(B.DEFECTO)
    assert len({B.clave(c) for c in r}) == len(r)
    assert all(c["seg"] == "unetpp" for c in B.rejilla("unetpp"))
    assert {c["fuente"] for c in r} == {"campeon", "fused"}
    assert sum(c["fuente"] == "fused" for c in r) == 9 * 5 * 4 * 2


def test_bootstrap_por_paciente_remuestrea_pacientes_enteros():
    dif = np.array([0.2, 0.2, -0.1, 0.0, 0.1, 0.1])
    pac = np.array(["a", "a", "b", "c", "d", "d"])
    lo, hi, medias = B.bootstrap_pacientes(dif, pac, n_boot=500, semilla=1)
    assert lo <= dif.mean() <= hi
    assert medias.min() >= dif.min() and medias.max() <= dif.max()
    # misma semilla, mismo resultado
    assert B.bootstrap_pacientes(dif, pac, n_boot=500, semilla=1)[:2] == (lo, hi)
    # sin variabilidad: intervalo degenerado
    lo0, hi0, _ = B.bootstrap_pacientes(np.full(6, 0.05), pac, n_boot=100)
    assert lo0 == pytest.approx(0.05) and hi0 == pytest.approx(0.05)
