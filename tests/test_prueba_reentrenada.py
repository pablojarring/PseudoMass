"""Prueba de un sistema reentrenado (`pseudomass.evaluacion.prueba_reentrenada`, `scripts/sistema/evaluar_prueba.sh`), sin GPU."""
import numpy as np
import pytest

from pseudomass.config import REPO_ROOT
from pseudomass.evaluacion import prueba_reentrenada as PR
from pseudomass.evaluacion import prueba_unica as P
from pseudomass.evaluacion import roles as R

DOCUMENTO = REPO_ROOT / "resultados" / "experiments" / "exp064_e4_saml"


@pytest.fixture
def falso(tmp_path, monkeypatch):
    """Un peso y una linea base de mentira: `archivos` y `_linea_base` leen lo que el test deja en `estado`."""
    f = tmp_path / "pesos.pt"
    f.write_bytes(b"abc")
    estado = {"par": {k: 1.0 for k in PR.PARAMETROS},
              "val": {"val_0_boxes": np.array([[10.0, 10.0, 50.0, 50.0]], np.float32), "val_0_scores": np.array([0.9], np.float32)}}
    monkeypatch.setattr(PR, "archivos", lambda out: {"x": f})
    monkeypatch.setattr(PR, "_linea_base", lambda: (dict(estado["par"]), {k: v.copy() for k, v in estado["val"].items()}))
    monkeypatch.setattr(P, "CORRIDAS", [])
    return tmp_path, f, estado


def test_congelar_y_verificar(falso):
    out, f, estado = falso
    c = PR.congelar(out, out / "estado" / "c.json")
    assert c["sha256"]["x"]["sha256"] == P.sha256(f)
    assert PR.verificar(out, out / "estado" / "c.json") == []
    estado["val"]["val_0_boxes"] = estado["val"]["val_0_boxes"] + 0.1   # desvio de GPU al repetir la fusion: se admite
    assert PR.verificar(out, out / "estado" / "c.json") == []
    estado["val"]["val_0_boxes"] = estado["val"]["val_0_boxes"] + 2.0   # otra fusion: no
    assert any("boxes" in m for m in PR.verificar(out, out / "estado" / "c.json"))


def test_verificar_detecta_pesos_y_parametros_cambiados(falso):
    out, f, estado = falso
    PR.congelar(out, out / "c.json")
    f.write_bytes(b"abd")
    estado["par"]["alpha"] = 0.25
    mal = PR.verificar(out, out / "c.json")
    assert any("cambio x" in m for m in mal) and any("parametros" in m for m in mal)


def test_congelar_se_niega_si_la_prueba_ya_se_evaluo(falso):
    out = falso[0]
    (out / "test").mkdir()
    with pytest.raises(SystemExit):
        PR.congelar(out, out / "c.json")


def test_linea_base_cbis_exige_desbloqueo(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "ARCHIVO", tmp_path / "PRUEBA_DESBLOQUEADA")
    monkeypatch.setattr(R, "_ROL", "val")
    with pytest.raises(R.ErrorPruebaBloqueada):
        PR.linea_base_cbis(0)


def test_comparar_lee_las_cuatro_bases_del_documento():
    md = PR.comparar(DOCUMENTO, DOCUMENTO, "test", "tesis", "tesis")
    filas = [f for f in md.splitlines()[2:] if "IC 95" not in f]
    assert len(filas) == 4 * 6 and all(f.rstrip(" |").endswith("| 0,000") for f in filas)
    # cifras de la prueba que da el documento (TOMPEI-CMMD: 0,817 -> 0,905 de sensibilidad; +0,113 de Dice)
    assert "| TOMPEI-CMMD | Sensibilidad a 1 FP/img, linea base (IoU >= 0,1) | 0,817 |" in md
    assert "| TOMPEI-CMMD | Sensibilidad a 1 FP/img, sistema propuesto (IoU >= 0,1) | 0,905 |" in md
    assert "| TOMPEI-CMMD | Mejora del Dice (umbral de cada base) | 0,113 |" in md
    assert "| INbreast |" in md
