import json

import numpy as np
import pytest

from pseudomass.evaluacion import prueba_unica as P
from pseudomass.evaluacion import roles as R


def _corrida(rng, n, base, extra=0.0):
    hall = rng.random(n) < 0.8
    z = {"hallada": hall, "grupos_cascada": np.array([f"p{i // 2}" for i in range(n)])}
    for m, d in (("campeon", 0.0), (P.CONJUNTO, 0.05), (P.SEG[0], 0.04), (P.SEG[1], 0.06)):
        v = np.clip(base + d + extra + 0.1 * rng.standard_normal(n), 0, 1) * hall
        z[f"cascada__{m}"], z[f"cascada_top__{m}"], z[f"bf1_top__{m}"] = v, v * 0.95, v * 0.5
        z[f"iou_top__{m}"], z[f"hd95_top__{m}"] = np.where(hall, v * 0.8, np.nan), np.where(hall, 20 - 10 * v, np.nan)
    det = {"sens_centro": {"1.0": 0.8}, "sens_iou50": {"1.0": 0.7}, "punto_operativo": {"sens": 0.8, "fp_img": 1.0}, "mAP50": 0.6, "mAP50_95": 0.3}
    return z, {"detector": det}


def test_tabla_base_diferencias_pareadas_y_markdown():
    rng = np.random.default_rng(0)
    z, j = {}, {}
    for det, regla in P.CORRIDAS:
        z[(det, regla)], j[(det, regla)] = _corrida(rng, 60, 0.6, 0.1 if det == "ev10" else 0.0)
    t = P.tabla_base(z, j)
    assert t["n_masas"] == 60 and t["n_pacientes"] == 30
    s = t["sistemas"]
    reg = t["diferencias"]["registrada: candidato(propio) - campeon(cbis)"]
    assert reg["dif"] == pytest.approx(s["candidato|propio"]["dice_top"] - s["campeon|cbis"]["dice_top"])
    assert reg["ic95"][0] <= reg["dif"] <= reg["ic95"][1]
    # descomposicion: (i) + (ii) = candidato - campeon a igualdad de regla
    for regla in ("cbis", "propio"):
        d = t["diferencias"]
        assert d[f"(i) detector ({regla}): intermedio - campeon"]["dif"] + d[f"(ii) segmentador ({regla}): candidato - intermedio"]["dif"] == \
            pytest.approx(d[f"igual regla ({regla}): candidato - campeon"]["dif"])
    assert t["semillas_sam_propio"]["min"] <= t["semillas_sam_propio"]["media"] <= t["semillas_sam_propio"]["max"]
    md = P.a_markdown({"cbis_val": t}, {"rol": "val", "fecha": "x", "git_head": "abc"})
    assert "candidato" in md and "(ii) segmentador (propio)" in md and "IoU50 1.0" in md


def test_tabla_de_prueba_exige_desbloqueo(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "ARCHIVO", tmp_path / "PRUEBA_DESBLOQUEADA")
    monkeypatch.setattr(R, "_ROL", "val")
    with pytest.raises(R.ErrorPruebaBloqueada):
        P.main(["tabla", "--out", str(tmp_path), "--rol", "test"])


def test_verificar_detecta_un_archivo_cambiado(tmp_path, monkeypatch):
    f = tmp_path / "pesos.pt"
    f.write_bytes(b"abc")
    monkeypatch.setattr(P, "archivos_congelados", lambda out: {"x": f})
    monkeypatch.setattr(P, "CORRIDAS", [])
    P.congelar(tmp_path, tmp_path / "c.json")
    assert json.loads((tmp_path / "c.json").read_text())["sha256"]["x"]["sha256"] == P.sha256(f)
    assert P.verificar(tmp_path, tmp_path / "c.json") == []
    f.write_bytes(b"abd")
    assert any("cambio x" in m for m in P.verificar(tmp_path, tmp_path / "c.json"))
