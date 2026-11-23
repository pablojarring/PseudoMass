import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("inc_cesm", Path(__file__).resolve().parents[1] / "scripts" / "incertidumbre_cesm_20_11.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)


def test_calcular_con_npz_sintetico_y_npz_ausente(tmp_path):
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(10), 2).astype(str)
    z = {"grupos_cascada": g, "grupos_oraculo": g}
    for m in ("a_s1", "a_s2", "b_s1", "b_s2"):
        z[f"cascada_top__{m}"] = rng.random(20)
        z[f"oraculo_3__{m}"] = rng.random(20)
    (tmp_path / "e1").mkdir()
    np.savez(tmp_path / "e1" / "dice_por_masa_x.npz", **z)
    c = [("c1", tmp_path / "e1", ["a_s1", "a_s2"], ["b_s1", "b_s2"]), ("c2", tmp_path / "e2", ["a_s1"], ["b_s1"])]
    r = M.calcular(c, bases=("x",), series=("cascada_top",), n=200)
    assert r["c1|x|cascada_top"]["disponible"] and r["c1|x|cascada_top"]["n_pacientes"] == 10
    assert not r["c2|x|cascada_top"]["disponible"]
