import numpy as np

from pseudomass.descartados.autonomo import r2_dice_iou as R

# 2 imagenes: la 0 con 2 masas, la 1 con 1 masa y otra sin detecciones.
N = [2, 1]
# detecciones de centro: (imagen, masa, puntuacion, IoU, Dice)
I = np.array([0, 0, 0, 1])
M = np.array([0, 0, 1, 0])
S = np.array([0.9, 0.5, 0.7, 0.4])
U = np.array([0.05, 0.60, 0.30, 0.80])
D = np.array([0.80, 0.60, 0.50, 0.90])


def test_centro_toma_la_de_mayor_puntuacion():
    assert np.allclose(R.dice_por_masa(N, I, M, S, U, D, "centro"), [0.80, 0.50, 0.90])


def test_estricto_cuenta_cero_si_la_de_mayor_puntuacion_no_alcanza_el_iou():
    # masa 0 de la imagen 0: la de mayor puntuacion tiene IoU 0,05 -> 0 con t = 0,1 aunque otra detecta con IoU 0,60
    assert np.allclose(R.dice_por_masa(N, I, M, S, U, D, "estricto", 0.1), [0.0, 0.50, 0.90])
    assert np.allclose(R.dice_por_masa(N, I, M, S, U, D, "estricto", 0.5), [0.0, 0.0, 0.90])


def test_entre_elige_la_mejor_puntuada_con_iou_suficiente():
    assert np.allclose(R.dice_por_masa(N, I, M, S, U, D, "entre", 0.1), [0.60, 0.50, 0.90])
    assert np.allclose(R.dice_por_masa(N, I, M, S, U, D, "entre", 0.5), [0.60, 0.0, 0.90])


def test_masa_sin_deteccion_vale_cero_en_todos_los_modos():
    m = R.todos_los_modos([1, 1], np.array([0]), np.array([0]), np.array([0.9]), np.array([0.7]), np.array([0.8]))
    assert all(np.allclose(v, [0.8, 0.0]) for v in m.values())


def test_el_estricto_nunca_supera_al_centro_y_la_cota_no_baja_del_estricto():
    rng = np.random.default_rng(0)
    n = [3, 2, 4]
    i = rng.integers(0, 3, 40)
    m = np.array([rng.integers(0, n[a]) for a in i])
    s, u, d = rng.random(40), rng.random(40), rng.random(40)
    modos = R.todos_los_modos(n, i, m, s, u, d)
    for t in ("0.1", "0.5"):
        assert (modos[f"estricto_{t}"] <= modos["centro"] + 1e-12).all()
        assert (modos[f"entre_{t}"] >= 0).all()
    assert modos["estricto_0.5"].mean() <= modos["estricto_0.1"].mean() + 1e-12


def test_tasa_de_hallazgo():
    assert abs(R.tasa_hallazgo(N, I, M, S, U, None) - 1.0) < 1e-12
    assert abs(R.tasa_hallazgo(N, I, M, S, U, 0.1) - 2 / 3) < 1e-12  # solo la masa (0,0) tiene su mejor deteccion con IoU 0,05


def test_ic_bootstrap_es_reproducible_y_contiene_la_media():
    rng = np.random.default_rng(1)
    v = rng.random(60)
    g = np.repeat(np.arange(20), 3)
    a, b = R.ic_bootstrap(v, g, n_boot=500), R.ic_bootstrap(v, g, n_boot=500)
    assert a == b and a["n_pacientes"] == 20 and a["n_masas"] == 60
    assert a["ic95_masa"][0] <= a["media_masa"] <= a["ic95_masa"][1]
    assert abs(a["media_masa"] - v.mean()) < 1e-12


def test_pacientes_por_masa():
    assert list(R.pacientes_por_masa([2, 0, 1], ["a", "b", "c"])) == ["a", "a", "c"]


# --- `--rol test`: misma guarda unica que `evaluar_seg` y `prueba_unica` (nunca se crea el archivo real) ---------------------------
def _bloquear(tmp_path, monkeypatch):
    import pytest  # noqa: F401
    from pseudomass.evaluacion import roles as RL

    monkeypatch.setattr(RL, "ARCHIVO", tmp_path / "PRUEBA_DESBLOQUEADA")
    monkeypatch.setattr(RL, "_ROL", "val")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    return RL


def test_calcular_con_rol_test_aborta_sin_el_archivo_de_desbloqueo(tmp_path, monkeypatch):
    import pytest

    RL = _bloquear(tmp_path, monkeypatch)
    salida = tmp_path / "salida"
    with pytest.raises(RL.ErrorPruebaBloqueada):
        R.main(["calcular", "--sistema", "campeon", "--regla", "cbis", "--cesm", str(tmp_path), "--rol", "test",
                "--congelado", str(tmp_path / "c.json"), "--ref", str(tmp_path / "test"), "--out", str(salida)])
    assert not salida.exists() and not RL.ARCHIVO.exists()  # abortó antes de crear carpetas o leer datos; el archivo no se creó
    assert RL.cbis() == "val"


def test_resumir_con_rol_test_aborta_sin_el_archivo_de_desbloqueo(tmp_path, monkeypatch):
    import pytest

    RL = _bloquear(tmp_path, monkeypatch)
    with pytest.raises(RL.ErrorPruebaBloqueada):
        R.main(["resumir", "--rol", "test", "--raiz", str(tmp_path), "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists()


def test_rol_test_desbloqueado_exige_congelado_y_ref_antes_de_leer_datos(tmp_path, monkeypatch):
    import pytest

    RL = _bloquear(tmp_path, monkeypatch)
    RL.ARCHIVO.write_text("")  # archivo temporal de la prueba, en tmp_path
    with pytest.raises(SystemExit):
        R.main(["calcular", "--sistema", "campeon", "--regla", "cbis", "--cesm", str(tmp_path), "--rol", "test", "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists()


def test_nombres_de_las_bases_segun_el_rol():
    assert R.bases_de("val") == R.BASES == {"cbis": "cbis_val", "tompei": "tompei_val_ext", "cesm": "cesm_val_ext"}
    assert R.bases_de("test")["tompei"] == "tompei_test_ext"
