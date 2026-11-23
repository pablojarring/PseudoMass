"""Pruebas rapidas (sin GPU ni datos) del campeon sobre TOMPEI val_ext: guardas de la particion bloqueada y metricas."""
import numpy as np
import pandas as pd
import pytest

from massfeat.autonomo.externas import evaluar_campeon as E


def _indice(tmp_path, roles):
    filas = [{"image_id": f"D1-{i:04d}_L_MLO", "study_id": f"D1-{i:04d}", "role": r, "n_masses": i % 2, "laterality": "LEFT"}
             for i, r in enumerate(roles)]
    pd.DataFrame(filas).to_csv(tmp_path / "index.csv", index=False)


def test_exigir_val_ext_rechaza_todo_lo_que_no_es_val_ext():
    E.exigir_val_ext([{"role": "val_ext"}, {"role": "val_ext"}])
    for malo in ([{"role": "test_ext"}], [{"role": "val_ext"}, {"role": "test_ext"}], [{"role": "val"}], [{"role": "test"}],
                 [{"role": "train"}], []):
        with pytest.raises(E.ErrorPruebaExterna):
            E.exigir_val_ext(malo)
    with pytest.raises(E.ErrorPruebaExterna):  # tambien con DataFrame
        E.exigir_val_ext(pd.DataFrame({"role": ["val_ext", "test_ext"]}))


def test_cargar_filas_descarta_test_ext_y_falla_si_no_queda_val_ext(tmp_path):
    _indice(tmp_path, ["val_ext", "test_ext", "val_ext", "test_ext", "val_ext", "test_ext"])
    val = E.cargar_filas(tmp_path)
    assert set(val.role) == {"val_ext"} and len(val) == 3
    assert len(E.cargar_filas(tmp_path, limite=2)) == 2
    _indice(tmp_path, ["test_ext", "test_ext"])
    with pytest.raises(E.ErrorPruebaExterna):
        E.cargar_filas(tmp_path)


def test_predicciones_y_cascada_rechazan_filas_de_prueba_antes_de_leer_nada():
    filas = pd.DataFrame({"role": ["val_ext", "test_ext"], "image_id": ["a", "b"], "study_id": ["a", "b"],
                          "laterality": ["LEFT", "LEFT"], "scale": [0.5, 0.5]})
    with pytest.raises(E.ErrorPruebaExterna):
        E.predecir_miembro("frcnn:cualquiera", filas, cache="/no/existe")
    with pytest.raises(E.ErrorPruebaExterna):
        E.predecir_miembro("ultra:cualquiera", filas.to_dict("records"), cache="/no/existe")
    with pytest.raises(E.ErrorPruebaExterna):
        E.localizar_dicom(filas)
    with pytest.raises(E.ErrorPruebaExterna):
        E.CascadaExterna(filas, "/no/existe", {})
    with pytest.raises(E.ErrorPruebaExterna):
        E.evaluar(filas, [], None, None)


def test_cascada_externa_hereda_la_guarda_de_evaluar_cascada_val():
    from massfeat.autonomo import cascada_val as C

    class Falsa(E.CascadaExterna):
        def __init__(self):
            C.CascadaVal.__init__(self)
            self._datos = {"val": pd.DataFrame({"role": ["val_ext", "test_ext"], "image_id": ["a", "b"]}), "gts": []}

    with pytest.raises(E.ErrorPruebaExterna):
        C.evaluar_cascada_val([np.zeros((0, 4))] * 2, [np.zeros(0)] * 2, cache=Falsa())


def test_punto_operativo_cuenta_fp_y_sensibilidad():
    gts = [np.array([[0, 0, 10, 10]], np.float32), np.zeros((0, 4), np.float32), np.array([[0, 0, 10, 10]], np.float32)]
    preds = [{"boxes": np.array([[1, 1, 9, 9], [50, 50, 60, 60]], np.float32), "scores": np.array([0.9, 0.5], np.float32)},
             {"boxes": np.array([[5, 5, 9, 9]], np.float32), "scores": np.array([0.6], np.float32)},
             {"boxes": np.array([[1, 1, 9, 9]], np.float32), "scores": np.array([0.2], np.float32)}]
    r = E.punto_operativo(preds, gts, 0.5, [0, 1, 2])
    assert r["sens"] == pytest.approx(0.5) and r["fp_img"] == pytest.approx(2 / 3)
    solo = E.punto_operativo(preds, gts, 0.5, [0, 2])  # convencion CBIS: solo imagenes con masa
    assert solo["fp_img"] == pytest.approx(0.5)


def test_bootstrap_por_pacientes_cubre_el_valor_puntual():
    filas = pd.DataFrame({"study_id": ["p0", "p0", "p1", "p2"]})
    gts = [np.array([[0, 0, 10, 10]], np.float32)] * 3 + [np.zeros((0, 4), np.float32)]
    preds = [{"boxes": np.array([[1, 1, 9, 9]], np.float32), "scores": np.array([0.9], np.float32)},
             {"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32)}] + \
            [{"boxes": np.array([[1, 1, 9, 9]], np.float32), "scores": np.array([0.8], np.float32)},
             {"boxes": np.array([[1, 1, 9, 9]], np.float32), "scores": np.array([0.7], np.float32)}]
    tabla = pd.DataFrame({"i": [0, 1, 2], "hallada": [True, False, True], "dice": [0.8, 0.0, 0.6]})
    ic = E.bootstrap_pacientes({"tabla": tabla}, preds, gts, filas, 0.5, [0, 1, 2], n=200)
    assert ic["sens"][0] <= 2 / 3 <= ic["sens"][1]
    assert ic["dice_todas"][0] <= (0.8 + 0.6) / 3 <= ic["dice_todas"][1]
    assert ic["fp_img_todas"][1] >= 0.25
