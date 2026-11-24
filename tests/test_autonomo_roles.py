"""Guarda unica de la prueba: sin `estado/PRUEBA_DESBLOQUEADA` ningun modulo puede pasar a rol `test`."""
import numpy as np
import pytest

from pseudomass.evaluacion import cascada_val as C
from pseudomass.evaluacion import evaluar_seg
from pseudomass.deteccion import factores_digital
from pseudomass.evaluacion import roles as R
from pseudomass.datos.externas import cdd_cesm
from pseudomass.evaluacion import campeon as E


@pytest.fixture
def bloqueada(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "ARCHIVO", tmp_path / "PRUEBA_DESBLOQUEADA")
    monkeypatch.setattr(R, "_ROL", "val")
    return tmp_path / "PRUEBA_DESBLOQUEADA"


def test_el_archivo_real_no_existe_y_el_rol_por_defecto_es_val():
    assert not R.ARCHIVO.exists() or R.ARCHIVO.name == "PRUEBA_DESBLOQUEADA"
    assert R.ARCHIVO.parts[-2:] == ("estado", "PRUEBA_DESBLOQUEADA")
    assert (R.cbis(), R.externo(), R.carpeta_pred()) == ("val", "val_ext", "pred")


def test_activar_test_sin_archivo_lanza(bloqueada):
    with pytest.raises(R.ErrorPruebaBloqueada):
        R.activar("test")
    assert R.cbis() == "val" and not R.en_prueba()
    with pytest.raises(ValueError):
        R.activar("train")
    with pytest.raises(C.ErrorPrueba):  # y las guardas siguen rechazando la prueba
        C.exigir_val([{"role": "test"}])
    with pytest.raises(E.ErrorPruebaExterna):
        E.exigir_val_ext([{"role": "test_ext"}])


def test_entradas_con_rol_test_lanzan_antes_de_leer_nada(bloqueada, tmp_path):
    with pytest.raises(R.ErrorPruebaBloqueada):
        evaluar_seg.main(["--exp", str(tmp_path), "--modelos", "m", "--out", str(tmp_path / "o"), "--rol", "test"])
    assert not (tmp_path / "o").exists()
    with pytest.raises(R.ErrorPruebaBloqueada):
        factores_digital.main(["predecir", "--out", str(tmp_path), "--rol", "test"])
    with pytest.raises(R.ErrorPruebaBloqueada):
        cdd_cesm.main(["predecir", "--out", str(tmp_path), "--rol", "test"])
    with pytest.raises(R.ErrorPruebaBloqueada):
        E.main(["--out", str(tmp_path), "--rol", "test"])
    with pytest.raises(RuntimeError):  # fundir un rol de prueba sin activar ni Platt congelado
        factores_digital.fundir_conjunto(["a"], tmp_path, "test_ext", None, platt={"a": (1.0, 0.0)})


def test_si_el_archivo_desaparece_el_rol_test_deja_de_valer(bloqueada):
    bloqueada.write_text("")
    assert R.activar("test") == "test" and R.externo() == "test_ext" and R.carpeta_pred() == "pred_test"
    bloqueada.unlink()
    with pytest.raises(R.ErrorPruebaBloqueada):
        R.cbis()


def test_con_archivo_el_rol_test_solo_admite_prueba(bloqueada, tmp_path):
    bloqueada.write_text("")
    R.activar("test")
    C.exigir_val([{"role": "test"}])
    E.exigir_val_ext([{"role": "test_ext"}])
    with pytest.raises(C.ErrorPrueba):  # un proceso, un rol: en prueba no se mezcla validacion
        C.exigir_val([{"role": "val"}, {"role": "test"}])
    with pytest.raises(E.ErrorPruebaExterna):
        E.exigir_val_ext([{"role": "val_ext"}])
    f = tmp_path / "p.npz"
    np.savez(f, val_0_boxes=np.zeros((1, 4)), val_0_scores=np.ones(1), test_0_boxes=np.zeros((2, 4)), test_0_scores=np.ones(2),
             test_1_boxes=np.zeros((0, 4)), test_1_scores=np.ones(0))
    assert [len(b) for b in C.cargar_npz_val(f)[0]] == [2, 0]
    assert E.ruta_pred(tmp_path).name == "pred_test_ext.npz" and E.ruta_rutas(tmp_path).name == "rutas_dicom_test_ext.json"
    R.activar("val")
    assert [len(b) for b in C.cargar_npz_val(f)[0]] == [1]
    assert E.ruta_pred(tmp_path).name == "pred_val_ext.npz" and E.ruta_rutas(tmp_path).name == "rutas_dicom.json"
