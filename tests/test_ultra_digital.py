import pandas as pd
import pytest

from pseudomass.estudios import ultra_digital as U


def test_lineas_yolo_normaliza_y_recorta():
    (linea,) = U.lineas_yolo([{"box": [100, 200, 300, 600]}], 0.5, 200, 400)
    assert linea == "0 0.500000 0.500000 0.500000 0.500000"
    (fuera,) = U.lineas_yolo([{"box": [-50, 0, 100, 100]}], 1.0, 200, 400)  # se recorta al borde de la imagen
    assert fuera.split()[1:] == ["0.250000", "0.125000", "0.500000", "0.250000"]
    assert U.lineas_yolo([], 1.0, 10, 10) == []


def test_vindr_test_nunca_entra():
    indice = pd.DataFrame({"role": ["train", "val", "test", "test"], "image_id": list("abcd")})
    assert set(U.filas_vindr(indice).image_id) == {"a", "b"}
    with pytest.raises(ValueError):
        U.filas_vindr(indice, roles=("train", "test"))


def test_solo_val_no_lee_test(tmp_path):
    import numpy as np

    datos = {f"{rol}|{i}|{v}|{k}": np.full((1, 4) if k == "boxes" else (1,), i + (100 if rol == "test" else 0), np.float32)
             for rol in ("val", "test") for i in range(3) for v in (0, 1) for k in ("boxes", "scores")}
    np.savez_compressed(tmp_path / "m.npz", **datos)
    val = U._solo_val(tmp_path / "m.npz")
    assert len(val) == 3 and len(val[0]) == 2 and float(val[2][1]["scores"][0]) == 2.0
