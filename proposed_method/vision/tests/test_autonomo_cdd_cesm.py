import numpy as np
import pytest

from massfeat.autonomo.externas import cdd_cesm as X


def test_mascara_regiones_une_poligono_elipse_y_circulo():
    formas = [{"name": "polygon", "all_points_x": [2, 10, 10, 2], "all_points_y": [2, 2, 10, 10]},
              {"name": "circle", "cx": 30, "cy": 30, "r": 5}, {"name": "ellipse", "cx": 50, "cy": 20, "rx": 8, "ry": 3}]
    m = X.mascara_regiones(formas, (64, 64))
    assert m[5, 5] and m[30, 30] and m[20, 50] and m[20, 57] and not m[26, 50] and not m[0, 0]
    assert abs(int(m[20:41, 20:41].sum()) - np.pi * 25) < 12
    with pytest.raises(ValueError):
        X.mascara_regiones([{"name": "point", "cx": 1, "cy": 1}], (8, 8))


def test_clasificar_solo_acepta_casos_inequivocos():
    pol = [{"name": "polygon"}]
    normal, maligno = {"patologia": "Normal"}, {"patologia": "Malignant"}
    assert X.clasificar(maligno, True, False, "High density mass", pol) == "masa"
    assert X.clasificar(maligno, True, True, "High density mass", pol) == "excl_masa_con_otros_hallazgos"
    assert X.clasificar(maligno, True, False, "Mass$Benign macrocalcifications", pol) == "excl_masa_varios_hallazgos"
    assert X.clasificar(maligno, True, False, "IMLN ", pol) == "excl_ganglio_intramamario"
    assert X.clasificar(maligno, True, False, "Mass", []) == "excl_masa_sin_region"
    assert X.clasificar(maligno, True, False, "Mass", [{"name": "polyline"}]) == "excl_forma_no_admitida"
    assert X.clasificar(normal, False, False, "", []) == "normal"
    assert X.clasificar(normal, False, False, "", pol) == "excl_otros"  # "normal" con una region dibujada: no es negativa limpia
    assert X.clasificar(maligno, False, False, "", []) == "excl_otros"
