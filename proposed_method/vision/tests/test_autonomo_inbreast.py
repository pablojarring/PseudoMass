import plistlib

import numpy as np

from massfeat.autonomo.externas import inbreast as X


def _roi(nombre, puntos):
    return {"Name": nombre, "Point_px": [f"({x:.6f}, {y:.6f})" for x, y in puntos]}


def test_leer_xml_y_mascara_solo_de_masas(tmp_path):
    f = tmp_path / "1.xml"
    cuadrado = [(2, 3), (10, 3), (10, 12), (2, 12)]
    f.write_bytes(plistlib.dumps({"Images": [{"ROIs": [_roi("Mass", cuadrado), _roi("Calcification", [(20, 20)]), _roi("Cluster", [(30, 30), (40, 30), (40, 40)])]}]}))
    rois = X.leer_xml(f)
    assert [n for n, _ in rois] == ["mass", "calcification", "cluster"]
    m = X.T.rasterizar(X.poligonos_masa(rois), (64, 64))
    assert m[5, 5] and m[12, 2] and not m[5, 20] and not m[35, 35]  # x es la columna, y la fila
    assert X.T.cajas_de_mascara(m) == [[2.0, 3.0, 11.0, 13.0]]
    assert X.leer_xml(tmp_path / "no_existe.xml") == []


def test_clasificar():
    p = np.zeros((4, 2))
    assert X.clasificar([("mass", p), ("spiculated region", p)]) == "masa"
    assert X.clasificar([]) == "normal"
    assert X.clasificar([("calcification", p[:1]), ("cluster", p)]) == "normal"
    assert X.clasificar([("asymmetry", p)]) == "excl_otro_hallazgo_sin_masa"
    assert X.clasificar([("mass", p[:2])]) == "excl_otro_hallazgo_sin_masa"  # "masa" de 2 puntos: no rasterizable
