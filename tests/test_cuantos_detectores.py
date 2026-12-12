import json

from pseudomass.estudios import cuantos_detectores as Q


def test_subconjuntos_deterministas_distintos_y_del_tamano_pedido():
    s = Q.subconjuntos()
    assert s == Q.subconjuntos() and len(s) == 35
    for nombre, m in s.items():
        assert len(m) == int(nombre[1:].split("_")[0]) == len(set(m)) and set(m) <= set(Q.E_V10)
    for k in (2, 4, 6):
        grupo = [tuple(m) for n, m in s.items() if n.startswith(f"k{k}_")]
        assert len(grupo) == len(set(grupo)) == 8
    assert sorted(m[0] for n, m in s.items() if n.startswith("k1_")) == sorted(Q.E_V10)


def test_resumen_agrupa_por_tamano(tmp_path):
    f = lambda s, d: {"sens": s, "dice_top": d, "dif_top": {"dif": d - 0.6, "ic95": [0, 0]}, "fp_img": 1.0}  # noqa: E731
    (tmp_path / "c.json").write_text(json.dumps({"resultados": {"tompei_val_ext": {
        "campeon|propio": {"sens": 0.7, "dice_top": 0.6, "fp_img": 1.0}, "k1_00|propio": f(0.8, 0.64), "k1_01|propio": f(0.9, 0.66), "k10_00|propio": f(0.95, 0.7)}}}))
    r = Q.resumen([tmp_path / "c.json"])["tompei_val_ext"]["propio"]
    assert abs(r[1]["dice_top"][0] - 0.65) < 1e-9 and r[1]["sens"][4] == 2 and r[10]["dif_top"][0] == 0.7 - 0.6
