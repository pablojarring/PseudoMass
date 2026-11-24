"""Pruebas rapidas (sin GPU ni datos) de las piezas puras de la auditoria."""
import numpy as np
import pytest

from pseudomass.evaluacion import auditoria as A


def test_paciente_de_ids_de_cbis():
    assert A.paciente_de("Mass-Training_P_00001_LEFT_CC") == "P_00001"
    assert A.paciente_de("Mass-Test_P_00016_LEFT_MLO_1") == "P_00016"
    assert A.paciente_de("P_01234_RIGHT_CC") == "P_01234"
    with pytest.raises(ValueError):
        A.paciente_de("D1-0001_R_MLO")


def test_fugas_detecta_paciente_en_dos_roles():
    ids = ["Mass-Training_P_00001_LEFT_CC", "Mass-Test_P_00001_LEFT_MLO", "P_00002_LEFT_CC", "P_00002_LEFT_MLO"]
    pac = [A.paciente_de(i) for i in ids]
    assert A.fugas(pac, ["train", "test", "val", "val"]) == {"P_00001": ["test", "train"]}
    assert A.fugas(pac, ["train", "train", "val", "val"]) == {}


def test_pliegues_por_paciente_no_parten_pacientes():
    pac = np.array(["a", "a", "b", "c", "c", "c", "d", "e", "f", "g"])
    pl = A.pliegues_por_paciente(pac, 3, 0)
    assert set(pl) == {0, 1, 2}
    for p in set(pac):
        assert len(set(pl[pac == p])) == 1
    assert (pl == A.pliegues_por_paciente(pac, 3, 0)).all()  # determinista
    assert (pl != A.pliegues_por_paciente(pac, 3, 5)).any()


def test_ic_razon_y_diferencia():
    rng = np.random.default_rng(0)
    grupos = np.repeat(np.arange(50), 2)
    a = rng.random(100)
    r = A.ic_razon(a, np.ones(100), grupos, 500)
    assert r["valor"] == pytest.approx(a.mean()) and r["ic95"][0] < r["valor"] < r["ic95"][1] and r["n_grupos"] == 50
    d = A.ic_razon(a, np.ones(100), grupos, 500, num2=a - 0.1, den2=np.ones(100))
    assert d["valor"] == pytest.approx(0.1) and d["ic95"] == pytest.approx([0.1, 0.1])  # pareado: sin varianza
    solo = A.ic_razon(a * (a > 0.5), (a > 0.5).astype(float), grupos, 200)  # media condicionada (p. ej. halladas)
    assert solo["valor"] == pytest.approx(a[a > 0.5].mean())


def test_geometria_ventana_igual_que_cortar_ventanas_y_pegado_inverso():
    from pseudomass.evaluacion.cascada_val import cortar_ventanas, dice_binario

    alto, ancho = 900, 700
    yy, xx = np.mgrid[:alto, :ancho]
    union = (((yy - 420) / 60.0) ** 2 + ((xx - 330) / 45.0) ** 2 <= 1).astype(np.uint8)
    imagen = np.zeros((alto, ancho), np.float32)
    caja = (280.0, 355.0, 380.0, 490.0)  # contiene la elipse, algo descentrada
    (_, tgt), = cortar_ventanas(imagen, union, [caja], A.VENTANA, 3.0)
    top, left, side = A.geometria_ventana(caja, 3.0)
    assert side == int(round(135 * 3.0)) and top == int((355 + 490) // 2 - side // 2)
    lienzo = np.zeros((alto, ancho), bool)
    A.pegar_mascara(lienzo, tgt, top, left, side)
    assert dice_binario(lienzo, union > 0) > 0.97  # solo se pierde la interpolacion de ida y vuelta
    # una ventana que se sale de la imagen no rompe y se recorta
    lienzo2 = np.zeros((alto, ancho), bool)
    A.pegar_mascara(lienzo2, np.ones((512, 512), bool), -100, -100, 300)
    assert lienzo2[:150, :150].all() and not lienzo2[151:, :].any()
    A.pegar_mascara(lienzo2, np.zeros((512, 512), bool), 0, 0, 300)  # vacia: no hace nada


def test_dice_de_sumas():
    assert A.dice_de_sumas(5, 10, 10) == 0.5
    assert np.isnan(A.dice_de_sumas(0, 0, 0)) and A.dice_de_sumas(0, 0, 0, vacio=1.0) == 1.0


def _juguete():
    gts = [np.array([[0, 0, 10, 10]], np.float32)] * 4
    verdaderas = [0.9, 0.8, 0.7, 0.2]
    falsas = [[0.6, 0.5], [0.4], [0.3], [0.1]]
    preds = [{"boxes": np.array([[1, 1, 9, 9]] + [[50, 50, 60, 60]] * len(f), np.float32),
              "scores": np.array([v] + f, np.float32)} for v, f in zip(verdaderas, falsas)]
    return preds, gts


def test_umbral_fp_cuenta_el_fp_de_mas():
    preds, gts = _juguete()
    r = A.umbral_fp(preds, gts, 1.0)
    # se permiten 4 FP, pero `score >= umbral` acepta el quinto (el que fija el umbral): 1,25 FP/img
    assert r["umbral"] == pytest.approx(0.1) and r["fp_permitidos"] == 4 and r["fp_aceptados"] == 5
    assert r["fp_img_real"] == pytest.approx(1.25) and r["empates_en_umbral"] == 1
    assert r["sens_estricta"] == r["sens_mayor_igual"] == 1.0


def test_asignar_y_tabla_por_masa_max_frente_a_mayor_puntuacion():
    # una imagen, dos masas solapadas; la deteccion 0 (centro en las dos) y la 1 (solo en la masa 0)
    gts = [np.array([[0, 0, 10, 10], [4, 4, 14, 14]], np.float32)]
    preds = [{"boxes": np.array([[4, 4, 8, 8], [0, 0, 4, 4], [50, 50, 60, 60], [1, 1, 3, 3]], np.float32),
              "scores": np.array([0.9, 0.5, 0.8, 0.05], np.float32)}]
    dets = A.asignar(preds, gts, 0.1)
    assert [d["masas"] for d in dets] == [[0, 1], [0], []]  # la de 0.05 queda bajo el umbral
    for d, dice in zip(dets, (0.4, 0.8, 0.0)):
        d["dice"] = dice
    t = A.tabla_por_masa(gts, dets, "primera")  # como cascada_val: la deteccion 0 solo cuenta para la masa 0
    assert t.hallada.tolist() == [True, False] and t.dice_max.tolist() == [0.8, 0.0]
    assert t.dice_top.tolist() == [0.4, 0.0] and t.dice_media[0] == pytest.approx(0.6) and t.n_dets.tolist() == [2, 0]
    t2 = A.tabla_por_masa(gts, dets, "todas")
    assert t2.hallada.tolist() == [True, True] and t2.dice_max.tolist() == [0.8, 0.4]
    assert A.asignar(preds, gts, 0.1, "iou50")[0]["masas"] == []  # caja pequena: centro dentro pero IoU < 0,5


def test_geometria_aciertos():
    gts = [np.array([[10, 10, 30, 50]], np.float32)]
    preds = [{"boxes": np.array([[10, 10, 50, 50], [12, 12, 28, 48]], np.float32), "scores": np.array([0.9, 0.5], np.float32)}]
    g = A.geometria_aciertos(preds, gts, 0.1)
    assert len(g) == 1 and g.cociente_area[0] == pytest.approx(2.0) and g.dx_rel[0] == pytest.approx(0.5)
    assert g.iou[0] == pytest.approx(0.5) and g.iou_max[0] > 0.7  # la de mayor puntuacion no es la mejor caja


def test_resumir_anidada_optimismo():
    import pandas as pd

    filas = []
    for rep in range(2):
        for i in range(6):
            base = {"i": i, "masa": 0, "rep": rep, "pliegue": i % 2, "paciente": f"p{i // 2}", "umbral": 0.1, "fp_img_reservado": 1.0}
            filas.append(base | {"metodo": "en_muestra", "dice": 0.8, "hallada": True})
            filas.append(base | {"metodo": "platt_umbral", "dice": 0.8 if i else 0.0, "hallada": bool(i)})
    r = A.resumir_anidada(pd.DataFrame(filas), 200)["metodos"]
    assert r["en_muestra"]["dice_todas"]["valor"] == pytest.approx(0.8)
    assert r["en_muestra"]["optimismo_dice_todas"]["valor"] == pytest.approx(0.0)
    assert r["platt_umbral"]["optimismo_dice_todas"]["valor"] == pytest.approx(0.8 / 6)
    assert r["platt_umbral"]["optimismo_sens"]["valor"] == pytest.approx(1 / 6)


def test_rejilla_de_familias_es_la_de_fuse_run():
    assert len(A.REJILLA_FAMILIAS) == 21
    ns, ps = A._miembros_de(["frcnn:a", "ultra:yolo11l_s0", "ultra:rtdetr_x_s0"], "frcnn+yolo", 0.5)
    assert ns == ["frcnn:a", "ultra:yolo11l_s0"] and ps == {"frcnn:a": 1.0, "ultra:yolo11l_s0": 0.5}
