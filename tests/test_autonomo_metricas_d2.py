"""D2 (16/11): metricas estandar de la prueba unica, con casos sinteticos de respuesta conocida.

Sensibilidad a 0,75 FP/img, acierto por IoU >= 0,1 (Garrucho et al. 2022), AUC de la FROC en [0, 1] FP/img, HD95 e IoU de mascaras
de las masas halladas.
"""
import numpy as np
import pytest

from pseudomass.evaluacion import evaluar_seg as S
from pseudomass.evaluacion import prueba_unica as P
from pseudomass.deteccion import detector as D

GT = np.array([[0.0, 0.0, 10.0, 10.0]], np.float32)


def _preds_dos_imagenes():
    """2 imagenes, 1 masa cada una. Imagen 0: acierto 0,9 y FP 0,7. Imagen 1: acierto 0,5 y FP 0,3."""
    lejos = [100.0, 100.0, 110.0, 110.0]
    return ([{"boxes": np.array([[0, 0, 10, 10], lejos], np.float32), "scores": np.array([0.9, 0.7], np.float32)},
             {"boxes": np.array([[0, 0, 10, 10], lejos], np.float32), "scores": np.array([0.5, 0.3], np.float32)}], [GT, GT])


def test_sensibilidad_en_075_fp_por_imagen():
    preds, gts = _preds_dos_imagenes()
    t = S.froc_puntos(preds, gts, "center")
    # N = 2: 0,25 FP/img -> 0 FP permitidos (umbral 0,7: solo la masa de 0,9); 0,5 y 0,75 -> 1 FP (umbral 0,3: las dos); ver sensitivity_at
    assert t["0.25"] == 0.5 and t["0.5"] == 1.0 and t["0.75"] == 1.0 and t["1.0"] == 1.0
    assert list(t) == ["0.25", "0.5", "0.75", "1.0", "2.0", "4.0"]
    # 4 imagenes, un FP por imagen (0,9 / 0,8 / 0,6 / 0,2) y aciertos 0,95 / 0,85 / 0,55 / 0,15: a 0,75 FP/img (3 FP permitidos, umbral 0,2) pasan 3 de 4
    lejos = np.array([[100, 100, 110, 110]], np.float32)
    p4 = [{"boxes": np.concatenate([[[0, 0, 10, 10]], lejos]).astype(np.float32), "scores": np.array([s, f], np.float32)}
          for s, f in ((0.95, 0.9), (0.85, 0.8), (0.55, 0.6), (0.15, 0.2))]
    t4 = S.froc_puntos(p4, [GT] * 4, "center")
    assert (t4["0.25"], t4["0.5"], t4["0.75"], t4["1.0"]) == (0.5, 0.5, 0.75, 1.0)


def test_criterio_iou_01_acepta_lo_que_el_centro_y_iou_05_rechazan():
    # caja desplazada: centro (11, 5) fuera de la masa; IoU = 40 / (100 + 100 - 40) = 0,25
    pred = np.array([[6, 0, 16, 10]], np.float32)
    assert not D.hit_matrix(pred, GT, "center")[0, 0]
    assert D.hit_matrix(pred, GT, "iou10")[0, 0] and not D.hit_matrix(pred, GT, "iou50")[0, 0]
    # IoU 0,0069: ni siquiera 0,1
    assert not D.hit_matrix(np.array([[8, 8, 30, 30]], np.float32), GT, "iou10")[0, 0]
    # el criterio entra en la FROC y en el resumen del detector
    p = [{"boxes": pred, "scores": np.array([0.8], np.float32)}]
    assert D.froc_table(p, [GT], "iou10", (1.0,))[1.0] == 1.0 and D.froc_table(p, [GT], "center", (1.0,))[1.0] == 0.0
    m = S.metricas_detector(p, [GT], 0.5)
    assert m["sens_iou10"]["0.75"] == 1.0 and m["sens_centro"]["0.75"] == 0.0 and m["sens_iou50"]["0.75"] == 0.0


def test_auc_de_la_froc_en_0_1_respuesta_conocida():
    preds, gts = _preds_dos_imagenes()
    # S_0 = 0,5 en [0; 0,5) y S_1 = 1 en [0,5; 1): area 0,75
    assert D.froc_auc(preds, gts, "center") == pytest.approx(0.75)
    # sin falsas alarmas la sensibilidad es la de los aciertos en todo el eje: AUC = fraccion hallada, sea cual sea el recorte
    sin_fp = [{"boxes": np.array([[0, 0, 10, 10]], np.float32), "scores": np.array([0.9], np.float32)}] * 2 + [
        {"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32)}]
    gts3 = [GT, GT, np.array([[50, 50, 60, 60]], np.float32)]  # la tercera no se halla
    for tope in (1.0, 0.5, 0.3):
        assert D.froc_auc(sin_fp, gts3, "center", tope) == pytest.approx(2 / 3)
    # detector perfecto -> 1; detector que no acierta nada -> 0
    assert D.froc_auc(sin_fp[:2], [GT, GT], "center") == pytest.approx(1.0)
    assert D.froc_auc([{"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32)}], [GT], "center") == 0.0
    # tres criterios en el resumen del detector, en [0, 1]
    a = S.metricas_detector(preds, gts, 0.5)["auc_froc01"]
    assert set(a) == {"center", "iou10", "iou50"} and a["center"] == pytest.approx(0.75)


def test_auc_ponderada_equivale_a_duplicar_pacientes():
    rng = np.random.default_rng(1)
    gt_best, fp = rng.random(7), rng.random(20)
    gt_best[2] = -np.inf  # una masa no hallada
    w_m, w_f = rng.integers(1, 4, 7).astype(float), rng.integers(1, 4, 20).astype(float)
    pond = D.froc_ponderado(gt_best, fp, w_m, w_f, 9.0, (0.25, 0.75, 1.0))
    dup = D.froc_ponderado(np.repeat(gt_best, w_m.astype(int)), np.repeat(fp, w_f.astype(int)), np.ones(int(w_m.sum())), np.ones(int(w_f.sum())),
                           9.0, (0.25, 0.75, 1.0))
    assert pond["auc"] == pytest.approx(dup["auc"]) and pond["sens"] == pytest.approx(dup["sens"])
    # con pesos 1 la sensibilidad coincide con `sensitivity_at`
    uno = D.froc_ponderado(gt_best, fp, np.ones(7), np.ones(20), 5.0, (0.25, 0.75, 1.0, 4.0))["sens"]
    for f, v in uno.items():
        assert v == pytest.approx(D.sensitivity_at(gt_best, fp, 5, f))


def _cuadrado(lado, y0, x0, n=64):
    m = np.zeros((n, n), bool)
    m[y0:y0 + lado, x0:x0 + lado] = True
    return m


def test_hd95_e_iou_de_mascaras():
    objetivo = _cuadrado(30, 5, 5)   # [5, 35)
    iguales = S.contorno(np.stack([objetivo]).astype(float), np.stack([objetivo]))
    assert iguales["iou"][0] == 1.0 and iguales["hd95"][0] == 0.0 and iguales["bf1"][0] == 1.0
    # cuadrado concentrico de 20 px: IoU = 400 / 900; los bordes distan 5 px, salvo cerca de las esquinas del exterior (7,07 y 6,40 px)
    interior = _cuadrado(20, 10, 10)
    r = S.contorno(np.stack([interior]).astype(float), np.stack([objetivo]))
    assert r["iou"][0] == pytest.approx(400 / 900) and r["hd95"][0] == pytest.approx(np.sqrt(41))
    # desplazado 4 px en x: IoU = 16*20 / (2*400 - 320) = 2/3
    d = S.contorno(np.stack([_cuadrado(20, 10, 14)]).astype(float), np.stack([_cuadrado(20, 10, 10)]))
    assert d["iou"][0] == pytest.approx(2 / 3) and 0 < d["hd95"][0] <= 4.0 * 1.0001
    # prediccion vacia: IoU 0 y HD95 = diagonal de la ventana
    v = S.contorno(np.zeros((1, 64, 64)), np.stack([objetivo]))
    assert v["iou"][0] == 0.0 and v["hd95"][0] == pytest.approx(np.hypot(64, 64))


def test_dice_top_distingue_no_hallada_de_cero():
    golpes = [{"i": 0, "masa": 0, "score": 0.4}, {"i": 0, "masa": 0, "score": 0.9}, {"i": 1, "masa": 0, "score": 0.5}]
    vals = np.array([0.1, 0.7, 0.3])
    assert S.dice_top([1, 1, 1], golpes, vals).tolist() == [0.7, 0.3, 0.0]   # la de mayor puntuacion, no la mejor; no hallada = 0
    v = S.dice_top([1, 1, 1], golpes, vals, vacio=np.nan)
    assert v[:2].tolist() == [0.7, 0.3] and np.isnan(v[2])


def test_ic_media_ignora_nan_y_remuestrea_pacientes():
    v = np.array([1.0, 3.0, np.nan, 5.0, 7.0, np.nan])
    g = np.array(["a", "a", "b", "c", "c", "d"])
    r = P.ic_media(v, g, n=2000)
    assert r["media"] == pytest.approx(4.0) and r["mediana"] == pytest.approx(4.0) and r["n"] == 4
    assert 1.0 <= r["ic95"][0] <= 4.0 <= r["ic95"][1] <= 7.0
    assert np.isnan(P.ic_media(np.full(3, np.nan), np.array(list("abc")))["media"])


def test_froc_con_ic_cubre_la_cifra_puntual_y_cuadra_con_la_serie_completa():
    preds, gts = _preds_dos_imagenes()
    z = S.froc_crudo(preds, gts, ["p0", "p1"]) | {"grupos_cascada": np.array(["p0", "p1"])}
    r = P.froc_con_ic(z, "center", (0.25, 0.75, 1.0), n=300)
    assert r["auc01"]["valor"] == pytest.approx(0.75) and r["sens"]["0.25"]["valor"] == 0.5 and r["sens"]["0.75"]["valor"] == 1.0
    for v in (r["auc01"], r["sens"]["0.75"]):
        assert v["ic95"][0] <= v["valor"] + 1e-9 and v["ic95"][1] >= v["valor"] - 1e-9
    assert P.froc_con_ic({"hallada": 1}, "center", (1.0,)) is None   # npz antiguo sin insumos de la FROC


def test_tabla_base_y_markdown_con_las_metricas_nuevas():
    from tests.test_autonomo_prueba_unica import _corrida  # noqa: PLC0415

    rng = np.random.default_rng(3)
    z, j = {}, {}
    for det, regla in P.CORRIDAS:
        z[(det, regla)], j[(det, regla)] = _corrida(rng, 40, 0.6)
        preds, gts = (x * 20 for x in _preds_dos_imagenes())   # 40 imagenes de 1 masa, como las 40 masas de `_corrida`
        z[(det, regla)].update(S.froc_crudo(preds, gts, [f"p{i // 2}" for i in range(40)]))
        j[(det, regla)]["detector"] = S.metricas_detector(preds, gts, 0.5)
    t = P.tabla_base(z, j)
    f = t["sistemas"]["candidato|propio"]
    assert f["iou_halladas"]["n"] == int(z[("ev10", "propio")]["hallada"].sum()) and f["hd95_halladas"]["media"] > 0
    assert f["iou_halladas"]["ic95"][0] <= f["iou_halladas"]["media"] <= f["iou_halladas"]["ic95"][1]
    md = P.a_markdown({"cbis_val": t}, {"rol": "val", "fecha": "x", "git_head": "abc"})
    for texto in ("IoU halladas", "HD95 halladas, px", "IoU10 0.75", "AUC IoU10", "Sens. 0,75 FP/img", "AUC FROC en [0, 1]"):
        assert texto in md, texto
