"""Pruebas rapidas (sin GPU ni datos) del Dice de cascada en validacion."""
import numpy as np
import pytest

from pseudomass.evaluacion import cascada_val as C


def test_exigir_val_rechaza_prueba():
    C.exigir_val([{"role": "val"}, {"role": "val"}])
    with pytest.raises(C.ErrorPrueba):
        C.exigir_val([{"role": "val"}, {"role": "test"}])
    with pytest.raises(C.ErrorPrueba):
        C.exigir_val([{"role": "train"}])


class _Falso(C.CascadaVal):
    """Cascada con datos sinteticos; permite probar las guardas sin disco ni GPU."""

    def __init__(self, roles):
        super().__init__()
        self._datos = {"val": __import__("pandas").DataFrame({"role": roles, "image_id": range(len(roles))}), "gts": []}


def test_evaluar_rechaza_filas_de_prueba_y_otro_tamano():
    with pytest.raises(C.ErrorPrueba):
        C.evaluar_cascada_val([np.zeros((0, 4))], [np.zeros(0)], cache=_Falso(["test"]))
    with pytest.raises(C.ErrorPrueba):  # 361 imagenes de prueba no cuadran con 2 de validacion
        C.evaluar_cascada_val([np.zeros((0, 4))] * 3, [np.zeros(0)] * 3, cache=_Falso(["val", "val"]))


def test_cargar_npz_solo_lee_val(tmp_path):
    ruta = tmp_path / "p.npz"
    np.savez(ruta, val_0_boxes=np.ones((1, 4)), val_0_scores=np.ones(1), val_1_boxes=np.zeros((0, 4)),
             val_1_scores=np.zeros(0), test_0_boxes=np.full((1, 4), 9.0), test_0_scores=np.ones(1))
    b, s = C.cargar_npz_val(ruta)
    assert len(b) == len(s) == 2 and b[0].max() == 1.0


def test_dice_binario_coincide_con_contour_metrics():
    from pseudomass.segmentacion import seg_lab

    rng = np.random.default_rng(0)
    a, b = rng.random((64, 64)) > 0.6, rng.random((64, 64)) > 0.6
    assert C.dice_binario(a, b) == pytest.approx(seg_lab.contour_metrics(a, b)["dice"])
    assert C.dice_binario(np.zeros((4, 4), bool), np.zeros((4, 4), bool)) == 1.0


def test_umbral_a_1fp_por_imagen():
    # 4 imagenes, una masa cada una (caja 0-10); FP con puntuaciones conocidas.
    gts = [np.array([[0, 0, 10, 10]], np.float32)] * 4
    verdaderas = [0.9, 0.8, 0.7, 0.2]
    falsas = [[0.6, 0.5], [0.4], [0.3], [0.1]]
    preds = [{"boxes": np.array([[1, 1, 9, 9]] + [[50, 50, 60, 60]] * len(f), np.float32),
              "scores": np.array([v] + f, np.float32)} for v, f in zip(verdaderas, falsas)]
    umbral, sens, n = C.umbral_a_fp(preds, gts, 1.0)
    # FP ordenados: .6 .5 .4 .3 .1 ; se permiten 4 -> el quinto (0.1) es el umbral
    assert umbral == pytest.approx(0.1) and n == 4
    assert sens[1.0] == 1.0  # todas las verdaderas superan 0.1
    umbral2, sens2, _ = C.umbral_a_fp(preds, gts, 0.25)  # 1 FP permitido -> umbral 0.5
    assert umbral2 == pytest.approx(0.5) and sens2[0.25] == 0.75
    assert C.umbral_a_fp(preds, gts, 10.0)[0] == 0.0  # menos FP de los permitidos


def test_dice_por_masa_maximo_y_cero_si_no_hallada():
    gts = [np.array([[0, 0, 10, 10], [20, 20, 30, 30]], np.float32), np.array([[0, 0, 5, 5]], np.float32)]
    preds = [{"boxes": np.array([[1, 1, 9, 9], [2, 2, 8, 8], [100, 100, 110, 110]], np.float32),
              "scores": np.array([0.9, 0.8, 0.7], np.float32)},
             {"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32)}]
    dets = C.asignar_detecciones(preds, gts, 0.0)
    assert [d["masa"] for d in dets] == [0, 0, -1]
    # mascaras sinteticas: la segunda deteccion segmenta mejor
    gt = np.zeros((32, 32), bool); gt[8:24, 8:24] = True
    mala = np.zeros_like(gt); mala[8:24, 8:16] = True          # dice 2*128/(128+256)=0.667
    buena = gt.copy()                                           # dice 1
    dets[0]["dice"], dets[1]["dice"] = C.dice_binario(mala, gt), C.dice_binario(buena, gt)
    tabla = C.tabla_masas(gts, dets[:2])
    assert list(tabla.hallada) == [True, False, False]
    assert tabla.dice.tolist() == pytest.approx([1.0, 0.0, 0.0])
    todas, halladas = C.resumen_masas(tabla)
    assert todas == pytest.approx(1 / 3) and halladas == pytest.approx(1.0)


class _FalsoSeg(C.CascadaVal):
    """Cascada sintetica con segmentador falso: la probabilidad es un cuadrado central (Dice 1 con el objetivo)."""

    def __init__(self, roles, gts):
        import pandas as pd

        super().__init__()
        self._datos = {"val": pd.DataFrame({"role": roles, "image_id": [f"im{i}" for i in range(len(roles))]}),
                       "gts": gts}
        self.pedidos = []

    def probabilidades(self, pedidos, contexto, tta):
        self.pedidos += [i for i, _ in pedidos]
        p = np.zeros((64, 64), np.float32)
        p[16:48, 16:48] = 1.0
        return [p] * len(pedidos), [p > 0.5] * len(pedidos)


def _caso_indices():
    gts = [np.array([[0, 0, 10, 10]], np.float32)] * 4
    verdaderas = [0.9, 0.8, 0.7, 0.2]
    falsas = [[0.6, 0.5], [0.4], [0.3], [0.1]]
    boxes = [np.array([[1, 1, 9, 9]] + [[50, 50, 60, 60]] * len(f), np.float32) for f in falsas]
    scores = [np.array([v] + f, np.float32) for v, f in zip(verdaderas, falsas)]
    return gts, boxes, scores


def test_indices_fija_umbral_y_dice_solo_en_el_subconjunto():
    gts, boxes, scores = _caso_indices()
    cv = _FalsoSeg(["val"] * 4, gts)
    # completo: umbral 0.1 (quinto FP), halla las 4 masas
    r = C.evaluar_cascada_val(boxes, scores, cache=cv)
    assert r["umbral"] == pytest.approx(0.1) and r["n_imagenes"] == 4 and r["n_halladas"] == 4
    # subconjunto {1, 3}: FP .4 y .1 -> con 2 imagenes se permiten 2 FP -> el tercero no existe: umbral 0.0
    cv.pedidos.clear()
    s = C.evaluar_cascada_val(boxes, scores, cache=cv, indices=[1, 3])
    assert s["n_imagenes"] == 2 and s["n_masas"] == 2 and s["umbral"] == 0.0
    assert s["dice_todas"] == pytest.approx(1.0) and s["n_halladas"] == 2
    assert sorted(set(s["tabla"].i)) == [1, 3]            # posiciones globales
    assert sorted(set(cv.pedidos)) == [1, 3]              # el segmentador solo ve el subconjunto (indices globales)
    # subconjunto {0}: 1 imagen, 1 FP permitido; FP .6 .5 -> umbral = 0.5 (el 2.o) deja pasar la verdadera 0.9 y el FP .6
    u = C.evaluar_cascada_val(boxes, scores, cache=cv, indices=[0])
    assert u["umbral"] == pytest.approx(0.5) and u["n_imagenes"] == 1 and u["n_masas"] == 1


def test_indices_mantiene_guardas():
    gts, boxes, scores = _caso_indices()
    with pytest.raises(C.ErrorPrueba):  # filas de prueba: bloqueado aunque se pasen indices
        C.evaluar_cascada_val(boxes, scores, cache=_FalsoSeg(["val", "val", "test", "val"], gts), indices=[0, 1])
    cv = _FalsoSeg(["val"] * 4, gts)
    with pytest.raises(C.ErrorPrueba):  # el largo de las predicciones debe seguir siendo el de la validacion
        C.evaluar_cascada_val(boxes[:2], scores[:2], cache=cv, indices=[0, 1])
    for malos in ([], [0, 0], [4], [-1]):
        with pytest.raises(ValueError):
            C.evaluar_cascada_val(boxes, scores, cache=cv, indices=malos)


def _ventanas_falsas(job):  # a nivel de modulo para poder enviarla a otro proceso
    return [(np.zeros((4, 4), np.uint16), np.zeros((4, 4), bool)) for _ in job[1]]


def test_probabilidades_no_pierde_lo_pedido_si_supera_el_limite_de_cache(monkeypatch):
    """Regresion: 614 imagenes x 10 cajas > max_entradas daba KeyError al expulsar lo recien calculado."""
    from pseudomass.segmentacion import seg_lab

    class _Cv(C.CascadaVal):
        def __init__(self):
            super().__init__(max_entradas=3)
            self._datos = {"escala": np.ones(5)}
            self._modelo = object()

        def _trabajo(self, i, claves, contexto):
            return (i, [k[1] for k in claves])

    monkeypatch.setattr(seg_lab, "predict", lambda m, x, device, tta: np.arange(len(x), dtype=np.float32)[:, None, None] * np.ones((1, 4, 4)))
    cv = _Cv()
    cv.workers = 1
    cv._funcion_ventanas = _ventanas_falsas
    pedidos = [(i, np.array([0.0, 0, 1, 1]) + i) for i in range(5)]
    probs, tgts = cv.probabilidades(pedidos, 3.0, True)
    assert len(probs) == len(tgts) == 5 and len(cv._prob) == 3
