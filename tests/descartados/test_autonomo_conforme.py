"""Pruebas rapidas (sin datos reales) del control de riesgo conforme del umbral."""
import numpy as np
import pytest

from pseudomass.descartados.autonomo import conforme as K
from pseudomass.evaluacion import cascada_val as C


def _sintetico(n_pac=40, seed=0):
    """Una imagen por paciente (algunas con 2 masas); la masa se halla con puntuacion U(0,1)."""
    rng = np.random.default_rng(seed)
    preds, gts, pac = [], [], []
    for p in range(n_pac):
        m = 1 + (p % 3 == 0)
        g = np.array([[100 * j, 0, 100 * j + 50, 50] for j in range(m)], np.float32)
        boxes = [[100 * j + 20, 20, 100 * j + 30, 30] for j in range(m)]  # centro dentro de la masa j
        scores = list(rng.uniform(0.2, 1.0, m))
        for _ in range(5):  # falsos positivos lejos de las masas
            boxes.append([1000, 1000, 1010, 1010]); scores.append(rng.uniform(0, 0.8))
        preds.append({"boxes": np.array(boxes, np.float32), "scores": np.array(scores, np.float32)})
        gts.append(g); pac.append(f"P{p}")
    return preds, gts, pac


def test_guarda_prueba():
    preds, gts, pac = _sintetico(4)
    K.construir_datos(preds, gts, pac, ["val"] * 4)
    with pytest.raises(C.ErrorPrueba):
        K.construir_datos(preds, gts, pac, ["val", "val", "val", "test"])
    with pytest.raises(C.ErrorPrueba):
        K.construir_datos(preds, gts, pac, ["train"] * 4)


def test_cargar_datos_val_rechaza_otro_tamano(tmp_path, monkeypatch):
    """Si el npz no cuadra con las imagenes de validacion (p. ej. trae la prueba) se lanza ErrorPrueba."""
    import pandas as pd

    class _P:
        datasets = {"cbis_detection_1536": tmp_path}

    from pseudomass import config
    monkeypatch.setattr(config.Paths, "load", classmethod(lambda cls: _P()))
    pd.DataFrame({"image_id": ["a", "b", "c"], "study_id": ["p", "q", "r"], "role": ["val", "val", "test"]}).to_csv(tmp_path / "index.csv", index=False)
    np.savez(tmp_path / "p.npz", val_0_boxes=np.zeros((0, 4)), val_0_scores=np.zeros(0), test_0_boxes=np.ones((1, 4)), test_0_scores=np.ones(1))
    with pytest.raises(C.ErrorPrueba):  # el npz trae 1 imagen de validacion y el indice 2; las claves test_* no se leen
        K.cargar_datos_val(tmp_path / "p.npz")


def test_perdida_monotona_y_coincide_con_froc():
    from pseudomass.deteccion import detector

    preds, gts, pac = _sintetico(40)
    d = K.construir_datos(preds, gts, pac, ["val"] * 40)
    assert (np.diff(d.perdidas, axis=1) >= -1e-12).all() and (np.diff(d.fp, axis=1) <= 0).all()
    assert d.perdidas[:, 0].max() == 0 and d.n_masas.sum() == sum(len(g) for g in gts)
    gt_best, fp = detector.froc_inputs(preds, gts, "center")
    fp_all = np.concatenate(fp)
    for f in (0.5, 1.0, 2.0):
        k_ord = np.sort(fp_all)[::-1][int(np.floor(f * len(preds)))]
        k = int(np.searchsorted(d.lambdas, np.nextafter(np.float32(k_ord), np.float32(2)), side="left"))
        todos = np.arange(d.n_pacientes)
        r = K.evaluar_umbral(d, todos, k)
        assert r["sens_masa"] == pytest.approx(detector.sensitivity_at(gt_best, fp_all, len(preds), f), abs=0.02)
        assert r["fp_img"] <= f + 0.1


def test_cota_hb_y_reglas():
    # sin ningun fallo y n grande, la cota rechaza H0 (p <= delta); con riesgo alto no
    assert K.p_hoeffding_bentkus(np.array([0.0]), 100, 0.05)[0] <= 0.1
    assert K.p_hoeffding_bentkus(np.array([0.2]), 100, 0.05)[0] > 0.1
    # n minimo con riesgo 0: Hoeffding da ceil(ln(10)/-ln(.95)) = 45
    assert K.p_hoeffding(np.array([0.0]), 45, 0.05)[0] <= 0.1 < K.p_hoeffding(np.array([0.0]), 44, 0.05)[0]
    p = K.p_hoeffding_bentkus(np.linspace(0, 1, 50), 80, 0.05)
    assert (np.diff(p) >= -1e-12).all()
    rhat = np.array([0.0, 0.0, 0.01, 0.03, 0.05, 0.2])
    assert K.elegir("ingenuo", rhat, 50, 0.05) == 4
    assert K.elegir("crc", rhat, 50, 0.05) == 3          # 50/51*0.03 + 1/51 = 0.049 <= 0.05
    assert K.elegir("crc", rhat, 50, 0.05) <= K.elegir("ingenuo", rhat, 50, 0.05)
    assert K.elegir("rcps", rhat, 200, 0.05) <= K.elegir("crc", rhat, 200, 0.05) + 1
    assert K.elegir("rcps", rhat, 10, 0.05) == 0         # n pequeno: solo vale el umbral trivial


def test_remuestreo_orden_de_metodos_y_garantia_crc():
    preds, gts, pac = _sintetico(120, seed=1)
    d = K.construir_datos(preds, gts, pac, ["val"] * 120)
    r = K.remuestrear(d, 0.1, 0.5, n_particiones=300, semilla=3)
    s = K.resumen_particion(r)["metodos"]
    # el ingenuo es el menos conservador (menos FP), RCPS el mas conservador
    assert s["ingenuo"]["fp_img_media"] <= s["crc"]["fp_img_media"] <= s["rcps"]["fp_img_media"] + 1e-9
    # CRC garantiza el riesgo medio <= alfa (con holgura de simulacion)
    assert s["crc"]["riesgo_pac_medio"] <= 0.1 + 0.02
    assert s["ingenuo"]["riesgo_pac_medio"] > s["rcps"]["riesgo_pac_medio"] - 1e-9


def test_techo_y_n_necesario():
    preds, gts, pac = _sintetico(60)
    t = K.techo(preds, gts)
    assert t["sens_maxima"] == 1.0 and t["fp_img_con_todas"] == 5.0
    d = K.construir_datos(preds, gts, pac, ["val"] * 60)
    nn = K.n_necesario(d, 0.1, ns=(10, 100, 1000))
    assert [f["n"] for f in nn["tabla"]] == [10, 100, 1000]
    assert nn["n_minimo_crc_riesgo0"] == 9
