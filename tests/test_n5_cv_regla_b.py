import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_RAIZ = Path(__file__).resolve().parents[1] / "scripts" / "estudios"


def _cargar(nombre):
    spec = importlib.util.spec_from_file_location(nombre, _RAIZ / f"{nombre}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = m
    spec.loader.exec_module(m)
    return m


N5 = _cargar("n5_cv_regla_b")


def _sintetico(seed=3, n_img=40, n_pac=16):
    """Detecciones sinteticas por imagen: masas en el 60 % de las imagenes, aciertos y FP con puntuaciones aleatorias; el Dice de una
    deteccion es 0,9 x su puntuacion (unico por deteccion, asi se puede recuperar desde fuera)."""
    rng = np.random.default_rng(seed)
    pac = np.array([f"P{i % n_pac}" for i in range(n_img)])
    gts, preds = [], []
    for i in range(n_img):
        g = np.array([[10, 10, 50, 50], [100, 100, 140, 140]], float)[: rng.integers(1, 3)] if rng.random() < 0.6 else np.zeros((0, 4))
        boxes, scores = [], []
        for m in range(len(g)):
            if rng.random() < 0.85:
                boxes.append([g[m, 0] + 5, g[m, 1] + 5, g[m, 2] - 5, g[m, 3] - 5]); scores.append(rng.uniform(0.02, 0.95))
        for _ in range(rng.integers(1, 6)):
            boxes.append([200, 200, 230, 230]); scores.append(rng.uniform(0.02, 0.6))
        gts.append(g)
        preds.append({"boxes": np.array(boxes, float).reshape(-1, 4), "scores": np.array(scores, np.float32)})
    return pac, gts, preds


def _fuente(pac, gts, preds, u_ref):
    """Fuente guardada de una 'corrida' a umbral `u_ref`, tal como la deja `evaluar_seg` (Dice y hallada con las detecciones >= u_ref)."""
    from pseudomass.evaluacion import cascada_val as C
    from pseudomass.evaluacion.evaluar_seg import dice_top
    from pseudomass.deteccion import detector

    gt_best, fp = detector.froc_inputs(preds, gts, "center")
    golpes = [x for x in C.asignar_detecciones(preds, gts, u_ref) if x["masa"] >= 0]
    dg = [0.9 * x["score"] for x in golpes]
    n_masas = [len(g) for g in gts]
    hallada = np.array([any((x["i"], x["masa"]) == (i, j) for x in golpes) for i, n in enumerate(n_masas) for j in range(n)], bool)
    return N5.Fuente(gt_best=gt_best, pac_masa=np.array([pac[i] for i, n in enumerate(n_masas) for _ in range(n)]), pac_img=pac,
                     fp=np.concatenate(fp), fp_img=np.concatenate([np.full(len(f), i) for i, f in enumerate(fp)]).astype(int),
                     u_ref=u_ref, dice_ref=dice_top(n_masas, golpes, dg), hallada_ref=hallada)


def _referencia(gts, preds, u):
    """Dice de mayor puntuacion con umbral `u` calculado desde cero con las funciones del sistema oficial."""
    from pseudomass.evaluacion import cascada_val as C
    from pseudomass.evaluacion.evaluar_seg import dice_top

    golpes = [x for x in C.asignar_detecciones(preds, gts, u) if x["masa"] >= 0]
    return dice_top([len(g) for g in gts], golpes, [0.9 * x["score"] for x in golpes])


def test_pliegues_disjuntos_por_paciente():
    pac = np.array([f"P{i % 23}" for i in range(100)])
    for rep in range(5):
        de = N5.pliegues_por_paciente(pac, 5, rep)
        assert set(de) == set(pac)  # cada paciente en un solo pliegue (un solo valor por paciente)
        assert sorted(set(de.values())) == list(range(5))
        tam = np.bincount(list(de.values()), minlength=5)
        assert tam.max() - tam.min() <= 1
        por_img = np.array([de[p] for p in pac])
        for j in range(5):  # entrenamiento y reservado no comparten pacientes
            assert not (set(pac[por_img == j]) & set(pac[por_img != j]))
    assert N5.pliegues_por_paciente(pac, 5, 0) == N5.pliegues_por_paciente(pac, 5, 0)
    assert N5.pliegues_por_paciente(pac, 5, 0) != N5.pliegues_por_paciente(pac, 5, 1)


def test_umbral_1fp_regla_oficial():
    from pseudomass.evaluacion import cascada_val as C

    pac, gts, preds = _sintetico()
    f = _fuente(pac, gts, preds, 0.2)
    u_oficial = C.umbral_a_fp(preds, gts, 1.0)[0]
    assert N5.umbral_1fp(f.fp, len(preds)) == pytest.approx(u_oficial)
    assert N5.umbral_1fp(np.array([0.9, 0.5]), 10) == 0.0  # menos FP que los permitidos


def test_umbral_fuera_de_pliegue_solo_usa_entrenamiento():
    pac, gts, preds = _sintetico()
    f = _fuente(pac, gts, preds, 0.05)
    r = N5.validar_cv({"s": f}, k=4, reps=2)["s"]
    for rep in range(2):
        de = N5.pliegues_por_paciente(pac, 4, rep)
        f_img = np.array([de[p] for p in pac])
        for j in range(4):
            tr = f_img != j
            esperado = N5.umbral_1fp(f.fp[tr[f.fp_img]], int(tr.sum()))
            assert r["umbral"][rep, j] == pytest.approx(esperado)
    # envenenar los FP del pliegue reservado no cambia su umbral; envenenar los de entrenamiento si
    de = N5.pliegues_por_paciente(pac, 4, 0)
    f_img = np.array([de[p] for p in pac])
    fp2 = f.fp.copy()
    fp2[~(f_img != 0)[f.fp_img]] = 0.99  # FP del reservado (pliegue 0) con puntuacion enorme
    g = N5.Fuente(**{**f.__dict__, "fp": fp2})
    r2 = N5.validar_cv({"s": g}, k=4, reps=1)["s"]
    assert r2["umbral"][0, 0] == pytest.approx(r["umbral"][0, 0])
    assert r2["fp_img_reservado"][0, 0] > r["fp_img_reservado"][0, 0]  # pero si cuentan en los FP/img del reservado
    assert r2["umbral"][0, 1] != pytest.approx(r["umbral"][0, 1])


def test_cifra_en_muestra_coincide_con_referencia():
    pac, gts, preds = _sintetico()
    u_ref = 0.1
    f = _fuente(pac, gts, preds, u_ref)
    for u in (0.1, 0.15, 0.3, 0.6, 0.97):  # umbrales >= u_ref: exacto, masa a masa
        d, desc = f.dice_en(u)
        assert not desc.any()
        assert np.allclose(d, _referencia(gts, preds, u))
    u_muestra = N5.umbral_1fp(f.fp, len(preds))
    if u_muestra >= u_ref:
        r = N5.validar_cv({"s": f}, k=4, reps=1)["s"]
        assert r["en_muestra"]["dice"].mean() == pytest.approx(_referencia(gts, preds, u_muestra).mean())


def test_umbral_bajo_la_referencia_marca_desconocidas_y_acota():
    pac, gts, preds = _sintetico()
    f = _fuente(pac, gts, preds, 0.4)
    u = 0.1
    d, desc = f.dice_en(u)
    ref = _referencia(gts, preds, u)
    assert desc.any()
    assert np.allclose(d[~desc], ref[~desc])  # lo conocido es exacto
    assert np.all(ref[desc] >= 0.0) and np.all(d[desc] == 0.0)  # cota inferior: 0
    # el Dice real de las desconocidas es el de una deteccion con puntuacion en [u, u_ref): entre 0,9 u y 0,9 u_ref
    assert np.all(ref[desc] <= 0.9 * 0.4 + 1e-9) and np.all(ref[desc] >= 0.9 * u - 1e-9)


def test_validar_cv_resumen_y_diferencia():
    pac, gts, preds = _sintetico()
    f = _fuente(pac, gts, preds, 0.02)
    g = N5.Fuente(**{**f.__dict__, "dice_ref": np.clip(f.dice_ref - 0.1, 0, 1) * f.hallada_ref})
    ver = N5.validar_cv({"a": f, "b": g}, k=4, reps=3)
    ra = N5.resumen(ver["a"])
    assert ra["fuera_de_pliegue"]["dice_top"]["min"] <= ra["fuera_de_pliegue"]["dice_top"]["media"] <= ra["fuera_de_pliegue"]["dice_top"]["max"]
    assert ra["optimismo"]["dice_top"]["media"] == pytest.approx(ra["en_muestra"]["dice_top"] - ra["fuera_de_pliegue"]["dice_top"]["media"])
    d = N5.diferencia(ver["a"], ver["b"], f.pac_masa, n_boot=200)
    assert d["en_muestra"]["dif"] > 0 and d["fuera_de_pliegue"]["dif"] > 0
    assert d["en_muestra"]["ic95"][0] <= d["en_muestra"]["dif"] <= d["en_muestra"]["ic95"][1]


def test_nunca_se_lee_prueba():
    with pytest.raises(AssertionError):
        N5._npz("exp057_prueba_unica_saml", "campeon", "propio", "tompei_test_ext")
