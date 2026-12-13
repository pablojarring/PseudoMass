import numpy as np

from pseudomass.descartados.autonomo import fusion, genome as G, motor

NAMES = [f"m{i}" for i in range(10)]


def test_wbf_funde_cajas_solapadas():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [100, 100, 120, 120]], np.float32)
    out = fusion.wbf(boxes, np.array([0.9, 0.8, 0.5], np.float32), np.ones(3, np.float32), 2.0, 0.55)
    assert len(out["boxes"]) == 2
    assert out["scores"].max() <= 1.0


def test_wbf_agregaciones_en_rango():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], np.float32)
    for agg in fusion.AGG:
        out = fusion.wbf(boxes, np.array([0.9, 0.7], np.float32), np.ones(2, np.float32), 2.0, 0.5, agg)
        assert 0 <= out["scores"][0] <= 1.0


def test_mutacion_y_cruce_validos():
    rng = np.random.default_rng(0)
    a, b = G.random_genome(NAMES, rng), G.random_genome(NAMES, rng)
    for _ in range(200):
        c = motor.mutate(motor.crossover(a, b, rng), NAMES, rng)
        assert sum(w > 0 for w in c["w"]) >= 1
        assert len(c["w"]) == len(NAMES)
        assert c["iou"] in G.STAGE1["iou"] and c["agg"] in G.STAGE1["agg"]


def test_clave_estable():
    g = G.random_genome(NAMES, np.random.default_rng(1))
    assert G.key(g) == G.key(dict(reversed(list(g.items()))))
