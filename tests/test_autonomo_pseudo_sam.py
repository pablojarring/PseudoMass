import numpy as np

from pseudomass.segmentacion import pseudo_sam as P


def test_limpiar_recorta_a_la_caja_y_deja_la_componente_mayor():
    m = np.zeros((40, 40), bool)
    m[5:25, 5:25] = True      # se sale de la caja por arriba y por la izquierda
    m[12:14, 12:14] = False   # hueco
    m[30:32, 30:32] = True    # componente pequena dentro de la caja
    r = P.limpiar(m, (10, 10, 35, 35))
    assert r[10:25, 10:25].all() and r.sum() == 15 * 15  # recortada, hueco relleno, sin la componente pequena
    assert not P.limpiar(np.zeros((8, 8), bool), (0, 0, 8, 8)).any()


def test_llenado_y_aceptar():
    m = np.zeros((20, 20), bool)
    m[0:10, 0:5] = True
    assert abs(P.llenado(m, (0, 0, 10, 10)) - 0.5) < 1e-9
    assert P.aceptar(np.array([0.1, 0.35, 0.8])).tolist() == [False, True, True]


def test_mascara_en_parche_traslada_la_caja_al_recorte_central():
    class Falso:
        def mascara(self, img, caja):
            self.forma, self.caja = img.shape, caja
            m = np.zeros(img.shape, bool)
            m[int(caja[0]):int(caja[2]), int(caja[1]):int(caja[3])] = True
            return m

    f = Falso()
    r = P.mascara_en_parche(f, np.zeros((96, 96), np.uint16), (40, 44, 56, 60), lado=64)
    assert f.forma == (64, 64) and f.caja == [24.0, 28.0, 40.0, 44.0]
    assert r[40:56, 44:60].all() and r.sum() == 16 * 16


def test_submuestra_es_fija_y_sin_repetidos():
    a, b = P.submuestra(100, 0.5), P.submuestra(100, 0.5)
    assert (a == b).all() and len(a) == 50 and len(set(a.tolist())) == 50 and (np.diff(a) > 0).all()


def test_a_768_recorta_el_centro_y_reduce():
    im = np.zeros((2, 96, 96), np.uint16)
    un = np.zeros((2, 96, 96), np.uint8)
    im[:, 16:80, 16:80] = 1000  # el recorte central de 64 px queda entero a 1000
    un[:, 40:56, 40:56] = 1     # masa central de 16 px -> 8 px tras reducir a la mitad
    a, b = P.a_768(im, un, lado_sam=64, lado=32)
    assert a.shape == (2, 32, 32) and a.dtype == np.uint16 and (a == 1000).all()
    assert b.dtype == np.uint8 and b[0].sum() == 64 and b[0, 12:20, 12:20].all()


def test_dosis_es_anidada_y_mitadB_es_el_complemento(tmp_path):
    n = 40
    np.savez_compressed(tmp_path / "extra_sam.npz", images=np.arange(n, dtype=np.uint16)[:, None, None] * np.ones((1, 4, 4), np.uint16),
                        unions=np.ones((n, 4, 4), np.uint8))
    assert P.dosis(tmp_path) == {"octavo": 5, "cuarto": 10, "mitadB": 20}
    ind = {k: set(np.load(tmp_path / f"extra_sam_{k}.npz")["indices"].tolist()) for k in ("octavo", "cuarto", "mitadB")}
    mitad = set(P.submuestra(n, 0.5).tolist())
    assert ind["octavo"] < ind["cuarto"] < mitad and ind["mitadB"] == set(range(n)) - mitad
    with np.load(tmp_path / "extra_sam_cuarto.npz") as z:
        assert sorted(z["images"][:, 0, 0].tolist()) == sorted(ind["cuarto"])
