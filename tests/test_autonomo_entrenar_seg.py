import numpy as np

from pseudomass.segmentacion import entrenar_seg as T
from pseudomass.evaluacion import evaluar_seg as V


def test_limites_contienen_la_caja_central():
    for lado in (369, 512, 640, 712):
        lo, hi = T.limites_desplazamiento(lado)
        assert 0 <= lo <= hi and hi + lado <= 768
        assert hi <= 256 and lo + lado >= 512  # la caja [256, 512) queda dentro en ambos extremos
    assert T.limites_desplazamiento(200) == (284, 284)  # recorte menor que la caja: centrado


def test_muestra_conserva_la_masa_y_es_reproducible():
    img = np.full((768, 768), 30000, np.uint16)
    tgt = np.zeros((768, 768), np.uint8)
    tgt[256:512, 256:512] = 1
    ds = T.DatasetEscala([img], [tgt], aug="escala", seed=3)
    for epoch in range(20):
        im, tg, k = ds.muestra(0, epoch)
        assert im.shape == tg.shape == (512, 512) and 0.72 <= k <= 1.39
        assert abs(tg.sum() - (256 / k) ** 2) / (256 / k) ** 2 < 0.03  # la masa entera, reescalada 1/k
    a, b = ds.muestra(0, 5), ds.muestra(0, 5)
    assert np.array_equal(a[0], b[0]) and a[2] == b[2]
    assert T.DatasetEscala([img], [tgt], aug="base").muestra(0, 1)[2] == 1.0


def test_ventanas_val_centradas():
    img = np.zeros((2, 768, 768), np.uint16)
    tgt = np.zeros((2, 768, 768), np.uint8)
    tgt[:, 256:512, 256:512] = 1
    vv = T.ventanas_val(img, tgt)
    assert set(vv) == set(T.K_VAL)
    for k, (x, t) in vv.items():
        assert x.shape == (2, 512, 512) and abs(t[0].mean() - 0.25 / k**2) < 0.01


def test_resumir_compara_grupos_y_referencia():
    rng = np.random.default_rng(0)
    base = rng.uniform(0.5, 0.9, 40)
    hallada = np.ones(40, bool)
    hallada[:5] = False
    base[:5] = 0
    mod = {"campeon": base, "a1": base + 0.02 * hallada, "a2": base + 0.04 * hallada, "b1": base.copy()}
    g = [f"p{i // 2}" for i in range(40)]
    r = {"cascada": mod, "oraculo": {3.0: mod}, "hallada": hallada, "grupos_cascada": g, "grupos_oraculo": g}
    res = V.resumir(r, {"a": ["a1", "a2"], "b": ["b1"]})
    d = res["grupos"]["cascada"]["a_menos_b"]
    assert abs(d["dif"] - 0.03 * 35 / 40) < 1e-9 and d["ic95"][0] > 0
    assert abs(res["grupos"]["cascada"]["b_menos_campeon"]["dif"]) < 1e-12
    assert res["n_halladas"] == 35 and "cascada_vs_campeon" in res["modelos"]["a1"]


def test_dice_top_usa_la_mayor_puntuacion():
    golpes = [{"i": 0, "masa": 0, "score": 0.9}, {"i": 0, "masa": 0, "score": 0.5}, {"i": 1, "masa": 1, "score": 0.3}]
    assert V.dice_top([1, 2], golpes, [0.4, 0.8, 0.6]).tolist() == [0.4, 0.0, 0.6]


def test_geometria_hd():
    f = T.factor(T.HD_SIZE, T.HD_CONTEXT)
    assert abs(f - 4 / 3) < 1e-9 and T.factor(768, 3.0) == 1.0
    assert T.caja_central(768, 1.0) == (256, 512)
    img = np.full((1536, 1536), 30000, np.uint16)
    tgt = np.zeros((1536, 1536), np.uint8)
    lo, hi = T.caja_central(1536, f)
    tgt[lo:hi, lo:hi] = 1
    ds = T.DatasetEscala([img], [tgt], aug="escala", seed=1, k_min=0.5, k_max=1.5, f=f)
    for epoch in range(20):
        im, tg, k = ds.muestra(0, epoch)
        assert abs(tg.sum() - (256 / k) ** 2) / (256 / k) ** 2 < 0.04  # masa entera, 256/k px de lado
    vv = T.ventanas_val(img[None], tgt[None], f=f)
    assert abs(vv[1.0][1][0].mean() - 0.25) < 0.01


def test_conjunto_promedia_probabilidades():
    import torch

    class Fijo(torch.nn.Module):
        def __init__(self, v):
            super().__init__()
            self.v = v

        def forward(self, x):
            return torch.full_like(x, self.v)

    c = V.conjunto([Fijo(0.0), Fijo(100.0)])  # probabilidades 0,5 y 1 -> media 0,75
    assert abs(torch.sigmoid(c(torch.zeros(1, 1, 4, 4))).mean().item() - 0.75) < 1e-4


def test_atenuar_reduce_el_contraste_sin_tocar_el_fondo():
    im = np.full((256, 256), 0.3, np.float32)
    tg = np.zeros((256, 256), np.float32)
    tg[96:160, 96:160] = 1
    im[tg > 0] = 0.7
    assert np.array_equal(T.atenuar(im, tg, 1.0), im)
    medio = T.atenuar(im, tg, 0.5)
    assert abs(medio[128, 128] - 0.5) < 0.02 and abs(medio[10, 10] - 0.3) < 1e-6
    assert abs(T.atenuar(im, tg, 0.0)[128, 128] - 0.3) < 0.02
    assert np.array_equal(T.atenuar(im, np.zeros_like(tg), 0.2), im)
    ds = T.DatasetEscala([(im * 65535).astype(np.uint16).repeat(3, 0).repeat(3, 1)], [tg.repeat(3, 0).repeat(3, 1).astype(np.uint8)],
                         aug="base", seed=0, p_atenuar=1.0)
    a, b = ds.muestra(0, 1), T.DatasetEscala(ds.images, ds.targets, aug="base", seed=0).muestra(0, 1)
    assert np.array_equal(a[1], b[1]) and (a[0][a[1] > 0].mean() - a[0][a[1] == 0].mean()) < (b[0][b[1] > 0].mean() - b[0][b[1] == 0].mean())


def test_atenuar_baja_frecuencia_conserva_la_textura():
    rng = np.random.default_rng(0)
    tg = np.zeros((256, 256), np.float32)
    tg[96:160, 96:160] = 1
    ruido = rng.normal(0, 0.03, (256, 256)).astype(np.float32)
    im = np.clip(0.3 + 0.4 * tg + ruido, 0, 1)
    todo, bajo = T.atenuar(im, tg, 0.2), T.atenuar(im, tg, 0.2, sigma_textura=8.0)
    dentro = (slice(110, 146), slice(110, 146))
    assert bajo[dentro].std() > 0.9 * im[dentro].std() > 2 * todo[dentro].std()  # la textura sobrevive solo en `bajo`
    assert abs(bajo[dentro].mean() - todo[dentro].mean()) < 0.03 and bajo[dentro].mean() < 0.45  # ambos bajan el contraste


def _unet_falso():
    """Modelo minimo con la forma del codificador EfficientNet-B5 de smp (39 bloques)."""
    import torch.nn as nn

    class Bloque(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(2, 2, 1)
            self.bn = nn.BatchNorm2d(2)

    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self._conv_stem = nn.Conv2d(3, 2, 1)
            self._bn0 = nn.BatchNorm2d(2)
            self._blocks = nn.ModuleList([Bloque() for _ in range(39)])
            self._conv_head = nn.Conv2d(2, 2, 1)
            self._bn1 = nn.BatchNorm2d(2)

    class Seg(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Enc()
            self.decoder = nn.Conv2d(2, 1, 1)

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.seg = Seg()

    return M()


def test_congelar_codificador_por_etapas():
    from pseudomass.segmentacion import entrenar_seg as T

    m = _unet_falso()
    assert T.congelar_codificador(m, 0) == 0
    T.congelar_codificador(m, 2)  # tallo + 3 + 5 bloques
    enc = m.seg.encoder
    assert not enc._conv_stem.weight.requires_grad and not enc._blocks[7].conv.weight.requires_grad
    assert enc._blocks[8].conv.weight.requires_grad and enc._conv_head.weight.requires_grad
    m.train()
    T.modo_eval_congelado(m, 2)
    assert not enc._bn0.training and not enc._blocks[7].bn.training
    assert enc._blocks[8].bn.training and enc._bn1.training and m.seg.decoder.training
    m2 = _unet_falso()
    T.congelar_codificador(m2, 7)
    assert not any(p.requires_grad for p in m2.seg.encoder.parameters())
    assert all(p.requires_grad for p in m2.seg.decoder.parameters())
    m2.train()
    T.modo_eval_congelado(m2, 7)
    assert not m2.seg.encoder._bn1.training and not m2.seg.encoder._blocks[38].bn.training


def test_cargar_codificador_detector(tmp_path):
    import pytest
    import torch

    from pseudomass.segmentacion import entrenar_seg as T

    origen, destino = _unet_falso(), _unet_falso()
    sd = {"backbone.body." + k: v + 1.0 for k, v in origen.seg.encoder.state_dict().items() if v.is_floating_point()}
    sd["rpn.head.conv.weight"] = torch.zeros(1)
    torch.save(sd, tmp_path / "best.pt")
    assert T.cargar_codificador_detector(destino, tmp_path / "best.pt") == len(sd) - 1
    assert torch.allclose(destino.seg.encoder._blocks[5].conv.weight, origen.seg.encoder._blocks[5].conv.weight + 1.0)
    torch.save({"rpn.x": torch.zeros(1)}, tmp_path / "malo.pt")
    with pytest.raises(ValueError):
        T.cargar_codificador_detector(destino, tmp_path / "malo.pt")


def test_especificacion_pesos():
    import pytest

    from pseudomass.segmentacion import entrenar_seg as T

    assert T.especificacion_pesos("imagenet") == {}
    assert T.especificacion_pesos("mammo_clip_b5") == {"weights": "mammo_clip_b5"}
    assert T.especificacion_pesos("detector:/x/best.pt") == {"weights": "mammo_clip_b5"}
    with pytest.raises(ValueError):
        T.especificacion_pesos("otro")
