import importlib.util
import math
from pathlib import Path

import pytest

_RAIZ = Path(__file__).resolve().parents[1]


def _cargar(nombre):
    spec = importlib.util.spec_from_file_location(nombre, _RAIZ / "scripts" / "estudios" / f"{nombre}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


N3 = _cargar("n3_inventario_comparaciones")


def test_p_desde_ic_simetrico():
    # IC [0, 0,196] con estimacion 0,098: ee = 0,05, z = 1,96, p = 0,05
    assert N3.p_desde_ic(0.098, 0.0, 0.196) == pytest.approx(0.05, abs=1e-4)
    # estimacion 0 con IC simetrico: p = 1
    assert N3.p_desde_ic(0.0, -0.1, 0.1) == pytest.approx(1.0)
    # el IC que apenas excluye 0 da p ~ 0,05; z = 3 (est = 3 ee) da p ~ 0,0027
    ee = 0.02
    assert N3.p_desde_ic(3 * ee, 3 * ee - 1.96 * ee, 3 * ee + 1.96 * ee) == pytest.approx(0.0026998, abs=1e-6)
    # signo irrelevante (bilateral)
    assert N3.p_desde_ic(-0.098, -0.196, 0.0) == pytest.approx(N3.p_desde_ic(0.098, 0.0, 0.196))


def test_p_desde_ic_ancho_cero():
    assert N3.p_desde_ic(0.0, 0.0, 0.0) == 1.0
    assert math.isnan(N3.p_desde_ic(0.02, 0.02, 0.02))


def test_holm_ejemplo_conocido():
    # ordenados 0,005 0,01 0,03 0,04 -> x4, x3, x2, x1 = 0,02 0,03 0,06 0,04 -> monotono: 0,02 0,03 0,06 0,06
    ajustados = N3.holm([0.01, 0.04, 0.03, 0.005])
    assert ajustados == pytest.approx([0.03, 0.06, 0.06, 0.02])
    # otro ejemplo: 0,01..0,05 -> 0,05 0,08 0,09 0,09 0,09
    assert N3.holm([0.01, 0.02, 0.03, 0.04, 0.05]) == pytest.approx([0.05, 0.08, 0.09, 0.09, 0.09])
    # tope en 1
    assert N3.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_bh_ejemplo_conocido():
    # ordenados 0,005 0,01 0,03 0,04: p*m/i = 0,02 0,02 0,04 0,04
    ajustados = N3.benjamini_hochberg([0.01, 0.04, 0.03, 0.005])
    assert ajustados == pytest.approx([0.02, 0.04, 0.04, 0.02])
    # 0,01..0,05: p*5/i = 0,05 en todos
    assert N3.benjamini_hochberg([0.01, 0.02, 0.03, 0.04, 0.05]) == pytest.approx([0.05] * 5)
    # BH nunca es mayor que Holm
    ps = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205]
    assert all(b <= h + 1e-12 for b, h in zip(N3.benjamini_hochberg(ps), N3.holm(ps)))


def test_nan_queda_fuera_de_la_familia():
    h = N3.holm([0.01, float("nan"), 0.04])
    assert math.isnan(h[1])
    assert h[0] == pytest.approx(0.02) and h[2] == pytest.approx(0.04)  # m = 2, no 3
    b = N3.benjamini_hochberg([0.01, float("nan"), 0.04])
    assert math.isnan(b[1]) and b[0] == pytest.approx(0.02) and b[2] == pytest.approx(0.04)


def _csv(tmp_path):
    cab = "n,fecha,id,base,brazo,control,metrica,estimacion,ic_inf,ic_sup,ic_tipo,ic_pac_inf,ic_pac_sup,p_exacto,uso,uso_detalle,nivel,en_familia,tipo,origen,solo_diario,nota\n"
    filas = [
        "1,2026-11-13,A,TOMPEI val_ext,a,b,m,0.100,0.060,0.140,pacientes,,,,sí: adoptó,x,P,1,diseno,exp1,no,\n",
        "2,2026-11-13,B,TOMPEI val_ext,c,d,m,0.010,-0.010,0.030,pacientes,,,,no,x,P,1,diseno,exp1,no,\n",
        "3,2026-11-13,C,CDD-CESM val_ext,e,f,m,0.040,0.010,0.070,pacientes,,,0.001,sí: descartó,x,P,1,diseno,exp1,no,\n",
        "4,2026-11-13,D,TOMPEI val_ext,g,h,m,0.050,0.010,0.090,pacientes,,,,no,x,S,0,diseno,exp1,no,\n",
        "5,2026-11-13,E,TOMPEI val_ext,i,j,m,0.020,0.020,0.020,pacientes,,,,no,x,P,1,diseno,exp1,no,\n",
    ]
    f = tmp_path / "t.csv"
    f.write_text(cab + "".join(filas), encoding="utf-8")
    return f


def test_familias_y_p_exacto(tmp_path):
    filas = N3.leer_csv(_csv(tmp_path))
    sel = N3.corregir(filas, "principal", "mixto")
    assert [r["n"] for r in sel] == [1, 2, 3, 5]  # sin la de nivel S
    por_n = {r["n"]: r for r in sel}
    assert por_n[3]["p"] == pytest.approx(0.001)  # p exacto de la fila
    assert por_n[1]["p"] == pytest.approx(N3.p_desde_ic(0.1, 0.06, 0.14))
    assert math.isnan(por_n[5]["p"]) and math.isnan(por_n[5]["holm_global"])  # IC de ancho cero: fuera
    # Holm global sobre 3 p validos: el menor (fila 1, p ~ 1e-5) se multiplica por 3 y el segundo (fila 3, p = 0,001) por 2
    assert por_n[3]["holm_global"] == pytest.approx(0.002)
    # por base: CDD-CESM tiene una sola comparacion
    assert por_n[3]["holm_base"] == pytest.approx(0.001)
    assert {r["n"] for r in N3.corregir(filas, "elegir", "mixto")} == {1, 3}
    assert len(N3.corregir(filas, "todas", "mixto")) == 5
    # modo ic ignora el p exacto
    sel_ic = N3.corregir(N3.leer_csv(_csv(tmp_path)), "principal", "ic")
    assert {r["n"]: r for r in sel_ic}[3]["p"] == pytest.approx(N3.p_desde_ic(0.04, 0.01, 0.07))


def test_resumen_imprime(tmp_path):
    filas = N3.leer_csv(_csv(tmp_path))
    txt = N3.resumen(filas, 0.05, "mixto")
    assert "Familia `principal`" in txt and "GLOBAL" in txt and "adopto" in txt


def test_csv_real_es_coherente():
    filas = N3.leer_csv(N3.CSV_DEFECTO)
    assert len(filas) > 100
    for r in filas:
        assert r["origen"].strip(), r["n"]
        assert r["ic_inf"] <= r["ic_sup"], r["n"]
        assert r["base"].startswith(("TOMPEI", "CDD-CESM", "INbreast")), r["n"]
        # ninguna fila lee la prueba ni VinDr test
        assert "test_ext" not in r["origen"] and "pred_test" not in r["origen"] and "/test/" not in r["origen"], r["n"]
        assert r["nivel"] in ("P", "S")
    # las filas de INbreast llevan la marca de permiso en tramite
    assert all("[INbreast: permiso en trámite]" in r["base"] for r in filas if r["base"].startswith("INbreast"))
    # n correlativo
    assert [r["n"] for r in filas] == list(range(1, len(filas) + 1))
