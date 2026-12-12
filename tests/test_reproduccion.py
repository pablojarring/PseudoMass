"""Lo que usan los guiones para reproducir la tesis: particion sin entrenar, pesos comprobados y reparto de ordenes por GPU."""
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from pseudomass.datos import pesos
from pseudomass.deteccion import ensemble
from pseudomass.segmentacion import segmentation as S

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def experimento(tmp_path, monkeypatch):
    parches = tmp_path / "parches"
    parches.mkdir()
    filas = [dict(lesion_id=f"m{i}", patient_id=f"p{i // 2}", official_split="test" if i >= 40 else "train")
             for i in range(50)]
    pd.DataFrame(filas).to_csv(parches / "index.csv", index=False)
    pd.DataFrame([dict(lesion_id=f["lesion_id"], problem="") for f in filas]).to_csv(parches / "_patches.csv", index=False)
    cfg = tmp_path / "exp.yaml"
    cfg.write_text("name: prueba\npatches: parches\nseed: 1\nsplit: {val_fraction: 0.2}\n")
    rutas_falsas = SimpleNamespace(datasets={"parches": parches}, outputs=tmp_path / "salidas")
    monkeypatch.setattr("pseudomass.config.Paths.load", lambda *a, **k: rutas_falsas)
    return cfg


def test_particion_separa_pacientes_y_se_repite(experimento):
    r = S.particion(experimento)
    t = pd.read_csv(r["archivo"], dtype=str)
    assert t.groupby("patient_id").split.nunique().max() == 1 and set(t.split) == {"train", "val", "test"}
    assert S.particion(experimento) == r   # volver a llamarla no cambia nada


def test_particion_no_pisa_otra_distinta(experimento):
    archivo = Path(S.particion(experimento)["archivo"])
    t = pd.read_csv(archivo, dtype=str)
    t["split"] = "train"
    t.to_csv(archivo, index=False)
    with pytest.raises(RuntimeError, match="otra particion"):
        S.particion(experimento)
    assert set(pd.read_csv(archivo).split) == {"train"}


def test_pesos_con_otra_huella_se_rechazan(tmp_path, monkeypatch):
    monkeypatch.setattr(pesos.rutas, "pesos", lambda sub="": tmp_path / sub)
    (tmp_path / "sam").mkdir()
    (tmp_path / "sam" / "sam_l.pt").write_bytes(b"otro archivo")
    with pytest.raises(RuntimeError, match="sha256"):
        pesos.sam()


def test_los_detectores_se_buscan_en_la_carpeta_de_salidas_configurada(tmp_path, monkeypatch):
    """`outputs` de configs/paths.yaml puede estar fuera del repositorio."""
    monkeypatch.setenv("PSEUDOMASS_SALIDAS", str(tmp_path))
    nombre = "exp017_g2_05_5a29ab1d"
    pesos_det = tmp_path / "experiments" / nombre / "faster_rcnn_r50_fpn" / "best.pt"
    pesos_det.parent.mkdir(parents=True)
    pesos_det.touch()
    assert [n for n, _ in ensemble.candidates(REPO)] == [nombre]


def _repartir(ordenes, gpus):
    guion = f'source <(sed -n "/^paso()/p;/^repartir()/,/^}}/p" {REPO}/scripts/entorno.sh); GPUS="{gpus}"; repartir'
    return subprocess.run(["bash", "-c", guion], input="\n".join(ordenes) + "\n", text=True, capture_output=True)


def test_repartir_hace_todas_las_ordenes_una_vez(tmp_path):
    r = _repartir([f"echo @GPU@ >> {tmp_path}/{i}" for i in range(7)], "2 3")
    assert r.returncode == 0, r.stderr
    hechas = [(tmp_path / str(i)).read_text().split() for i in range(7)]
    assert all(len(h) == 1 and h[0] in {"2", "3"} for h in hechas)


def test_repartir_avisa_del_fallo_y_sigue(tmp_path):
    r = _repartir(["false", f"touch {tmp_path}/hecha"], "0")
    assert r.returncode == 1 and "FALLARON" in r.stdout and (tmp_path / "hecha").exists()
