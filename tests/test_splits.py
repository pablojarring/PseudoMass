"""Las particiones no pueden mezclar pacientes entre bloques, y si no pueden
garantizarlo tienen que decirlo."""

import pytest

from pseudomass.datos.splits import LeakageRisk, make_split
from pseudomass.schema import LesionRecord


def con_paciente(n=40):
    return [
        LesionRecord(
            dataset="cbis_ddsm",
            image_id=f"IMG{i:03d}",
            lesion_id=f"L{i:03d}",
            image_path=f"/tmp/{i}.tif",
            patient_id=f"P{i // 2:03d}",   # dos lesiones por paciente
            pathology="malignant" if i % 2 else "benign",
        )
        for i in range(n)
    ]


def sin_paciente(n=40):
    return [
        LesionRecord(
            dataset="dmid",
            image_id=f"IMG{i:03d}",
            lesion_id=f"L{i:03d}",
            image_path=f"/tmp/{i}.tif",
            patient_id=None,
            pathology="malignant" if i % 2 else "benign",
        )
        for i in range(n)
    ]


def test_ninguna_lesion_aparece_en_dos_bloques():
    split = make_split(con_paciente(), name="t")
    assert not (set(split.train) & set(split.test))
    assert not (set(split.train) & set(split.val))
    assert not (set(split.val) & set(split.test))


def test_las_lesiones_de_un_paciente_no_se_separan():
    registros = con_paciente()
    split = make_split(registros, name="t")
    por_lesion = {r.lesion_id: r.patient_id for r in registros}
    bloques = {}
    for nombre in ("train", "val", "test"):
        for lesion in getattr(split, nombre):
            bloques.setdefault(por_lesion[lesion], set()).add(nombre)
    repartidos = {p: b for p, b in bloques.items() if len(b) > 1}
    assert not repartidos, f"pacientes en mas de un bloque: {repartidos}"


def test_se_niega_a_particionar_sin_identificador_de_paciente():
    with pytest.raises(LeakageRisk) as excinfo:
        make_split(sin_paciente(), name="t")
    assert "allow_image_level" in str(excinfo.value)


def test_la_autorizacion_explicita_queda_registrada():
    split = make_split(sin_paciente(), name="t", allow_image_level=True)
    assert split.grouping == "image"
    assert split.leak_free is False
    assert split.warnings, "una particion no garantizada debe llevar advertencia"


def test_la_semilla_hace_la_particion_reproducible():
    a = make_split(con_paciente(), name="t", seed=7)
    b = make_split(con_paciente(), name="t", seed=7)
    c = make_split(con_paciente(), name="t", seed=8)
    assert a.test == b.test
    assert a.test != c.test


def test_el_manifiesto_va_y_vuelve_del_disco(tmp_path):
    from pseudomass.datos.splits import Split

    original = make_split(con_paciente(), name="t")
    ruta = original.save(tmp_path / "split.json")
    recuperada = Split.load(ruta)
    assert recuperada.to_dict() == original.to_dict()
