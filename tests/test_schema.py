"""El vocabulario canonico debe fallar en voz alta, no en silencio."""

import pytest

from pseudomass.schema import (
    NOT_APPLICABLE,
    DatasetCapabilities,
    LesionRecord,
    VocabularyError,
)


def make(**overrides) -> LesionRecord:
    base = dict(
        dataset="test", image_id="IMG001", lesion_id="IMG001_1", image_path="/tmp/a.tif"
    )
    base.update(overrides)
    return LesionRecord(**base)


def test_acepta_descriptores_del_lexico():
    record = make(mass_shape="irregular", mass_margin="spiculated")
    assert record.has_morphology


def test_rechaza_un_descriptor_inventado():
    with pytest.raises(VocabularyError) as excinfo:
        make(mass_margin="muy_irregular")
    # El mensaje debe decir donde se arregla, no solo que fallo.
    assert "curation" in str(excinfo.value)


def test_rechaza_una_densidad_en_la_escala_equivocada():
    # CBIS codifica la densidad 1-4 y el atlas vigente a-d. Mezclarlas es un
    # error real, no hipotetico, asi que el esquema tiene que atraparlo.
    with pytest.raises(VocabularyError):
        make(breast_density="2")


def test_ausencia_y_no_consignado_son_distintos():
    sin_campo = make(mass_shape=None)
    no_consignado = make(mass_shape=NOT_APPLICABLE)
    assert sin_campo.mass_shape is None
    assert no_consignado.mass_shape == NOT_APPLICABLE
    assert not sin_campo.has_morphology and not no_consignado.has_morphology


def test_delimitacion_distingue_contorno_de_caja():
    assert make(roi_kind="mask").is_delineated
    assert make(roi_kind="contour").is_delineated
    assert not make(roi_kind="bbox").is_delineated
    assert not make(roi_kind="circle").is_delineated


def test_capacidades_resumen_lo_que_falta():
    dmid = DatasetCapabilities(
        name="dmid",
        has_mass_shape=False,
        has_mass_margin=True,
        has_patient_id=False,
        roi_kind="mask",
        has_free_text_report=True,
        bit_depth=8,
        has_pixel_spacing=False,
        citation_key="Oza2024",
    )
    assert not dmid.supports_morphology_objective
    assert not dmid.supports_leakfree_splits
    faltantes = dmid.unmet_requirements()
    assert "forma de la masa" in faltantes
    assert "identificador de paciente" in faltantes
