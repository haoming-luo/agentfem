from agentfem import models, studies, units
import pytest


def test_force_length_and_hours_define_consistent_creep_units():
    u = units.consistent(length="mm",time="h",force="N")
    assert (u.force,u.stress,u.energy,u.mass)==("N","N/mm^2","N mm","N*h^2/mm")
    assert not u.summary()["automatic_conversion"]
    with pytest.raises(ValueError,match="exactly one"):
        units.consistent(length="mm",time="h",force="N",mass="kg")


def test_unit_system_records_consistent_base_and_derived_contracts():
    selected = units.n_mm_mpa(temperature="degC")

    assert selected.length == "mm"
    assert selected.mass == "tonne"
    assert selected.stress == "tonne/(mm*s^2)"
    assert selected.summary()["automatic_conversion"] is False


def test_model_manifest_exposes_units_without_changing_numerical_values():
    model = models.create(
        study=studies.static_solid(dimension=3),
        units=units.si(),
    )

    assert model.summary()["unit_system"]["name"] == "SI"
    assert model.manifest()["model"]["unit_system"]["base"]["length"] == "m"
