# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent checks for steady orthotropic conduction and flat thermal shells."""
import numpy as np
import pytest
import ufl
from mpi4py import MPI

from agentfem import fields, materials, mesh, models, operators, studies, units
from agentfem.step_providers import StepCapabilityError


def _plate(*, cell="quadrilateral", degree=2):
    frame = materials.material_frame([1., 1., 0.], [0., 0., 1.])
    d = mesh.mapped_grid(axes=(np.linspace(0., 2., 5), [0., .5, 1.]), cell_type=cell,
                         mapping=lambda x: frame.basis[:, :2] @ x, comm=MPI.COMM_SELF)
    model = models.create(study=studies.steady_heat_transfer(dimension=3), mesh=d, units=units.si())
    T = model.field(fields.mixed_scalar_unknown(d, degrees=dict.fromkeys(("low", "mid", "high"), degree)))
    shell = operators.ThermalShell(T, thickness=.4, conductivity=[5., 4., 2.], frame=frame)
    return d, model, T, shell, frame


@pytest.mark.parametrize("cell", ["triangle", "quadrilateral"])
@pytest.mark.parametrize("face", ["top", "bottom"])
def test_thickness_thermal_resistance(cell, face, tmp_path):
    d, model, T, shell, _ = _plate(cell=cell)
    other = "bottom" if face == "top" else "top"
    film, env = shell.convection(face=other, coefficient=8., ambient_temperature=100.)
    step = model.step(target=T, K=shell.conduction()+film, F=shell.flux(20., face=face)+env)
    result = step.solve_result(output=tmp_path/"faces.xdmf", strict_output=True)
    # Series resistance: T_cold - ambient = q/h; T_hot - T_cold = q*t/k.
    expected = [102.5, 104.5, 106.5]
    if face == "bottom":
        expected.reverse()
    for name, value in zip(T.component_names, expected):
        np.testing.assert_allclose(result.fields[name].field.x.array, value, atol=1.e-8, rtol=0.)
        assert result.fields[name].unit == "K"
    assert not result.metadata["field_output"]["warp_compatible"]
    assert operators.heat_power(step) == pytest.approx(0., abs=1.e-8)


def test_uniform_source_and_fixed_inlet():
    d, model, T, shell, frame = _plate()
    a = frame.basis[:, 0]
    base = mesh.boundary(d, lambda x: np.isclose(a @ x, 0.))
    model.fix(T, on=base, value=10., components=(0, 1, 2))
    step = model.step(target=T, K=shell.conduction(), F=shell.source(12.))
    result = step.solve_result()
    for name in T.component_names:
        temp = result.fields[name].field
        x = temp.function_space.tabulate_dof_coordinates() @ a
        np.testing.assert_allclose(temp.x.array, 10.+12./5.*(2.*x-.5*x*x), atol=1.e-8, rtol=0.)
    assert operators.heat_power(step) == pytest.approx(12.*2.*.4)


def test_symmetric_cooling_of_internally_heated_wall():
    # q*t/2 leaves each face. Tmax - Tface = q*t²/(8*k_normal).
    _, model, T, shell, _ = _plate(degree=1)
    top, qt = shell.convection(face="top", coefficient=5., ambient_temperature=300.)
    bottom, qb = shell.convection(face="bottom", coefficient=5., ambient_temperature=300.)
    step = model.step(target=T, K=shell.conduction()+top+bottom, F=shell.source(100.)+qt+qb)
    result = step.solve_result()
    for label, expected in zip(T.component_names, [304., 305., 304.]):
        np.testing.assert_allclose(result.fields[label].field.x.array, expected, atol=1.e-8, rtol=0.)


@pytest.mark.parametrize("angle", [0., 34., 90.])
def test_rotated_planar_tensor_energy(angle):
    domain = mesh.rectangle((0., 0.), (3., 2.), (4, 3), comm=MPI.COMM_SELF)
    T = fields.temperature(domain)
    T.value.interpolate(lambda x: 2.*x[0]-x[1])
    K = operators.orthotropic_conduction(
        T, conductivity=[3., 7.], frame=materials.MaterialFrame.from_angle(angle))
    along = 2.*np.cos(np.deg2rad(angle))-np.sin(np.deg2rad(angle))
    # |grad T|²=5, domain area=6.
    assert operators.quadratic_form(K, T.value) == pytest.approx(6.*(3.*along**2+7.*(5.-along**2)))


def test_nodal_source_versus_cell_density():
    domain = mesh.rectangle((0., 0.), (2., 1.), (8, 2), comm=MPI.COMM_SELF)
    zone = mesh.cells(domain, where=lambda x: x[0] >= 1., name="heated")
    q = operators.nodal_heat_source(domain, direction=[1., 0.], stations=[0., .5, 1., 1.5, 2.],
                                   values=[0., 0., 6., 6., 6.], degree=2)
    for nodal, power in ((False, 6.), (True, 7.)):
        model = models.create(study=studies.steady_heat_transfer(dimension=2), mesh=domain)
        T = model.field(fields.temperature(domain, degree=2))
        model.prescribed_temperature(T, 0., on=mesh.face(domain, axis="x", value=0.))
        if nodal:
            model.heat_source(q, target=T)
        else:
            model.heat_source(6., measure=zone.measure, target=T)
        step = model.step(target=T, K=operators.conduction_operator(T, 4.))
        with pytest.raises(RuntimeError, match="Solve"):
            operators.heat_power(step)
        step.solve()
        assert operators.heat_power(step) == pytest.approx(power)


def test_shell_preflight_rejects_missing_sources_and_unrelated_mixed_operators():
    d, model, T, shell, frame = _plate()
    K = shell.conduction()
    F = shell.flux(1., face="bottom")
    with pytest.raises(StepCapabilityError, match="explicit shell K and F"):
        model.step(target=T, K=K)
    unrelated = operators.from_ufl(ufl.inner(T.trial, T.test)*ufl.dx, name="mass")
    with pytest.raises(StepCapabilityError, match="thermal shell conduction"):
        model.step(target=T, K=unrelated, F=F)
    model.heat_source(1., target=T)
    with pytest.raises(StepCapabilityError, match="explicitly"):
        model.step(target=T, K=K, F=F)
    with pytest.raises(ValueError, match="three named"):
        operators.ThermalShell(fields.temperature(d), thickness=.1, conductivity=[1.]*3, frame=frame)
    with pytest.raises(ValueError, match="flat"):
        operators.ThermalShell(T, thickness=.1, conductivity=[1.]*3,
                               frame=materials.MaterialFrame("not_normal", np.eye(3)))
    with pytest.raises(ValueError, match="Face"):
        shell.flux(0., face="middle")
    with pytest.raises(ValueError, match="cell measure"):
        shell.flux(1., face="top", measure=ufl.ds)
    with pytest.raises(ValueError, match="film"):
        shell.convection(face="top", coefficient=0., ambient_temperature=25.)
    for k in ([0., 2., 3.], [2., 3.], [np.inf, 2., 3.]):
        with pytest.raises(ValueError, match="positive"):
            operators.ThermalShell(T, thickness=.1, conductivity=k, frame=frame)
    with pytest.raises(ValueError, match="thickness"):
        operators.ThermalShell(T, thickness=-1., conductivity=[1.]*3, frame=frame)


def test_profile_rejects_incomplete_ranges_and_invalid_degree():
    domain = mesh.rectangle((0., 0.), (3., 2.), (2, 2), comm=MPI.COMM_SELF)
    for options in ({"stations": [1., 2.]}, {"stations": [0., 0.]},
                    {"stations": [0., 3.], "degree": 2}):
        with pytest.raises(ValueError):
            operators.nodal_heat_source(domain, direction=[1., 0.], values=[2., 5.], **options)


def test_rotated_shell_uses_the_standard_unmarked_form_signatures():
    from agentfem import forms
    from validation.portability import build_forms

    _, _, _, shell, _ = _plate()
    keys = {forms._operator_signature(form) for form in
            build_forms.kernels("thermal_shell", ("quadrilateral",), 2)}
    h, q = shell.convection(face="bottom", coefficient=11., ambient_temperature=25.)
    for op in (shell.conduction(), shell.flux(5., face="top"), shell.source(12.), h, q):
        assert forms._operator_signature(op.expression) in keys
