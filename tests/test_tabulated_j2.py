# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent local roots and derivatives for tabulated isotropic J2."""
import numpy as np
import pytest
from scipy.optimize import brentq

from agentfem import constitutive
from agentfem.constitutive.plasticity import J2PlasticState, von_mises, update_uniaxial


def material(scale=1., extrapolation="constant"):
    return constitutive.J2TabulatedIsotropicHardening(
        210000.*scale, .3,
        constitutive.TabulatedIsotropicHardening((0., .002, .01),
            tuple(scale*x for x in (200., 240., 280.)), extrapolation=extrapolation))


@pytest.mark.parametrize("scale", [1., 1.e6])
@pytest.mark.parametrize("extrapolation", ["constant", "linear"])
@pytest.mark.parametrize("old_p", [0., .001, .004, .015])
@pytest.mark.parametrize("target_p", [.0005, .003, .008, .02])
def test_return_agrees_with_independent_scalar_root(scale, extrapolation, old_p, target_p):
    m = material(scale, extrapolation)
    gamma = target_p
    qtrial = m.current_yield_stress(old_p+gamma)+3.*m.shear_modulus*gamma
    old = J2PlasticState(np.diag([old_p, -.5*old_p, -.5*old_p]), old_p)
    strain = old.plastic_strain + np.diag([1., -.5, -.5])*qtrial/(3.*m.shear_modulus)
    result = m.update(strain, old)
    root = brentq(lambda x: qtrial-3.*m.shear_modulus*x-m.current_yield_stress(old_p+x),
                   0., qtrial/(3.*m.shear_modulus), xtol=5.e-324, rtol=1.e-14)
    assert result.plastic_multiplier_increment == pytest.approx(root, rel=1.e-10, abs=1.e-14)
    q = von_mises(result.stress)
    assert abs(q-m.current_yield_stress(result.state.equivalent_plastic_strain))/qtrial < 1.e-10
    energy = result.energy_increment
    assert abs(energy.balance_residual) / max(1., abs(energy.plastic_work)) < 1.e-10
    assert energy.reference_yield_dissipation >= 0.
    assert energy.backward_euler_dissipation >= -1.e-12*scale


@pytest.mark.parametrize("equivalent", [.001, .004, .02])
def test_directional_algorithmic_tangent(equivalent):
    m = material()
    qtrial = m.current_yield_stress(equivalent)+3.*m.shear_modulus*equivalent
    strain = np.diag([1., -.5, -.5])*qtrial/(3.*m.shear_modulus)
    direction = np.array([[.2,.3,-.1],[.3,-.4,.15],[-.1,.15,.1]])
    r = m.update(strain)
    derivative = np.einsum("ijkl,kl->ij", r.algorithmic_tangent, direction)
    errors = []
    for h in (1.e-6, 1.e-7, 1.e-8):
        fd = (m.update(strain+h*direction).stress-m.update(strain-h*direction).stress)/(2*h)
        errors.append(np.linalg.norm(fd-derivative)/np.linalg.norm(derivative))
    assert min(errors) < 1.e-6


@pytest.mark.parametrize("knot", [.002, .01])
def test_right_branch_at_knot(knot):
    m = material()
    qtrial = m.current_yield_stress(knot)+3.*m.shear_modulus*knot
    direction = np.diag([1., -.5, -.5])
    strain = direction*qtrial/(3.*m.shear_modulus)
    r = m.update(strain)
    derivative = np.einsum("ijkl,kl->ij", r.algorithmic_tangent, direction)
    fd = (m.update(strain+1.e-8*direction).stress-r.stress)/1.e-8
    np.testing.assert_allclose(fd, derivative, rtol=1.e-6, atol=1.e-5)


def test_linear_table_matches_original_material_history():
    linear = constitutive.J2LinearIsotropicHardening(210000., .3, 200., 1500.)
    table = constitutive.J2TabulatedIsotropicHardening(210000., .3,
        constitutive.TabulatedIsotropicHardening((0., .01), (200., 215.), extrapolation="linear"))
    a = b = None
    for e in (.0001, .003, .01, .004, -.007, -.02, .025):
        strain = np.diag([e, -.25*e, -.25*e])
        ra, rb = linear.update(strain, a), table.update(strain, b)
        np.testing.assert_allclose(ra.stress, rb.stress, rtol=1.e-11, atol=1.e-12)
        np.testing.assert_allclose(ra.algorithmic_tangent, rb.algorithmic_tangent, rtol=1.e-11, atol=1.e-12)
        np.testing.assert_allclose(ra.state.plastic_strain, rb.state.plastic_strain, rtol=1.e-11, atol=1.e-12)
        for key, value in vars(ra.energy_increment).items():
            assert getattr(rb.energy_increment, key) == pytest.approx(value, rel=1.e-11, abs=1.e-12)
        a,b = ra.state,rb.state


def test_hydrostatic_and_uniaxial_contracts():
    m = material()
    hydro = m.update(np.eye(3)*.01)
    assert hydro.elastic and hydro.state.equivalent_plastic_strain == 0.
    stress, state = update_uniaxial(.02, m)
    assert stress == pytest.approx(m.young*(.02-state.plastic_strain), rel=1.e-10)
    assert stress == pytest.approx(m.current_yield_stress(state.equivalent_plastic_strain), rel=1.e-10)


@pytest.mark.parametrize("amplitude", [.003, .008, .02])
@pytest.mark.parametrize("duration", [.1, 1., 10.])
def test_simultaneous_creep_plasticity_against_independent_coaxial_root(amplitude, duration):
    plastic = material()
    creep = constitutive.isotropic_power_law(
        young=plastic.young, poisson=plastic.poisson, density=1.,
        coefficient=1.e-5, reference_stress=100., stress_exponent=3.)
    law = constitutive.CreepPlasticityMaterial(creep=creep, plastic=plastic)
    strain = np.diag([amplitude, -.5*amplitude, -.5*amplitude])
    stiffness = 3.*plastic.shear_modulus
    qtrial = stiffness*amplitude
    def residual(p):
        q = plastic.current_yield_stress(p)
        return q + stiffness*(p + duration*1.e-5*(q/100.)**3) - qtrial
    p = brentq(residual, 0., amplitude, xtol=5.e-324, rtol=1.e-14)
    q = plastic.current_yield_stress(p)
    update = law.update(strain, time_start=0., time_end=duration)
    assert von_mises(update.stress) == pytest.approx(q, rel=1.e-10)
    assert update.state.plastic.equivalent_plastic_strain == pytest.approx(p, rel=1.e-10)
    assert update.creep_increment == pytest.approx(duration*1.e-5*(q/100.)**3, rel=1.e-10)
    direction = np.array([[.2, .1, 0.], [.1, -.3, .1], [0., .1, .1]])
    h = 1.e-8
    fd = (law.update(strain+h*direction, time_start=0., time_end=duration).stress
          - law.update(strain-h*direction, time_start=0., time_end=duration).stress)/(2*h)
    tangent = np.einsum("ijkl,kl->ij", update.algorithmic_tangent, direction)
    assert np.linalg.norm(fd-tangent)/np.linalg.norm(tangent) < 1.e-6


@pytest.mark.parametrize("extension", [.002, .008, .02])
def test_public_structure_matches_uniaxial_equilibrium(extension):
    from dolfinx import mesh as dmesh
    from mpi4py import MPI
    from agentfem import fields, mesh, models, solvers, steps, studies

    domain = dmesh.create_unit_cube(MPI.COMM_SELF, 1, 1, 1)
    model = models.create(study=studies.nonlinear_static(physics="solid_mechanics", dimension=3), mesh=domain)
    u = model.field(fields.displacement(domain))
    law = material()
    selected = model.material(law)
    for component, axis in enumerate(("x", "y", "z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=component+1),
                  component=component, value=0.)
    model.fix(u, on=mesh.face(domain, axis="x", value=1., tag=4), component=0, value=extension)
    step = model.step(target=u, material=selected, incrementation=steps.fixed(8),
        progress=False, solver_options=solvers.newton(relative_tolerance=1.e-10,
            absolute_tolerance=1.e-10, maximum_iterations=30, line_search="backtracking"))
    result = step.solve_result()
    p = brentq(lambda p: law.young*(extension-p)-law.current_yield_stress(p),
               0., extension, xtol=5.e-324, rtol=1.e-14)
    expected = law.current_yield_stress(p)
    stress = step.state.stress.values.reshape(-1, 3, 3)
    np.testing.assert_allclose(stress[:, 0, 0], expected, rtol=1.e-8)
    np.testing.assert_allclose(stress[:, 1:, 1:], 0., atol=1.e-8)
    np.testing.assert_allclose(step.state.equivalent_plastic_strain.values, p, rtol=1.e-8)
    assert "PEEQ_CELL" in result.fields


@pytest.mark.parametrize("strain", [.0005, .002, .008, .015])
def test_editable_tension_tracks_elastic_hardening_and_plateau(strain, tmp_path, monkeypatch):
    from pathlib import Path
    import runpy

    main = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                              "examples/tabulated_j2/case.py"))["main"]
    monkeypatch.chdir(tmp_path)
    result = main(strain=strain)
    reference = result.metadata["numerical_reference"]
    # Independent equilibrium in plastic strain, not inversion of the total-strain knots.
    def stress(p):
        return np.interp(p, [0., .002, .01], [200.e6, 240.e6, 280.e6])
    p = (0. if strain*210.e9 <= stress(0.) else
         brentq(lambda p: 210.e9*(strain-p)-stress(p), 0., strain))
    assert reference["equivalent_plastic_strain"] == pytest.approx(p, abs=1.e-12)
    assert reference["stress_pa"] == pytest.approx(210.e9*(strain-p), rel=1.e-8)
