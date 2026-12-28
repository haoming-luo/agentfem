# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent controls for mixed, prescribed generalized-plane-strain sections."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import constitutive, mesh, solvers
from agentfem.mechanics import generalized_section as gs


def _metal(E=1200., nu=.26, sy=6., H=0.):
    return constitutive.J2LinearIsotropicHardening(
        young=E, poisson=nu, yield_stress=sy, hardening_modulus=H)


def _core(material, *, widths=(3., 2.), cells=(2, 2), fixed=None):
    a, b = np.array(widths)*.5
    grid = mesh.rectangle((-a, -b), (a, b), cells, cell_type="quadrilateral", comm=MPI.COMM_SELF)
    if fixed is None:
        fixed = {(0., 0.): "xy", (0., b): "x"}
    return gs.solid(grid, name="bulk", control="solid", material=material, fixed=fixed)


@pytest.mark.parametrize("width,height,cells,nu", [
    (3., 2., (2, 2), .26), (.8, 1.6, (1, 2), -.15), (2., 1., (2, 4), .43)])
def test_free_poisson_relaxation_under_combined_extension_bending(width, height, cells, nu):
    # A quadratic transverse displacement reproduces free Poisson contraction
    # exactly. A constrained-strain 3D stress would fail for nonzero Poisson ratio.
    metal = _metal(nu=nu)
    core = _core(metal, widths=(width, height), cells=cells)
    path = gs.StrainPath(extension=[.001, -.0007], curvature=[.002, -.0015])
    result = gs.Section([core]).step(stations=[.5, 1.], controls={"solid": path}).solve_result()
    area = width*height
    np.testing.assert_allclose(result.histories["Nz"].values,
                               metal.young*area*np.array(path.extension), rtol=1.e-11)
    np.testing.assert_allclose(result.histories["Mx"].values,
                               metal.young*area*height**2/12*np.array(path.curvature), rtol=1.e-11)
    assert result.metadata["section"][0]["area"] == pytest.approx(area)


@pytest.mark.parametrize("reverse", [True, False])
def test_different_controls_and_materials_sum_virtual_work(reverse):
    strip, wire = _metal(nu=0.), _metal(E=720.)
    h, b, eps, kappa = 1.7, .62, .0005, .001
    y = [0., .35, h]
    film = gs.strip(y[::-1] if reverse else y, width=b, fixed=[0],
                    material=strip, name="film", control="film_load")
    z, A = np.array([-.3, -.9]), np.array([.13, .22])
    tips = gs.fibers(z, area=A, material=wire, name="wire", control="wire_load")
    result = gs.Section([tips, film]).step(stations=[1.], controls={
        "film_load": gs.StrainPath(extension=eps, curvature=kappa),
        "wire_load": gs.StrainPath(extension=-eps, curvature=2*kappa),
    }).solve_result()
    f = wire.young*A*(-eps + 2*kappa*z)
    assert result.quantity("Mx_final") == pytest.approx(
        strip.young*b*(eps*h**2/2 + kappa*h**3/3) + f @ z)
    assert result.quantity("Nz_final") == pytest.approx(
        strip.young*b*(eps*h + kappa*h**2/2) + f.sum())
    assert result.histories["Mx_wire"].latest == pytest.approx(f @ z)
    assert result.histories["control_wire_load_Mx"].latest == pytest.approx(f @ z)
    assert result.histories["control_film_load_Nz"].latest == pytest.approx(
        strip.young*b*(eps*h + kappa*h**2/2))


def test_fibers_only_isotropic_hardening_and_unloading():
    wire = gs.fibers([.35], area=.4, material=_metal(E=1000., sy=2., H=100.),
                     name="wire", control="load")
    path = gs.StrainPath(extension=[.01, .009, .008])
    result = gs.Section([wire]).step(stations=[1., 2., 3.], controls={"load": path}).solve_result()
    ep = (1000.*.01-2.)/(1000.+100.)
    np.testing.assert_allclose(result.histories["Nz"].values,
                               .4*1000.*(np.asarray(path.extension)-ep), atol=1.e-12)


@pytest.mark.parametrize("H", [0., 100., 500.])
def test_strip_reverse_yield_and_restart_match_uniaxial_solution(tmp_path, H):
    # Free transverse contraction makes axial stress exactly uniaxial.
    # After reversal the hardening variable accumulates both plastic steps,
    # even as the signed plastic strain decreases.
    E, sy, area = 1000., 2., .8
    strains = np.array([.01, .009, -.012, -.011])
    film = gs.strip([-.5, -.2, 1.5], width=.4, fixed=[0], material=_metal(E=E, sy=sy, H=H),
                    name="film", control="load")
    step = gs.Section([film]).step(stations=[1., 2., 3., 4.],
                                   controls={"load": gs.StrainPath(extension=strains)})
    checkpoint = tmp_path/"reverse.npz"
    result = step.solve_result(checkpoint=(2., checkpoint))
    resumed = step.solve_result(restart_from=checkpoint)
    tensile = (E*strains[0]-sy)/(E+H)
    reverse = (E*(tensile-strains[2])-sy-H*tensile)/(E+H)
    stress = E*(strains-[tensile, tensile, tensile-reverse, tensile-reverse])
    np.testing.assert_allclose(result.histories["Nz"].values, area*stress, atol=1.e-8)
    np.testing.assert_allclose(result.histories["Mx"].values, .5*area*stress, atol=1.e-8)
    np.testing.assert_array_equal(result.histories["Nz"].values, resumed.histories["Nz"].values)
    assert result.metadata["final_state_sha256"] == resumed.metadata["final_state_sha256"]
    with np.load(checkpoint, allow_pickle=False) as data:
        np.testing.assert_allclose(data["state_0"][:, 3], tensile, atol=1.e-11)


def _mixed(*, E=1100., fixed=None):
    metal = _metal(E=E)
    return gs.Section([
        _core(metal, fixed=fixed),
        gs.strip([-1., -1.5], width=.7, fixed=[0], material=metal, name="mem", control="solid"),
        gs.fibers([1.75], area=.12, material=metal, name="wire", control="solid")])


def _path(section, curvature, options=None):
    return section.step(stations=np.arange(1, len(curvature)+1),
                        controls={"solid": gs.StrainPath(curvature=curvature)}, solver_options=options)


def test_resume_stored_plastic_history_and_extend_reverse_path(tmp_path):
    checkpoint = tmp_path/"plastic.npz"
    curve = [.002, .006, .011, .009, .002, -.004]
    prefix = _path(_mixed(), curve[:3]).solve_result(checkpoint=(3, checkpoint))
    assert prefix.histories["Mx"].abscissa.size == 3
    resumed = _path(_mixed(), curve).solve_result(restart_from=checkpoint)
    reference = _path(_mixed(), curve).solve_result()
    assert resumed.metadata["resumed_stations"] == 3
    assert resumed.metadata["resumed_from"] == 3.
    np.testing.assert_allclose(resumed.histories["control_solid_Mx"].values,
                               sum(resumed.histories[f"Mx_{k}"].values for k in ("bulk", "mem", "wire")))
    assert resumed.metadata["final_state_sha256"] == reference.metadata["final_state_sha256"]
    for key in reference.histories:
        np.testing.assert_array_equal(resumed.histories[key].values, reference.histories[key].values)
    for section in (_mixed(E=1110.), _mixed(fixed={(0., 0.): "xy", (0., -1.): "x"})):
        with pytest.raises(ValueError, match="changed"):
            _path(section, curve).solve_result(restart_from=checkpoint)
    with pytest.raises(ValueError, match="changed"):
        _path(_mixed(), [.002, .007, .011, 0.]).solve_result(restart_from=checkpoint)
    with pytest.raises(ValueError, match="distinct"):
        _path(_mixed(), curve).solve_result(restart_from=checkpoint, output=checkpoint)
    with pytest.raises(ValueError, match="remaining"):
        _path(_mixed(), curve).solve_result(restart_from=checkpoint,
                                            checkpoint=(3., tmp_path/"again.npz"))
    with np.load(checkpoint, allow_pickle=False) as data:
        payload = dict(data)
    payload["state_0"][0, 0] += 1.e-5
    np.savez(checkpoint, **payload)
    with pytest.raises(ValueError, match="Damaged"):
        _path(_mixed(), curve).solve_result(restart_from=checkpoint)


def test_failed_newton_does_not_poison_accepted_checkpoint(tmp_path):
    path = tmp_path/"accepted.npz"
    section = _mixed()
    curve = [.001, .013]
    limited = solvers.newton(maximum_iterations=1, relative_tolerance=1.e-12)
    with pytest.raises(RuntimeError, match="station 2"):
        _path(section, curve, limited).solve_result(checkpoint=(1, path))
    restored = _path(section, curve).solve_result(restart_from=path)
    fresh = _path(_mixed(), curve).solve_result()
    assert restored.metadata["resumed_stations"] == 1
    assert restored.metadata["final_state_sha256"] == fresh.metadata["final_state_sha256"]
    np.testing.assert_array_equal(restored.histories["Mx"].values, fresh.histories["Mx"].values)


def test_reject_incompatible_parts_supports_and_paths():
    with pytest.raises(ValueError, match="rigid"):
        _core(_metal(), fixed={(0., 0.): "xy"})
    with pytest.raises(ValueError, match="exactly one"):
        _core(_metal(), fixed={(.02, 0.): "xy"})
    with pytest.raises(ValueError, match="ordered"):
        gs.strip([0., 1., .8], width=1., fixed=[0], material=_metal(H=20.), name="a", control="b")
    with pytest.raises(ValueError, match="positive"):
        gs.fibers([1., 2.], area=[.4, -.1], material=_metal(), name="a", control="b")
    section = _mixed()
    with pytest.raises(ValueError, match="unique"):
        gs.Section([section.parts[0], section.parts[0]])
    with pytest.raises(ValueError, match="increasing"):
        section.step(stations=[1., 1.], controls={"solid": gs.StrainPath()})
    with pytest.raises(ValueError, match="every named"):
        section.step(stations=[1.], controls={})
    with pytest.raises(ValueError, match="finite"):
        _path(section, [.001, np.nan])
