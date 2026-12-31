# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
import json

import numpy as np
import pytest
from dolfinx import fem
from mpi4py import MPI
from agentfem import fracture, mesh, units


def test_j_terms_preserve_signed_lip_work_without_inferring_modes():
    # Both contributions have units force/length. The correction can have either sign.
    path = fracture.JIntegralPath
    mat = fracture.linear_elastic_fracture_material(young_modulus=96., poisson_ratio=.2)
    report = fracture.j_integral_summary(
        [path(2., 6., -2., 1.), path(1., 6., 2., -4.)],
        units=units.consistent(length="mm", force="N", time="s"), material=mat)
    assert report["integration_radii"] == (2., 1.)
    assert report["J"] == [9., 0.]
    assert report["face_work"] == [-2., 2.]
    assert report["K_equivalent"] == pytest.approx([30., 0.])
    assert "K_I" not in report and "K_II" not in report
    assert report["units"]["length"] == "mm"
    assert report["J_relative_span"] == 1.
    json.dumps(report, allow_nan=False)

    # Tiny signed totals must not be scaled by their zero mean or clipped to zero.
    signed = [path(1., -1.e-25, 0., 0.), path(2., 1.e-25, 0., 0.)]
    assert fracture.j_integral_summary(signed)["J_relative_span"] == 2.
    single = fracture.j_integral_summary(signed[:1], units=units.si())
    assert single["J_relative_span"] is None
    assert single["units"]["K"] == "Pa*sqrt(m)"
    assert single["units"]["J"] == "N/m"
    assert "K_equivalent" not in single
    with pytest.raises(ValueError, match="Negative J"):
        fracture.j_integral_summary(signed, material=mat)
    with pytest.raises(ValueError, match="radii"):
        fracture.j_integral_summary(signed*2)
    with pytest.raises(ValueError, match="finite"):
        fracture.j_integral_summary([path(1., np.nan, 0., 0.)])
    with pytest.raises(TypeError, match="UnitSystem"):
        fracture.j_integral_summary(signed, units="SI")


def test_j_paths_cannot_mix_distinct_crack_ends():
    tips = fracture.segment("slit", start=(-1., 0.), end=(1., 0.)).tips
    paths = [fracture.JIntegralPath(i+1, 0., 0., 0., tip=t) for i, t in enumerate(tips)]
    with pytest.raises(ValueError, match="same crack tip"):
        fracture.j_integral_summary(paths)


@pytest.mark.parametrize("scale", [.25, 1., 10.])
def test_auxiliary_normalization_is_scale_independent(scale):
    mat = fracture.linear_elastic_fracture_material(
        young_modulus=100., poisson_ratio=.2, assumption="plane_strain")
    C = 1./mat.effective_modulus
    kwargs = dict(material=mat, interaction=(2*C*(-4.)+.01)*scale,
                  auxiliary_j=(C+.003)*scale**2, interaction_work=.01*scale,
                  auxiliary_work=.003*scale**2)
    assert fracture.discrete_mode_intensity(**kwargs) == pytest.approx(-4.)
    with pytest.raises(ValueError):
        fracture.discrete_mode_intensity(**{**kwargs, "auxiliary_j": 0.})


def test_displaced_apparent_tip():
    E, K = 210000., 135.
    r = np.array([.04, .1, .2, .3])
    for offset in [-.01, .0, .015]:
        opening = 8*K/E*np.sqrt((r-offset)/(2*np.pi))
        assert fracture.opening_mode_intensity(
            r, opening, effective_modulus=E) == pytest.approx(K)
    for gap in [opening[::-1], -opening, opening[:2], np.ones_like(opening)]:
        with pytest.raises(ValueError):
            fracture.opening_mode_intensity(r, gap, effective_modulus=E)


@pytest.mark.parametrize("order", [1, 2])
def test_nodal_tip_patches(order):
    grid = mesh.rectangle((0., 0.), (6., 6.), (6, 6), cell_type="quadrilateral",
                          comm=MPI.COMM_WORLD)
    V = fem.functionspace(grid, ("P", order))
    xy = V.tabulate_dof_coordinates()[:, :2]
    for n in [0, 1, 2]:
        q = fracture.dolfinx_patch_weight(V, point=[3., 3.], layers=n)
        np.testing.assert_array_equal(q.x.array, np.max(np.abs(xy-3.),axis=1) <= n+1.e-9)
    for p, n in [([3., 3.], 3), ([3., 3.], -1), ([5.1, .25], 1)]:
        with pytest.raises(ValueError):
            fracture.dolfinx_patch_weight(V, point=p, layers=n)
