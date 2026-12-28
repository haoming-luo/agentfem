# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent virtual-work and displacement checks for planar frames."""
import numpy as np
import pytest
from mpi4py import MPI

from agentfem import fields, mesh, models, operators, results, studies


def frame(xy, *, dim=3, reverse=False):
    i = np.arange(len(xy)-1)
    cells = np.column_stack((i, i+1))
    if reverse:
        cells[::2] = cells[::2, ::-1]
    d = mesh.from_arrays(cells=cells, coordinates=np.asarray(xy), cell_type="interval",
                         comm=MPI.COMM_SELF)
    model = models.create(mesh=d, study=studies.static_solid(
        dimension=2, assumption="plane_stress"))
    q = model.field(fields.vector_unknown(d, dim=dim))
    model.fix(q, on=mesh.face(d, axis="x", value=xy[0][0]), name="clamp")
    end = mesh.face(d, axis="x", value=xy[-1][0], tag=2)
    return d, model, q, end


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("GA", [4., 4.e4])
def test_frame_combined_load_on_inclined_cantilever(reverse, GA):
    """Discrete solution integrates M^2 by composite midpoint, shear exactly."""
    n, length = 4, 2.
    t, normal = np.array([.6, .8]), np.array([-.8, .6])
    xy = np.array([1., 1.]) + np.linspace(0., length, n+1)[:, None]*t
    _, model, q, end = frame(xy, reverse=reverse)
    EA, EI = 340., 15.
    P, V, M = 3., -4., .7
    K = operators.planar_frame_operator(q.trial, q.test, rigidities=(EA, GA, EI))
    F = operators.planar_frame_load(q.test, on=end, force=P*t + V*normal, moment=M)
    model.step(target=q, K=K, F=F).solve()
    tip = results.probe(q, at=xy[-1])
    flex = length**3/EI * (1/3 - 1/(12*n**2))
    expected = (P*length/EA, V*(flex + length/GA) + M*length**2/(2*EI),
                (M*length + V*length**2/2)/EI)
    np.testing.assert_allclose([tip[:2]@t, tip[:2]@normal, tip[2]], expected, rtol=1.e-10)


def elbow():
    # A straight inlet, then two chords spanning different angles on the same bend.
    radius = .4
    theta = np.array([0., .3, 1.1])
    arc = radius*np.column_stack((np.sin(theta), 1-np.cos(theta)))
    xy = np.vstack(([-.6, 0.], arc))
    domain, model, q, end = frame(xy, reverse=True)
    region = mesh.cell_region(domain, tag=4, marker=lambda x: x[0] >= 0.)
    return xy, model, q, end, region, radius


@pytest.mark.parametrize("correct", [True, False])
def test_nonuniform_elbow_pressure_is_axial_on_each_chord(correct):
    xy, model, q, _, region, radius = elbow()
    E, p, ro, ri = 9.e5, 200., .1, .09
    pipe = operators.PlanarPipe(young=E, poisson=.25, outer_radius=ro, thickness=ro-ri,
                                bends=((region, radius),), pressure=p)
    model.step(target=q, K=pipe.stiffness(q.trial, q.test),
               F=pipe.pressure_load(q.test, chord_correction=correct)).solve()
    stations = results.sample_points(q, xy)
    factors = 1/np.cos([0., .15, .4]) if correct else np.ones(3)
    strain = p*ri**2 / (E*(ro**2-ri**2))
    np.testing.assert_allclose(np.diff(stations[:, :2], axis=0),
                               strain*factors[:, None]*np.diff(xy, axis=0), atol=1.e-13)
    np.testing.assert_allclose(stations[:, 2], 0., atol=1.e-13)


@pytest.mark.parametrize("pressure", [0., 200., 1.e4])
def test_elbow_flexibility_from_pure_moment_rotation(pressure):
    # Pressure is a prescribed operating condition for flexibility. Incremental
    # end couple only, so the bending response cannot be masked by axial extension.
    xy, model, q, end, region, radius = elbow()
    E, ro, ri, M = 9.e5, .1, .09, -2.
    pipe = operators.PlanarPipe(young=E, poisson=.25, outer_radius=ro, thickness=ro-ri,
                                bends=((region, radius),), pressure=pressure)
    F = operators.planar_frame_load(q.test, on=end, moment=M)
    model.step(target=q, K=pipe.stiffness(q.trial, q.test), F=F).solve()
    angles = results.sample_points(q, xy)[:, 2]
    # Independent section compliance using mean diameter.
    diameter, h = ro+ri, ro-ri
    pterm = 3*pressure*diameter/(h*E) * (diameter/(2*h))**(4/3)*(2*radius/diameter)**(1/3)
    factor = max(1., 1.65*diameter**2 / (4*h*radius*(1+pterm)))
    curvature = 4*M/(E*np.pi*(ro**4-ri**4))
    chord = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    np.testing.assert_allclose(np.diff(angles)/chord,
                               curvature*np.array([1., factor, factor]), rtol=1.e-11)


@pytest.mark.parametrize("nu, shear", [(.1, .4), (.3, .7)])
def test_pressure_and_tip_shear_superposition(nu, shear):
    xy = np.array([[0., 0.], [1., 0.]])
    _, model, q, end = frame(xy)
    E, ro, ri, V = 1.e5, .2, .15, 5.
    pipe = operators.PlanarPipe(young=E, poisson=nu, outer_radius=ro, thickness=ro-ri,
                                pressure=0., shear_factor=shear)
    F = pipe.pressure_load(q.test) + operators.planar_frame_load(q.test, on=end, force=(0., V))
    model.step(target=q, K=pipe.stiffness(q.trial, q.test), F=F).solve()
    u, v, rotation = results.probe(q, at=xy[-1])
    expected_shear = 2*(1+nu)*V / (E*shear*np.pi*(ro**2-ri**2))
    assert u == pytest.approx(0.)
    assert v - rotation/2 == pytest.approx(expected_shear, rel=1.e-11)


def test_invalid_frame_and_elbow_data():
    _, _, q, end, region, radius = elbow()
    props = dict(young=1.e4, poisson=.3, outer_radius=.1, thickness=.02)
    for invalid in [dict(thickness=.1), dict(pressure=-2.), dict(shear_factor=0.),
                    dict(poisson=.5), dict(young=np.nan), dict(bends=((region, .06),))]:
        with pytest.raises(ValueError):
            operators.PlanarPipe(**{**props, **invalid})
    for bends in [((region, radius), (region, radius)), ((region, .11),)]:
        with pytest.raises(ValueError, match="chord"):
            operators.PlanarPipe(**props, bends=bends).stiffness(q.trial, q.test)
    _, _, other, foreign = frame([[0., 0.], [1., 0.]], dim=2)
    with pytest.raises(ValueError, match="P1"):
        operators.planar_frame_operator(other.trial, other.test, rigidities=[1, 2, 3])
    with pytest.raises(ValueError, match="rigidities"):
        operators.planar_frame_operator(q.trial, q.test, rigidities=[1, 0, 1])
    with pytest.raises(ValueError, match="end boundary"):
        operators.planar_frame_load(q.test, on=foreign, moment=1.)
    with pytest.raises(ValueError, match="force"):
        operators.planar_frame_load(q.test, on=end, force=[1, 0, 0])
    with pytest.raises(ValueError, match="facet"):
        operators.planar_frame_load(q.test, on=mesh.face(end.domain, axis="x", value=8.), moment=1.)
