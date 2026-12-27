# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent checks on shell interpolation, crack work and interface traces."""
import numpy as np
import pytest
import ufl
from dolfinx import fem
from mpi4py import MPI

from agentfem import fields, fracture, mesh, models, operators, results, studies


def test_dkt_constant_curvature_and_rigid_motion():
    d = mesh.mapped_grid(axes=([0., .4, 1.], [0., .6, 1.]),
                         mapping=lambda xy: np.vstack((xy, 0*xy[0])),
                         cell_type="triangle", comm=MPI.COMM_SELF)
    s = fields.shell(d, interpolation="DKT")
    K = operators.linear_shell_operator(s.trial, s.test, young=1200., poisson=.25, thickness=.1)
    assert K.metadata["interpolation"] == "DKT"
    def twice_energy():
        work = ufl.action(ufl.action(K.expression, s.value), s.value)
        return fem.assemble_scalar(fem.form(work))

    s.displacement.interpolate(lambda x: np.vstack((0*x[0], 0*x[0], x[0]**2/2)))
    s.rotation.interpolate(lambda x: np.vstack((0*x[0], -x[0], 0*x[0])))
    assert twice_energy() == pytest.approx(1200*.1**3/(12*(1-.25**2)), rel=1.e-9)
    s.displacement.interpolate(lambda x: np.vstack((-x[1], x[0], x[0]+2)))
    s.rotation.interpolate(lambda x: np.vstack((0*x[0], -1+0*x[0], 1+0*x[0])))
    assert abs(twice_energy()) < 1.e-10

    m = models.create(study=studies.static_solid(dimension=3, assumption="shell"), mesh=d)
    u = m.field(s)
    m.clamp(u, on=mesh.face(d, axis="x", value=0., tag=1))
    m.nodal_force((0., 0., -3.), at=(1., 1., 0.))
    result = m.step(target=u, K=K).solve_result()
    uz = results.sample_points(u.displacement.collapse(), np.array([[1., 1., 0.]]))[0, 2]
    assert uz < 0.
    assert 2*result.quantity("strain_energy") == pytest.approx(-3*uz)


def test_signed_face_work_and_half_model_factor():
    d = mesh.rectangle((0.,0.), (2.,1.), (8,4), cell_type="quadrilateral", comm=MPI.COMM_SELF)
    face = mesh.boundary(d, lambda x: np.isclose(x[1], 0.) & (x[0]<=1.), tag=1, name="lip")
    p = fracture.crack_set(fracture.segment("crack",start=(0.,0.),end=(1.,0.))).tip("crack:end")
    x = ufl.SpatialCoordinate(d)
    u = ufl.as_vector([0., x[0]])
    def evaluate(r, traction):
        return fracture.dolfinx_j_integral_paths(
            d, ufl.Identity(2), u, tip=p, integration_radii=[r],
            face_tractions=[(face,(0.,traction))], symmetry_factor=2.)[0]

    # Integral of (1-x²)^3 from 0 to 1 is 16/35.
    for r in (1., .5):
        assert evaluate(r, 1.).face_work == pytest.approx(2*r*16/35)
        assert evaluate(r,-1.).total-evaluate(r,1.).total == pytest.approx(4*r*16/35)
    with pytest.raises(ValueError, match="radii"):
        evaluate(0., 1.)
    with pytest.raises(ValueError, match="no active"):
        evaluate(1.e-8, 1.)


def test_front_virtual_extension_scaling_and_shape():
    d = mesh.cuboid((0.,0.,0.), (1.,1.,1.), (2,2,2), cell_type="hexahedron", comm=MPI.COMM_SELF)
    x = ufl.SpatialCoordinate(d)
    u = ufl.as_vector([x[0],0.,0.])
    stress = ufl.diag(ufl.as_vector([2.,0.,0.]))
    def j(factor, length):
        return fracture.dolfinx_front_j_integral(
            d, stress, u, extension=factor*u, weighted_length=length)
    # Constant manufactured flux diag(1,-1,-1); rescaling the virtual
    # extension and its line weight equally must not change the integral.
    assert j(1., 1.) == pytest.approx(1.)
    assert j(4., 4.) == pytest.approx(1.)
    with pytest.raises(ValueError, match="positive"):
        j(1., 0.)


def test_dg1_primary_field_retains_both_interface_traces(tmp_path):
    from agentfem.results.output import attach_result_field_output
    meshio = pytest.importorskip("meshio")
    d = mesh.rectangle((0.,0.), (2.,1.), (2,1), cell_type="quadrilateral", comm=MPI.COMM_SELF)
    v = fem.Function(fem.functionspace(d, ("DG", 1, (2,))), name="U")
    for c in range(2):
        local = v.function_space.dofmap.cell_dofs(c)
        v.x.array.reshape((-1, 2))[local, 0] = c+1
    r = results.SimulationResult("linear_static")
    r.add_field("U", v, processing={"method": "primary_finite_element_solution"})
    path = tmp_path / "two.xdmf"
    attach_result_field_output(r, path, strict=True)
    with meshio.xdmf.TimeSeriesReader(path) as reader:
        xyz, _ = reader.read_points_cells()
        _, values, _ = reader.read_data(0)
    assert len(xyz) == 8
    np.testing.assert_array_equal(np.sort(values["U"][np.isclose(xyz[:,0],1.),0]), [1,1,2,2])
