"""Curved-strip shape change under release of a uniform bending resultant.

Independent thin-shell, small elastic release. This tests curved geometry,
not plastic history generation in a drawing process.
"""
import numpy as np
import ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI

from test_linear_shell_foundation import roof


def test_cylindrical_release_profile(record_property):
    domain, W, v, op = roof(12, comm=MPI.COMM_WORLD)
    R, beta = 25., np.deg2rad(40)
    curvature = .0001
    moment = curvature*4.32e8*.25**3/12
    clamp = mesh.locate_entities_boundary(domain, 1, lambda x: np.isclose(x[1], 0.))
    edge = mesh.locate_entities_boundary(domain, 1, lambda x: np.isclose(x[1], R*np.sin(beta)))
    tags = mesh.meshtags(domain, 1, np.sort(edge), np.ones(len(edge), dtype=np.int32))
    ds = ufl.Measure("ds", domain=domain, subdomain_data=tags)(1)
    bc = fem.dirichletbc(fem.Function(W), fem.locate_dofs_topological(W, 1, clamp))
    solve = LinearProblem(op.expression, moment*ufl.split(v)[1][0]*ds, bcs=[bc],
        petsc_options_prefix="curved_release_", petsc_options={"ksp_type": "preonly",
        "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"})
    u = solve.solve().sub(0).collapse()
    assert solve.solver.getConvergedReason() > 0
    xyz = u.function_space.tabulate_dof_coordinates()
    b = np.arctan2(xyz[:, 1], xyz[:, 2])
    exact = curvature*R**2*np.column_stack((0*b, np.sin(b)-b*np.cos(b),
                                            b*np.sin(b)+np.cos(b)-1))
    # For each displacement node, compare all three Cartesian components;
    # do not align or rescale the calculated shape.
    error = np.linalg.norm(u.x.array.reshape(-1,3)-exact, axis=1).max(initial=0.)
    tip = curvature*R**2*np.hypot(np.sin(beta)-beta*np.cos(beta),
                                   beta*np.sin(beta)+np.cos(beta)-1)
    normalized = domain.comm.allreduce(error, op=MPI.MAX)/tip
    record_property("max_shape_error_over_tip_displacement", normalized)
    assert normalized < .02
