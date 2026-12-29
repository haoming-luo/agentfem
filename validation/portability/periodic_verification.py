# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent matching-cell stiffness and multiplier checks for installed runtimes."""

from pathlib import Path
import sys

import numpy as np


def opposite_tractions():
    """Two opposite tractions do no work on a periodic displacement field."""
    from agentfem import constitutive, constraints, fields, mesh, models, solvers, studies
    domain = mesh.rectangle((0., 0.), (1., 1.), (4, 3), cell_type="triangle")
    model = models.create(study=studies.static_solid(dimension=2, assumption="plane_stress"),
                          mesh=domain)
    u = model.field(fields.displacement(domain, degree=2))
    model.material(constitutive.isotropic_elastic(young=1000., poisson=.3, density=1.))
    for i, force in enumerate((-7., 7.)):
        side = mesh.face(domain, axis="x", value=float(i), name="side"+str(i), tag=i+1)
        model.traction((force, 0.), on=side)
    mpc = constraints.rectangular_periodic_mpc(u, axes=(0,))
    pin = constraints.pin(u, at=(0., 0.))
    step = model.step(target=u, K=model.stiffness(u), F=model.external_force(u),
                      constraints=(pin, mpc),
                      solver_options=solvers.LinearSolverOptions(mpc_assembly="algebraic"))
    step.solve()
    dual = mpc.dual_evidence(step.problem)
    x = u.space.tabulate_dof_coordinates()[:, 0]
    distribution = dual.distribution.x.array.reshape(-1, 2)
    forces = [distribution[np.isclose(x, side)].sum(axis=0) for side in (0., 1.)]
    np.testing.assert_allclose(forces, [[7., 0.], [-7., 0.]], atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(u.value.x.array, 0., atol=1.e-12, rtol=0.)
    for key in ("constraint_virtual_work", "resultant_norm", "constraint_gap_linf_norm"):
        assert abs(dual.diagnostics[key]) < 1.e-10
    return forces


def stiffness(kind, degree, assumption):
    from agentfem import constitutive, fields, mechanics, mesh, models, studies
    dim = 3 if assumption is None else 2
    factory = mesh.rectangle if dim == 2 else mesh.cuboid
    domain = factory((0.,)*dim, (1.,)*dim, (3,)*dim, cell_type=kind)
    model = models.create(study=studies.static_solid(dimension=dim, assumption=assumption),
                          mesh=domain)
    w = model.field(fields.displacement(domain, degree=degree))
    E, nu = 847., .27
    model.material(constitutive.isotropic_elastic(young=E, poisson=nu, density=1.))
    result = mechanics.periodic_elasticity(model, w, anchor=(0.,)*dim)
    mu = E/(2*(1+nu))
    lam = 2*mu*nu/(1.-nu if assumption == "plane_stress" else 1.-2*nu)
    exact = mu*np.eye(3 if dim == 2 else 6)
    exact[:dim, :dim] = lam + 2*mu*np.eye(dim)
    C = result.quantity("effective_stiffness")
    np.testing.assert_allclose(C, exact, rtol=1.e-10, atol=1.e-10)
    for key in ("hill_mandel_relative_errors", "periodic_relative_errors",
                "equilibrium_relative_errors"):
        assert max(result.quantity(key)) < 1.e-8
    return C


def probe():
    values = {"forces": opposite_tractions()}
    for kind in ("triangle", "quadrilateral"):
        for degree in (1, 2):
            for mode in ("plane_stress", "plane_strain"):
                values[f"{kind}_{degree}_{mode}"] = stiffness(kind, degree, mode)
    for kind in ("tetrahedron", "hexahedron"):
        values[kind] = stiffness(kind, 1, None)
    return values


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for verification.")
    mode = sys.argv[1]
    if mode != "petsc":
        from verify_installed import guard
        guard(mode)
    import agentfem
    assert Path(agentfem.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    np.savez(Path(sys.argv[2]) / "periodic.npz", **probe())
