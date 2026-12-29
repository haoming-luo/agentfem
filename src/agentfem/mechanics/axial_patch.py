# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Condensation of homogeneous, traction-free transverse uniaxial patches."""

import numpy as np
import ufl

from .. import constitutive, eigenstrains, fields, models, operators, results
from .._axisymmetric import is_axisymmetric


def axial_patch_modes(
    domain, *, study, material, loaded, axis, length, area, fixed, element=None,
    units=None, quadrature_degree=4,
):
    """Solve two elastic basis problems for a homogeneous uniaxial history.

    Return axial stress coefficients, nodal coordinates and displacement
    modes for [total axial strain, signed incompressible axial flow strain].
    Supply fixed (region, component) pairs including axial restraint at the
    opposite end. Area is the full cross-section, or width for plane stress.
    The basis is only valid for spatially uniform axial states. Reject patches
    whose stresses fail this check. Returns serial, blocked-vector DOF data.
    """
    dim = domain.geometry.dim
    ring = is_axisymmetric(study)
    if (domain.comm.size != 1 or dim not in (2, 3) or axis not in range(dim)
            or (ring and axis != 1)
            or (dim == 2 and not ring and study.assumption != "plane_stress")):
        raise ValueError("Require serial 3D, plane stress or axial meridian kinematics.")
    if not np.isfinite([length, area]).all() or min(length, area) <= 0:
        raise ValueError("Supply a positive gauge length and cross-section.")
    fixed = tuple(fixed)
    direction = np.full(3 if ring else dim, -.5)
    direction[2 if ring else axis] = 1.
    responses, modes = [], []
    dx = ufl.dx(degree=quadrature_degree)
    for total, vp in ((1., 0.), (0., 1.)):
        model = models.create(study=study, mesh=domain, units=units)
        u = model.field(fields.displacement(domain, element=element))
        mat = model.material(material)
        for region, component in fixed:
            model.fix(u, on=region, component=component)
        model.fix(u, on=loaded, component=axis, value=total*length)
        stiffness = operators.stiffness_operator(u, mat, study=study, measure=dx)
        flow = eigenstrains.prescribed(ufl.as_tensor((vp*np.diag(direction)).tolist()))
        force = None
        if vp:
            force = operators.eigenstrain_vector(u, flow, mat, study=study, measure=dx)
        step = model.step(target=u, K=stiffness, F=force)
        step.solve_result()
        response = results.reaction_resultant(step, on=loaded, component=axis)/area
        responses.append(response)
        xyz = u.space.tabulate_dof_coordinates()[:, :dim]
        modes.append(u.value.x.array.reshape(xyz.shape).copy())
        sigma = constitutive.stress(u.value, mat, study=study)
        sigma -= flow.equivalent_stress(mat, dimension=dim, study=study)
        uniaxial = np.diag((direction == 1.)*response)
        error = sigma - ufl.as_tensor(uniaxial.tolist())
        _, peak = results.quadrature_extrema(ufl.inner(error, error), domain,
                                             degree=quadrature_degree)
        if not np.isfinite([peak, response]).all() or np.sqrt(peak) > 1.e-7*abs(response):
            raise ValueError("Non-uniform or non-axial stress in the proposed patch.")
    if not np.allclose(responses, [material.young, -material.young], atol=0., rtol=1.e-8):
        raise ValueError("Patch response is inconsistent with uniaxial elasticity.")
    return np.array(responses), xyz, np.array(modes)
