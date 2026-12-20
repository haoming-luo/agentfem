# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Physical result fields for admitted beam/plate/shell operators.

Splitting belongs here, not in a case or the viewer. The solver's generalized
unknown is untouched. Nonconforming rotations retain their original space;
the common writer supplies an explicitly named cell-average representation.
"""

import ufl
from dolfinx import fem

_SHELL_POINTS = {"S_SP1": -1., "S_SP2": 0., "S_SP3": 1.}


def primary_fields(step, solution):
    kind = getattr(getattr(step.system, "stiffness", None), "kind", None)
    if kind not in {"timoshenko_beam", "reissner_mindlin_plate", "linear_shell"}:
        return None
    mesh = solution.function_space.mesh
    if kind == "linear_shell":
        displacement = solution.sub(0).collapse()
        rotation = solution.sub(1).collapse()
    elif kind == "reissner_mindlin_plate":
        space = fem.functionspace(mesh, ("P", 2, (3,)))
        displacement = fem.Function(space)
        w, _ = ufl.split(solution)
        displacement.interpolate(fem.Expression(
            ufl.as_vector((0., 0., w)), space.element.interpolation_points))
        rotation = solution.sub(1).collapse()
    else:
        space = fem.functionspace(mesh, ("P", 1, (3,)))
        displacement, rotation = fem.Function(space), fem.Function(space)
        for target, offset in ((displacement, 0), (rotation, 3)):
            target.interpolate(fem.Expression(
                ufl.as_vector([solution[i + offset] for i in range(3)]),
                space.element.interpolation_points))
    displacement.name = "U"
    rotation.name = "SLOPE" if kind == "reissner_mindlin_plate" else "UR"
    displacement.x.scatter_forward()
    rotation.x.scatter_forward()
    return displacement, rotation


def _shell_expressions(solution, data, *, warped=False):
    from ..backends._coefficients import live_scalars
    domain = solution.function_space.mesh
    from ..operators._linear_shell import _strains
    e, b, g, _ = _strains(solution, domain, warped=warped)
    n = ufl.CellNormal(domain)
    P = ufl.Identity(3)-ufl.outer(n, n)
    E, nu, t, k = live_scalars(solution, data["young"], data["poisson"],
                               data["thickness"], data["shear_correction"])

    def elastic(a):
        return (1-nu)*a + nu*ufl.tr(a)*P

    expressions = {"SF": E*t/(1-nu**2)*elastic(e),
                   "SM": E*t**3/(12*(1-nu**2))*elastic(b),
                   "SQ": k*E*t/(2*(1+nu))*g}
    return expressions, t


def section_fields(step, solution, requested=None):
    """Recover resultants, never relabel section forces as solid stress."""
    from .projection import project, project_piecewise
    from ._field_metadata import projected_field_processing
    operator = step.system.stiffness
    kind, data = operator.kind, operator.metadata
    domain = solution.function_space.mesh
    basis = "global_cartesian"
    warped = kind == "linear_shell" and data.get("interpolation") == "MITC4_PLUS_Q1_Q1"
    if kind == "linear_shell":
        expressions, t = _shell_expressions(solution, data, warped=warped)
    elif kind == "reissner_mindlin_plate":
        w, theta = ufl.split(solution)
        b, nu = ufl.sym(ufl.grad(theta)), data["poisson"]
        expressions = {"SM": data["bending_rigidity"]*((1-nu)*b+nu*ufl.tr(b)*ufl.Identity(2)),
                       "SQ": data["shear_rigidity"]*(ufl.grad(w)-theta)}
    else:
        tangent, axis1, axis2 = (ufl.as_vector(row) for row in data["frame"])
        displacement = ufl.as_vector([solution[i] for i in range(3)])
        rotation = ufl.as_vector([solution[i] for i in range(3, 6)])
        du = ufl.grad(displacement)*tangent
        dr = ufl.grad(rotation)*tangent
        shear = du-ufl.cross(rotation, tangent)
        a = data["rigidities"]
        expressions = {"SF": ufl.as_vector((a[0]*ufl.dot(du, tangent),
                                             a[1]*ufl.dot(shear, axis1), a[2]*ufl.dot(shear, axis2))),
                       "SM": ufl.as_vector((a[3]*ufl.dot(dr, tangent),
                                             a[4]*ufl.dot(dr, axis1), a[5]*ufl.dot(dr, axis2)))}
        basis = "beam_section_frame_rows"
    names = tuple(expressions) if requested is None else tuple(requested)
    # Keep defaults unchanged. Only the isotropic four-node shell
    # checks material-side orientation, and admits signed layer recovery.
    layers = (_SHELL_POINTS if kind == "linear_shell" and
              data.get("interpolation") in {"MITC4_Q1_Q1", "MITC4_PLUS_Q1_Q1"} else {})
    for name in names:
        if name in layers:
            # Linear through-thickness stress, no transverse shear implied.
            expressions[name] = expressions["SF"]/t + 6*layers[name]*expressions["SM"]/t**2
    if any(name not in expressions for name in names):
        raise ValueError(f"Section outputs must be selected from {tuple(expressions)}.")
    result = []
    for name in names:
        if warped:
            # Use the same four Gauss points as the bilinear shell form.
            dx = ufl.dx(domain=domain, metadata={"quadrature_degree": 2})
            field = project_piecewise(((expressions[name], dx),), domain=domain, name=name)
        else:
            field = project(expressions[name], domain=domain, family="DG", degree=0, name=name)
        field._agentfem_processing = {
            **projected_field_processing(field), "quantity": "section_resultant",
            "basis": basis, "operator": kind,
            "measure": "force" if name != "SM" else "moment",
            "per_unit_width": kind != "timoshenko_beam",
        }
        if kind == "linear_shell" and data.get("interpolation"):
            field._agentfem_processing["interpolation"] = data["interpolation"]
        if warped:
            field._agentfem_processing["quadrature_degree"] = 2
        if name in layers:
            xi = layers[name]
            field._agentfem_processing.update(
                quantity="section_stress", measure="in_plane_stress", per_unit_width=False,
                variable="S", section_point=int(xi)+2, section_points=3, rule="simpson",
                xi=xi, reference_offset=.5*t*xi, normal="oriented_cell_normal",
                recovery="linear_elastic_cell_average")
        if kind == "timoshenko_beam":
            field._agentfem_processing.update({"frame": data["frame"],
                "component_names": ["Axial", "Shear 1", "Shear 2"] if name == "SF"
                else ["Torsion", "Bending 1", "Bending 2"]})
        result.append(field)
    return tuple(result)


def field_unit(step, name):
    if name in step.result_units:
        return step.result_units[name]
    if name in {"UR", "SLOPE"}:
        return "rad"
    force = step.result_units.get("external_force_resultant")
    length = step.result_units.get("primary")
    if force is None or length is None:
        return None
    if name in _SHELL_POINTS:
        return step.result_units.get("S") or f"({force})/({length})^2"
    if step.system.stiffness.kind == "timoshenko_beam":
        return f"({force})*{length}" if name == "SM" else force
    return force if name == "SM" else f"({force})/{length}"


__all__ = ()
