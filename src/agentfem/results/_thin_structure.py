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
_BEAMS = {"timoshenko_beam", "euler_bernoulli_beam"}


def beam_section(operator):
    """Identify a unique physical beam in a sum without mutating operator identity."""
    if getattr(operator, "operation", None) not in {"sum", "scale"}:
        return operator.metadata if getattr(operator, "kind", None) in _BEAMS else None

    def sources(record, scaled=False):
        if record.get("operation") in {"sum", "scale"}:
            for part in record["parts"]:
                yield from sources(part["operator"], scaled or record["operation"] == "scale")
        elif record.get("kind") in _BEAMS:
            if scaled:
                raise ValueError("For beam resultants specify physical rigidities directly, "
                                 "not a scaled beam operator.")
            yield record["metadata"]

    candidates = list(sources(operator.summary()))
    if len(candidates) > 1:
        raise ValueError("Multiple beam stiffnesses have ambiguous section resultants; "
                         "supply one physical beam plus auxiliary contributions.")
    return candidates[0] if candidates else None


def beam_vectors(solution):
    """Extract nodal translations and rotations from a blocked six-DOF field."""
    mesh = solution.function_space.mesh
    space = fem.functionspace(mesh, ("P", 1, (3,)))
    displacement, rotation = fem.Function(space), fem.Function(space)
    for target, offset in ((displacement, 0), (rotation, 3)):
        target.interpolate(fem.Expression(
            ufl.as_vector([solution[i + offset] for i in range(3)]),
            space.element.interpolation_points))
        target.x.scatter_forward()
    return displacement, rotation


def line_vectors(solution):
    """A third generalized component is rotation, not transverse displacement."""
    d = solution.function_space.mesh
    space = fem.functionspace(d, ("Lagrange", 1, (3,)))
    u, r = fem.Function(space), fem.Function(space)
    for out, expr in ((u, [solution[0], solution[1], 0.]), (r, [0., 0., solution[2]])):
        out.interpolate(fem.Expression(ufl.as_vector(expr), space.element.interpolation_points))
        out.x.scatter_forward()
    return u, r


def _planar_frame(stiffness):
    """Only an explicit primitive role can identify a frame inside a sum."""
    def declared(record):
        if record.get("operation") in {"scale", "sum"}:
            return any(declared(part["operator"]) for part in record["parts"])
        return record.get("kind") == "planar_frame"

    if getattr(stiffness, "operation", None) in {"scale", "sum"}:
        return declared(stiffness.summary())
    return getattr(stiffness, "kind", None) == "planar_frame"


def beam_moment_reference(step, point):
    """Validate a declared frame and the optional lever-arm origin before solving."""
    import numpy as np
    from ..provenance import collective_call
    from .quantities import _require_collective_points

    stiffness = getattr(step.system, "stiffness", None)
    planar = _planar_frame(stiffness)
    if not planar and beam_section(stiffness) is None:
        if point is None:
            return None
        raise ValueError("moment_reference requires declared planar_frame or 3D beam stiffness.")
    solution = step.problem._solution()
    V = solution.function_space
    dim = 2 if planar else 3

    def validate():
        if planar and (V.mesh.topology.dim != 1 or V.mesh.geometry.dim != 2
                or solution.ufl_shape != (3,) or V.dofmap.index_map_bs != 3
                or not V.element.interpolation_ident or V.element.basix_element.discontinuous
                or getattr(step.study, "assumption", None) == "axisymmetric"):
            raise ValueError("planar_frame requires a continuous nodal (Ux, Uy, Rz) "
                             "field on a Cartesian line embedded in 2D.")
        about = np.zeros(dim) if point is None else np.asarray(getattr(point, "coordinates", point))
        if (about.shape != (dim,) or about.dtype.kind not in "iuf"
                or not np.isfinite(about).all()):
            raise ValueError(f"moment_reference must contain {dim} finite Cartesian coordinates.")
        return about.astype(float)

    about = collective_call(validate, comm=V.mesh.comm, label="AFM-FRAME-REFERENCE")
    if V.mesh.comm.size > 1:
        _require_collective_points(about[None, :], V.mesh.comm)
    return about


def primary_fields(step, solution):
    stiffness = getattr(step.system, "stiffness", None)
    kind = getattr(stiffness, "kind", None)
    if _planar_frame(stiffness):
        # Copy nodal DOFs exactly, including higher-order edge DOFs.
        displacement = solution.copy()
        displacement.x.array[2::3] = 0.
        rotation = solution.sub(2).collapse()
        displacement.name, rotation.name = "U", "Rz"
        displacement.x.scatter_forward()
        rotation.x.scatter_forward()
        return displacement, rotation
    if kind == "line_shell":
        u, r = line_vectors(solution)
        u.name, r.name = "U", "UR"
        return u, r
    if kind not in {"reissner_mindlin_plate", "linear_shell"} and beam_section(stiffness) is None:
        return None
    mesh = solution.function_space.mesh
    if kind == "linear_shell":
        displacement = solution.sub(0).collapse()
        rotation = solution.sub(1).collapse()
    elif kind == "reissner_mindlin_plate":
        space = fem.functionspace(mesh, ("P", 2, (3,)))
        displacement = fem.Function(space)
        if stiffness.metadata["interpolation"] == "Q8":
            V = fem.functionspace(mesh, ("P", 2, (2,)))
            rotation = fem.Function(V)
            displacement.sub(2).interpolate(solution.sub(0))
            for i in range(2):
                rotation.sub(i).interpolate(solution.sub(i+1))
        else:
            w, _ = ufl.split(solution)
            displacement.interpolate(fem.Expression(
                ufl.as_vector((0., 0., w)), space.element.interpolation_points))
            rotation = solution.sub(1).collapse()
    else:
        displacement, rotation = beam_vectors(solution)
    displacement.name = "U"
    rotation.name = "SLOPE" if kind == "reissner_mindlin_plate" else "UR"
    displacement.x.scatter_forward()
    rotation.x.scatter_forward()
    return displacement, rotation


def _shell_expressions(solution, data, *, warped=False):
    if "laminate" in data:
        from ..operators._linear_shell import _laminate_resultants
        return _laminate_resultants(solution, data), data["thickness"]
    from ..backends._coefficients import live_scalars
    domain = solution.function_space.mesh
    from ..operators._linear_shell import _strains
    dkt = data.get("interpolation") == "DKT"
    e, b, g, _ = _strains(solution, domain, warped=warped, dkt=dkt)
    n = ufl.CellNormal(domain)
    P = ufl.Identity(3)-ufl.outer(n, n)
    E, nu, t, k = live_scalars(solution, data["young"], data["poisson"],
                               data["thickness"], data["shear_correction"])

    def elastic(a):
        return (1-nu)*a + nu*ufl.tr(a)*P

    expressions = {"SF": E*t/(1-nu**2)*elastic(e),
                   "SM": E*t**3/(12*(1-nu**2))*elastic(b),
                   "SQ": k*E*t/(2*(1+nu))*g}
    if dkt:
        del expressions["SQ"]  # not an independent shear constitutive law
    return expressions, t


def section_fields(step, solution, requested=None):
    """Recover resultants, never relabel section forces as solid stress."""
    from .projection import project, project_piecewise
    from ._field_metadata import projected_field_processing
    operator = step.system.stiffness
    kind, data = operator.kind, operator.metadata
    if _planar_frame(operator):
        if requested is not None and set(requested) - {"U", "Rz"}:
            raise ValueError("A planar_frame declares U and Rz only. Supply additional fields explicitly.")
        return ()
    section = beam_section(operator)
    if section is not None:
        data = section
        kind = ("euler_bernoulli_beam" if data.get("interpolation") == "cubic_hermite"
                else "timoshenko_beam")
    domain = solution.function_space.mesh
    basis = "global_cartesian"
    warped = kind == "linear_shell" and data.get("interpolation") == "MITC4_PLUS_Q1_Q1"
    if kind == "line_shell":
        from ..operators.line_shell import _kinematics, _resultants, _coordinate
        ax = data["axisymmetric"]
        E, nu, h = data["young"], data["poisson"], data["thickness"]
        _, _, e, b = _kinematics(solution, _coordinate(domain), ax)
        N, M = _resultants(solution, e, b, E, nu, h, ax, data.get("layer_radius", False))
        expressions = {"SF": ufl.as_vector(N), "SM": ufl.as_vector(M)}
        basis = "meridian_hoop" if ax else "longitudinal_transverse"
    elif kind == "linear_shell":
        expressions, t = _shell_expressions(solution, data, warped=warped)
    elif kind == "reissner_mindlin_plate":
        from ..operators.plate import _components
        w, theta = _components(solution)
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
        if kind == "euler_bernoulli_beam":
            # Cell-mean force and moment of a two-node Hermite beam.
            h2 = ufl.CellDiameter(domain)**2
            a = (a[0], 12*a[3]/h2, 12*a[2]/h2, *a[1:])
        expressions = {"SF": ufl.as_vector((a[0]*ufl.dot(du, tangent),
                                             a[1]*ufl.dot(shear, axis1), a[2]*ufl.dot(shear, axis2))),
                       "SM": ufl.as_vector((a[3]*ufl.dot(dr, tangent),
                                             a[4]*ufl.dot(dr, axis1), a[5]*ufl.dot(dr, axis2)))}
        basis = "beam_section_frame_rows"
    names = tuple(expressions) if requested is None else tuple(requested)
    # Keep defaults unchanged. Only the isotropic four-node shell
    # checks material-side orientation, and admits signed layer recovery.
    layers = (_SHELL_POINTS if kind == "linear_shell" and "laminate" not in data and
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
            "per_unit_width": kind not in _BEAMS,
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
        if kind in _BEAMS:
            field._agentfem_processing.update({"frame": data["frame"],
                "component_names": ["Axial", "Shear 1", "Shear 2"] if name == "SF"
                else ["Torsion", "Bending 1", "Bending 2"]})
        result.append(field)
    return tuple(result)


def add_beam_balance(step, solution, result, *, moment_reference=None):
    """Sum nodal forces and X cross force + nodal couple, counting owners once."""
    import numpy as np
    from mpi4py import MPI
    from ..kernel import dofs
    from .quantities import _owned_loads, StaticForceBalance

    K = step.system.stiffness
    planar = _planar_frame(K)
    if not planar and beam_section(K) is None:
        return
    dim, width = (2, 3) if planar else (3, 6)
    about = np.zeros(dim) if moment_reference is None else moment_reference

    def admitted(record):
        if record["operation"] == "sum":
            if len(record["parts"]) != record["metadata"]["operand_count"]:
                return False
        elif record["operation"] != "scale":
            physical = {"planar_frame"} if planar else _BEAMS
            return record["kind"] in physical or record["kind"] == "elastic_support"
        return all(admitted(part["operator"]) for part in record["parts"])

    V = solution.function_space
    support = getattr(K, "support_form", None)
    if (V.dofmap.index_map_bs != width or step.constraint_dual_provider is not None
            or step.problem.mpc_constraint is not None or not admitted(K.summary())
            or (not planar and K.operation == "sum" and support is None)):
        result.metadata["static_equilibrium"] = {
            "status": "unavailable",
            "reason": "Beam balance requires strong supports and declared elastic_support stiffness only.",
        }
        return

    loads = _owned_loads(step.system.rhs_form(), V).reshape(-1, width)
    # Retain reactions only on prescribed DOFs. Free residuals must be
    # allowed to show up as a nonzero equilibrium error.
    residual = dofs.owned_array(step.reaction_field())
    fixed = np.zeros_like(residual)
    for bc in step.bcs:
        indices, owned = bc.dof_indices()
        fixed[indices[:owned]] = residual[indices[:owned]]
    springs = np.zeros_like(loads)
    if support is not None:
        springs = -_owned_loads(ufl.action(support, solution), V).reshape(-1, width)

    xyz = V.tabulate_dof_coordinates()[:len(loads), :dim] - about
    channels = np.stack((loads, fixed.reshape(-1, width), springs))
    forces, couples = channels[:, :, :dim], channels[:, :, dim:]
    if planar:
        arms = (xyz[:, 0]*forces[:, :, 1] - xyz[:, 1]*forces[:, :, 0])[..., None]
    else:
        arms = np.cross(xyz, forces)
    local = np.concatenate((forces, arms+couples, np.abs(forces), np.abs(arms)+np.abs(couples)), axis=2)
    totals = np.empty((3, 2*width), dtype=local.dtype)
    V.mesh.comm.Allreduce(local.sum(axis=1), totals, op=MPI.SUM)
    evidence = {"reaction_scope": "strong_dirichlet_and_declared_elastic_supports",
                "operator": "planar_frame" if planar else "beam", "configuration": "reference"}
    quantities, units = {}, {}
    for offset, end, key, unit in ((0, dim, "force", field_unit(step, "SF")),
                                   (dim, width, "moment", field_unit(step, "SM"))):
        external, strong, elastic = totals[:, offset:end]
        reaction = strong + elastic
        error = reaction + external
        scale = float(np.max(totals[:, offset+width:end+width].sum(axis=1)))
        absolute = float(np.linalg.norm(error))
        data = {"external": external.tolist(), "reaction": reaction.tolist(),
                "strong_reaction": strong.tolist(), "elastic_support": elastic.tolist(),
                "residual": error.tolist(), "absolute_error": absolute,
                "normalization_"+key: scale, "relative_error": absolute/scale if scale else None}
        if key == "moment":
            if planar:
                for label in ("external", "strong_reaction", "elastic_support", "reaction", "residual"):
                    data[label] = data[label][0]
            data.update(origin=about.tolist(), includes_nodal_couples=True, unit=unit,
                        reference_unit=step.result_units.get("primary"), configuration="reference")
            evidence["moment_about_origin"] = data
        else:
            evidence.update(StaticForceBalance(
                external=external, reaction=reaction, residual=error, absolute_error=absolute,
                relative_error=absolute/scale if scale else 0., provider_reaction=np.zeros(dim),
                reaction_scope=evidence["reaction_scope"], elastic_support=elastic,
                normalization_force=scale, resultant_normalization_force=max(
                    float(np.linalg.norm(v)) for v in (external, strong, elastic, reaction))
            ).as_dict())
            evidence["normalization"] = "max(external, strong reaction, elastic support) nodal force L1"
        for label in ("external", "reaction", "strong_reaction", "elastic_support"):
            name = f"{label}_{key}_resultant"
            quantities[name] = data[label]
            units[name] = unit
        quantities[key+"_balance_residual"] = data["residual"]
        units[key+"_balance_residual"] = unit
        if planar:
            quantities[key+"_balance_error"] = absolute
            units[key+"_balance_error"] = unit
        if scale:
            quantities[f"relative_{key}_balance_error"] = data["relative_error"]
            units[f"relative_{key}_balance_error"] = "1"
    result.add_quantities(quantities, units=units, kind="diagnostic")
    result.metadata["static_equilibrium"] = evidence


def field_unit(step, name):
    if name in step.result_units:
        return step.result_units[name]
    if name in {"UR", "SLOPE", "Rz"}:
        return "rad"
    force = step.result_units.get("external_force_resultant")
    length = step.result_units.get("primary")
    if _planar_frame(step.system.stiffness):
        if name == "SF":
            return force
        return f"{force}*{length}" if force and length else None
    if force is None or length is None:
        return None
    if name in _SHELL_POINTS:
        return step.result_units.get("S") or f"({force})/({length})^2"
    if beam_section(step.system.stiffness) is not None:
        return f"({force})*{length}" if name == "SM" else force
    return force if name == "SM" else f"({force})/{length}"


__all__ = ()
