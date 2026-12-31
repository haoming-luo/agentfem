# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""MPI-safe quantities of interest assembled from finite-element expressions."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from operator import index as integer_index

import numpy as np
import basix
import ufl
from dolfinx import fem
from mpi4py import MPI

from ._field_metadata import element_degree as _space_degree
from .. import fields as field_api
from .. import _axisymmetric
from ..kernel import dofs
from ._point_sampling import (
    PointSample as PointSample, probe as probe, sample_points, _point_array,
    _single_point, _require_collective_points as _require_collective_points,
)


@dataclass(frozen=True)
class PathSample:
    """Values sampled along a physical-space segment or polyline."""

    coordinates: np.ndarray
    distance: np.ndarray
    values: np.ndarray
    field_name: str

    def add_to(
        self,
        result,
        *,
        name: str | None = None,
        unit: str | None = None,
        distance_unit: str | None = None,
        description: str = "",
    ):
        """Attach the path as a standard result history and return it."""

        selected_name = name or f"{self.field_name}_path"
        selected_description = description or (
            f"{self.field_name} sampled along a physical-space path."
        )
        return result.add_history(
            selected_name,
            self.distance,
            self.values,
            unit=unit,
            abscissa_name="distance",
            abscissa_unit=distance_unit,
            description=selected_description,
        )


@dataclass(frozen=True)
class RectilinearGridSample:
    """A finite-element field sampled on a Cartesian observation grid.

    ``shape`` follows array order: ``(ny, nx)`` in two dimensions and
    ``(nz, ny, nx)`` in three. ``inside`` distinguishes the physical domain
    from the surrounding bounding box, so irregular domains can retain honest
    ``NaN`` values without confusing them with failed in-domain evaluations.
    """

    axes: tuple[np.ndarray, ...]
    values: np.ndarray
    inside: np.ndarray
    field_name: str
    reduction: str | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(value) for value in self.inside.shape)

    def summary(self) -> dict[str, object]:
        return {
            "kind": "rectilinear_grid_sample",
            "field": self.field_name,
            "shape": self.shape,
            "inside_points": int(np.count_nonzero(self.inside)),
            "outside_points": int(self.inside.size - np.count_nonzero(self.inside)),
            "reduction": self.reduction,
        }


@dataclass(frozen=True)
class StaticForceBalance:
    """Global algebraic force equilibrium for one linear static solid."""

    external: object
    reaction: object
    residual: object
    absolute_error: float
    relative_error: float
    provider_reaction: object = 0.0
    reaction_scope: str = "strong Dirichlet constraints"
    normalization_force: float = 0.0
    resultant_normalization_force: float = 0.0
    moment: dict | None = None
    axial_only: bool = False
    elastic_support: object | None = None

    def as_dict(self) -> dict[str, object]:
        def value(item):
            array = np.asarray(item)
            return float(array) if array.ndim == 0 else array.tolist()

        return {
            **({"moment_about_origin": self.moment} if self.moment is not None else {}),
            "external_force_resultant": value(self.external),
            "reaction_force_resultant": value(self.reaction),
            "provider_reaction_force_resultant": value(self.provider_reaction),
            **({"elastic_support_force_resultant": value(self.elastic_support),
                "strong_reaction_force_resultant": value(
                    self.reaction - self.elastic_support - self.provider_reaction)}
               if self.elastic_support is not None else {}),
            "force_balance_residual": value(self.residual),
            "absolute_error": float(self.absolute_error),
            "relative_error": float(self.relative_error),
            "definition": ("axial (z) component of reaction + assembled external force"
                           if self.axial_only else "reaction + assembled external force"),
            **({"checked_components": ["z"],
                "excluded_radial_generalized_force": float(
                    np.asarray(self.external)[0] + np.asarray(self.reaction)[0]),
                "reason": "Uniform radial variation produces hoop strain, not rigid translation."}
               if self.axial_only else {}),
            "reaction_scope": self.reaction_scope,
            "normalization_force": float(self.normalization_force),
            "normalization": "max(load dof L1, strong-reaction dof L1, sum of provider resultant norms)",
            "resultant_normalization_force": float(self.resultant_normalization_force),
            "resultant_relative_error": (
                float(self.absolute_error / self.resultant_normalization_force)
                if self.resultant_normalization_force else 0.0
            ),
        }


@dataclass(frozen=True)
class StaticWorkBalance:
    """Energy closure including proportional prescribed boundary motion."""

    strain_energy: float
    natural_load_work: float
    prescribed_motion_work: float
    external_work: float
    balance_error: float
    prescribed_dof_count: int
    provider_constraint_work: float = 0.0
    reaction_scope: str = "strong Dirichlet constraints"

    def as_dict(self) -> dict[str, object]:
        return {
            "strain_energy": float(self.strain_energy),
            "natural_load_work": float(self.natural_load_work),
            "prescribed_motion_work": float(self.prescribed_motion_work),
            "provider_constraint_work": float(self.provider_constraint_work),
            "external_work": float(self.external_work),
            "energy_balance_error": float(self.balance_error),
            "prescribed_dof_count": int(self.prescribed_dof_count),
            "path": "linear proportional ramp from zero",
            "reaction_scope": self.reaction_scope,
        }


@dataclass(frozen=True)
class ForceMomentResultant:
    """Integrated force and moment about an explicit physical point."""

    force: np.ndarray
    moment: np.ndarray | float
    about: np.ndarray
    measure: float
    source: str

    def force_component(self, axis: str) -> float:
        """Signed resultant along one global Cartesian axis, in force units."""
        axes = "xyz"[:len(self.force)]
        if not isinstance(axis, str) or len(axis) != 1 or axis not in axes:
            raise ValueError(f"Choose one force component from {axes}.")
        return float(self.force[axes.index(axis)])

    def as_dict(self) -> dict[str, object]:
        moment = np.asarray(self.moment)
        return {
            "force": np.asarray(self.force).tolist(),
            "moment": float(moment) if moment.ndim == 0 else moment.tolist(),
            "about": np.asarray(self.about).tolist(),
            "measure": float(self.measure),
            "source": self.source,
        }


def integral(expression, *, measure=ufl.dx, comm=None):
    """Integrate a scalar, vector or tensor. By default use the field's mesh."""
    return _moments(expression, measure, comm)[0]


def average(expression, *, measure=ufl.dx, comm=None):
    """Return the measure-weighted global average of an expression."""
    value, volume = _moments(expression, measure, comm, weight=1.)
    if volume <= 0.0:
        raise ValueError("average requires a measure with positive total weight.")
    return value / volume


def l2_norm(expression, *, measure=ufl.dx, comm=None) -> float:
    """Return the global L² norm. Invalid data must not look like zero error."""
    field = field_api.unwrap(expression)
    squared = integral(ufl.inner(field, field), measure=measure, comm=comm)
    if squared < 0.:
        raise ValueError("l2_norm requires a nonnegative integral of the squared field.")
    return sqrt(squared)


def quadrature_extrema(
    expression,
    domain,
    *,
    degree: int = 4,
) -> tuple[float, float]:
    """Return global min/max sampled at Basix quadrature points.

    This is useful for bounded nonlinear diagnostics such as ``det(F)``.  It is
    a quadrature-point diagnostic, not a mathematical proof of an element-wise
    bound.
    """

    if tuple(getattr(expression, "ufl_shape", ())):
        raise ValueError("quadrature_extrema currently requires a scalar expression.")
    expression = ufl.as_ufl(expression)
    if not ufl.domain.extract_domains(expression):
        value = float(expression)
        return value, value
    points, _ = basix.make_quadrature(domain.basix_cell(), int(degree))
    from ..assembly import _cell_expression
    evaluator = _cell_expression(expression, points)
    cells = np.arange(
        domain.topology.index_map(domain.topology.dim).size_local,
        dtype=np.int32,
    )
    values = np.asarray(evaluator.eval(domain, cells), dtype=float)
    local_min = float(np.min(values)) if values.size else np.inf
    local_max = float(np.max(values)) if values.size else -np.inf
    return (
        float(domain.comm.allreduce(local_min, op=MPI.MIN)),
        float(domain.comm.allreduce(local_max, op=MPI.MAX)),
    )


def region_integral(expression, *, on, study=None):
    """Integrate over a named region using its declared physical measure.

    Pass the model ``study`` for an axisymmetric meridian so the result uses
    the full-revolution ``2*pi*r`` measure instead of planar unit thickness.
    """

    weight = _axisymmetric.integration_weight(on.domain, study)
    return integral(weight * field_api.unwrap(expression), measure=_region_measure(on))


def region_average(expression, *, on, study=None):
    """Return a measure-weighted average over a named mesh region."""

    weight = _axisymmetric.integration_weight(on.domain, study)
    measure = _region_measure(on)
    value, denominator = _moments(weight * field_api.unwrap(expression), measure, on.domain.comm, weight=weight)
    if denominator <= 0.0:
        from ..validation import ValidationReport, issue
        ValidationReport.from_issues((issue("AFM-REGION-EMPTY", "observation.region",
            "region_average requires a region with positive measure.",
            hint="Inspect the region selector/tag and physical measure before computing an average.",
            region=getattr(on, "name", None), measure=float(denominator)),), scope="result_observation").raise_if_errors()
    return value / denominator


def region_measure(*, on, study=None) -> float:
    """Return the global length, area, or volume of a named region."""

    measure = _region_measure(on)
    weight = _axisymmetric.integration_weight(on.domain, study)
    return integral(weight, measure=measure, comm=on.domain.comm)


def boundary_resultant(traction, *, on, study=None):
    """Integrate traction/flux over a named physical boundary.

    In an axisymmetric study the returned meridional components use the
    full-revolution ``2*pi*r`` measure.  An axial component is a physical
    resultant; a radial component is the circumferential integral of radial
    magnitude, not a Cartesian vector sum (which vanishes by symmetry).
    """

    weight = _axisymmetric.integration_weight(on.domain, study)
    return integral(weight * traction, measure=_region_measure(on))


def section_resultant(stress, *, on, normal=None, about=None) -> ForceMomentResultant:
    """Integrate section force and moment from a Cauchy/nominal stress field."""

    domain = on.domain
    dimension = int(domain.geometry.dim)
    selected_normal = normal if normal is not None else ufl.FacetNormal(domain)
    traction = ufl.dot(stress, selected_normal)
    x = ufl.SpatialCoordinate(domain)
    measure = region_measure(on=on)
    if about is None:
        selected_about = np.asarray(
            average(x, measure=on.measure, comm=domain.comm), dtype=float
        )
    else:
        selected_about = np.asarray(about, dtype=float).reshape(-1)
    if selected_about.size != dimension:
        raise ValueError(f"section_resultant about requires {dimension} components.")
    reference = ufl.as_vector(tuple(float(value) for value in selected_about))
    arm = x - reference
    force = np.asarray(integral(traction, measure=on.measure, comm=domain.comm))
    if dimension == 3:
        moment_expression = ufl.cross(arm, traction)
    elif dimension == 2:
        moment_expression = arm[0] * traction[1] - arm[1] * traction[0]
    else:
        raise NotImplementedError("section_resultant supports 2D and 3D mechanics.")
    moment = integral(moment_expression, measure=on.measure, comm=domain.comm)
    return ForceMomentResultant(force, moment, selected_about, measure, "section_stress")


def free_body_resultant(
    *,
    boundary_tractions=(),
    body_forces=(),
    about,
) -> ForceMomentResultant:
    """Integrate boundary and volume forces into one free-body resultant."""

    contributions = tuple(boundary_tractions) + tuple(body_forces)
    if not contributions:
        raise ValueError("free_body_resultant requires at least one force contribution.")
    first_expression, first_region = contributions[0]
    domain = first_region.domain
    dimension = int(domain.geometry.dim)
    selected_about = np.asarray(about, dtype=float).reshape(-1)
    if selected_about.size != dimension:
        raise ValueError(f"free_body_resultant about requires {dimension} components.")
    force = np.zeros(dimension)
    moment = np.zeros(3) if dimension == 3 else 0.0
    total_measure = 0.0
    reference = ufl.as_vector(tuple(float(value) for value in selected_about))
    x = ufl.SpatialCoordinate(domain)
    for expression, region in contributions:
        if region.domain is not domain:
            raise ValueError("All free-body contributions must use the same mesh.")
        force += np.asarray(integral(expression, measure=region.measure, comm=domain.comm))
        arm = x - reference
        moment_expression = (
            ufl.cross(arm, expression)
            if dimension == 3
            else arm[0] * expression[1] - arm[1] * expression[0]
        )
        moment += integral(moment_expression, measure=region.measure, comm=domain.comm)
        total_measure += region_measure(on=region)
    return ForceMomentResultant(
        force, moment, selected_about, total_measure, "free_body_forces"
    )


def field_extrema(
    field,
    *,
    magnitude: bool = False,
    location: bool = False,
) -> dict[str, object]:
    """Return MPI-global field extrema, optionally with physical locations.

    Values are sampled at finite-element dofs. For a scalar DG0 field these are
    cell values and the reported location is the cell interpolation point. For
    a vector field ``magnitude=True`` reports nodal vector norms. Tensor
    component extrema retain the compact legacy result and do not claim one
    unambiguous physical location. For a subfield, global DOF numbers
    refer to its collapsed space, not the mixed parent.
    """

    selected_field = (
        field.field
        if hasattr(field, "field") and getattr(field, "field") is not None
        else field
    )
    function = field_api._standalone(field_api.unwrap(selected_field))
    values = np.asarray(dofs.owned_array(function), dtype=float)
    shape = tuple(getattr(function, "ufl_shape", ()))
    if magnitude:
        if len(shape) != 1:
            raise ValueError("field_extrema(magnitude=True) requires a vector field.")
        components = int(shape[0])
        if values.size % components:
            raise ValueError("Vector dof storage is incompatible with its value shape.")
        values = np.linalg.norm(values.reshape(-1, components), axis=1)
    comm = function.function_space.mesh.comm
    local_min = float(np.min(values)) if values.size else np.inf
    local_max = float(np.max(values)) if values.size else -np.inf
    output = {
        "minimum": float(comm.allreduce(local_min, op=MPI.MIN)),
        "maximum": float(comm.allreduce(local_max, op=MPI.MAX)),
        "magnitude": bool(magnitude),
    }
    if not location:
        return output
    if shape and not magnitude:
        raise ValueError(
            "field_extrema(location=True) requires a scalar field or "
            "magnitude=True for a vector field."
        )

    space = function.function_space
    coordinates = np.asarray(space.tabulate_dof_coordinates(), dtype=float)
    owned_blocks = int(space.dofmap.index_map.size_local)
    coordinates = coordinates[:owned_blocks, : space.mesh.geometry.dim]
    if values.size != owned_blocks:
        raise ValueError(
            "Field storage cannot be mapped one-to-one to interpolation points."
        )
    global_ids = space.dofmap.index_map.local_to_global(
        np.arange(owned_blocks, dtype=np.int32)
    )
    element = getattr(space.element, "basix_element", None)
    is_cellwise = (
        bool(getattr(element, "discontinuous", False))
        and _space_degree(space) == 0
        and not shape
    )
    global_cells = np.full(owned_blocks, -1, dtype=np.int64)
    if is_cellwise:
        cell_map = space.mesh.topology.index_map(space.mesh.topology.dim)
        owned_cells = np.arange(cell_map.size_local, dtype=np.int32)
        cell_ids = cell_map.local_to_global(owned_cells)
        for local_cell, global_cell in zip(owned_cells, cell_ids):
            cell_dofs = space.dofmap.cell_dofs(int(local_cell))
            if len(cell_dofs) == 1 and int(cell_dofs[0]) < owned_blocks:
                global_cells[int(cell_dofs[0])] = int(global_cell)

    def candidate(index: int | None):
        if index is None:
            return None
        return (
            float(values[index]),
            int(comm.rank),
            int(global_ids[index]),
            tuple(float(value) for value in coordinates[index]),
            int(global_cells[index]) if is_cellwise else None,
        )

    local_minimum = candidate(int(np.argmin(values)) if values.size else None)
    local_maximum = candidate(int(np.argmax(values)) if values.size else None)
    minimum_candidates = [item for item in comm.allgather(local_minimum) if item]
    maximum_candidates = [item for item in comm.allgather(local_maximum) if item]
    minimum = min(minimum_candidates, key=lambda item: (item[0], item[1], item[2]))
    maximum = max(maximum_candidates, key=lambda item: (item[0], -item[1], -item[2]))
    output.update(
        {
            "sampling": "cell_values" if is_cellwise else "finite_element_dofs",
            "field_representation": (
                getattr(field, "processing", {}).get(
                    "representation", "finite_element_dofs"
                )
                if getattr(field, "processing", {})
                else "finite_element_dofs"
            ),
            "space_family": str(
                getattr(
                    element,
                    "family",
                    getattr(space.element, "family_name", "finite_element"),
                )
            ),
            "space_degree": _space_degree(space),
            "minimum_location": minimum[3],
            "maximum_location": maximum[3],
            "minimum_rank": minimum[1],
            "maximum_rank": maximum[1],
            "minimum_global_dof": minimum[2],
            "maximum_global_dof": maximum[2],
        }
    )
    if is_cellwise:
        output["entity_kind"] = "cell"
        output["minimum_global_cell"] = minimum[4]
        output["maximum_global_cell"] = maximum[4]
    return output


def reaction_resultant(
    problem,
    *,
    on=None,
    component: int | None = None,
    name: str = "RF",
):
    """Return an MPI-global strong-constraint reaction resultant.

    The problem residual is zero on converged free degrees of freedom, so its
    owned-dof sum gives strong Dirichlet reactions.  ``on=boundary`` restricts
    the sum to a named boundary; ``component=...`` returns one component. This
    is essential for displacement-controlled tests where reactions on several
    constrained boundaries would otherwise cancel globally. Affine MPC, weak,
    and contact reactions require dedicated definitions and remain outside
    this helper.
    """

    if not hasattr(problem, "reaction_field"):
        raise TypeError("reaction_resultant requires a problem with reaction_field().")
    reaction = field_api._standalone(problem.reaction_field(name=name))
    values = np.asarray(dofs.owned_array(reaction))
    shape = tuple(getattr(reaction, "ufl_shape", ()))
    comm = reaction.function_space.mesh.comm
    marker = on
    if not shape:
        selected = values
        if marker is not None:
            indices = np.asarray(
                dofs.locate_dofs(reaction.function_space, marker),
                dtype=np.int64,
            )
            indices = indices[indices < values.size]
            selected = values[indices]
        if component is not None:
            raise ValueError("Scalar reaction fields do not accept component=....")
        local = float(np.sum(selected))
        return float(comm.allreduce(local, op=MPI.SUM))
    if len(shape) != 1:
        raise NotImplementedError(
            "Reaction resultants currently require scalar or vector fields."
        )
    components = int(shape[0])
    if values.size % components:
        raise ValueError("Reaction dof storage is incompatible with its value shape.")
    if component is not None:
        selected_component = int(component)
        if not 0 <= selected_component < components:
            raise ValueError(
                f"Reaction component must lie in [0, {components - 1}]."
            )
        if marker is None:
            local = float(
                np.sum(values.reshape((-1, components))[:, selected_component])
            )
        else:
            indices = np.asarray(
                dofs.locate_component_dofs(
                    reaction.function_space,
                    selected_component,
                    marker,
                ),
                dtype=np.int64,
            )
            indices = indices[indices < values.size]
            local = float(np.sum(values[indices]))
        return float(comm.allreduce(local, op=MPI.SUM))
    if marker is None:
        local = np.sum(values.reshape((-1, components)), axis=0)
    else:
        local = np.zeros(components, dtype=values.dtype)
        for selected_component in range(components):
            indices = np.asarray(
                dofs.locate_component_dofs(
                    reaction.function_space,
                    selected_component,
                    marker,
                ),
                dtype=np.int64,
            )
            indices = indices[indices < values.size]
            local[selected_component] = np.sum(values[indices])
    global_values = np.empty_like(local)
    comm.Allreduce(local, global_values, op=MPI.SUM)
    return global_values.reshape(shape)


def external_force_resultant(problem):
    """Return the MPI-global resultant of a static problem's assembled load.

    Linear systems expose ``rhs_form()``; bounded nonlinear procedures may
    expose the exact external-force operator they consumed.  The result
    includes every body, boundary, and other contribution in that operator.
    It is algebraic evidence, not inferred load provenance.
    """

    return _external_force_evidence(problem)[0]


def _external_force_evidence(problem, *, nodal_loads=None):
    """Assemble once and retain a force scale before opposite loads cancel."""
    if hasattr(problem, "system") and hasattr(problem.system, "rhs_form"):
        expression = problem.system.rhs_form()
    else:
        operator = getattr(problem, "external_force_operator", None)
        expression = getattr(operator, "expression", None)
    solution_getter = getattr(problem, "_solution", None)
    solution = (
        solution_getter()
        if callable(solution_getter)
        else getattr(problem, "solution", None)
    )
    if solution is None:
        raise TypeError("external_force_resultant requires a solved field.")
    shape = tuple(getattr(solution, "ufl_shape", ()))
    if expression is None and getattr(problem, "external_force_is_zero", False):
        return (0.0 if not shape else np.zeros(shape, dtype=float)), 0.0
    if expression is None:
        raise TypeError(
            "external_force_resultant requires a system rhs_form() or an "
            "explicit external_force_operator."
        )
    space = solution.function_space
    values = _owned_loads(expression, space)
    comm = space.mesh.comm
    magnitude = float(comm.allreduce(float(np.sum(np.abs(values))), op=MPI.SUM))
    if not shape:
        return float(comm.allreduce(float(np.sum(values)), op=MPI.SUM)), magnitude
    if len(shape) != 1:
        raise NotImplementedError(
            "External resultants currently require scalar or vector fields."
        )
    components = int(shape[0])
    if values.size % components:
        raise ValueError(
            "External-force storage is incompatible with its value shape."
        )
    if nodal_loads is not None:
        nodal_loads.append(values.copy())
    local = np.sum(values.reshape((-1, components)), axis=0)
    global_values = np.empty_like(local)
    comm.Allreduce(local, global_values, op=MPI.SUM)
    return global_values.reshape(shape), magnitude


def nodal_actions(stiffness, field, *, at, load=None, tolerance=1e-10):
    """Ordered global nodal actions Ku (or Ku-F) including any rotation block.

    Evaluate before elimination; at a shared node this sums incident members.
    Only Ku-F on restrained DOFs is a support reaction. Collective on the field.
    """
    from .._mpi_collectives import object_allgather
    from .._nodal import nodal_selection
    from ._point_sampling import _field_layout

    solution = field_api.unwrap(field)
    space = solution.function_space
    comm = space.mesh.comm
    error = contract = None
    try:
        if (space.ufl_element().family_name != "P" or space.ufl_element().discontinuous
                or any(a.ufl_function_space() != space for a in stiffness.expression.arguments())
                or stiffness.role != "matrix"):
            raise ValueError("Expected a stiffness on the same continuous nodal field.")
        selection = nodal_selection(at=at, tolerance=tolerance)
        form = ufl.action(stiffness.expression, solution)
        if load is not None:
            if load.role != "vector" or load.expression.arguments() != form.arguments():
                raise ValueError("Supply a force on the same test space.")
            form -= load.expression
        if comm.size > 1:
            contract = (_field_layout(solution), load is not None, form.signature())
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        error = str(exc)
    reports = object_allgather(comm, (error, contract))
    if any(err is not None for err, _ in reports):
        raise ValueError("AFM-NODAL-ACTIONS: " + "; ".join(
            f"rank {rank}: {err}" for rank, (err, _) in enumerate(reports) if err is not None))
    if any(other != contract for _, other in reports):
        raise ValueError("AFM-NODAL-ACTIONS: field layout, stiffness and load forms must agree on every rank.")
    _, indices = selection._bind_space(space)
    solution.x.scatter_forward()
    rows = _owned_loads(form, space).reshape(-1, space.dofmap.index_map_bs)
    local = np.zeros((len(indices), rows.shape[1]), dtype=rows.dtype)
    ids = np.asarray(indices)
    local[ids >= 0] = rows[ids[ids >= 0]]
    comm.Allreduce(MPI.IN_PLACE, local, op=MPI.SUM)
    return local


def nodal_loads(load):
    """Return the unconstrained load per owned node, in local DOF order.

    Accept a linear form or OperatorForm on a nodal scalar or blocked vector
    space. Rows exclude ghost copies; sum across ranks for a global resultant.
    Components retain their original order, including independent traces.
    """
    expression = getattr(load, "expression", load)
    args = expression.arguments()
    if len(args) != 1 or args[0].number() != 0:
        raise ValueError("Expected a linear load form with one test argument.")
    test = args[0]
    space = test.ufl_function_space()
    shape = test.ufl_shape
    if (len(shape) > 1 or space.dofmap.index_map_bs != (shape[0] if shape else 1)
            or not space.element.interpolation_ident):
        raise ValueError("Use a nodal scalar or blocked vector test space.")
    return _owned_loads(expression, space).reshape((-1, *shape))


def _owned_loads(expression, space):
    from dolfinx import has_petsc
    if not has_petsc:
        from ..backends._serial_linear import assembled_load
        return assembled_load(expression, space)

    import dolfinx.fem.petsc as fem_petsc
    from petsc4py import PETSc

    from .. import assembly
    vector = fem_petsc.assemble_vector(assembly.make_form(expression))
    try:
        vector.ghostUpdate(
            addv=PETSc.InsertMode.ADD,
            mode=PETSc.ScatterMode.REVERSE,
        )
        owned = space.dofmap.index_map.size_local * space.dofmap.index_map_bs
        return vector.array_r[:owned].copy()
    finally:
        vector.destroy()


def _cartesian_moment(reaction, nodal_loads, support_loads=None):
    """Sum owned nodal forces about X=0. Valid only for Cartesian nodal solids."""
    space = reaction.function_space
    dim = space.mesh.geometry.dim
    if (dim not in (2, 3) or space.mesh.topology.dim != dim
            or reaction.ufl_shape != (dim,) or space.dofmap.index_map_bs != dim
            or not getattr(space.element, "interpolation_ident", False)):
        return None
    forces = dofs.owned_array(reaction).reshape(-1, dim)
    if support_loads is not None:
        forces = forces + support_loads.reshape(-1, dim)
    external = nodal_loads[0].reshape(-1, dim) if nodal_loads else np.zeros_like(forces)
    positions = space.tabulate_dof_coordinates()[:len(forces), :dim]

    def moment(values):
        if dim == 2:
            return (positions[:, 0]*values[:, 1] - positions[:, 1]*values[:, 0])[:, None]
        return np.cross(positions, values)

    local = np.stack([moment(external), moment(forces)])
    width = local.shape[-1]
    # One reduction, with scales retained before cancellation, including pure couples.
    packed = np.concatenate((local.sum(axis=1), np.abs(local).sum(axis=1)), axis=1)
    total = np.empty_like(packed)
    space.mesh.comm.Allreduce(packed, total, op=MPI.SUM)
    applied, support = total[:, :width]
    scale = float(np.max(total[:, width:].sum(axis=1)))
    residual = applied + support
    error = float(np.linalg.norm(residual))

    def output(value):
        return float(value[0]) if dim == 2 else value.tolist()

    return {"origin": [0.0]*dim, "configuration": "reference", "external": output(applied),
            "reaction": output(support), "residual": output(residual), "absolute_error": error,
            "normalization_moment": scale, "relative_error": error/scale if scale else None}


def static_force_balance(
    problem,
    *,
    constraints=(),
    provider_duals=(),
    cartesian_moment=False,
    axisymmetric=False,
) -> StaticForceBalance:
    """Evaluate ``R + F = 0`` for a converged static solid.

    For axisymmetric solids the resultants retain both generalized components,
    but only z is a rigid translation. The residual is then a scalar, in z.
    Request cartesian_moment only for linear Cartesian displacement solids.
    The moment is unavailable for provider duals and non-nodal fields.
    Strong-Dirichlet reactions come from the unconstrained residual. Affine
    MPC, weak, contact, and multiplier providers must supply both their
    generalized dual and a physical-space resultant. When either is missing,
    the diagnostic fails closed instead of publishing a partial balance.
    """

    from .. import constraints as constraint_api

    contract = constraint_api.constraint_balance_contract(
        constraints,
        provider_duals=provider_duals,
    )
    if not contract["force_balance_available"]:
        raise NotImplementedError(
            "static_force_balance requires complete strong-Dirichlet reaction "
            "evidence; dedicated provider dual reactions are missing for "
            f"{contract['force_balance_gaps']!r}."
        )

    nodal_loads = [] if cartesian_moment and not provider_duals else None
    external, load_magnitude = (_external_force_evidence(problem) if nodal_loads is None
                                else _external_force_evidence(problem, nodal_loads=nodal_loads))
    strong_reaction = np.asarray(reaction_resultant(problem))
    reaction_field = field_api._standalone(problem.reaction_field())
    reaction_magnitude = float(reaction_field.function_space.mesh.comm.allreduce(
        float(np.sum(np.abs(dofs.owned_array(reaction_field)))), op=MPI.SUM,
    ))
    provider_reaction = np.zeros_like(strong_reaction, dtype=float)
    provider_magnitude = 0.0
    for item in provider_duals:
        selected = np.asarray(item.resultant, dtype=float)
        if selected.size != provider_reaction.size:
            raise ValueError(
                f"Constraint dual {item.constraint_name!r} resultant has "
                f"{selected.size} components; expected {provider_reaction.size}."
            )
        provider_reaction = provider_reaction + selected.reshape(
            provider_reaction.shape
        )
        provider_magnitude += float(np.linalg.norm(selected.reshape(-1)))
    reaction = strong_reaction + provider_reaction
    stiffness = getattr(getattr(problem, "system", None), "stiffness", None)
    if getattr(stiffness, "kind", None) == "elastic_joint":
        # The two independent traces share one physical rigid translation.
        # Taking their 2*d norm separately counts internal tractions as an
        # imbalance. Keep the original nodal L1 magnitudes for normalization.
        dimension = reaction_field.function_space.mesh.geometry.dim
        if axisymmetric or reaction.shape != (2 * dimension,):
            raise ValueError("A matching joint requires two Cartesian displacement traces.")
        external = np.asarray(external).reshape(2, dimension).sum(axis=0)
        strong_reaction = strong_reaction.reshape(2, dimension).sum(axis=0)
        provider_reaction = provider_reaction.reshape(2, dimension).sum(axis=0)
        reaction = strong_reaction + provider_reaction
    support_form = getattr(stiffness, "support_form", None)
    backing = backing_loads = None
    if support_form is not None:
        import ufl
        space = reaction_field.function_space
        if reaction.ndim != 1 or reaction.size != space.dofmap.index_map_bs:
            raise NotImplementedError("Elastic backing requires a blocked displacement field.")
        backing_loads = -_owned_loads(ufl.action(support_form, problem._solution()), space)
        local = backing_loads.reshape(-1, reaction.size).sum(axis=0)
        backing = np.empty_like(local)
        space.mesh.comm.Allreduce(local, backing, op=MPI.SUM)
        reaction_magnitude += space.mesh.comm.allreduce(float(np.abs(backing_loads).sum()), op=MPI.SUM)
        reaction = reaction + backing
    residual = np.asarray(external) + np.asarray(reaction)
    if axisymmetric:
        if residual.shape != (2,) or cartesian_moment:
            raise ValueError("Axisymmetric balance requires (r,z) and no Cartesian moment.")
        residual = np.asarray(residual[1])
    absolute = float(np.linalg.norm(np.atleast_1d(residual)))
    resultant_scale = max(
        float(np.linalg.norm(np.atleast_1d(external))),
        float(np.linalg.norm(np.atleast_1d(reaction))),
        float(np.linalg.norm(np.atleast_1d(strong_reaction))),
        float(np.linalg.norm(np.atleast_1d(provider_reaction))),
    )
    scale = max(load_magnitude, reaction_magnitude, provider_magnitude, resultant_scale)
    relative = 0.0 if scale == 0.0 else absolute / scale
    if residual.ndim == 0:
        residual = float(residual)
    return StaticForceBalance(
        external=external,
        reaction=reaction,
        residual=residual,
        absolute_error=absolute,
        relative_error=relative,
        provider_reaction=(
            float(provider_reaction)
            if provider_reaction.ndim == 0
            else provider_reaction
        ),
        reaction_scope=str(contract["reaction_scope"]),
        normalization_force=scale,
        axial_only=axisymmetric,
        resultant_normalization_force=resultant_scale,
        elastic_support=backing,
        moment=(_cartesian_moment(reaction_field, nodal_loads, backing_loads)
                if nodal_loads is not None else None),
    )


def static_work_balance(
    problem,
    *,
    constraints=(),
    provider_duals=(),
    provider_work=(),
) -> StaticWorkBalance:
    """Evaluate linear-static work including nonzero strong Dirichlet data.

    Natural loads and prescribed values are assumed to ramp proportionally
    from zero.  The prescribed-motion contribution is the trapezoidal path
    integral ``0.5 * R_c dot ubar`` on uniquely constrained owned dofs.  MPC,
    weak, contact, and multiplier constraints contribute through provider-owned
    dual force/coordinate records. No missing channel is inferred as zero.
    """

    if not hasattr(problem, "system") or not hasattr(problem, "reaction_field"):
        raise TypeError("static_work_balance requires a linear system problem.")
    from .. import constraints as constraint_api
    from .. import operators

    contract = constraint_api.constraint_balance_contract(
        constraints,
        provider_duals=provider_duals,
        provider_work=provider_work,
    )
    if not contract["work_balance_available"]:
        raise NotImplementedError(
            "static_work_balance requires inspectable proportional strong-"
            "Dirichlet paths; dedicated provider dual work is missing for "
            f"{contract['work_balance_gaps']!r}."
        )

    solution = problem._solution()
    from dolfinx import has_petsc
    if has_petsc:
        strain = 0.5 * operators.quadratic_form(problem.system.K, solution)
        natural = 0.5 * operators.dual_product(problem.system.F, solution)
        reaction = problem.reaction_field()
        reaction_values = np.asarray(reaction.x.array)
    else:
        from ..backends._serial_linear import actions
        internal, applied = actions(problem.system, solution)
        strain = 0.5 * float(solution.x.array @ internal)
        natural = 0.5 * float(solution.x.array @ applied)
        reaction_values = internal - applied
    block_size = int(solution.function_space.dofmap.index_map_bs)
    prescribed: dict[int, float] = {}
    unsupported = []
    strong_constraints = tuple(
        item
        for item in constraint_api.constraint_assets(constraints)
        if (
            (capability := constraint_api.constraint_capabilities(item))
            is not None
            and capability.kind == "dirichlet_constraint"
        )
    )
    for item in strong_constraints:
        bc = getattr(item, "bc", None)
        if bc is None:
            unsupported.append(type(item).__name__)
            continue
        value = getattr(item, "value", None)
        if value is None:
            value = getattr(item, "constant", None)
        if value is None:
            # A raw backend BC has no inspectable prescribed-motion contract;
            # do not silently assume that its value and work are zero.
            unsupported.append(f"{type(item).__name__}:uninspectable_value")
            continue
        dof_indices, first_ghost = bc.dof_indices()
        selected_dofs = np.asarray(dof_indices[:first_ghost], dtype=np.int64)
        if hasattr(value, "x") and hasattr(value.x, "array"):
            selected_values = np.asarray(value.x.array)[selected_dofs]
        else:
            raw = np.asarray(value.value if hasattr(value, "value") else value)
            flat = raw.reshape(-1)
            if flat.size == 1:
                selected_values = np.full(selected_dofs.shape, float(flat[0]))
            elif flat.size == block_size:
                selected_values = flat[selected_dofs % block_size]
            else:
                raise ValueError(
                    "Prescribed value shape does not match the constrained field."
                )
        for dof, selected_value in zip(selected_dofs, selected_values):
            value_float = float(selected_value)
            previous = prescribed.get(int(dof))
            if previous is not None and not np.isclose(previous, value_float):
                raise ValueError(
                    f"Conflicting prescribed values were found at local dof {dof}."
                )
            prescribed[int(dof)] = value_float
    if unsupported:
        raise NotImplementedError(
            "static_work_balance only accepts strong Dirichlet constraints; "
            f"unsupported={tuple(unsupported)}."
        )
    local_generalized = sum(
        reaction_values[dof] * value
        for dof, value in prescribed.items()
    )
    comm = solution.function_space.mesh.comm
    generalized = float(comm.allreduce(float(local_generalized), op=MPI.SUM))
    prescribed_work = 0.5 * generalized
    accepted_path_names = {
        item.constraint_name for item in provider_work if item.complete
    }
    provider_work_value = float(
        sum(item.value for item in provider_work if item.complete)
        + sum(
            0.5 * np.dot(item.force, item.coordinate)
            for item in provider_duals
            if item.work_complete
            and item.constraint_name not in accepted_path_names
        )
    )
    external = float(natural + prescribed_work + provider_work_value)
    return StaticWorkBalance(
        strain_energy=float(strain),
        natural_load_work=float(natural),
        prescribed_motion_work=float(prescribed_work),
        external_work=external,
        balance_error=float(external - strain),
        prescribed_dof_count=int(comm.allreduce(len(prescribed), op=MPI.SUM)),
        provider_constraint_work=provider_work_value,
        reaction_scope=str(contract["work_scope"]),
    )


def sample_path(
    field,
    *,
    start=None,
    end=None,
    vertices=None,
    count: int = 101,
    padding: float = 1.0e-10,
    missing: str = "raise",
) -> PathSample:
    """Sample a segment or polyline, with uniform cumulative arc-length spacing.

    Supply either start/end or vertices. Corners are retained when they coincide
    with a sample station; distance always follows the supplied polyline.
    """

    function = field_api.unwrap(field)
    domain = function.function_space.mesh
    error = None
    try:
        coordinates, distance = _path_coordinates(domain, start, end, vertices, count)
    except (TypeError, ValueError) as exc:
        error = str(exc)
    errors = domain.comm.allgather(error)
    if any(errors):
        raise ValueError("AFM-PATH-INPUT: " + "; ".join(item for item in errors if item))
    values = sample_points(
        function,
        coordinates,
        padding=padding,
        missing=missing,
    )
    return PathSample(
        coordinates=coordinates,
        distance=distance,
        values=values,
        field_name=str(getattr(function, "name", "field")),
    )


def _path_coordinates(domain, start, end, vertices, count):
    if isinstance(count, (bool, np.bool_)):
        raise ValueError("sample_path count must be an integer.")
    selected_count = integer_index(count)
    if selected_count < 2:
        raise ValueError("sample_path count must be at least two.")
    if vertices is not None:
        if start is not None or end is not None:
            raise ValueError("AFM-PATH-INPUT: use vertices or start/end, not both.")
        waypoints = _point_array(vertices, domain)
    else:
        if start is None or end is None:
            raise ValueError("AFM-PATH-INPUT: supply start/end or vertices.")
        waypoints = np.vstack((_single_point(start, domain), _single_point(end, domain)))
    dim = domain.geometry.dim
    if np.any(waypoints[:, dim:] != 0.):
        raise ValueError("Coordinates outside the geometric dimension must be zero.")
    waypoints = waypoints[:, :dim]
    if len(waypoints) < 2:
        raise ValueError("AFM-PATH-INPUT: at least two vertices are required.")
    lengths = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
    if np.any(lengths <= 0):
        raise ValueError("AFM-PATH-INPUT: consecutive vertices must be distinct.")
    stations = np.r_[0., np.cumsum(lengths)]
    distance = np.linspace(0., stations[-1], selected_count)
    coordinates = np.column_stack([np.interp(distance, stations, waypoints[:, axis])
                                   for axis in range(domain.geometry.dim)])
    return coordinates, distance


def sample_rectilinear_grid(
    field,
    *,
    bbox,
    shape,
    reduction: str | None = None,
    component: int | None = None,
    padding: float = 1.0e-10,
) -> RectilinearGridSample:
    """Sample a scalar or vector field on a 2D/3D rectilinear grid.

    The grid may extend beyond an irregular finite-element domain. Such points
    are represented by ``NaN`` and recorded by ``inside``. Vector values may be
    reduced with ``reduction="magnitude"`` or by selecting ``component=...``.
    The operation is collective and returns the same arrays on every MPI rank.
    """

    function = field_api.unwrap(field)
    domain = function.function_space.mesh
    dimension = int(domain.geometry.dim)
    selected_shape = tuple(int(value) for value in shape)
    selected_bbox = tuple(float(value) for value in bbox)
    if dimension not in {2, 3}:
        raise ValueError("sample_rectilinear_grid supports 2D and 3D meshes.")
    if len(selected_shape) != dimension or any(value < 2 for value in selected_shape):
        raise ValueError(f"shape must contain {dimension} entries, each at least two.")
    if len(selected_bbox) != 2 * dimension:
        raise ValueError(f"bbox must contain {2 * dimension} coordinates.")
    if reduction is not None and component is not None:
        raise ValueError("Pass either reduction=... or component=..., not both.")
    selected_reduction = None if reduction is None else str(reduction).lower()
    if selected_reduction not in {None, "magnitude"}:
        raise ValueError("reduction must be None or 'magnitude'.")

    axes = tuple(
        np.linspace(selected_bbox[2 * axis], selected_bbox[2 * axis + 1], selected_shape[axis])
        for axis in range(dimension)
    )
    indexing_axes = tuple(reversed(axes))
    grids = np.meshgrid(*indexing_axes, indexing="ij")
    points = np.zeros((int(np.prod(selected_shape)), 3), dtype=float)
    for axis in range(dimension):
        points[:, axis] = grids[dimension - 1 - axis].reshape(-1)

    raw = np.asarray(sample_points(function, points, padding=padding, missing="nan"))
    field_shape = tuple(getattr(function, "ufl_shape", ()))
    if field_shape:
        inside = np.all(np.isfinite(raw.reshape(raw.shape[0], -1)), axis=1)
        if component is not None:
            selected_component = int(component)
            if selected_component < 0 or selected_component >= raw.shape[1]:
                raise ValueError(
                    f"component={selected_component} is outside vector size {raw.shape[1]}."
                )
            raw = raw[:, selected_component]
        elif selected_reduction == "magnitude":
            raw = np.linalg.norm(raw, axis=1)
    else:
        inside = np.isfinite(raw)

    array_shape = tuple(reversed(selected_shape))
    trailing = tuple(raw.shape[1:])
    values = raw.reshape((*array_shape, *trailing))
    return RectilinearGridSample(
        axes=axes,
        values=values,
        inside=inside.reshape(array_shape),
        field_name=str(getattr(function, "name", "field")),
        reduction=selected_reduction if component is None else f"component_{component}",
    )


def _local_integral(form):
    from dolfinx import has_petsc
    from .. import assembly

    if not has_petsc and len(form.integrals()) > 1:
        # The precompiled inventory is by integral, not by sum or tag ID.
        return sum(fem.assemble_scalar(assembly.make_form(ufl.Form([term])))
                   for term in form.integrals())
    return fem.assemble_scalar(assembly.make_form(form))


def _moments(expression, measure, comm, *, weight=None):
    """Reduce every component and the optional normalization in one collective."""
    field = ufl.as_ufl(field_api.unwrap(expression))
    if isinstance(measure, ufl.Measure) and measure.ufl_domain() is None:
        domain = ufl.domain.extract_unique_domain(field)
        if domain is None:
            raise ValueError("A constant needs an integration measure with a mesh.")
        measure = measure.reconstruct(domain=domain)
    shape = field.ufl_shape
    terms = [field[i] * measure for i in np.ndindex(shape)] if shape else [field * measure]
    mesh_comm = ufl.domain.extract_unique_domain(terms[0]).ufl_cargo().comm
    if comm is None:
        comm = mesh_comm
    elif isinstance(comm, MPI.Comm) and (
        not comm or MPI.Comm.Compare(mesh_comm, comm) not in (MPI.IDENT, MPI.CONGRUENT)
    ):
        raise ValueError("Integration communicator must match the mesh communicator.")
    if weight is not None:
        terms.append(ufl.as_ufl(weight) * measure)
    local = np.array([_local_integral(term) for term in terms], dtype=float)
    values = np.empty_like(local)
    comm.Allreduce(local, values, op=MPI.SUM)
    if not np.isfinite(values).all():
        raise ValueError("Expected finite integrated results on all ranks.")
    volume = None
    if weight is not None:
        values, volume = values[:-1], float(values[-1])
    return (values.reshape(shape) if shape else float(values[0])), volume


def _region_measure(region):
    measure = getattr(region, "measure", None)
    if measure is None:
        raise ValueError("A named cell or boundary region with a measure is required.")
    return measure


def export_deformed_paths(displacement, path, *, paths, count, reference_axes, current_axes):
    """Write ordered material paths to CSV, one block per polyline.

    Sample the reference mesh. Current positions are X + u with no display
    scaling. Supply enough reference axes to distinguish the selected paths.
    Every rank supplies the same paths; only rank zero writes the file.
    """
    from io import StringIO
    from pathlib import Path
    from .._atomic_text import atomic_write_text
    from ..provenance import collective_call

    field = field_api.unwrap(displacement)
    domain = field.function_space.mesh
    comm = domain.comm
    axes = "xyz"[:domain.geometry.dim]

    def prepare():
        columns = (reference_axes, current_axes)
        if any(not isinstance(s, str) or not s or len(set(s)) != len(s)
               or not set(s) <= set(axes) for s in columns):
            raise ValueError(f"Choose distinct coordinate components from {axes}.")
        if field.ufl_shape != (len(axes),):
            raise ValueError("Expected one displacement component per geometric axis.")
        segments = tuple(paths)
        if not segments:
            raise ValueError("Supply at least one material path.")
        return segments

    segments = collective_call(prepare, comm=comm, label="Deformed paths")
    if len(set(comm.allgather((len(segments), reference_axes, current_axes)))) != 1:
        raise ValueError("All ranks must request the same paths and axes.")
    if field.function_space.component():
        field = field.collapse()
    ref, cur = ([axes.index(c) for c in s] for s in (reference_axes, current_axes))
    rows = []
    for vertices in segments:
        edge = sample_path(field, vertices=vertices, count=count)
        current = edge.coordinates + edge.values
        rows.append(np.column_stack((edge.coordinates[:, ref], current[:, cur])))

    def write():
        if comm.rank == 0:
            header = [f"reference_{c}" for c in reference_axes] + list(current_axes)
            output = StringIO()
            np.savetxt(output, np.vstack(rows), delimiter=",", header=",".join(header), comments="")
            atomic_write_text(path, output.getvalue())

    collective_call(write, comm=comm, label="Deformed path CSV")
    return Path(path)
