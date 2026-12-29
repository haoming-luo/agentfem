# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""MPI-safe quantities of interest assembled from finite-element expressions."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import sqrt
from operator import index as integer_index

import numpy as np
import basix
import ufl
from dolfinx import fem
from dolfinx import geometry as geometry_api
from mpi4py import MPI

from ._field_metadata import element_degree as _space_degree
from .. import fields as field_api
from .. import _axisymmetric
from .. import _mpi_collectives
from ..kernel import dofs


@dataclass(frozen=True)
class PointSample:
    """Point values with distinct mesh coverage and numerical validity masks."""
    coordinates: np.ndarray
    values: np.ndarray
    located: np.ndarray
    finite: np.ndarray

    def summary(self):
        count = len(self.located)
        valid = self.located & self.finite
        return {"point_count": count, "located_count": int(np.sum(self.located)),
                "finite_count": int(np.sum(valid)),
                "mesh_coverage": float(np.mean(self.located)) if count else None,
                "valid_coverage": float(np.mean(valid)) if count else None,
                "missing_indices": np.flatnonzero(~self.located).tolist(),
                "nonfinite_inside_indices": np.flatnonzero(self.located & ~self.finite).tolist()}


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
    """Return the global integral of a scalar, vector, or tensor expression."""

    shape = tuple(getattr(expression, "ufl_shape", ()))
    selected_comm = comm or _comm_from_measure(measure)
    if not shape:
        return _assemble_component(expression, measure, selected_comm)
    values = np.empty(shape, dtype=float)
    for index in np.ndindex(shape):
        values[index] = _assemble_component(
            expression[index],
            measure,
            selected_comm,
        )
    return values


def average(expression, *, measure=ufl.dx, comm=None):
    """Return the measure-weighted global average of an expression."""

    selected_comm = comm or _comm_from_measure(measure)
    volume = _assemble_component(ufl.as_ufl(1.0), measure, selected_comm)
    if volume <= 0.0:
        raise ValueError("average requires a measure with positive total weight.")
    return integral(expression, measure=measure, comm=selected_comm) / volume


def l2_norm(expression, *, measure=ufl.dx, comm=None) -> float:
    """Return ``sqrt(integral(inner(value, value)))`` globally."""

    selected_comm = comm or _comm_from_measure(measure)
    squared = _assemble_component(
        ufl.inner(expression, expression),
        measure,
        selected_comm,
    )
    return sqrt(max(0.0, squared))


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
    from ..constitutive.quadrature import _cell_expression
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
    return integral(weight * expression, measure=_region_measure(on))


def region_average(expression, *, on, study=None):
    """Return a measure-weighted average over a named mesh region."""

    weight = _axisymmetric.integration_weight(on.domain, study)
    measure = _region_measure(on)
    denominator = integral(weight, measure=measure, comm=on.domain.comm)
    if denominator <= 0.0:
        from ..validation import ValidationReport, issue
        ValidationReport.from_issues((issue("AFM-REGION-EMPTY", "observation.region",
            "region_average requires a region with positive measure.",
            hint="Inspect the region selector/tag and physical measure before computing an average.",
            region=getattr(on, "name", None), measure=float(denominator)),), scope="result_observation").raise_if_errors()
    return integral(weight * expression, measure=measure, comm=on.domain.comm) / denominator


def region_measure(*, on, study=None) -> float:
    """Return the global length, area, or volume of a named region."""

    measure = _region_measure(on)
    comm = _comm_from_measure(measure)
    weight = _axisymmetric.integration_weight(on.domain, study)
    return float(_assemble_component(weight, measure, comm))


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
    unambiguous physical location.
    """

    selected_field = (
        field.field
        if hasattr(field, "field") and getattr(field, "field") is not None
        else field
    )
    function = field_api.unwrap(selected_field)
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
    reaction = problem.reaction_field(name=name)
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
    from .._nodal import nodal_selection
    solution = field_api.unwrap(field)
    space = solution.function_space
    if (space.ufl_element().family_name != "P" or space.ufl_element().discontinuous
            or any(a.ufl_function_space() != space for a in stiffness.expression.arguments())
            or stiffness.role != "matrix"):
        raise ValueError("Expected a stiffness on the same continuous nodal field.")
    _, indices = nodal_selection(at=at, tolerance=tolerance)._bind_space(space)
    solution.x.scatter_forward()
    form = ufl.action(stiffness.expression, solution)
    if load is not None:
        if load.role != "vector" or load.expression.arguments() != form.arguments():
            raise ValueError("Supply a force on the same test space.")
        form -= load.expression
    rows = _owned_loads(form, space).reshape(-1, space.dofmap.index_map_bs)
    local = np.zeros((len(indices), rows.shape[1]))
    for j, i in enumerate(indices):
        if i >= 0:
            local[j] = rows[i]
    return space.mesh.comm.allreduce(local)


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
    reaction_field = problem.reaction_field()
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


def probe(field, *, at, padding: float = 1.0e-10):
    """Return one scalar, vector, or tensor field value at a physical point."""

    function = field_api.unwrap(field)
    point = _single_point(at, function.function_space.mesh)
    value = sample_points(function, point, padding=padding)[0]
    return value.item() if np.asarray(value).ndim == 0 else np.asarray(value).copy()


def sample_points(
    field,
    points,
    *,
    padding: float = 1.0e-10,
    missing: str = "raise",
    return_info: bool = False,
    component=None,
    study=None,
) -> np.ndarray | PointSample:
    """Evaluate a finite-element field at common physical points under MPI.

    Every rank must call this function with identical point coordinates.  One
    deterministic rank evaluates each point in an owned cell, then the values
    are shared collectively.  For discontinuous fields, a point exactly on an
    interelement boundary uses the lowest-rank, lowest-local-cell candidate;
    sample inside the intended cell when a one-sided value is required.
    Use component="ZZ" with an axisymmetric FieldResult or supply study=...
    for a raw field. Integer and tuple component indices are also accepted.
    """

    from .core import FieldResult
    from ._components import component_index
    function = field_api.unwrap(field.field if isinstance(field, FieldResult) else field)
    domain = function.function_space.mesh
    comm = domain.comm
    try:
        selection = None if component is None else component_index(field, component, study=study)
        if isinstance(field, FieldResult) and field.location == "quadrature_points":
            raise ValueError("Quadrature fields require explicit recovery before spatial sampling.")
        selected_padding = float(padding)
        if not np.isfinite(selected_padding) or selected_padding < 0.0:
            raise ValueError("sample_points padding must be finite and non-negative.")
        selected_missing = str(missing).lower()
        if selected_missing not in {"raise", "nan"}:
            raise ValueError("sample_points missing must be 'raise' or 'nan'.")
        coordinates = _point_array(points, domain)
        coordinate_error = None
    except (TypeError, ValueError) as exc:
        coordinate_error = str(exc)
    coordinate_errors = _mpi_collectives.object_allgather(comm, coordinate_error)
    if any(error is not None for error in coordinate_errors):
        raise ValueError("sample_points: " + "; ".join(
            f"rank {rank}: {error}" for rank, error in enumerate(coordinate_errors)
            if error is not None))
    contract = (selected_missing, selected_padding, tuple(function.ufl_shape), function.x.array.dtype.str, selection)
    contracts = _mpi_collectives.object_allgather(comm, contract)
    if any(item != contracts[0] for item in contracts):
        raise ValueError("AFM-POINT-CONTRACT: missing policy, padding, field shape, scalar dtype and component must agree on every rank.")
    _require_collective_points(coordinates, comm)
    point_count = int(coordinates.shape[0])
    if point_count == 0:
        shape = () if selection is not None else tuple(getattr(function, "ufl_shape", ()))
        empty = np.empty((0, *shape), dtype=function.x.array.dtype)
        return PointSample(coordinates, empty, np.empty(0, dtype=bool), np.empty(0, dtype=bool)) if return_info else empty

    topology = domain.topology
    owned_count = int(topology.index_map(topology.dim).size_local)
    from ..provenance import collective_call

    def locate_owned():
        local_cells = np.full(point_count, -1, dtype=np.int32)
        if owned_count:
            owned_cells = np.arange(owned_count, dtype=np.int32)
            tree = geometry_api.bb_tree(domain, topology.dim, padding=selected_padding, entities=owned_cells)
            candidates = geometry_api.compute_collisions_points(tree, coordinates)
            collisions = geometry_api.compute_colliding_cells(domain, candidates, coordinates)
            for index in range(point_count):
                cells = np.asarray(collisions.links(index), dtype=np.int32)
                cells = cells[cells < owned_count]
                if cells.size:
                    local_cells[index] = int(np.min(cells))
        return local_cells

    local_cells = collective_call(locate_owned, comm=comm, label="AFM-POINT-LOCATION")

    local_owner = np.where(local_cells >= 0, comm.rank, comm.size).astype(np.int32)
    owner = np.empty_like(local_owner)
    comm.Allreduce(local_owner, owner, op=MPI.MIN)
    missing_indices = np.flatnonzero(owner == comm.size)
    if missing_indices.size and selected_missing == "raise":
        listed = ", ".join(str(int(index)) for index in missing_indices[:8])
        from ..validation import ValidationReport, issue
        ValidationReport.from_issues((issue("AFM-POINT-OUTSIDE", "observation.points",
            f"sample_points could not locate point indices [{listed}] in the mesh.",
            hint="Check point units and reference coordinates; use missing='nan' only when incomplete coverage is intentional.",
            missing_indices=missing_indices.tolist()),), scope="result_observation").raise_if_errors()

    value_shape = tuple(getattr(function, "ufl_shape", ()))
    value_size = int(np.prod(value_shape, dtype=int)) if value_shape else 1
    local_values = np.zeros(
        (point_count, value_size),
        dtype=function.x.array.dtype,
    )
    selected = np.flatnonzero(owner == comm.rank)
    function.x.scatter_forward()

    def evaluate_owned():
        if not selected.size:
            return
        from ..elements._composite_tet_dolfinx import is_composite_space, interpolation_weights
        if is_composite_space(function.function_space):
            V = function.function_space
            evaluated = np.array([
                interpolation_weights(V, int(local_cells[i]), coordinates[i])
                @ function.x.array.reshape(-1, value_size)[V.dofmap.cell_dofs(local_cells[i])]
                for i in selected
            ]).reshape(selected.size, value_size)
        else:
            evaluated = np.asarray(
                function.eval(coordinates[selected], local_cells[selected])
            ).reshape(selected.size, value_size)
        local_values[selected] = evaluated

    collective_call(evaluate_owned, comm=comm, label="AFM-POINT-EVALUATION")
    values = np.empty_like(local_values)
    comm.Allreduce(local_values, values, op=MPI.SUM)
    if missing_indices.size:
        values[missing_indices] = np.nan
    shaped = values.reshape((point_count, *value_shape)) if value_shape else values[:, 0]
    if selection is not None:
        shaped = shaped[(slice(None), *selection)]
    if return_info:
        return PointSample(coordinates, shaped, owner < comm.size,
                           np.all(np.isfinite(shaped.reshape(point_count, -1)), axis=1))
    return shaped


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
    selected_count = integer_index(count)
    if isinstance(count, bool):
        raise ValueError("sample_path count must be an integer.")
    if selected_count < 2:
        raise ValueError("sample_path count must be at least two.")
    if vertices is not None:
        if start is not None or end is not None:
            raise ValueError("AFM-PATH-INPUT: use vertices or start/end, not both.")
        waypoints = _point_array(vertices, domain)[:, :domain.geometry.dim]
    else:
        if start is None or end is None:
            raise ValueError("AFM-PATH-INPUT: supply start/end or vertices.")
        waypoints = np.vstack((_single_point(start, domain), _single_point(end, domain)))[:, :domain.geometry.dim]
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


def _assemble_component(expression, measure, comm) -> float:
    from .. import assembly
    form = assembly.make_form(expression * measure)
    local = fem.assemble_scalar(form)
    return float(comm.allreduce(local, op=MPI.SUM))


def _single_point(point, domain) -> np.ndarray:
    selected = np.asarray(point, dtype=domain.geometry.x.dtype)
    if selected.ndim != 1:
        raise ValueError("A probe point must be one coordinate vector.")
    return _point_array(selected.reshape(1, -1), domain)


def _point_array(points, domain) -> np.ndarray:
    selected = np.asarray(points, dtype=domain.geometry.x.dtype)
    if selected.ndim == 1 and domain.geometry.dim == 1:
        selected = selected.reshape(-1, 1)
    if selected.ndim != 2:
        raise ValueError("Point coordinates must have shape (number, dimension).")
    if not np.all(np.isfinite(selected)):
        raise ValueError("Point coordinates must be finite; NaN/Inf cannot be located in a mesh.")
    geometric_dimension = int(domain.geometry.dim)
    storage_dimension = int(domain.geometry.x.shape[1])
    if selected.shape[1] == storage_dimension:
        return np.ascontiguousarray(selected)
    if selected.shape[1] != geometric_dimension:
        raise ValueError(
            "Point coordinates must match the mesh geometric dimension "
            f"{geometric_dimension}."
        )
    coordinates = np.zeros(
        (selected.shape[0], storage_dimension),
        dtype=domain.geometry.x.dtype,
    )
    coordinates[:, :geometric_dimension] = selected
    return coordinates


def _require_collective_points(points: np.ndarray, comm) -> None:
    digest = sha256(np.ascontiguousarray(points).tobytes()).hexdigest()
    identity = (tuple(int(value) for value in points.shape), digest)
    identities = _mpi_collectives.object_allgather(comm, identity)
    if any(item != identities[0] for item in identities[1:]):
        raise ValueError(
            "sample_points requires identical coordinates on every MPI rank."
        )


def _comm_from_measure(measure):
    domain = measure.ufl_domain()
    cargo = None if domain is None else domain.ufl_cargo()
    comm = getattr(cargo, "comm", None)
    if comm is None:
        raise ValueError(
            "Could not infer an MPI communicator from the integration measure; "
            "pass comm=... explicitly."
        )
    return comm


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
