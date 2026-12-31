# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Reusable projection and standard small-strain result fields."""

from __future__ import annotations

import re

import numpy as np
import ufl
from dolfinx import fem
from ufl.algorithms.analysis import extract_coefficients, extract_constants

from .. import _axisymmetric
from .. import fields as field_api
from ..constitutive import elasticity
from ..solvers import LinearSolverOptions, prepare_linear_problem
from .field_catalog import resolve_field_variables


class PreparedProjection:
    """A reusable L2 projection with one assembled mass matrix.

    The projected expression may depend on live finite-element fields. Calling
    :meth:`solve` reassembles only the right-hand side, while retaining the
    projection space, matrix, and KSP. This is the appropriate lifecycle for
    frequency sweeps and time histories that repeatedly recover one field.
    Its weight and integration measure are fixed for this lifecycle; mutable
    coefficients may appear in the projected expression but not in the mass
    operator.
    """

    def __init__(self, problem, output) -> None:
        self._problem = problem
        self.output = output

    @property
    def closed(self) -> bool:
        """Whether the retained projection allocation has been released."""

        return bool(self._problem.closed)

    def _require_open(self) -> None:
        if self.closed:
            raise RuntimeError("PreparedProjection is closed.")

    @property
    def solve_count(self) -> int:
        return int(self._problem.solve_count)

    def solve(self):
        """Project the current expression into the retained output field."""

        self._require_open()
        self._problem.solve()
        return self.output

    def summary(self) -> dict[str, object]:
        return {
            "kind": "prepared_l2_projection",
            "matrix_reused": True,
            "solve_count": self.solve_count,
            "field_name": self.output.name,
        }

    def close(self) -> None:
        """Release the retained PETSc matrix and solver."""

        self._problem.close()

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False


def project(
    expression,
    *,
    domain=None,
    family: str = "DG",
    degree: int = 0,
    name: str = "ProjectedField",
    weight=1.0,
):
    """Return the global L2 projection of a UFL expression.

    ``DG0`` is the conventional default for element stress and strain output:
    it produces a cell-average field rather than a value at an arbitrary
    visualization point. Higher degrees remain available for users who need a
    richer post-processing space.
    """

    selected_degree = int(degree)
    if selected_degree < 0:
        raise ValueError("Projection degree must be non-negative.")
    selected_domain = domain or _expression_domain(expression)
    if selected_domain is None:
        raise ValueError(
            "Could not infer a mesh from the expression; pass domain=... explicitly."
        )
    prepared = _prepare_projection_terms(
        ((expression, ufl.dx(domain=selected_domain), weight),),
        domain=selected_domain,
        family=family,
        degree=selected_degree,
        name=name,
        weight=weight,
    )
    try:
        return prepared.solve()
    finally:
        prepared.close()


def prepare_projection(
    expression,
    *,
    domain=None,
    family: str = "DG",
    degree: int = 0,
    name: str = "ProjectedField",
    weight=1.0,
) -> PreparedProjection:
    """Prepare a reusable global L2 projection with a static mass operator.

    The projected expression may contain changing finite-element fields. The
    ``weight`` and measure must not contain mutable UFL Constants or Functions;
    use :func:`project` after each change when the projection mass operator
    itself evolves.
    """

    selected_degree = int(degree)
    if selected_degree < 0:
        raise ValueError("Projection degree must be non-negative.")
    selected_domain = domain or _expression_domain(expression)
    if selected_domain is None:
        raise ValueError(
            "Could not infer a mesh from the expression; pass domain=... explicitly."
        )
    return _prepare_projection_terms(
        ((expression, ufl.dx(domain=selected_domain), weight),),
        domain=selected_domain,
        family=family,
        degree=selected_degree,
        name=name,
        weight=weight,
        require_static_lhs=True,
    )


def project_piecewise(
    terms,
    *,
    domain=None,
    family: str = "DG",
    degree: int = 0,
    name: str = "ProjectedField",
    weight=1.0,
):
    """Project region-dependent expressions into one finite-element field.

    Each term is ``(expression, measure)``.  This is the result-side analogue
    of assembling a multi-material stiffness from regional contributions: one
    mass problem is assembled over the same material partition, avoiding
    singular per-region projection spaces or case-specific field stitching.
    """

    selected_terms = tuple(terms)
    if not selected_terms:
        raise ValueError("project_piecewise requires at least one regional term.")
    selected_degree = int(degree)
    if selected_degree < 0:
        raise ValueError("Projection degree must be non-negative.")
    selected_domain = domain or _expression_domain(selected_terms[0][0])
    if selected_domain is None:
        raise ValueError(
            "Could not infer a mesh from the expressions; pass domain=... explicitly."
        )
    prepared = _prepare_projection_terms(
        selected_terms,
        domain=selected_domain,
        family=family,
        degree=selected_degree,
        name=name,
        weight=weight,
    )
    try:
        return prepared.solve()
    finally:
        prepared.close()


def _projection_forms(
    terms,
    *,
    domain,
    family,
    degree,
    name,
    weight=1.0,
    require_static_lhs: bool = False,
):
    shape = tuple(getattr(terms[0][0], "ufl_shape", ()))
    element = (str(family), degree) if not shape else (str(family), degree, shape)
    space = fem.functionspace(domain, element)
    trial = ufl.TrialFunction(space)
    test = ufl.TestFunction(space)
    output = fem.Function(space, name=str(name))
    lhs = None
    rhs = None
    for term in terms:
        if len(term) == 2:
            expression, measure = term
            term_weight = weight
        elif len(term) == 3:
            expression, measure, term_weight = term
        else:
            raise ValueError(
                "Projection terms must be (expression, measure[, weight])."
            )
        if tuple(getattr(expression, "ufl_shape", ())) != shape:
            raise ValueError(
                "All piecewise projection expressions need one value shape."
            )
        if isinstance(expression, ufl.constantvalue.Zero) or (
            isinstance(expression, (int, float, np.number)) and expression == 0
        ):
            # Retain the test space in an exactly zero projected field. UFL
            # otherwise erases the linear-form argument before PETSc assembly.
            expression = fem.Constant(domain, np.zeros(shape))
        lhs_term = term_weight * ufl.inner(trial, test) * measure
        rhs_term = term_weight * ufl.inner(expression, test) * measure
        lhs = lhs_term if lhs is None else lhs + lhs_term
        rhs = rhs_term if rhs is None else rhs + rhs_term
    if require_static_lhs and (extract_coefficients(lhs) or extract_constants(lhs)):
        raise ValueError(
            "prepare_projection requires a time-invariant weight and measure; "
            "the projection mass operator contains a mutable UFL coefficient. "
            "Use results.project(...) after each change instead."
        )
    return lhs, rhs, output


def _prepare_projection_terms(terms, **kwargs):
    lhs, rhs, output = _projection_forms(terms, **kwargs)
    from dolfinx import has_petsc
    if not has_petsc:
        from ..backends._serial_linear import PreparedSerialLinear
        return PreparedProjection(PreparedSerialLinear(lhs, rhs, output, projection=True), output)
    problem = prepare_linear_problem(
        lhs,
        rhs,
        output,
        options=LinearSolverOptions(
            ksp_type="cg",
            pc_type="jacobi",
            rtol=1.0e-12,
            atol=1.0e-14,
            error_if_not_converged=True,
        ),
    )
    return PreparedProjection(problem, output)


def small_strain_cell_fields(
    displacement,
    properties,
    *,
    study=None,
    variables=("S", "E", "MISES", "SENER"),
    degree: int = 0,
) -> tuple[object, ...]:
    """Create standard projected fields for linear small-strain elasticity.

    The returned fields use the public result-variable names ``S``, ``E``,
    ``MISES``, and ``SENER``. In two-dimensional plane strain, the von Mises
    calculation includes the constitutively implied out-of-plane stress.
    """

    function = field_api.unwrap(displacement)
    domain = function.function_space.mesh
    requested = resolve_field_variables(variables, finite_strain=False)
    expressions = _small_strain_expressions(
        function,
        properties,
        study=study,
        variables=tuple(item.key for item in requested),
    )
    weight = _axisymmetric.integration_weight(function, study)
    fields = []
    for variable in requested:
        if variable.key == "U":
            continue
        if variable.key not in expressions:
            raise NotImplementedError(
                f"Small-strain output does not provide {variable.key!r}."
            )
        fields.append(
            project(
                expressions[variable.key],
                domain=domain,
                family="DG",
                degree=degree,
                name=variable.key,
                weight=weight,
            )
        )
    return tuple(fields)


def fabric_membrane_cell_fields(
    displacement,
    material,
    *,
    variables=(
        "FABRIC_GENERALIZED_STRAIN",
        "FABRIC_GENERALIZED_RESULTANT",
        "FABRIC_WARP_DIRECTION",
        "FABRIC_WEFT_DIRECTION",
        "SENER",
    ),
    degree: int = 0,
    scale: float = 1.0,
) -> tuple[object, ...]:
    """Project standard woven-membrane observables for inspection and export.

    The fields preserve material-resultant semantics. Generalized strain and
    resultant vectors use ``(warp, weft, trellising)`` component order;
    direction fields are current unit vectors. ``variables`` uses the common
    result-field catalog, including its compatibility aliases. ``scale`` is
    reserved for an explicitly identified same-orientation physical-layer
    group; it scales conjugate resultants and energy, not kinematics.
    """

    selected_scale = float(scale)
    if not np.isfinite(selected_scale) or selected_scale <= 0.0:
        raise ValueError("Fabric result scale must be positive and finite.")
    function = field_api.unwrap(displacement)
    domain = function.function_space.mesh
    expressions = material.membrane_expressions_ufl(function)
    expressions_by_key = {
        "FABRIC_GENERALIZED_STRAIN": ufl.as_vector(
            (
                expressions.warp_strain,
                expressions.weft_strain,
                expressions.shear_angle,
            )
        ),
        "FABRIC_GENERALIZED_RESULTANT": (
            selected_scale * expressions.membrane_resultants
        ),
        "FABRIC_WARP_DIRECTION": expressions.warp_direction,
        "FABRIC_WEFT_DIRECTION": expressions.weft_direction,
        "SENER": selected_scale * expressions.stored_energy,
    }
    selected = resolve_field_variables(variables, finite_strain=True)
    unsupported = tuple(
        variable.key for variable in selected if variable.key not in expressions_by_key
    )
    if unsupported:
        raise ValueError(
            f"Fabric membrane recovery does not provide variables {unsupported!r}."
        )
    return tuple(
        project(
            expressions_by_key[variable.key],
            domain=domain,
            family="DG",
            degree=degree,
            name=variable.key,
        )
        for variable in selected
    )


def fabric_stack_membrane_cell_fields(
    displacement,
    material,
    *,
    variables=(
        "FABRIC_GENERALIZED_STRAIN",
        "FABRIC_GENERALIZED_RESULTANT",
        "FABRIC_WARP_DIRECTION",
        "FABRIC_WEFT_DIRECTION",
        "SENER",
    ),
    degree: int = 0,
) -> tuple[object, ...]:
    """Project unambiguous per-layer observables for a fabric stack.

    A generic fabric request expands into one field per named computational
    layer. The prefix includes the stable stack order and a readable layer
    slug, while the manifest retains every physical layer represented by that
    group. Equal-looking local vectors are never silently summed across unlike
    fibre frames. ``SENER`` additionally produces one aggregate stack-energy
    field.
    """

    from ..constitutive.fabric import FabricStack

    if not isinstance(material, FabricStack):
        raise TypeError("fabric_stack_membrane_cell_fields requires FabricStack.")
    selected = resolve_field_variables(variables, finite_strain=True)
    allowed = {
        "FABRIC_GENERALIZED_STRAIN",
        "FABRIC_GENERALIZED_RESULTANT",
        "FABRIC_WARP_DIRECTION",
        "FABRIC_WEFT_DIRECTION",
        "SENER",
    }
    unsupported = tuple(item.key for item in selected if item.key not in allowed)
    if unsupported:
        raise ValueError(
            "Fabric-stack membrane recovery does not provide variables "
            f"{unsupported!r}."
        )

    requested = tuple(item.key for item in selected)
    fields = []
    for index, layer in enumerate(material.layers):
        layer_fields = fabric_membrane_cell_fields(
            displacement,
            layer.material,
            variables=requested,
            degree=degree,
            scale=layer.multiplicity,
        )
        prefix = _fabric_layer_field_prefix(index, layer.name)
        for field in layer_fields:
            field.name = f"{prefix}__{field.name}"
            fields.append(field)
    if "SENER" in requested:
        function = field_api.unwrap(displacement)
        fields.append(
            project(
                material.membrane_energy_ufl(function),
                domain=function.function_space.mesh,
                family="DG",
                degree=degree,
                name="SENER",
            )
        )
    return tuple(fields)


def fabric_stack_result_manifest(material) -> tuple[dict[str, object], ...]:
    """Return the stable public mapping between layers and field prefixes."""

    from ..constitutive.fabric import FabricStack

    if not isinstance(material, FabricStack):
        raise TypeError("fabric_stack_result_manifest requires FabricStack.")
    return tuple(
        {
            "layer_index": index,
            "layer_name": layer.name,
            "physical_layer_ids": list(layer.physical_layer_ids),
            "multiplicity": layer.multiplicity,
            "field_prefix": _fabric_layer_field_prefix(index, layer.name),
            "fiber_frame": layer.material.frame.as_dict(),
            "field_semantics": "aggregate_over_listed_identical_physical_layers",
        }
        for index, layer in enumerate(material.layers)
    )


def _fabric_layer_field_prefix(index: int, name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", str(name)).strip("_").upper()
    return f"FABRIC_LAYER_{int(index):03d}_{slug or 'LAYER'}"


def small_strain_partition_fields(
    displacement,
    assignments,
    *,
    study=None,
    variables=("S", "E", "MISES", "SENER"),
    degree: int = 0,
    eigenstrains=(),
) -> tuple[object, ...]:
    """Create standard fields for a complete regional material partition.

    ``assignments`` accepts AgentFEM material records or ``(material, region)``
    pairs.  Every assignment contributes its constitutive expression on its
    own cell measure, producing one coherent output field over the mesh.
    """

    function = field_api.unwrap(displacement)
    domain = function.function_space.mesh
    assignments = tuple(assignments)
    normalized = tuple(_material_assignment(item) for item in assignments)
    partition_identity = tuple(_material_assignment_identity(item) for item in assignments)
    if not normalized:
        raise ValueError("small_strain_partition_fields requires material assignments.")
    if len(normalized) > 1 and any(measure is None for _, measure in normalized):
        raise ValueError(
            "Every material in a multi-material result needs a cell region."
        )
    requested = resolve_field_variables(variables, finite_strain=False)
    sources = tuple(eigenstrains)
    weight = _axisymmetric.integration_weight(function, study)
    regional = []
    for properties, measure in normalized:
        regional.append(
            (
                _small_strain_expressions(
                    function,
                    properties,
                    study=study,
                    variables=tuple(item.key for item in requested),
                    eigenstrains=sources,
                ),
                ufl.dx(domain=domain) if measure is None else measure,
            )
        )
    fields = []
    for variable in requested:
        if variable.key == "U":
            continue
        terms = []
        for expressions, measure in regional:
            if variable.key not in expressions:
                raise NotImplementedError(
                    f"Small-strain output does not provide {variable.key!r}."
                )
            terms.append((expressions[variable.key], measure, weight))
        projected = project_piecewise(
            terms,
            domain=domain,
            family="DG",
            degree=degree,
            name=variable.key,
        )
        projected._agentfem_processing = {
            "quantity": variable.name,
            "expression_source": (
                "constitutive_stress_with_eigenstrain"
                if variable.key == "S" and sources
                else "kinematic_strain_decomposition"
                if variable.key in {"E_TOTAL", "E_EIGEN", "E_MECH"}
                else "constitutive_expression"
            ),
            "material_partition": partition_identity,
            "eigenstrain_sources": tuple(source.summary() for source in sources),
        }
        fields.append(projected)
    return tuple(fields)


def _small_strain_expressions(
    function,
    properties,
    *,
    study=None,
    variables=("S", "E", "MISES", "SENER"),
    eigenstrains=(),
):
    total_strain = elasticity.strain(function, study=study)
    dimension = int(total_strain.ufl_shape[0])
    sources = tuple(eigenstrains)
    source_strains = tuple(
        source.strain(properties, dimension=dimension, study=study)
        for source in sources
    )
    eigenstrain = _sum_tensors(source_strains, total_strain)
    mechanical_strain = total_strain - eigenstrain
    temperatures = tuple(
        item
        for item in (source.constitutive_temperature() for source in sources)
        if item is not None
    )
    temperature = temperatures[0] if temperatures else None
    if any(item is not temperature for item in temperatures[1:]):
        raise ValueError(
            "One material result cannot use several independent constitutive "
            "temperature fields. Combine the physical sources before projection."
        )
    stress = elasticity.stress(
        function,
        properties,
        study=study,
        temperature=temperature,
    ) - _sum_tensors(
        tuple(
            source.equivalent_stress(
                properties,
                dimension=dimension,
                study=study,
            )
            for source in sources
        ),
        total_strain,
    )
    expressions = {
        "S": stress,
        "E": total_strain,
        "E_TOTAL": total_strain,
        "E_EIGEN": eigenstrain,
        "E_MECH": mechanical_strain,
        "SENER": 0.5 * ufl.inner(stress, mechanical_strain),
    }
    if ("SENER" in variables and tuple(stress.ufl_shape) == (2, 2)
            and getattr(study, "assumption", None) == "plane_strain" and sources):
        stress_zz, strain_zz = _plane_strain_normal_response(
            mechanical_strain, properties, eigenstrains=sources,
            temperature=temperature,
        )
        expressions["SENER"] += 0.5 * stress_zz * strain_zz
    if "S_MATERIAL" in variables or "E_MATERIAL" in variables:
        orientation = getattr(properties, "orientation", None)
        if orientation is None:
            raise ValueError(
                "S_MATERIAL/E_MATERIAL output requires a declared material orientation."
            )
        basis = ufl.as_matrix(np.asarray(orientation.basis, dtype=float).tolist())
        expressions["S_MATERIAL"] = ufl.dot(
            ufl.transpose(basis), ufl.dot(stress, basis)
        )
        expressions["E_MATERIAL"] = ufl.dot(
            ufl.transpose(basis), ufl.dot(total_strain, basis)
        )
    if "MISES" in variables:
        expressions["MISES"] = _von_mises(
            stress,
            mechanical_strain,
            properties,
            study=study,
            eigenstrains=sources,
            temperature=temperature,
        )
    return expressions


def _material_assignment(assignment):
    if hasattr(assignment, "item") and hasattr(assignment, "region"):
        region = assignment.region
        return assignment.item, None if region is None else region.measure
    try:
        properties, location = assignment
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "A material assignment must be an AgentFEM material record or "
            "a (material, region) pair."
        ) from exc
    return properties, getattr(location, "measure", location)


def _material_assignment_identity(assignment) -> dict[str, object]:
    if hasattr(assignment, "item") and hasattr(assignment, "region"):
        properties = assignment.item
        region = assignment.region
    else:
        properties, region = assignment
    base_properties = getattr(properties, "material", properties)
    coefficient = getattr(base_properties, "thermal_expansion", None)
    return {
        "material": getattr(properties, "name", type(properties).__name__),
        "region": getattr(region, "name", None),
        "region_tag": getattr(region, "tag", None),
        "thermal_expansion": (
            coefficient.as_dict()
            if hasattr(coefficient, "as_dict")
            else coefficient
        ),
        "reference_temperature": getattr(
            base_properties,
            "reference_temperature",
            None,
        ),
    }


def _von_mises(
    stress,
    mechanical_strain,
    properties,
    *,
    study=None,
    eigenstrains=(),
    temperature=None,
):
    shape = tuple(stress.ufl_shape)
    if shape == (3, 3):
        deviator = stress - ufl.tr(stress) / 3.0 * ufl.Identity(3)
        return ufl.sqrt(1.5 * ufl.inner(deviator, deviator))
    if shape != (2, 2):
        raise ValueError("von Mises output requires a 2D or 3D stress tensor.")
    assumption = getattr(study, "assumption", None)
    if assumption == "plane_strain":
        stress_zz, _ = _plane_strain_normal_response(
            mechanical_strain, properties, eigenstrains=eigenstrains,
            temperature=temperature,
        )
    else:
        stress_zz = 0.0
    xx = stress[0, 0]
    yy = stress[1, 1]
    xy = stress[0, 1]
    return ufl.sqrt(
        0.5 * ((xx - yy) ** 2 + (yy - stress_zz) ** 2 + (stress_zz - xx) ** 2)
        + 3.0 * xy**2
    )


def _plane_strain_normal_response(mechanical_strain, properties, *, eigenstrains, temperature):
    """Recover the constrained normal strain/stress for isotropic 2D output."""
    material = getattr(properties, "material", properties)
    if not hasattr(material, "young") or not hasattr(material, "poisson"):
        raise NotImplementedError(
            "Plane-strain invariant output requires an isotropic material "
            "with an out-of-plane stress relation."
        )
    strain_zz = -_sum_scalars(tuple(
        source.strain(material, dimension=3, study=None)[2, 2]
        for source in eigenstrains
    ))
    full = ufl.as_tensor((
        (mechanical_strain[0, 0], mechanical_strain[0, 1], 0.),
        (mechanical_strain[1, 0], mechanical_strain[1, 1], 0.),
        (0., 0., strain_zz),
    ))
    return elasticity.stress_from_strain(full, material, temperature=temperature)[2, 2], strain_zz


def _sum_tensors(values, reference):
    shape = tuple(reference.ufl_shape)
    total = ufl.zero(shape)
    for value in values:
        if tuple(value.ufl_shape) != shape:
            raise ValueError(
                f"Eigenstrain shape {tuple(value.ufl_shape)} does not match {shape}."
            )
        total = total + value
    return total


def _sum_scalars(values):
    total = 0.0
    for value in values:
        total = total + value
    return total


def _expression_domain(expression):
    domains = ufl.domain.extract_domains(expression) if hasattr(expression, "ufl_shape") else ()
    if len(domains) != 1:
        return None
    # Reuse the exact wrapper when available: the single-grid writer
    # deliberately refuses fields associated with different mesh objects.
    for coefficient in ufl.algorithms.extract_coefficients(expression):
        mesh = getattr(getattr(coefficient, "function_space", None), "mesh", None)
        if mesh is not None and mesh.ufl_domain() is domains[0]:
            return mesh
    # Pure spatial expressions may have no function carrying a Python mesh.
    from dolfinx.mesh import Mesh
    cargo = domains[0].ufl_cargo()
    if cargo is None or isinstance(cargo, Mesh):
        return cargo
    return Mesh(cargo, domains[0])


__all__ = [
    "project",
    "project_piecewise",
    "small_strain_cell_fields",
    "fabric_membrane_cell_fields",
    "fabric_stack_membrane_cell_fields",
    "fabric_stack_result_manifest",
    "small_strain_partition_fields",
]
