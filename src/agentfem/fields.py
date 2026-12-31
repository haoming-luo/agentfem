# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Application-level unknown fields.

This layer bundles the finite-element space, solution field, trial function,
and test function so beginner workflows can talk about displacement or
temperature instead of V/u/du/v bookkeeping.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI

from . import spaces
from ._mpi_collectives import object_allgather, object_allreduce
from .kernel import dofs
from ._prescribed_fields import PrescribedField, prescribed

_DOCUMENTED_REEXPORTS = {
    "PrescribedField": "_prescribed_fields",
    "prescribed": "_prescribed_fields",
}


@dataclass
class Field:
    """Tensor-like finite-element field with immediate-value algebra.

    Arithmetic is intentionally eager: operations between compatible fields
    create a new DOLFINx function with computed dof values. This mirrors CAE
    field algebra such as Cast3M ``vp = vit0 + res1 * acc0``.
    """

    function: fem.Function
    name: str | None = None

    def __post_init__(self) -> None:
        if self.name is not None:
            self.function.name = self.name

    @property
    def x(self):
        """Return the underlying vector data."""

        return self.function.x

    @property
    def function_space(self):
        """Return the underlying function space."""

        return self.function.function_space

    @property
    def ufl_shape(self):
        """Return the UFL value shape."""

        return self.function.ufl_shape

    @property
    def value(self):
        """Compatibility alias for workflows expecting a field value."""

        return self.function

    def __getattr__(self, name: str):
        return getattr(self.function, name)

    def __len__(self) -> int:
        shape = getattr(self.function, "ufl_shape", ())
        if len(shape) == 0:
            raise TypeError("Scalar fields do not have len().")
        return int(shape[0])

    def __add__(self, other):
        return _binary_field_op(self, other, np.add, "add")

    def __radd__(self, other):
        return _binary_field_op(other, self, np.add, "add")

    def __sub__(self, other):
        return _binary_field_op(self, other, np.subtract, "sub")

    def __rsub__(self, other):
        return _binary_field_op(other, self, np.subtract, "sub")

    def __mul__(self, other):
        return _binary_field_op(self, other, np.multiply, "mul")

    def __rmul__(self, other):
        return _binary_field_op(other, self, np.multiply, "mul")

    def __truediv__(self, other):
        return _binary_field_op(self, other, np.divide, "div")

    def __rtruediv__(self, other):
        return _binary_field_op(other, self, np.divide, "div")

    def __neg__(self):
        return _binary_field_op(self, -1, np.multiply, "neg")

    def assign(self, source) -> None:
        """Assign another compatible field, DOLFINx function, or scalar."""

        assign(self, source)

    def copy(self, *, name: str | None = None) -> "Field":
        """Return a numerical copy of this field."""

        function = _standalone(self.function)
        result = empty_like(function, name=name or self.function.name)
        dofs.copy_function(result.function, function)
        role = _warp_role(self.function)
        if role is not None:
            result.function._agentfem_warp_compatible = role
        return result

    def summary(self) -> dict[str, object]:
        """Return a compact field summary."""

        return {
            "name": self.function.name,
            "kind": "field",
            "shape": self.ufl_shape,
            "space": str(self.function_space.ufl_element()),
        }


@dataclass(frozen=True)
class UnknownField:
    """Finite-element unknown bundle for application-level workflows."""

    name: str
    space: object
    value: object
    trial: object
    test: object
    kind: str = "unknown"

    @property
    def function_space(self):
        """Compatibility alias for the underlying function space."""

        return self.space

    def summary(self) -> dict[str, object]:
        """Return an inspectable field summary."""

        element = self.space.ufl_element()
        return {
            "name": self.name,
            "kind": self.kind,
            "element": str(element),
            "value_name": getattr(self.value, "name", self.name),
            **({"element_policy": self.space._agentfem_element_policy.summary()}
               if hasattr(self.space, "_agentfem_element_policy") else {}),
        }

    def assign_from(self, other) -> None:
        """Copy values from another unknown field or DOLFINx function."""

        _assign(self.value, unwrap(other), allow_equivalent=True)

    def max_value(self) -> float:
        """Return the distributed maximum value of the field."""

        values = dofs.owned_array(_standalone(self.value))
        # A rank with no entries must still participate, even for all-negative fields.
        local = float(np.max(values)) if values.size else -np.inf
        return object_allreduce(self.value.function_space.mesh.comm, local, op=MPI.MAX)

    def max_abs(self) -> float:
        """Return the distributed maximum absolute value of the field."""

        values = dofs.owned_array(_standalone(self.value))
        local = float(np.max(np.abs(values))) if values.size else 0.0
        return object_allreduce(self.value.function_space.mesh.comm, local, op=MPI.MAX)


@dataclass(frozen=True)
class DisplacementPressureUnknown:
    """Mixed displacement/pressure unknown for hybrid solid mechanics.

    ``displacement`` and ``pressure`` are views of one monolithic mixed
    solution.  Users apply mechanical constraints to ``displacement`` while
    the nonlinear problem solves both fields together.
    """

    name: str
    space: object
    value: object
    trial: tuple[object, object]
    test: tuple[object, object]
    displacement: UnknownField
    pressure: UnknownField
    displacement_degree: int = 2
    pressure_degree: int = 0
    pressure_family: str = "DG"
    kind: str = "displacement_pressure"

    @property
    def function_space(self):
        return self.space

    @property
    def ufl_shape(self):
        return None

    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "element": str(self.space.ufl_element()),
            **self.identity(),
            "pressure_interpolation": ("continuous" if self.pressure_family == "CG"
                                       else "cellwise_discontinuous"),
            "pressure_unknowns_per_cell": int(
                self.space.ufl_element().sub_elements[1].dim
            ),
        }

    def identity(self) -> dict[str, object]:
        """Return the scientific interpolation identity of the mixed field."""

        return {
            "kind": self.kind,
            "displacement_degree": int(self.displacement_degree),
            "pressure_family": self.pressure_family,
            "pressure_degree": int(self.pressure_degree),
        }

    def collapsed_displacement(self, *, name: str = "U"):
        """Return a standalone displacement field copied from the mixed state."""

        return _standalone_component(self.value, 0, name=name)

    def collapsed_pressure(self, *, name: str = "P"):
        """Return a standalone pressure field copied from the mixed state."""

        return _standalone_component(self.value, 1, name=name)


class _NamedMixed:
    """Independent snapshots of named components, including vector blocks."""

    def snapshots(self):
        return {name: _standalone_component(self.value, i, name=name, warp=False)
                for i, name in enumerate(self.component_names)}

    def refresh(self, components):
        self.value.x.scatter_forward()
        for i, component in enumerate(components):
            component.interpolate(self.value.sub(i))
            component.x.scatter_forward()


@dataclass(frozen=True)
class _ContinuousSolidPair(DisplacementPressureUnknown, _NamedMixed):
    """Preserve mixed-solid displacement semantics in linear-system outputs."""

    component_names = ("U", "P")

    def snapshots(self):
        return {"U": self.collapsed_displacement(), "P": self.collapsed_pressure()}


@dataclass(frozen=True)
class VelocityPressureUnknown(_NamedMixed):
    """Taylor--Hood velocity/pressure unknown for incompressible flow."""

    name: str
    space: object
    value: object
    trial: tuple[object, object]
    test: tuple[object, object]
    velocity: UnknownField
    pressure: UnknownField
    velocity_degree: int = 2
    pressure_degree: int = 1
    kind: str = "velocity_pressure"
    component_names = ("Velocity", "Pressure")

    @property
    def function_space(self):
        return self.space

    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "element": str(self.space.ufl_element()),
            "velocity_degree": int(self.velocity_degree),
            "pressure_degree": int(self.pressure_degree),
            "stability_family": "Taylor-Hood",
        }

    def collapsed_velocity(self, *, name: str = "V"):
        """Return a standalone velocity field copied from the mixed state."""

        return _standalone_component(self.value, 0, name=name, warp=False)

    def collapsed_pressure(self, *, name: str = "P"):
        """Return a standalone pressure field copied from the mixed state."""

        return _standalone_component(self.value, 1, name=name)


def _standalone_component(function, component, *, name, warp=True):
    space = spaces.independent_subspace(function.function_space, component)
    result = fem.Function(space, name=name)
    if result.ufl_shape and not warp:
        # A block's vector shape alone does not give it displacement units.
        result._agentfem_processing = {"warp_compatible": False}
    function.x.scatter_forward()
    result.interpolate(function.sub(component))
    result.x.scatter_forward()
    return result


def _warp_role(field):
    """A vector's geometry role is independent of derived-field registration."""
    role = getattr(field, "_agentfem_processing", {}).get(
        "warp_compatible", getattr(field, "_agentfem_warp_compatible", None))
    if role is not None:
        return bool(role)
    # Conventional names for bare DOLFINx vectors. A declared role wins.
    name = str(getattr(field, "name", "")).casefold()
    if name in ("velocity", "v", "acceleration", "a", "velocity_midstep"):
        return False
    if name in ("displacement", "u") and len(getattr(field, "ufl_shape", ())) == 1:
        return True
    return None


def _warp_vector(field):
    # Keep the historical first-vector convention for untyped primary fields.
    return len(getattr(field, "ufl_shape", ())) == 1 and _warp_role(field) is not False


@dataclass(frozen=True)
class _MixedFields(_NamedMixed, UnknownField):
    component_names: tuple[str, ...] = ()


def mixed_scalar_unknown(domain, *, degrees: dict[str, int]) -> UnknownField:
    """Create ordered continuous scalar fields for a monolithic system.

    Pass e.g. degrees={"a": 2, "b": 1}. Use ufl.split on trial and test,
    component_dirichlet in insertion order, and linear_system(unknown=...).
    For residuals, split w.value and pass the bundle w as the nonlinear
    solution or transient current. solve_result() returns named snapshots.
    """
    return mixed_unknown(domain, degrees=degrees)


def mixed_unknown(domain, *, degrees: dict[str, int], vectors: tuple[str, ...] = ()) -> UnknownField:
    """Ordered continuous Lagrange blocks; vector blocks use the mesh dimension.

    For example degrees={"flux": 2, "potential": 1}, vectors=("flux",).
    Split trial/test with ufl.split, not flat indexing. For incompressible
    flow prefer velocity_pressure, which checks the Taylor–Hood orders.
    """
    import basix.ufl

    if not isinstance(degrees, dict) or len(degrees) < 2 or any(
        not isinstance(key, str) or not key.strip() or key != key.strip() or "/" in key
        or type(order) is not int or order < 1 for key, order in degrees.items()
    ):
        raise ValueError("Expected at least two named scalar or vector fields with positive integer degrees.")
    if (not isinstance(vectors, (tuple, list)) or any(not isinstance(k, str) or k not in degrees
                                                     for k in vectors)
            or len(set(vectors)) != len(vectors)):
        raise ValueError("vectors must name distinct blocks in degrees.")
    domain = getattr(domain, "domain", domain)
    elements = [basix.ufl.element("Lagrange", domain.basix_cell(), order,
                                 shape=(domain.geometry.dim,) if key in vectors else ())
                for key, order in degrees.items()]
    space = fem.functionspace(domain, basix.ufl.mixed_element(elements))
    return _MixedFields(name="Mixed", kind="mixed" if vectors else "mixed_scalar", space=space,
                         component_names=tuple(degrees), value=spaces.named_function(space, "Mixed"),
                         trial=spaces.trial_function(space), test=spaces.test_function(space))


def scalar_unknown(domain, *, name: str = "Unknown", degree: int = 1, value=0.0, element=None) -> UnknownField:
    """Create a scalar finite-element unknown."""

    if element is None:
        V = spaces.scalar_space(domain, degree=degree)
    else:
        from dolfinx import fem
        if degree != 1:
            raise ValueError("Pass an explicit scalar element or degree, not both.")
        V = fem.functionspace(domain, element)
        if V.value_shape:
            raise ValueError("Expected a scalar element.")
    return UnknownField(
        name=name,
        kind="scalar_unknown",
        space=V,
        value=spaces.named_function(V, name, value=value),
        trial=spaces.trial_function(V),
        test=spaces.test_function(V),
    )


def vector_unknown(
    domain,
    *,
    name: str = "Unknown",
    degree: int = 1,
    dim: int | None = None,
    value=0.0,
    element=None,
) -> UnknownField:
    """Create a vector unknown, optionally with a specified vector element."""

    if element is not None:
        if degree != 1 or dim is not None:
            raise ValueError("Pass an explicit element or degree/dim, not both.")
        V = fem.functionspace(domain, element)
        if len(V.value_shape) != 1:
            raise ValueError("Expected an explicit vector element.")
    else:
        V = spaces.vector_space(domain, degree=degree, dim=dim)
    return UnknownField(
        name=name,
        kind="vector_unknown",
        space=V,
        value=spaces.named_function(V, name, value=value),
        trial=spaces.trial_function(V),
        test=spaces.test_function(V),
    )


def _shell_velocity(space, value):
    """Normalize initial rates shared by the explicit shell formulations."""
    if value is None:
        return None
    if isinstance(value, fem.Function):
        if value.function_space != space:
            raise ValueError("Use a velocity in this shell's mixed function space.")
        return value
    if not callable(value):
        vector = np.asarray(value)
        if vector.shape != (3,) or vector.dtype.kind not in "fiu":
            raise ValueError("Use a translation triple, a shell velocity function or rates(x).")
        return vector

    # A triangle can have distinct interpolation sites for translations and
    # rotations. Evaluate the same physical law at each subspace's own sites.
    def component(x, index):
        rates = value(x)
        if not isinstance(rates, (list, tuple)) or len(rates) != 2:
            raise ValueError("Shell rates(x) must return (translation, angular_velocity).")
        data = np.asarray(rates[index])
        if data.dtype.kind not in "fiu" or data.shape not in ((3,), (3, x.shape[1])):
            raise ValueError("Each shell rate must have shape (3,) or (3, number of points).")
        if data.ndim == 1:
            data = np.broadcast_to(data[:, None], (3, x.shape[1]))
        return np.ascontiguousarray(data, dtype=float)

    velocity = fem.Function(space)
    for part in range(2):
        velocity.sub(part).interpolate(lambda x, i=part: component(x, i))
    return velocity


class _ShellUnknown(UnknownField):
    """Boundary-condition views of one generalized field, without copies."""

    @property
    def displacement(self):
        return self.value.sub(0)

    @property
    def rotation(self):
        return self.value.sub(1)

    @property
    def displacement_test(self):
        """Virtual translation for prescribed loads on the midsurface."""
        return ufl.split(self.test)[0]

    def split_dual(self, vector):
        """Return owned force and moment entries in collapsed field order.

        Pass an assembled local action or residual in parent-space order.
        Translation and rotation need not have the same interpolation.
        """
        values = np.asarray(vector)
        owned = dofs.owned_size(self.value)
        if values.shape != (owned,):
            raise ValueError("Supply one assembled entry per owned shell DOF.")

        def block(index):
            _, ids = self.space.sub(index).collapse()
            ids = np.asarray(ids)
            return values[ids[ids < owned]]
        return block(0), block(1)


def shell(domain, *, interpolation=None) -> UnknownField:
    """Create translation and axial rotation for a linear elastic shell.

    Use a 3D midsurface: P2/CR1 on triangles or MITC4-type Q1/Q1 on
    quadrilaterals. Set interpolation="DKT" for a thin faceted triangle
    (linear membrane, discrete Kirchhoff bending, no shear strain).
    Set interpolation="Q8" for eight-node serendipity translation and
    rotation on planar Q1 quadrilateral facets (selective shear integration).
    Clamp the pair or prescribe its displacement and
    rotation separately. Use operators.linear_shell_operator for isotropy
    or operators.laminated_shell_operator for a Q1 or DKT laminate.
    """
    if interpolation == "DKT":
        # Faceted displacement and rotation are both vertex fields.
        import basix.ufl
        if (domain.topology.cell_type.name != "triangle" or domain.geometry.dim != 3
                or domain.ufl_domain().ufl_coordinate_element().embedded_superdegree != 1):
            raise ValueError("DKT requires affine triangular facets embedded in 3D.")
        p = basix.ufl.element("P", "triangle", 1, shape=(3,))
        space = fem.functionspace(domain, basix.ufl.mixed_element([p, p]))
    elif interpolation == "Q8":
        from .elements._quad8 import quad8_shell_element
        if (domain.topology.cell_type.name != "quadrilateral" or domain.geometry.dim != 3
                or domain.ufl_domain().ufl_coordinate_element().embedded_superdegree != 1):
            raise ValueError("Q8 requires first-order quadrilateral surface geometry in 3D.")
        space = fem.functionspace(domain, quad8_shell_element())
    elif interpolation is None:
        space = spaces._shell_space(domain)
    else:
        raise ValueError("Use the default shell interpolation, 'DKT' or 'Q8'.")
    return _ShellUnknown(name="Shell", kind="shell", space=space,
                         value=spaces.named_function(space, "Shell"),
                         trial=spaces.trial_function(space), test=spaces.test_function(space))


def displacement(domain, *, degree: int = 1, dim: int | None = None, value=0.0, element=None, element_policy=None) -> UnknownField:
    """Create a displacement unknown for mechanics workflows."""

    if element_policy is not None:
        from .elements import CompositeTet10Policy
        from .elements._composite_tet_dolfinx import local_order
        if not isinstance(element_policy, CompositeTet10Policy):
            raise TypeError("This displacement factory supports CompositeTet10Policy only.")
        if element is not None or dim is not None or degree != 1:
            raise ValueError("Declare element_policy without degree, dim or element overrides.")
        if element_policy.independent_center:
            from .elements._composite_storage import vector_element
            field = displacement(domain, element=vector_element(), value=value)
        else:
            field = displacement(domain, degree=2, value=value)
        local_order(field.space)
        field.space._agentfem_composite_tet10 = True
        field.space._agentfem_element_policy = element_policy
        return field
    field = vector_unknown(domain, name="Displacement", degree=degree, dim=dim, value=value,
                           element=element)
    if element is not None and field.space.value_shape != (domain.geometry.dim,):
        raise ValueError("Displacement element must have one component per geometric dimension.")
    field.value._agentfem_warp_compatible = True
    return UnknownField(
        name=field.name,
        kind="displacement",
        space=field.space,
        value=field.value,
        trial=field.trial,
        test=field.test,
    )


def displacement_pressure(
    domain,
    *,
    displacement_degree: int = 2,
    pressure_degree: int = 0,
    pressure_family: str = "DG",
    name: str = "DisplacementPressure",
) -> DisplacementPressureUnknown:
    """Create a mixed displacement/pressure unknown.

    The default has quadratic displacement interpolation and one constant
    pressure value per cell.  Apply constraints through
    ``unknown.displacement`` and request pressure output through
    ``unknown.collapsed_pressure()``.

    For linear plane strain choose pressure_family="CG", pressure_degree=1
    and displacement_degree=1 or 2 with operators.mixed_elastic_stiffness.
    """

    W = spaces.displacement_pressure_space(
        domain,
        displacement_degree=displacement_degree,
        pressure_degree=pressure_degree,
        pressure_family=pressure_family,
    )
    mixed_value = fem.Function(W, name=name)
    trial = tuple(ufl.TrialFunctions(W))
    test = tuple(ufl.TestFunctions(W))
    displacement_value = mixed_value.sub(0)
    displacement_value.name = "Displacement"
    pressure_value = mixed_value.sub(1)
    pressure_value.name = "Pressure"
    displacement_unknown = UnknownField(
        name="Displacement",
        kind="displacement_subfield",
        space=W.sub(0),
        value=displacement_value,
        trial=trial[0],
        test=test[0],
    )
    pressure_unknown = UnknownField(
        name="Pressure",
        kind="pressure_subfield",
        space=W.sub(1),
        value=pressure_value,
        trial=trial[1],
        test=test[1],
    )
    cls = (_ContinuousSolidPair if pressure_family.strip().upper() == "CG"
           else DisplacementPressureUnknown)
    return cls(
        name=name,
        space=W,
        value=mixed_value,
        trial=trial,
        test=test,
        displacement=displacement_unknown,
        pressure=pressure_unknown,
        displacement_degree=int(displacement_degree),
        pressure_degree=int(pressure_degree),
        pressure_family=str(pressure_family).strip().upper(),
    )


def velocity_pressure(
    domain,
    *,
    velocity_degree: int = 2,
    pressure_degree: int = 1,
    name: str = "VelocityPressure",
) -> VelocityPressureUnknown:
    """Create a Taylor--Hood incompressible-flow unknown."""

    W = spaces.velocity_pressure_space(
        domain,
        velocity_degree=velocity_degree,
        pressure_degree=pressure_degree,
    )
    mixed_value = fem.Function(W, name=name)
    trial = tuple(ufl.TrialFunctions(W))
    test = tuple(ufl.TestFunctions(W))
    velocity_value = mixed_value.sub(0)
    velocity_value.name = "Velocity"
    pressure_value = mixed_value.sub(1)
    pressure_value.name = "Pressure"
    return VelocityPressureUnknown(
        name=name,
        space=W,
        value=mixed_value,
        trial=trial,
        test=test,
        velocity=UnknownField(
            name="Velocity",
            kind="velocity_subfield",
            space=W.sub(0),
            value=velocity_value,
            trial=trial[0],
            test=test[0],
        ),
        pressure=UnknownField(
            name="Pressure",
            kind="pressure_subfield",
            space=W.sub(1),
            value=pressure_value,
            trial=trial[1],
            test=test[1],
        ),
        velocity_degree=int(velocity_degree),
        pressure_degree=int(pressure_degree),
    )


def temperature(domain, *, degree: int = 1, value=0.0, element=None) -> UnknownField:
    """Create a temperature unknown for heat-transfer workflows."""

    field = scalar_unknown(domain, name="Temperature", degree=degree, value=value, element=element)
    return UnknownField(
        name=field.name,
        kind="temperature",
        space=field.space,
        value=field.value,
        trial=field.trial,
        test=field.test,
    )


def wrap(function, *, name: str | None = None) -> Field:
    """Wrap a DOLFINx function as an AgentFEM field."""

    if isinstance(function, Field):
        if name is not None:
            function.function.name = name
        return function
    return Field(function=function, name=name)


def unwrap(field_or_function):
    """Return the underlying DOLFINx function when given an AgentFEM field."""

    if isinstance(field_or_function, Field):
        return field_or_function.function
    if hasattr(field_or_function, "value") and hasattr(field_or_function.value, "x"):
        return field_or_function.value
    return field_or_function


def _standalone(function):
    """A subfunction shares its parent vector, including unrelated fields."""
    return function.collapse() if function.function_space.component() else function


def _owned_indices(function):
    """Select owned scalar coefficients in parent numbering, even for a vector block."""
    space = function.function_space
    count = dofs.owned_size(function)
    if not space.component():
        return slice(count)
    _, parent = space.collapse()
    indices = np.asarray(parent).ravel()
    return indices[indices < count]


def empty_like(field_or_function, *, name: str | None = None) -> Field:
    """Create a zero-valued field with the same function space."""

    function = unwrap(field_or_function)
    return Field(fem.Function(function.function_space, name=name or "Field"))


def nodal_transfer(source, *, target):
    """Prepare a checked pointwise transfer to a different nodal space.

    Call ``plan.apply()`` to interpolate the current source into a **new**
    Field in the target space. Neither input is overwritten. ``plan.summary()``
    describes the mapping, not the source values. Collective on the target
    mesh communicator. For continuous scalar/blocked P1 or P2 fields on
    affine triangles/tetrahedra in the same physical frame. Coverage is
    checked at interpolation points only. Not a conservative projection,
    a unit conversion or a transfer of crack traces or material history.
    """
    from ._nodal_transfer import NodalTransfer

    return NodalTransfer(unwrap(source), unwrap(target))


def compute(expression, *, name: str | None = None) -> Field:
    """Return a computed field.

    For eager AgentFEM field algebra, ``expression`` is already a field. This
    helper gives user code a readable Cast3M-like spelling when a named result
    is desired.
    """

    if isinstance(expression, Field):
        if name is None:
            return expression
        return expression.copy(name=name)
    if hasattr(expression, "function_space") and hasattr(expression, "x"):
        return wrap(expression, name=name)
    raise TypeError("fields.compute currently requires a Field or DOLFINx Function.")


def assign(target, source) -> None:
    """Assign a scalar, compatible field, or DOLFINx function into ``target``.

    A subfield can be copied to or from the same element on the same mesh.
    This copies just the chosen component, not the surrounding mixed state.
    """

    _assign(unwrap(target), unwrap(source), allow_equivalent=False)


def _assign(target, source, *, allow_equivalent):
    space = target.function_space
    scalar = np.isscalar(source)
    other = None if scalar else source.function_space
    compatible = scalar or (space.mesh is other.mesh and space.ufl_element() == other.ufl_element())
    if space.mesh.comm.size > 1:
        # A collapse and a ghost exchange are collective. No rank may start
        # either (or change any values) while a peer rejects a different view.
        layout = (tuple(space.component()), None if scalar else tuple(other.component()),
                  compatible, space is other)
        if len(set(object_allgather(space.mesh.comm, layout))) != 1:
            raise ValueError("Field assignment must select compatible components across MPI ranks.")
    if scalar:
        target.x.array[_owned_indices(target)] = source
        target.x.scatter_forward()
        return
    if not (space.component() or other.component()):
        if space is other:
            dofs.copy_function(target, source)
            return
        if not allow_equivalent:
            require_same_space(target, source)
    if not compatible:
        raise ValueError("Field copies require the same mesh and finite element.")
    # Equal elements need not have equal DOF order. DOLFINx pairs cell-local
    # coefficients. Detach a source view first, including for sibling copies.
    target.interpolate(_standalone(source))
    target.x.scatter_forward()


def dot(left, right) -> float:
    """Return the distributed algebraic dot product of two compatible fields.

    This is an immediate numerical dof-vector operation, not a weak-form
    integral. Use operator-level helpers for mass-weighted or stiffness-weighted
    products such as ``x^T M y``.
    """

    require_same_space(left, right)
    left_function = unwrap(left)
    right_function = unwrap(right)
    selected = _owned_indices(left_function)
    local = float(np.dot(left_function.x.array[selected], right_function.x.array[selected]))
    return object_allreduce(left_function.function_space.mesh.comm, local, op=MPI.SUM)


def weighted_dot(left, weights, right=None) -> float:
    """Return ``left^T diag(weights) right`` for compatible fields.

    ``weights`` is normally a lumped mass/capacity/stiffness-like diagonal
    vector assembled on the same function space. For subfield views supply
    the parent diagonal; use a collapsed field for a standalone diagonal.
    If ``right`` is omitted, this returns ``left^T diag(weights) left``.
    """

    if right is None:
        right = left
    require_same_space(left, right)
    left_function = unwrap(left)
    right_function = unwrap(right)
    comm = left_function.function_space.mesh.comm
    diagonal = np.asarray(weights)
    valid = diagonal.ndim == 1 and len(diagonal) >= dofs.owned_size(left_function)
    if comm.size > 1:
        valid = all(object_allgather(comm, valid))
    if not valid:
        raise ValueError(
            "weighted_dot requires a vector covering the local owned parent DOFs."
        )
    selected = _owned_indices(left_function)
    local = float(np.sum(diagonal[selected] * left_function.x.array[selected]
                         * right_function.x.array[selected]))
    return object_allreduce(comm, local, op=MPI.SUM)


def norm(field, *, weight=None) -> float:
    """Return the distributed algebraic norm of a field.

    Without ``weight`` this is ``sqrt(field^T field)``. With a lumped diagonal
    weight this is ``sqrt(field^T diag(weight) field)``.
    """

    value = weighted_dot(field, weight) if weight is not None else dot(field, field)
    return float(np.sqrt(value))


def require_same_space(left, right) -> None:
    """Raise if two fields/functions are not on the same function space."""

    left_function = unwrap(left)
    right_function = unwrap(right)
    if left_function.function_space is not right_function.function_space:
        raise ValueError(
            "Field algebra requires the same function space in this release. "
            f"Got {left_function.function_space!r} and {right_function.function_space!r}."
        )


def same_space(left, right) -> bool:
    """Return whether two fields/functions share the same function space."""

    return unwrap(left).function_space is unwrap(right).function_space


def _binary_field_op(left, right, op, op_name: str) -> Field:
    left_is_field = _is_field_like(left)
    right_is_field = _is_field_like(right)
    if not left_is_field and not right_is_field:
        raise TypeError("At least one operand must be a field.")

    if left_is_field and right_is_field:
        require_same_space(left, right)

    template = unwrap(left if left_is_field else right)
    space = template.function_space
    indices = slice(None)
    if space.component():
        space, parent = space.collapse()
        indices = np.asarray(parent).ravel()
    result = Field(fem.Function(space, name=f"{op_name}_{template.name}"))
    # Arithmetic changes the name, not a rate's exclusion from mesh motion.
    # Do not infer displacement units for an otherwise untyped expression.
    if ((left_is_field and _warp_role(unwrap(left)) is False)
            or (right_is_field and _warp_role(unwrap(right)) is False)):
        result.function._agentfem_warp_compatible = False
    left_values = unwrap(left).x.array[indices] if left_is_field else left
    right_values = unwrap(right).x.array[indices] if right_is_field else right
    result.x.array[:] = op(left_values, right_values)
    result.x.scatter_forward()
    return result


def _is_field_like(value) -> bool:
    return isinstance(value, Field) or (
        hasattr(value, "function_space") and hasattr(value, "x")
    )
