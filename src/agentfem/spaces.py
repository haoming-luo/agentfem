# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Function-space construction helpers."""

from __future__ import annotations

import basix
import basix.ufl
import ufl
from dolfinx import fem

__all__ = [
    "InputNodeMap", "locate_input_nodes",
    "triangular_shell_space", "lagrange_space", "scalar_space",
    "vector_lagrange_space", "vector_space", "velocity_pressure_space",
    "independent_subspace", "displacement_pressure_space",
    "test_function", "trial_function", "named_function",
]


class InputNodeMap:
    """Bind original P1/Q1 node identities once and read matching live fields.

    Use input indices as in locate_input_nodes, not external node labels.
    Order and repetitions are preserved; coincident nodes are not merged.
    One map serves displacement, velocity and acceleration on the same space.
    Serial only. Rebind after changing the mesh or space.
    """

    def __init__(self, space, input_node_indices):
        if (not isinstance(space, fem.FunctionSpace) or space.component()
                or space.ufl_element().is_mixed or space.dofmap.bs != space.dofmap.index_map_bs):
            raise ValueError("Bind a full scalar or blocked nodal space, not a subspace or mixed space.")
        self._space = space
        self._blocks = locate_input_nodes(space, input_node_indices)

    @property
    def blocks(self):
        """Read-only local DOF block indices for element and boundary operators."""
        # A view also isolates changes to the caller's array shape and dtype.
        return self._blocks.view()

    def values(self, field):
        """Copy a live field or lumped mass diagonal in (nodes, components) order.

        A scalar has one column. A vector mass has one entry per component,
        not one physical mass per component to be added together.
        """
        return self.dof_values(field).reshape(-1, self._space.dofmap.index_map_bs)[self._blocks]

    def dof_values(self, field):
        """Read-only live flat view in solver order for a bound element operator.

        Unlike values(), this always includes the complete local space. Use
        values() for plotting by input-node identity. Do not retain across steps.
        """
        import numpy as np
        from .fields import unwrap

        function = unwrap(field)
        if getattr(function, "function_space", None) is not self._space:
            raise ValueError("Expected a live field or mass in the bound nodal space.")
        dofs = self._space.dofmap
        width = dofs.index_map_bs
        values = function.x.array if isinstance(function, fem.Function) else getattr(function, "mass", None)
        if (not isinstance(values, np.ndarray) or np.ma.isMaskedArray(values)
                or values.dtype.kind not in "fci" or values.shape != (dofs.index_map.size_local*width,)):
            raise ValueError("Expected one unmasked scalar per local degree of freedom.")
        # A NumPy view of mutable storage can otherwise re-enable writes.
        return np.asarray(memoryview(values).toreadonly())

    def constrained(self, *supports):
        """Mark prescribed components in the same order as values(), not MPC slaves."""
        import numpy as np
        from .kernel.dofs import owned_dirichlet_dofs

        bcs = [getattr(item, "bc", item) for item in supports]
        if any(not isinstance(bc, fem.DirichletBC)
               or not self._space._cpp_object.contains(bc.function_space) for bc in bcs):
            raise ValueError("Use Dirichlet supports from the bound nodal space.")
        dofs = self._space.dofmap
        mask = np.zeros(dofs.index_map.size_local * dofs.index_map_bs, dtype=bool)
        mask[owned_dirichlet_dofs(bcs)] = True
        return mask.reshape(-1, dofs.index_map_bs)[self._blocks]


    def support_record(self, support, *, times, fixed_dt=None):
        """Record one static or amplitude-driven support, in input node order.

        Call on a complete node map. Positions are (map row, component), both
        zero-based. Scalar histories are sampled once per station, not per
        node. This is a prescription record, not an observation of the solve.
        """
        import numpy as np
        from .provenance import scientific_input_manifest

        mask = self.constrained(support)
        size = self._space.dofmap.index_map.size_local
        if len(self._blocks) != size or len(np.unique(self._blocks)) != size:
            raise ValueError("A support record requires all input nodes exactly once.")
        if not mask.any():
            raise ValueError("The support does not constrain any input node.")
        clock = np.asarray(times, dtype=float)
        if (clock.ndim != 1 or not clock.size or not np.isfinite(clock).all()
                or not (np.diff(clock) > 0).all()):
            raise ValueError("Provide a finite, increasing time grid.")
        record = {"positions": np.argwhere(mask).tolist()}
        motion = getattr(support, "amplitude", None)
        if motion is None:
            data = np.zeros(mask.size)
            support.bc.set(data)
            values = data.reshape(mask.shape)[self._blocks][mask]
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite prescribed values.")
            record["values"] = values.tolist()
        else:
            rates = getattr(support, "explicit_rates", "centered")
            samples = dict(time=clock, value=motion.sample(clock))
            if rates == "velocity_control":
                samples["velocity"] = motion.sample(clock, derivative=1)
                if clock.size > 1:
                    # Match the integrator's t - dt/2 exactly on fixed grids.
                    if fixed_dt is not None and (not np.isscalar(fixed_dt) or fixed_dt <= 0
                            or not np.array_equal(clock, np.arange(clock.size)*fixed_dt)):
                        raise ValueError("Expected a uniform clock starting at zero.")
                    dt = np.diff(clock) if fixed_dt is None else fixed_dt
                    samples["half_velocity"] = motion.sample(clock[1:] - dt/2, derivative=1)
            if not all(np.isfinite(v).all() for v in samples.values()):
                raise ValueError("Nonfinite prescribed history.")
            record.update(rates=rates, first=float(samples["value"][0]),
                          last=float(samples["value"][-1]),
                          history=scientific_input_manifest(samples)["record"])
        return record


def locate_input_nodes(space, input_node_indices):
    """Map original mesh input indices to scalar/block P1/Q1 DOFs, in order.

    Serial degree-one coordinate and continuous nodal spaces only. Input
    indices are ``mesh.geometry.input_global_indices``, not source-solver node
    labels. The backend's entity layouts determine the map; coordinates are not
    matched, so coincident independent interface nodes remain independent.
    Returned indices address blocks, not flattened vector components.
    """
    import numpy as np
    domain = space.mesh
    if domain.comm.size != 1:
        raise NotImplementedError("Input-node lookup currently requires a serial mesh")
    if np.ma.isMaskedArray(input_node_indices):
        raise ValueError("Input-node indices cannot be masked")
    requested = np.asarray(input_node_indices)
    if requested.ndim != 1 or requested.dtype.kind not in 'iu':
        raise ValueError("Input-node indices must be an integer vector")
    low = _owned_vertex_ids(space)
    order = np.argsort(low)
    positions = np.searchsorted(low[order], requested)
    if np.any(positions >= low.size) or not np.array_equal(low[order[positions]], requested):
        raise ValueError("Requested input node is absent from this function space")
    selected = np.ascontiguousarray(order[positions], dtype=np.int32)
    return np.frombuffer(selected.tobytes(), dtype=selected.dtype)


def _owned_vertex_ids(space):
    """Map owned P1/Q1 blocks to mesh input IDs without matching coordinates."""
    import numpy as np

    domain = space.mesh
    element = space.element.basix_element
    maps = getattr(domain.geometry, 'cmaps', None)
    if maps is not None and len(maps) != 1:
        raise NotImplementedError("Input-node lookup requires one coordinate element")
    coordinate = maps[0] if maps is not None else domain.geometry.cmap
    vertices = basix.cell.topology(element.cell_type)[0]
    layout = coordinate.create_dof_layout()
    geometric = [layout.entity_dofs(0, vertex) for vertex in range(len(vertices))]
    field = element.entity_dofs[0]
    if (element.degree != 1 or element.discontinuous or coordinate.degree != 1
            or any(len(dofs) != 1 for dofs in (*geometric, *field))
            or element.dim != len(vertices)):
        raise NotImplementedError("Input-node lookup requires continuous nodal P1/Q1 and degree-one geometry")
    gmap = np.asarray(domain.geometry.dofmaps[0])[:, np.array(geometric)[:, 0]]
    dofs = np.asarray(space.dofmap.list)[:, np.array(field)[:, 0]]
    ids = np.asarray(domain.geometry.input_global_indices)[gmap]
    size = space.dofmap.index_map.size_local
    low, high = np.full(size, np.iinfo(np.int64).max), np.full(size, -1, dtype=np.int64)
    owned = dofs < size
    np.minimum.at(low, dofs[owned], ids[owned])
    np.maximum.at(high, dofs[owned], ids[owned])
    if np.any(low != high) or len(np.unique(low)) != size:
        raise ValueError("Input-node identity does not define a one-to-one nodal DOF map")
    return low


def _shell_space(domain):
    domain = _domain(domain)
    if domain.topology.cell_type.name == "triangle":
        return triangular_shell_space(domain)
    if domain.topology.cell_type.name != "quadrilateral" or domain.geometry.dim != 3:
        raise ValueError("Use a triangle or quadrilateral shell midsurface embedded in 3D.")
    if domain.ufl_domain().ufl_coordinate_element().embedded_superdegree != 1:
        raise ValueError("Four-node shells require degree-one quadrilateral geometry.")
    q = basix.ufl.element("P", "quadrilateral", 1, shape=(3,))
    return fem.functionspace(domain, basix.ufl.mixed_element([q, q]))


def triangular_shell_space(domain):
    """Quadratic displacement and CR1 rotation on a triangle embedded in 3D."""
    domain = _domain(domain)
    if domain.topology.cell_type.name != "triangle" or domain.geometry.dim != 3:
        raise ValueError("Expected a triangular shell mesh embedded in 3D.")
    element = basix.ufl.element
    pair = basix.ufl.mixed_element([
        element("P", "triangle", 2, shape=(3,)),
        element("CR", "triangle", 1, shape=(3,)),
    ])
    return fem.functionspace(domain, pair)


def lagrange_space(domain, degree: int = 1):
    """Create a scalar Lagrange function space."""

    domain = _domain(domain)
    return fem.functionspace(domain, ("Lagrange", degree))


def scalar_space(domain, degree: int = 1):
    """Create a scalar Lagrange function space."""

    return lagrange_space(domain, degree=degree)


def vector_lagrange_space(domain, degree: int = 1, dim: int | None = None):
    """Create a vector Lagrange function space."""

    domain = _domain(domain)
    value_dim = domain.geometry.dim if dim is None else dim
    return fem.functionspace(domain, ("Lagrange", degree, (value_dim,)))


def vector_space(domain, degree: int = 1, dim: int | None = None):
    """Create a vector Lagrange function space."""

    return vector_lagrange_space(domain, degree=degree, dim=dim)


def velocity_pressure_space(
    domain,
    *,
    velocity_degree: int = 2,
    pressure_degree: int = 1,
):
    """Create a Taylor--Hood velocity/pressure mixed space.

    The default ``P2/P1`` pair is the standard conforming choice for
    incompressible Stokes and Navier--Stokes flow. The interpolation policy is
    explicit because a mesh alone never determines a stable mixed method.
    """

    domain = _domain(domain)
    if int(velocity_degree) < 2:
        raise ValueError("velocity_degree must be at least two for Taylor--Hood.")
    if int(pressure_degree) < 1:
        raise ValueError("pressure_degree must be at least one.")
    if int(velocity_degree) <= int(pressure_degree):
        raise ValueError(
            "Taylor--Hood requires velocity_degree greater than pressure_degree."
        )
    cell = domain.basix_cell()
    velocity_element = basix.ufl.element(
        "Lagrange",
        cell,
        int(velocity_degree),
        shape=(int(domain.geometry.dim),),
    )
    pressure_element = basix.ufl.element(
        "Lagrange",
        cell,
        int(pressure_degree),
    )
    return fem.functionspace(
        domain,
        basix.ufl.mixed_element((velocity_element, pressure_element)),
    )


def independent_subspace(space, component: int):
    """Build an independently numbered space for one mixed-field component.

    Use it for boundary interpolation or standalone output. Its coefficient
    numbering is not the parent numbering: transfer Functions by interpolation,
    and locate boundary dofs with ``(space.sub(component), independent)``.
    The finite element (including degree and variant) is preserved.
    """
    selected = space.sub(component)
    return fem.functionspace(space.mesh, selected.ufl_element())


def displacement_pressure_space(
    domain,
    *,
    displacement_degree: int = 2,
    pressure_degree: int = 0,
    pressure_family: str = "DG",
):
    """Create a mixed H1 displacement and pressure space.

    CG selects continuous linear pressure explicitly. Pair selection alone
    does not stabilize equal orders; use mixed_elastic_stiffness for P1/P1.

    The default ``P2/DG0`` pair provides one constant pressure unknown per
    cell.  This is AgentFEM's explicit mixed-field analogue for constant-
    pressure hybrid solid formulations such as Abaqus ``C3D10H``; the mesh
    topology alone never selects this formulation implicitly.  ``DPC`` is an
    explicit alternative on quadrilateral and hexahedral cells; in particular,
    ``P2/DPC1`` gives the complete three-mode discontinuous pressure space on a
    quadrilateral without changing the public mixed-field contract.
    """

    domain = _domain(domain)
    if int(displacement_degree) < 1:
        raise ValueError("displacement_degree must be at least one.")
    if int(pressure_degree) < 0:
        raise ValueError("pressure_degree must be non-negative.")
    cell = domain.basix_cell()
    displacement_element = basix.ufl.element(
        "Lagrange",
        cell,
        int(displacement_degree),
        shape=(int(domain.geometry.dim),),
    )
    if isinstance(pressure_family, str) and pressure_family.strip().upper() == "CG":
        if (isinstance(pressure_degree, bool) or isinstance(displacement_degree, bool)
                or pressure_degree != 1 or displacement_degree not in (1, 2)):
            raise ValueError("CG pressure requires degree 1 with displacement degree 1 or 2.")
        pressure_element = basix.ufl.element("Lagrange", cell, 1)
    else:
        pressure_element = _discontinuous_pressure_element(
            cell, degree=int(pressure_degree), family=pressure_family,
        )
    return fem.functionspace(
        domain,
        basix.ufl.mixed_element((displacement_element, pressure_element)),
    )


def _discontinuous_pressure_element(
    cell: basix.CellType,
    *,
    degree: int,
    family: str,
):
    """Construct from the deliberately small public pressure-family set."""

    if not isinstance(family, str):
        raise TypeError("pressure_family must be a string: 'DG' or 'DPC'.")
    selected = family.strip().upper()
    if selected == "DG":
        return basix.ufl.element("DG", cell, degree)
    if selected != "DPC":
        raise ValueError("pressure_family must be either 'DG' or 'DPC'.")
    supported_cells = {
        basix.CellType.quadrilateral,
        basix.CellType.hexahedron,
    }
    if cell not in supported_cells:
        raise ValueError(
            "DPC pressure interpolation requires a quadrilateral or "
            f"hexahedron cell; received {cell.name}."
        )
    return basix.ufl.element(
        basix.ElementFamily.DPC,
        cell,
        degree,
        dpc_variant=basix.DPCVariant.legendre,
        discontinuous=True,
    )


def test_function(V):
    """Create a UFL test function for a function space."""

    return ufl.TestFunction(V)


def trial_function(V):
    """Create a UFL trial function for a function space."""

    return ufl.TrialFunction(V)


def named_function(V, name: str, value=0.0):
    """Create a named finite-element function and optionally initialize it."""

    function = fem.Function(V, name=name)
    function.x.array[:] = value
    function.x.scatter_forward()
    return function


def _domain(mesh_or_domain):
    """Accept a DOLFINx mesh or an AgentFEM imported-mesh facade."""

    return getattr(mesh_or_domain, "domain", mesh_or_domain)
