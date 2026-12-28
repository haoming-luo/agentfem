# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Translate registered physical assets once, before resident time integration."""

import numpy as np

from .. import constraints, fields, loads, operators
from ..backends import _dual
from ..time.explicit import _owned_dirichlet_dofs, _prescribed_rates
from ..time._resident_state import fingerprint


def mesh_identity(space):
    """Track mutable geometry and both local maps used by assembly and output."""
    geometry = space.mesh.geometry
    maps = getattr(geometry, 'dofmaps', None)
    return fingerprint(geometry.x, geometry.dofmap if maps is None else maps[0], space.dofmap.list)


def cell_data(target):
    from .._step_provider_support import is_standalone_h1_vector_field

    space = getattr(target, "function_space", None)
    if space is None or not is_standalone_h1_vector_field(target):
        raise ValueError("Resident execution requires a standalone displacement field.")
    domain = space.mesh
    if domain.comm.size != 1:
        raise NotImplementedError("Resident execution requires a single rank.")
    element = space.element.basix_element
    kind = element.cell_type.name
    maps = getattr(domain.geometry, 'cmaps', None)
    coordinate_map = domain.geometry.cmap if maps is None else maps[0]
    if (domain.topology.dim != 3 or domain.geometry.dim != 3
            or space.dofmap.index_map_bs != 3 or element.degree != 1
            or element.family.name != "P" or element.discontinuous
            or kind not in ("tetrahedron", "hexahedron")
            or coordinate_map.degree != 1
            or getattr(space, "_agentfem_element_policy", None) is not None):
        raise NotImplementedError("Expected continuous 3D Tet4 or full-integration Hex8.")
    if fields.unwrap(target).x.array.dtype != np.float64 or np.any(fields.unwrap(target).x.array):
        raise ValueError("Resident explicit dynamics requires a zero FP64 initial displacement.")
    xyz = space.tabulate_dof_coordinates()
    cells = np.array(space.dofmap.list, dtype=np.int64, copy=True)
    if kind == "tetrahedron":
        # DOLFINx allows both orientations. Reorder only the local basis and
        # its matching scatter map, never mutate global topology or fields.
        corners = xyz[cells]
        flip = np.linalg.det(corners[:, 1:] - corners[:, :1]) < 0
        cells[flip, :2] = cells[flip, 1::-1]
    return xyz, cells


def partition(model, cells):
    from ..constitutive.small_strain_explicit import SmallStrainExplicitMaterial, _builtin_j2_law
    from .._model_support import domain

    points = 1 if cells.shape[1] == 4 else 8
    density = np.zeros(len(cells))
    regions = []
    for record in model.materials:
        material = record.item
        if getattr(record, "orientation", None) is not None:
            raise NotImplementedError("Resident material orientations are not supported.")
        rho = getattr(material, "density", None)
        if rho is None:
            raise ValueError("Every dynamic material requires a positive mass density.")
        law = material
        if type(material) is SmallStrainExplicitMaterial:
            law = _builtin_j2_law(material)
            if law is None:
                raise TypeError("Resident J2 requires an unmodified built-in provider and envelope.")
        region = record.region
        if region is None:
            indices = np.arange(len(cells))
        else:
            if region.domain is not domain(model.mesh):
                raise ValueError("Material region belongs to a different mesh.")
            indices = np.asarray(region.cell_tags.find(region.tag), dtype=np.int64)
        if (not len(indices) or indices.min() < 0 or indices.max() >= len(cells)
                or np.any(density[indices]) or len(np.unique(indices)) != len(indices)):
            raise ValueError("Resident material regions must be nonempty and disjoint.")
        density[indices] = rho
        ids = (points * indices[:, None] + np.arange(points)).ravel()
        regions.append((law, ids))
    if not np.all(np.isfinite(density) & (density > 0.)):
        raise ValueError("Positive finite density is required on every cell.")
    return density, regions[0][0] if len(regions) == 1 else tuple(regions)


def dead_force(model, target):
    from .._step_builders_dynamics import _explicit_external_force

    for item in model.loads:
        if isinstance(item, loads.NodalForce):
            if item.amplitude.kind != "constant":
                raise NotImplementedError("Resident dynamics requires constant nodal forces.")
        elif callable(getattr(item, "update", None)):
            raise NotImplementedError("Resident dynamics requires time-independent loads.")
    external = _explicit_external_force(model, target)
    if external is None:
        return np.zeros((fields.unwrap(target).x.array.size // 3, 3))
    vector = operators.assemble_vector(external)
    try:
        return _dual.owned(vector).reshape(-1, 3).copy()
    finally:
        _dual.release(vector)


class PrescribedMotion:
    """Bind strong displacement data and sample the existing velocity convention."""

    def __init__(self, assets, target):
        self.assets = tuple(constraints.constraint_assets(assets))
        identities, groups = [], []
        self.moving = False
        for item in self.assets:
            if not isinstance(item, (constraints.DirichletConstraint, constraints.TimeDependentDirichlet)):
                raise NotImplementedError("Resident dynamics accepts strong displacement constraints only.")
            if not target.function_space._cpp_object.contains(item.bc.function_space):
                raise ValueError("Constraint belongs to a different function space.")
            dofs = _owned_dirichlet_dofs([item.bc])
            if not len(dofs):
                raise ValueError("Resident dynamics received an empty constraint.")
            amp = getattr(item, "amplitude", None)
            if amp is None:
                probe = np.zeros_like(fields.unwrap(target).x.array)
                item.bc.set(probe)
                if np.any(probe):
                    raise ValueError("Use a displacement history starting from zero.")
            elif not amp.fingerprint or amp.kind == "custom":
                raise NotImplementedError("Prescribed motion requires a serializable amplitude.")
            else:
                self.moving = True
            identities.append(fingerprint(dofs, amp.fingerprint if amp else "fixed"))
            groups.append((dofs, amp))
        self.indices = _owned_dirichlet_dofs([a.bc for a in self.assets])
        self.identity = fingerprint(*identities)
        # Each constrained DOF follows one scalar history. Preserve declaration
        # order at shared DOFs, including the checks for incompatible histories.
        self._dofs = tuple(dofs for dofs, _ in groups)
        self._amplitudes = []
        columns = {}
        owners = np.full(len(self.indices), -1, dtype=np.int64)
        self._overlaps = set()
        for dofs, amp in groups:
            ids = np.searchsorted(self.indices, dofs)
            if id(amp) not in columns:
                columns[id(amp)] = len(self._amplitudes)
                self._amplitudes.append(amp)
            col = columns[id(amp)]
            self._overlaps.update((old, col) for old in np.unique(owners[ids])
                                  if old >= 0 and old != col)
            owners[ids] = col
        self._used, self.mapping = np.unique(owners, return_inverse=True)

    def _sample(self, times, dt):
        values = np.empty((len(times), len(self._amplitudes), 4))
        for j, amp in enumerate(self._amplitudes):
            if amp is None:
                values[:, j] = 0.
                continue
            for row, t in enumerate(times):
                mid, acc, velocity = _prescribed_rates(amp, t, dt)
                values[row, j] = amp(t), velocity, acc, mid
        for a, b in self._overlaps:
            if not np.allclose(values[:, a, 1:], values[:, b, 1:]):
                raise ValueError("Conflicting prescribed kinematics at a shared DOF.")
            if not np.array_equal(values[:, a, 0], values[:, b, 0]):
                raise ValueError("Conflicting prescribed displacements.")
        return values[:, self._used, :3]

    def at(self, time, dt):
        return self._sample([time], dt)[0, self.mapping]

    def window(self, start, stop, dt):
        if not self.moving:
            return None
        for asset, dofs in zip(self.assets, self._dofs, strict=True):
            if not np.array_equal(_owned_dirichlet_dofs([asset.bc]), dofs):
                raise ValueError("Prescribed DOFs changed after plan creation.")
        return self._sample([i*dt for i in range(start+1, stop+1)], dt)


def contact_inputs(pairs, limit, xyz, cells):
    from ..boundary_models.deformable_pair import DeformableContactPair

    if not pairs and limit is not None:
        raise ValueError("A contact motion bound requires contact pairs.")
    for pair in pairs:
        if (not isinstance(pair, DeformableContactPair) or pair.execution is not None
                or pair.geometry_policy != "oriented_open_patch" or cells.shape[1] != 8):
            raise NotImplementedError("Expected a bilinear open Hex8 contact pair with no execution override.")
        if limit is None or not 0. < limit <= pair.search_radius / 2:
            raise ValueError("contact_motion_limit must be positive and at most half the search radius.")
        both = np.concatenate((pair.secondary_dofs, pair.primary_dofs))
        if len(both) != len(np.unique(both)) or both.min() < 0 or both.max() >= len(xyz):
            raise ValueError("Contact requires disjoint valid trace node indices.")
        for ids, trace in ((pair.secondary_dofs, pair.secondary), (pair.primary_dofs, pair.primary)):
            if not np.array_equal(xyz[ids], trace.vertices):
                raise ValueError("Contact trace differs from mapped nodes.")
        active = pair.candidate_nodes
        yield dict(query=pair.secondary_dofs[active], faces=pair.primary_dofs[pair.primary.quadrilaterals],
                   motion=limit, search_radius=pair.search_radius,
                   friction=pair.friction, slip_speed=pair.slip_speed,
                   penalty=pair.penalty * pair.secondary.nodal_measures[active])


def publish_observations(result, latest, cells):
    """Physical measures returned at a committed observation station."""
    for field, key, shape, description in (
        ("S", "stress", (3, 3), "Cauchy stress."),
        ("F", "deformation_gradient", (3, 3), "Total deformation gradient from the reference mesh."),
        ("PK1", "first_piola", (3, 3), "First Piola-Kirchhoff stress per reference area."),
        ("SENER", "stored_energy", (), "Recoverable energy per reference volume."),
    ):
        if key in latest:
            result.add_field(field, latest[key].reshape(cells, -1, *shape).copy(),
                             location="quadrature", description=description)
    for field, key, description in (
        ("COPEN", "gaps", "Signed separation, negative in penetration."),
        ("CF", "contact_force", "Total force on the secondary node."),
        ("CFT", "tangential_force", "Tangential force on the secondary node."),
        ("CSLIP_INC", "slip_increment", "Co-rotated slip over the final increment."),
        ("CFRIC_WORK", "friction_work", "Accumulated nonnegative dissipation per query."),
    ):
        if key in latest and latest[key].size:
            result.add_field(field, latest[key].copy(), location="contact_query",
                             description=description + " Pair order, then secondary mask order.")
