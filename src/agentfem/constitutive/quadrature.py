# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Integration-point storage for stateful constitutive models."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
import os
from pathlib import Path
from typing import Mapping

import basix
import basix.ufl
import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI

from .plasticity import (
    ChabocheCombinedHardening,
    ChabocheState,
    _J2IsotropicHardening,
    _plane_stress_update,
    J2PlasticState,
)
from ._j2_batch import execution_device, supports_batch as _supports_j2_batch
from .creep import ImplicitCreepState, IsotropicCreepMaterial, IsotropicPowerLawCreepMaterial
from ..materials.properties import TemperatureDependentThermoElasticProperties


def _cell_expression(expr, points):
    from dolfinx import has_petsc
    if has_petsc:
        return fem.Expression(expr, points)
    from ..backends._compiled_forms import InstalledExpression
    return InstalledExpression(expr, points)


@dataclass(frozen=True)
class _QuadratureExpressionEvaluator:
    """Compile one UFL expression once and reevaluate only its live coefficients."""

    expression: object
    domain: object
    cells: np.ndarray
    value_shape: tuple[int, ...]

    @classmethod
    def create(cls, expression, quadrature_field, *, value_shape):
        domain = quadrature_field.function.function_space.mesh
        topology = domain.topology
        cell_dim = topology.dim
        topology.create_connectivity(cell_dim, cell_dim)
        index_map = topology.index_map(cell_dim)
        cells = np.arange(
            index_map.size_local + index_map.num_ghosts,
            dtype=np.int32,
        )
        return cls(
            expression=_cell_expression(expression, quadrature_field.points),
            domain=domain,
            cells=cells,
            value_shape=tuple(value_shape),
        )

    def evaluate(self) -> np.ndarray:
        values = self.expression.eval(self.domain, self.cells)
        return np.asarray(values).reshape((-1, *self.value_shape))


def _material_record(material) -> dict[str, object]:
    if hasattr(material, "as_dict"):
        return material.as_dict()
    if hasattr(material, "summary"):
        return material.summary()
    raise TypeError(
        f"Material {type(material).__name__} needs as_dict() or summary() "
        "for a restartable quadrature contract."
    )


@dataclass(frozen=True)
class QuadratureMaterialMap:
    """Cell-region material dispatch shared by stateful solid procedures.

    ``cell_regions`` contains one stable region id for every locally visible
    cell, including ghosts.  It is deliberately separate from a UFL measure:
    local constitutive integration needs an unambiguous material at every
    quadrature point, while the resulting stress/tangent fields can still be
    assembled over the ordinary whole-domain measure.
    """

    domain: object
    materials: Mapping[int, object]
    cell_regions: np.ndarray
    region_names: Mapping[int, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        selected = {int(key): value for key, value in self.materials.items()}
        if not selected:
            raise ValueError("QuadratureMaterialMap requires at least one material.")
        regions = np.asarray(self.cell_regions, dtype=np.int64).reshape(-1)
        cell_map = self.domain.topology.index_map(self.domain.topology.dim)
        expected = int(cell_map.size_local + cell_map.num_ghosts)
        if regions.size != expected:
            raise ValueError(
                f"Quadrature material map requires {expected} visible cells, "
                f"got {regions.size}."
            )
        unknown = sorted(set(regions.tolist()) - set(selected))
        if unknown:
            raise ValueError(f"Quadrature material map has unknown regions: {unknown}.")
        object.__setattr__(self, "materials", selected)
        object.__setattr__(self, "cell_regions", regions)
        object.__setattr__(
            self,
            "region_names",
            {int(key): str(value) for key, value in self.region_names.items()},
        )

    @classmethod
    def from_assignments(cls, domain, assignments, *, material_type):
        """Build a complete owned/ghost map from Model material assignments."""

        expected_name = (
            " or ".join(item.__name__ for item in material_type)
            if isinstance(material_type, tuple)
            else material_type.__name__
        )

        records = tuple(assignments)
        if not records:
            raise ValueError("At least one material assignment is required.")
        if len(records) == 1 and records[0].region is None:
            material = records[0].item
            if not isinstance(material, material_type):
                raise TypeError(
                    f"Expected {expected_name}, got "
                    f"{type(material).__name__}."
                )
            cell_map = domain.topology.index_map(domain.topology.dim)
            return cls(
                domain,
                {0: material},
                np.zeros(cell_map.size_local + cell_map.num_ghosts, dtype=np.int64),
                {0: "whole_domain"},
            )
        if any(record.region is None for record in records):
            raise ValueError(
                "Multiple stateful materials require a CellRegion for every "
                "material assignment."
            )
        cell_map = domain.topology.index_map(domain.topology.dim)
        owned = int(cell_map.size_local)
        original = _original_cell_keys(domain)
        owned_regions = np.full(owned, -1, dtype=np.int64)
        materials = {}
        names = {}
        local_problem = None
        for region_id, record in enumerate(records, start=1):
            if not isinstance(record.item, material_type):
                raise TypeError(
                    f"Expected {expected_name}, got "
                    f"{type(record.item).__name__}."
                )
            region = record.region
            if region.domain is not domain:
                raise ValueError("Material CellRegion belongs to a different mesh.")
            cells = np.asarray(region.cell_tags.find(region.tag), dtype=np.int64)
            cells = cells[cells < owned]
            if np.any(owned_regions[cells] >= 0):
                local_problem = (
                    f"Stateful material regions overlap in {region.name!r}."
                )
            owned_regions[cells] = region_id
            materials[region_id] = record.item
            names[region_id] = region.name
        missing = np.flatnonzero(owned_regions < 0)
        if missing.size and local_problem is None:
            local_problem = (
                "Stateful material regions do not cover every owned cell; "
                f"sample local cells={missing[:8].tolist()}."
            )
        problems = domain.comm.allgather(local_problem)
        if any(problem is not None for problem in problems):
            rank = next(
                index for index, problem in enumerate(problems) if problem is not None
            )
            raise ValueError(f"Rank {rank}: {problems[rank]}")
        gathered = domain.comm.allgather(
            (original[:owned].copy(), owned_regions.copy())
        )
        lookup = {}
        for keys, values in gathered:
            for key, value in zip(keys, values, strict=True):
                previous = lookup.setdefault(int(key), int(value))
                if previous != int(value):
                    raise ValueError(
                        f"Physical cell {int(key)} has inconsistent material regions."
                    )
        visible = np.asarray([lookup[int(key)] for key in original], dtype=np.int64)
        return cls(domain, materials, visible, names)

    def material_for_point(self, point: int, *, points_per_cell: int):
        cell = int(point) // int(points_per_cell)
        return self.materials[int(self.cell_regions[cell])]

    def require_common_state_schema(self):
        """Return the one state schema shared by every regional material.

        One quadrature transaction has one named storage layout.  Regional
        providers may carry different parameter values, but they cannot share
        that transaction if their state variables differ.  Compare the full
        schema record rather than trusting a reused name/version pair.
        """

        schemas = []
        for region in sorted(self.materials):
            selected = getattr(self.materials[region], "state_schema", None)
            if selected is None or not hasattr(selected, "summary"):
                raise TypeError(
                    "Every regional material in a stateful quadrature map must "
                    "declare state_schema."
                )
            schemas.append((region, selected))
        reference = schemas[0][1]
        expected = json.dumps(reference.summary(), sort_keys=True)
        incompatible = [
            region
            for region, schema in schemas[1:]
            if json.dumps(schema.summary(), sort_keys=True) != expected
        ]
        if incompatible:
            raise ValueError(
                "Regional stateful materials must share one complete state "
                f"schema; incompatible regions={incompatible}."
            )
        return reference

    def require_common_tangent_convention(self):
        """Return the one global-Newton tangent convention used by the map."""

        conventions = []
        for region in sorted(self.materials):
            selected = getattr(
                self.materials[region],
                "tangent_convention",
                None,
            )
            if selected is None or not hasattr(selected, "summary"):
                raise TypeError(
                    "Every regional material in a stateful quadrature map must "
                    "declare tangent_convention."
                )
            conventions.append((region, selected))
        reference = conventions[0][1]
        expected = json.dumps(reference.summary(), sort_keys=True)
        incompatible = [
            region
            for region, convention in conventions[1:]
            if json.dumps(convention.summary(), sort_keys=True) != expected
        ]
        if incompatible:
            raise ValueError(
                "Regional stateful materials must share one complete tangent "
                f"convention; incompatible regions={incompatible}."
            )
        return reference

    def require_common_stored_energy_component_names(self) -> tuple[str, ...]:
        """Return the common optional stored-energy decomposition.

        Regional materials may use different parameters, but a shared
        quadrature response needs one stable set of named energy fields.  An
        empty tuple is a valid declaration for providers that expose only the
        legacy total strain-energy density.
        """

        records = [
            (
                region,
                tuple(
                    str(name).strip().upper()
                    for name in getattr(
                        self.materials[region],
                        "stored_energy_component_names",
                        (),
                    )
                ),
            )
            for region in sorted(self.materials)
        ]
        reference = records[0][1]
        incompatible = [
            region for region, names in records[1:] if names != reference
        ]
        if incompatible:
            raise ValueError(
                "Regional stateful materials must share one stored-energy "
                f"component contract; incompatible regions={incompatible}."
            )
        return reference

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": "quadrature_material_map",
            "regions": [
                {
                    "id": region,
                    "name": self.region_names.get(region, f"region_{region}"),
                    "material": _material_record(self.materials[region]),
                }
                for region in sorted(self.materials)
            ],
        }

    def summary(self) -> dict[str, object]:
        """Return the same stable record used by provenance and checkpoints."""

        return self.as_dict()


def _original_cell_keys(domain) -> np.ndarray:
    """Return partition-stable original input cell ids for visible cells."""

    cell_map = domain.topology.index_map(domain.topology.dim)
    count = int(cell_map.size_local + cell_map.num_ghosts)
    keys = np.asarray(domain.topology.original_cell_index, dtype=np.int64)
    if keys.size != count:
        raise RuntimeError(
            "DOLFINx original_cell_index does not cover every visible cell."
        )
    owned = keys[: int(cell_map.size_local)]
    gathered = domain.comm.allgather(owned.copy())
    global_keys = np.concatenate(gathered) if gathered else np.empty(0, np.int64)
    if global_keys.size != int(cell_map.size_global):
        raise RuntimeError("Owned physical-cell identity count is inconsistent.")
    if np.unique(global_keys).size != global_keys.size:
        raise RuntimeError("Original physical-cell identities are not globally unique.")
    return keys


def _quadrature_rule_identity(field, *, degree: int, scheme: str) -> dict[str, object]:
    points = np.ascontiguousarray(field.points, dtype=np.float64)
    weights = np.ascontiguousarray(field.weights, dtype=np.float64)
    return {
        "degree": int(degree),
        "scheme": str(scheme),
        "points_per_cell": int(len(points)),
        "reference_points_sha256": sha256(points.tobytes()).hexdigest(),
        "weights_sha256": sha256(weights.tobytes()).hexdigest(),
    }


def _portable_state_identity(state, material=None) -> dict[str, object]:
    from ..checkpointing import mesh_portable_identity

    transaction = state.transaction
    fields = transaction.committed
    identity = {
        "schema": transaction.schema,
        "schema_version": transaction.schema_version,
        "mesh": mesh_portable_identity(state.domain),
        "quadrature": _quadrature_rule_identity(
            _quadrature_reference_field(state),
            degree=state.degree,
            scheme=state.scheme,
        ),
        "state": {
            name: {
                "value_shape": list(selected.value_shape),
                "dtype": str(selected.function.x.array.dtype),
            }
            for name, selected in fields.items()
        },
        "materials": (
            None if material is None else _material_record(material)
        ),
    }
    material_schema = transaction.metadata.get("material_state_schema")
    if material_schema is not None:
        identity["material_state_schema"] = material_schema
    return identity


def _quadrature_reference_field(state):
    selected = getattr(state, "reference_field", None)
    if selected is not None:
        return selected
    selected = getattr(state, "stress", None)
    if selected is not None:
        return selected
    raise TypeError(
        "Portable quadrature state requires reference_field or stress metadata."
    )


def save_portable_quadrature_state(path, state, *, material=None) -> Path:
    """Collectively save committed state by physical cell and point identity."""

    selected = Path(path)
    if selected.suffix != ".npz":
        selected = selected.with_suffix(".npz")
    comm = state.domain.comm
    identity = _portable_state_identity(state, material)
    if comm.size > 1:
        # The archive carries one identity for all rows. Never label another
        # rank's history with rank zero's material or integration rule.
        from hashlib import sha256

        try:
            signature = sha256(json.dumps(identity, sort_keys=True).encode()).digest()
        except (TypeError, ValueError):
            signature = None
        signatures = comm.allgather(signature)
        if None in signatures or len(set(signatures)) != 1:
            raise ValueError("Cannot save: quadrature checkpoint identity is invalid or differs between ranks.")
    cell_map = state.domain.topology.index_map(state.domain.topology.dim)
    owned = int(cell_map.size_local)
    keys = _original_cell_keys(state.domain)[:owned]
    points_per_cell = len(_quadrature_reference_field(state).points)
    snapshot = state.snapshot()
    local = {
        name: np.asarray(values).reshape((
            cell_map.size_local + cell_map.num_ghosts,
            points_per_cell,
            *np.asarray(values).shape[1:],
        ))[:owned].copy()
        for name, values in snapshot.items()
    }
    regions = (
        np.zeros(owned, dtype=np.int64)
        if not isinstance(material, QuadratureMaterialMap)
        else material.cell_regions[:owned].copy()
    )
    gathered = comm.gather((keys, regions, local), root=0)
    error = None
    if comm.rank == 0:
        try:
            selected.parent.mkdir(parents=True, exist_ok=True)
            all_keys = np.concatenate([item[0] for item in gathered])
            all_regions = np.concatenate([item[1] for item in gathered])
            order = np.argsort(all_keys, kind="stable")
            all_keys = all_keys[order]
            all_regions = all_regions[order]
            if np.unique(all_keys).size != all_keys.size:
                raise ValueError("Portable quadrature archive has duplicate cells.")
            arrays = {
                "schema": "agentfem.portable-quadrature-state.v1",
                "identity": json.dumps(identity, sort_keys=True),
                "cell_keys": all_keys,
                "material_regions": all_regions,
            }
            for name in state.transaction.names:
                arrays[name] = np.concatenate(
                    [item[2][name] for item in gathered], axis=0
                )[order]
            from ..checkpointing import atomic_savez

            atomic_savez(selected, **arrays)
        except Exception as exc:  # pragma: no cover - filesystem failure
            error = f"{type(exc).__name__}: {exc}"
    error = comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeError(f"Portable quadrature checkpoint write failed: {error}")
    comm.barrier()
    return selected


def load_portable_quadrature_state(path, state, *, material=None) -> None:
    """Collectively restore committed state under a changed MPI partition."""

    selected = Path(path)
    comm = state.domain.comm
    archive = None
    error = None
    if comm.rank == 0:
        try:
            with np.load(selected, allow_pickle=False) as data:
                if str(data["schema"]) != "agentfem.portable-quadrature-state.v1":
                    raise ValueError("Unsupported portable quadrature state schema.")
                archive = {name: np.asarray(data[name]).copy() for name in data.files}
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    error = comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeError(f"Portable quadrature checkpoint read failed: {error}")
    archive = comm.bcast(archive, root=0)
    archive.pop("schema", None)
    stored_identity = json.loads(str(archive.pop("identity")))
    current_identity = json.loads(
        json.dumps(_portable_state_identity(state, material), sort_keys=True)
    )
    # All ranks must take the same exit before the row-lookup collectives.
    if not all(comm.allgather(stored_identity == current_identity)):
        raise ValueError(
            "Portable quadrature mesh, rule, material regions, state schema, "
            "or value layout differs from the current analysis."
        )
    stored_keys = np.asarray(archive["cell_keys"], dtype=np.int64)
    lookup = {int(key): index for index, key in enumerate(stored_keys)}
    visible_keys = _original_cell_keys(state.domain)
    local_problem = None
    try:
        rows = np.asarray([lookup[int(key)] for key in visible_keys], dtype=np.int64)
    except KeyError as exc:
        rows = np.empty(0, dtype=np.int64)
        local_problem = (
            f"Portable quadrature state lacks physical cell {int(exc.args[0])}."
        )
    expected_regions = (
        np.zeros(len(visible_keys), dtype=np.int64)
        if not isinstance(material, QuadratureMaterialMap)
        else material.cell_regions
    )
    if local_problem is None and not np.array_equal(
        archive["material_regions"][rows], expected_regions
    ):
        local_problem = "Portable quadrature material-region assignment differs."
    problems = comm.allgather(local_problem)
    if any(problem is not None for problem in problems):
        rank = next(
            index for index, problem in enumerate(problems) if problem is not None
        )
        raise ValueError(f"Rank {rank}: {problems[rank]}")
    snapshot = {}
    for name in state.transaction.names:
        values = np.asarray(archive[name])[rows]
        snapshot[name] = values.reshape((-1, *values.shape[2:]))
    state.restore(snapshot)


def _state_value_snapshot(selected) -> np.ndarray:
    # The concrete field already returns an independent, cell-ordered copy.
    # Other providers (including subclasses) may expose live views, so retain
    # the defensive copy for the open state protocol.
    values = np.asarray(selected.values)
    return values if type(selected) is QuadratureField else values.copy()


def _integration_input(selected, *, borrow):
    """Only synchronous built-in readers may borrow. Never cache a live view."""
    if borrow and type(selected) is QuadratureField and selected._in_cell_order():
        return selected.function.x.array.reshape((-1, *selected.value_shape))
    return selected.values


def _disjoint_serial_state_views(source, target):
    """Borrow identity-layout sources only for a synchronous disjoint transfer.

    Never use these views as snapshots. Open providers, distributed fields,
    permuted layouts and cross-aliased state retain the detached-copy route.
    Caller-owned field transactions still protect destination assignment.
    """
    selected = tuple(source.values()) + tuple(target.values())
    if any(type(item) is not QuadratureField for item in selected):
        return None
    domain = selected[0].function.function_space.mesh
    if domain.comm.size != 1 or any(
        item.function.function_space.mesh is not domain for item in selected
    ):
        return None
    # An overridden assignment may mutate sources or retain an argument.
    if any(getattr(item.assign, "__func__", None) is not QuadratureField.assign
           for item in target.values()):
        return None
    inputs = [item.function.x.array for item in source.values()]
    outputs = [item.function.x.array for item in target.values()]
    if any(np.shares_memory(a, b) for a in inputs for b in outputs):
        return None
    views = {}
    for name, item in source.items():
        if not item._in_cell_order():
            return None
        views[name] = item.function.x.array.reshape((-1, *item.value_shape))
    return views


@dataclass
class QuadratureTransaction:
    """Shared trial/commit/rollback contract for integration-point state.

    The transaction owns state transitions only. A material consumer remains
    responsible for local integration, stress, consistent tangent, and error
    estimates. J2, creep, viscoplasticity, and damage can therefore share one
    failure-safe state mechanism without sharing a constitutive algorithm.
    """

    committed: Mapping[str, object]
    trial: Mapping[str, object]
    schema: str
    schema_version: str = "0.1.0"
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        committed = dict(self.committed)
        trial = dict(self.trial)
        if not committed:
            raise ValueError("QuadratureTransaction requires committed state.")
        if set(committed) != set(trial):
            raise ValueError(
                "Committed and trial quadrature state names must match."
            )
        if not str(self.schema).strip():
            raise ValueError("QuadratureTransaction.schema must not be empty.")
        for name, selected in committed.items():
            candidate = trial[name]
            for label, field_value in (
                ("Committed", selected),
                ("Trial", candidate),
            ):
                if not hasattr(field_value, "values") or not hasattr(
                    field_value, "assign"
                ):
                    raise TypeError(
                        f"{label} state {name!r} must provide values and assign()."
                    )
            if np.asarray(selected.values).shape != np.asarray(candidate.values).shape:
                raise ValueError(
                    f"Committed/trial state {name!r} shapes do not match."
                )
        self.committed = committed
        self.trial = trial
        self.metadata = dict(self.metadata)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.committed)

    def begin(self) -> None:
        """Start an attempt from the last committed state."""

        self.rollback()

    def commit(self) -> None:
        """Atomically accept every trial state variable."""

        snapshots = _disjoint_serial_state_views(self.trial, self.committed)
        if snapshots is None:
            snapshots = {
                name: _state_value_snapshot(selected)
                for name, selected in self.trial.items()
            }
        for name, selected in self.committed.items():
            selected.assign(snapshots[name])

    def rollback(self) -> None:
        """Discard all trial variables and restore the committed state."""

        snapshots = _disjoint_serial_state_views(self.committed, self.trial)
        if snapshots is None:
            snapshots = {
                name: _state_value_snapshot(selected)
                for name, selected in self.committed.items()
            }
        for name, selected in self.trial.items():
            selected.assign(snapshots[name])

    def snapshot(self) -> dict[str, np.ndarray]:
        """Return a restart-safe copy of committed state values."""

        return {
            name: _state_value_snapshot(selected)
            for name, selected in self.committed.items()
        }

    def restore(self, snapshot: Mapping[str, object]) -> None:
        if set(snapshot) != set(self.committed):
            raise ValueError(
                "Quadrature snapshot variables differ from this transaction; "
                f"expected={self.names}, received={tuple(snapshot)}."
            )
        for name, selected in self.committed.items():
            selected.assign(snapshot[name])
        self.rollback()

    def summary(self) -> dict[str, object]:
        return {
            "kind": "quadrature_transaction",
            "schema": self.schema,
            "schema_version": self.schema_version,
            "state_variables": self.names,
            "metadata": dict(self.metadata),
        }


def _quadrature_space(domain, shape, points, weights):
    element = basix.ufl.quadrature_element(
        domain.basix_cell(), value_shape=shape, points=points, weights=weights)
    return fem.functionspace(domain, element)


@dataclass
class QuadratureField:
    """A DOLFINx quadrature function with an explicit NumPy point view."""

    function: object
    points: np.ndarray
    weights: np.ndarray
    value_shape: tuple[int, ...]
    _array_indices_cache: np.ndarray | None = field(
        init=False,
        default=None,
        repr=False,
    )
    _identity_layout_cache: bool | None = field(
        init=False,
        default=None,
        repr=False,
    )
    _measure_expression_cache: tuple[object, np.ndarray, object] | None = field(
        init=False,
        default=None,
        repr=False,
    )

    @classmethod
    def create(
        cls,
        domain,
        *,
        name: str,
        degree: int,
        value_shape=(),
        scheme: str = "default",
    ):
        shape = tuple(value_shape)
        points, weights = basix.make_quadrature(
            domain.basix_cell(),
            int(degree),
            rule=getattr(basix.QuadratureType, scheme),
        )
        space = _quadrature_space(domain, shape, points, weights)
        return cls(
            function=fem.Function(space, name=name),
            points=np.asarray(points),
            weights=np.asarray(weights),
            value_shape=shape,
        )

    @property
    def component_count(self) -> int:
        return int(np.prod(self.value_shape)) if self.value_shape else 1

    @property
    def point_count(self) -> int:
        """Number of locally visible points, including ghosts, without values."""
        return self._cell_count() * len(self.points)

    @property
    def values(self) -> np.ndarray:
        """Return values in deterministic ``cell, point, component`` order.

        Local quadrature dof numbering is not guaranteed to equal local cell
        numbering on a distributed mesh. Going through the cell dofmap is
        therefore required; a direct reshape is only accidentally correct on
        many serial meshes.
        """

        source = self.function.x.array
        flat = source.copy() if self._in_cell_order() else np.take(source, self._array_indices())
        return flat.reshape((-1, *self.value_shape))

    @property
    def owned_values(self) -> np.ndarray:
        """Return integration points owned by this rank, excluding ghosts."""

        domain = self.function.function_space.mesh
        cell_map = domain.topology.index_map(domain.topology.dim)
        count = int(cell_map.size_local) * len(self.points)
        return self.values[:count]

    @property
    def owned_cell_keys(self) -> np.ndarray:
        """Return stable physical-cell identities for locally owned cells.

        The identities come from DOLFINx's original input-cell numbering, not
        from partition-local cell indices.  They can therefore key scientific
        integration-point output across MPI partitions and rank counts.
        """

        domain = self.function.function_space.mesh
        cell_map = domain.topology.index_map(domain.topology.dim)
        return _original_cell_keys(domain)[: int(cell_map.size_local)].copy()

    @property
    def owned_physical_points(self) -> np.ndarray:
        """Return physical coordinates in ``cell, point, coordinate`` order."""

        domain = self.function.function_space.mesh
        cell_map = domain.topology.index_map(domain.topology.dim)
        owned = int(cell_map.size_local)
        cells = np.arange(owned, dtype=np.int32)
        coordinates = np.asarray(
            _cell_expression(ufl.SpatialCoordinate(domain), self.points).eval(
                domain, cells
            ),
            dtype=float,
        )
        return coordinates.reshape((owned, len(self.points), -1))

    def evaluate_owned(self, expression) -> np.ndarray:
        """Evaluate a UFL field on the same owned sites as physical weights."""
        domain = self.function.function_space.mesh
        cells = np.arange(domain.topology.index_map(domain.topology.dim).size_local,
                          dtype=np.int32)
        values = _cell_expression(expression, self.points).eval(domain, cells)
        return np.asarray(values).reshape(len(cells), len(self.points), *expression.ufl_shape)

    def owned_physical_weights(self, *, multipliers=None) -> np.ndarray:
        """Return physical weights for owned integration points.

        Reference-rule weights are multiplied by the absolute geometric
        Jacobian.  Optional explicit ``multipliers`` support measures such as
        an axisymmetric ``2*pi*r`` factor without silently changing the
        meaning of ordinary two-dimensional statistics.
        """

        domain = self.function.function_space.mesh
        cell_map = domain.topology.index_map(domain.topology.dim)
        owned = int(cell_map.size_local)
        cells = np.arange(owned, dtype=np.int32)
        # Reuse preparation, never evaluated geometry weights. eval() reads
        # current mesh coordinates. Points/domain changes invalidate preparation;
        # MPI keeps its existing collective JIT path, without rank-local cache
        # decisions that could strand another rank in compilation.
        cached = self._measure_expression_cache if domain.comm.size == 1 else None
        if (
            cached is not None
            and cached[0] is domain
            and np.array_equal(cached[1], self.points)
        ):
            expression = cached[2]
        else:
            expression = _cell_expression(ufl.JacobianDeterminant(domain), self.points)
            if domain.comm.size == 1:
                self._measure_expression_cache = (
                    domain, np.asarray(self.points).copy(), expression
                )
        determinants = np.abs(
            np.asarray(
                expression.eval(domain, cells),
                dtype=float,
            ).reshape(-1)
        )
        weights = determinants * np.tile(np.asarray(self.weights, dtype=float), owned)
        if multipliers is not None:
            selected = np.asarray(multipliers, dtype=float).reshape(-1)
            if selected.size != weights.size:
                raise ValueError(
                    "physical weight multipliers must match owned quadrature points."
                )
            if np.any(~np.isfinite(selected)) or np.any(selected < 0.0):
                raise ValueError(
                    "physical weight multipliers must be finite and nonnegative."
                )
            weights = weights * selected
        return weights

    def weighted_statistics(
        self,
        *,
        quantiles=(0.05, 0.5, 0.95),
        thresholds=(),
        multipliers=None,
    ):
        """Summarize one scalar quadrature field using physical measure."""

        if self.value_shape:
            raise ValueError(
                "QuadratureField.weighted_statistics requires a scalar field; "
                "derive an invariant or component explicitly for tensor fields."
            )
        from ..results.statistics import weighted_field_statistics

        domain = self.function.function_space.mesh
        return weighted_field_statistics(
            self.owned_values.reshape(-1),
            self.owned_physical_weights(multipliers=multipliers),
            quantiles=quantiles,
            thresholds=thresholds,
            location="quadrature_points",
            representation="raw_quadrature_values",
            comm=domain.comm,
        )

    def global_max(self) -> float:
        """Return the MPI-global maximum without double-counting ghost cells."""

        owned = np.asarray(self.owned_values)
        local = float(np.max(owned, initial=-np.inf))
        return float(
            self.function.function_space.mesh.comm.allreduce(local, op=MPI.MAX)
        )

    def global_count_nonzero(self, *, tolerance: float = 0.0) -> int:
        """Count owned integration-point entries above a scalar tolerance."""

        owned = np.asarray(self.owned_values).reshape(-1)
        local = int(np.count_nonzero(np.abs(owned) > float(tolerance)))
        return int(
            self.function.function_space.mesh.comm.allreduce(local, op=MPI.SUM)
        )

    def assign(self, values) -> None:
        selected = np.asarray(values, dtype=self.function.x.array.dtype)
        expected = self._cell_count() * len(self.points) * self.component_count
        if selected.size != expected:
            raise ValueError(
                f"{self.function.name} requires {expected} cell-point values, "
                f"got {selected.size}."
            )
        self._write_cell_prefix(selected)

    def _write_cell_prefix(self, selected: np.ndarray) -> None:
        """Write all or just owned cells in cell order, then refresh ghosts."""
        array = self.function.x.array
        if self._in_cell_order():
            # A downloaded field can be a strided column of a wider packet.
            # Reshape the contiguous destination, never flatten-copy the packet.
            array[:selected.size].reshape(selected.shape)[...] = selected
        else:
            source = selected.reshape(-1)
            if np.shares_memory(array, source):
                source = source.copy()
            array[self._array_indices()[:source.size]] = source
        self.function.x.scatter_forward()

    def _in_cell_order(self) -> bool:
        """Check the backend point numbering once, including ghost cells.

        A block's components are contiguous by construction. Checking one
        index per point suffices. Avoid a persistent scalar permutation on
        identity layouts, especially for fourth-order tensor fields.
        """
        if self._identity_layout_cache is None:
            dofmap = self.function.function_space.dofmap
            points = np.asarray(dofmap.list)
            if points.shape != (self._cell_count(), len(self.points)):
                raise RuntimeError("Quadrature dof count does not match the selected rule.")
            self._identity_layout_cache = bool(
                int(dofmap.bs) == self.component_count
                and points.size * int(dofmap.bs) == self.function.x.array.size
                and np.array_equal(points.ravel(), np.arange(points.size, dtype=np.int64))
            )
        return self._identity_layout_cache

    def _array_indices(self) -> np.ndarray:
        """Materialize scalar indices only for a permutation or an explicit gather."""
        if self._array_indices_cache is None:
            if self._in_cell_order():
                indices = np.arange(self.function.x.array.size, dtype=np.int64)
            else:
                dofmap = self.function.function_space.dofmap
                block = int(dofmap.bs)
                points = np.asarray(dofmap.list, dtype=np.int64)
                indices = (points[..., None] * block + np.arange(block, dtype=np.int64)).reshape(-1)
            indices.setflags(write=False)
            self._array_indices_cache = indices
        return self._array_indices_cache

    def cell_average(self, *, name: str | None = None):
        """Recover quadrature values as physical-measure DG0 cell averages.

        This is a discontinuous scientific field, not nodal extrapolation or
        contour smoothing. Reference-rule weights include the mesh Jacobian;
        on non-affine cells their normalized reference weights alone are not
        physical averages. The measure belongs to the mesh coordinates, with
        no deformation-gradient or axisymmetric factor inferred from a field.
        """

        domain = self.function.function_space.mesh
        element = (
            ("DG", 0)
            if not self.value_shape
            else ("DG", 0, self.value_shape)
        )
        output = fem.Function(
            fem.functionspace(domain, element),
            name=name or self.function.name,
        )
        owned = int(domain.topology.index_map(domain.topology.dim).size_local)
        local_problem = None
        try:
            point_values = self.owned_values.reshape((owned, len(self.points), self.component_count))
            weights = self.owned_physical_weights().reshape((owned, len(self.points)))
            measures = weights.sum(axis=1)
            if (not np.isfinite(weights).all() or not np.isfinite(measures).all()
                    or np.any(measures <= 0) or not np.isfinite(point_values).all()):
                raise ValueError("Cell recovery requires finite values and positive physical cell measures.")
            averages = np.einsum("cp,cpi->ci", weights / measures[:, None], point_values)
            if not np.isfinite(averages).all():
                raise ValueError("Physical cell-average calculation overflowed.")
            block_size = int(output.function_space.dofmap.bs)
            dofs = np.asarray(output.function_space.dofmap.list[:owned], dtype=np.int64)
            if dofs.shape != (owned, 1) or block_size != self.component_count:
                raise RuntimeError("DG0 output requires one matching block dof per cell.")
            indices = (dofs[..., None] * block_size + np.arange(block_size)).reshape(-1)
        except Exception as exc:
            local_problem = f"{type(exc).__name__}: {exc}"
        # Reject on every rank before the forward scatter. A bad local measure
        # must not strand other ranks waiting for an output that cannot publish.
        problems = domain.comm.allgather(local_problem)
        if any(problem is not None for problem in problems):
            rank = next(index for index, problem in enumerate(problems) if problem is not None)
            raise ValueError(f"AFM-RECOVERY-MEASURE: rank {rank}: {problems[rank]}")
        output.x.array[indices] = averages.reshape(-1)
        output.x.scatter_forward()
        return output

    def _cell_count(self) -> int:
        domain = self.function.function_space.mesh
        index_map = domain.topology.index_map(domain.topology.dim)
        return int(index_map.size_local + index_map.num_ghosts)


class _QuadratureOperations:
    """Share the integration rule and transaction protocol, never the material update."""

    @property
    def measure(self):
        """Return the integration measure matching this quadrature identity."""

        return ufl.Measure(
            "dx",
            domain=self.domain,
            metadata={
                "quadrature_degree": self.degree,
                "quadrature_scheme": self.scheme,
            },
        )

    def commit(self) -> None:
        self.transaction.commit()

    def rollback(self) -> None:
        self.transaction.rollback()

    def snapshot(self) -> dict[str, np.ndarray]:
        return self.transaction.snapshot()

    def save(self, path, *, material=None) -> Path:
        """Collectively save state by original physical cell and point."""

        return save_portable_quadrature_state(path, self, material=material)

    def load(self, path, *, material=None) -> None:
        load_portable_quadrature_state(path, self, material=material)


class _StressQuadratureOperations(_QuadratureOperations):
    """Kinematics and pointwise stress recovery for states with a 3D stress field."""

    @property
    def domain(self):
        return self.stress.function.function_space.mesh

    def evaluate_strain(self, strain_expression) -> np.ndarray:
        """Evaluate a 3x3 strain expression at this state's quadrature points."""

        if not isinstance(strain_expression, _QuadratureExpressionEvaluator):
            strain_expression = self.compile_strain(strain_expression)
        return strain_expression.evaluate()

    def compile_strain(self, strain_expression):
        """Compile a repeatedly evaluated live-displacement strain once."""

        return _QuadratureExpressionEvaluator.create(
            strain_expression,
            self.stress,
            value_shape=(3, 3),
        )

    def equivalent_stress(self) -> QuadratureField:
        """Return pointwise von Mises stress on the constitutive quadrature."""

        stress = self.stress.values
        trace = np.trace(stress, axis1=-2, axis2=-1)
        identity = np.eye(3, dtype=stress.dtype)
        deviator = stress - trace[:, None, None] * identity / 3.0
        mises = np.sqrt(1.5 * np.sum(deviator * deviator, axis=(-2, -1)))
        output = QuadratureField.create(
            self.domain,
            name="MISES",
            degree=self.degree,
            scheme=self.scheme,
        )
        output.assign(mises)
        return output


@dataclass
class MaterialQuadratureState(_QuadratureOperations):
    """Schema-lowered committed/trial state for one material provider.

    This container owns storage and atomic lifecycle only. It deliberately
    does not implement a constitutive update or assume an Abaqus interface.
    """

    state_schema: object
    committed: Mapping[str, QuadratureField]
    trial: Mapping[str, QuadratureField]
    degree: int
    scheme: str = "default"
    transaction: QuadratureTransaction = field(init=False)

    def __post_init__(self) -> None:
        from .user_material import MaterialStateSchema

        if not isinstance(self.state_schema, MaterialStateSchema):
            raise TypeError("state_schema must be a MaterialStateSchema.")
        committed = dict(self.committed)
        trial = dict(self.trial)
        expected = tuple(item.name for item in self.state_schema.variables)
        if not expected:
            raise ValueError(
                "MaterialQuadratureState requires at least one state variable."
            )
        if tuple(committed) != expected or tuple(trial) != expected:
            raise ValueError(
                "Material quadrature fields must follow the declared schema order."
            )
        if int(self.degree) <= 0 or not str(self.scheme).strip():
            raise ValueError("Material quadrature degree and scheme must be valid.")
        reference_domain = None
        for variable in self.state_schema.variables:
            selected = committed[variable.name]
            candidate = trial[variable.name]
            if tuple(selected.value_shape) != variable.shape:
                raise ValueError(
                    f"Committed field {variable.name!r} does not match its "
                    f"declared state shape {variable.shape}."
                )
            if tuple(candidate.value_shape) != variable.shape:
                raise ValueError(
                    f"Trial field {variable.name!r} does not match its "
                    f"declared state shape {variable.shape}."
                )
            for field_value in (selected, candidate):
                domain = field_value.function.function_space.mesh
                if reference_domain is None:
                    reference_domain = domain
                elif domain is not reference_domain:
                    raise ValueError(
                        "Every material quadrature field must use the same mesh."
                    )
        self.committed = committed
        self.trial = trial
        self.degree = int(self.degree)
        self.transaction = QuadratureTransaction(
            committed=committed,
            trial=trial,
            schema=self.state_schema.name,
            schema_version=self.state_schema.version,
            metadata={"material_state_schema": self.state_schema.summary()},
        )

    @classmethod
    def create(
        cls,
        domain,
        state_schema,
        *,
        degree: int = 2,
        scheme: str = "default",
    ) -> "MaterialQuadratureState":
        """Lower a named material schema to initialized quadrature fields."""

        from .user_material import MaterialStateSchema

        if not isinstance(state_schema, MaterialStateSchema):
            raise TypeError("state_schema must be a MaterialStateSchema.")
        if not state_schema.variables:
            raise ValueError(
                "MaterialQuadratureState requires at least one state variable."
            )
        committed = {}
        trial = {}
        common = {"degree": int(degree), "scheme": str(scheme)}
        for variable in state_schema.variables:
            public_name = variable.output_name or variable.name
            committed_field = QuadratureField.create(
                domain,
                name=public_name,
                value_shape=variable.shape,
                **common,
            )
            trial_field = QuadratureField.create(
                domain,
                name=f"{public_name}_trial",
                value_shape=variable.shape,
                **common,
            )
            point_count = committed_field.point_count
            initial = variable.initial_values().reshape(
                (1, *variable.shape) if variable.shape else (1,)
            )
            values = np.broadcast_to(
                initial,
                (point_count, *variable.shape) if variable.shape else (point_count,),
            ).copy()
            committed_field.assign(values)
            trial_field.assign(values)
            committed[variable.name] = committed_field
            trial[variable.name] = trial_field
        return cls(
            state_schema=state_schema,
            committed=committed,
            trial=trial,
            degree=int(degree),
            scheme=str(scheme),
        )

    @property
    def reference_field(self) -> QuadratureField:
        return next(iter(self.committed.values()))

    @property
    def domain(self):
        return self.reference_field.function.function_space.mesh

    def compile_expression(self, expression, *, value_shape):
        """Compile a live UFL expression on this state's quadrature rule."""

        return _QuadratureExpressionEvaluator.create(
            expression,
            self.reference_field,
            value_shape=tuple(value_shape),
        )

    def evaluate_expression(self, expression, *, value_shape) -> np.ndarray:
        """Evaluate a compiled or raw UFL expression on visible cells."""

        evaluator = (
            expression
            if isinstance(expression, _QuadratureExpressionEvaluator)
            else self.compile_expression(expression, value_shape=value_shape)
        )
        return evaluator.evaluate()

    def begin(self) -> None:
        self.transaction.begin()

    def _state_vectors(self, fields: Mapping[str, QuadratureField]) -> np.ndarray:
        columns = []
        point_count = None
        for variable in self.state_schema.variables:
            values = np.asarray(fields[variable.name].values, dtype=float)
            flattened = values.reshape((len(values), variable.size))
            if point_count is None:
                point_count = len(flattened)
            elif len(flattened) != point_count:
                raise RuntimeError("Material state fields have inconsistent point counts.")
            columns.append(flattened)
        if len(columns) == 1:
            # QuadratureField.values already returns detached cell-ordered data.
            # A single named history block needs no second full-state copy.
            return columns[0]
        return np.concatenate(columns, axis=1)

    def committed_state_vectors(self) -> np.ndarray:
        """Pack named committed fields in schema order, one row per point."""

        return self._state_vectors(self.committed)

    def trial_state_vectors(self) -> np.ndarray:
        """Pack named trial fields in schema order, one row per point."""

        return self._state_vectors(self.trial)

    def assign_trial_state_vectors(self, values) -> None:
        """Unpack point-state rows into the named trial quadrature fields."""

        selected = np.asarray(values, dtype=float)
        point_count = self.reference_field.point_count
        if selected.shape != (point_count, self.state_schema.size):
            raise ValueError(
                "Trial state vectors require shape "
                f"({point_count}, {self.state_schema.size})."
            )
        if not np.all(np.isfinite(selected)):
            raise ValueError("Trial state vectors must be finite.")
        offset = 0
        for variable in self.state_schema.variables:
            block = selected[:, offset : offset + variable.size]
            shape = (point_count, *variable.shape) if variable.shape else (point_count,)
            self.trial[variable.name].assign(block.reshape(shape))
            offset += variable.size

    def restore(self, snapshot: Mapping[str, object]) -> None:
        self.transaction.restore(snapshot)

    def summary(self) -> dict[str, object]:
        return {
            "kind": "material_quadrature_state",
            "degree": self.degree,
            "scheme": self.scheme,
            "state_schema": self.state_schema.summary(),
            "transaction": self.transaction.summary(),
        }


class _FactoredJ2Tangent(QuadratureField):
    """Eight live coefficients for assembly, dense DDSDDE only on explicit read."""

    def __init__(self, domain, *, degree, scheme):
        if domain.comm.size != 1:
            raise ValueError("On-demand quadrature functions require a single rank.")
        self.factors = QuadratureField.create(
            domain, name="J2_factors", degree=degree, scheme=scheme, value_shape=(8,))
        self.bulk = fem.Constant(domain, 0.)
        self.points, self.weights = self.factors.points, self.factors.weights
        self.value_shape = (3, 3, 3, 3)
        self._function = None

    def __repr__(self):
        return f"FactoredJ2Tangent(points={self.point_count})"

    def _cell_count(self):
        return self.factors._cell_count()

    def _expand(self):
        from ._j2_batch import expand_tangent
        return expand_tangent(self.factors.values, self.bulk.value)

    @property
    def values(self):
        return self._expand() if self._function is None else super().values

    @property
    def function(self):
        # An explicitly requested Function is a live public coefficient.
        # Ordinary assembly, checkpointing and .values retain no such field.
        if self._function is None:
            domain = self.factors.function.function_space.mesh
            space = _quadrature_space(domain, self.value_shape, self.points, self.weights)
            self._function = fem.Function(space, name="DDSDDE")
            super().assign(self._expand())
        return self._function

    def set_factors(self, factors, bulk):
        self.factors.assign(factors)
        self.bulk.value = float(bulk)
        if self._function is not None:
            super().assign(self._expand())


class _J2Operations(_StressQuadratureOperations):
    """Share response storage between the J2 procedures and failed attempts."""

    def _equilibrium(self, test, trial, weight):
        from .. import forms
        stress, tangent = self.stress.function, self.tangent
        if isinstance(tangent, _FactoredJ2Tangent):
            from dolfinx import has_petsc
            from ..backends._compiled_forms import has_kernel
            jacobian = forms._j2_tangent_form(tangent.factors.function, tangent.bulk,
                                              test, trial, self.measure, weight)
            if has_petsc or has_kernel(jacobian):
                return weight * ufl.inner(stress, test) * self.measure, jacobian
            # Older compatible packs can still bind their original dense form.
            # Never catch ABI, integrity or load failures as a missing optimization.
            self.tangent = QuadratureField.create(self.domain, name="DDSDDE", degree=self.degree,
                                                  value_shape=tangent.value_shape, scheme=self.scheme)
        return forms._material_equilibrium(stress, self.tangent.function, test, trial, self.measure, weight)

    def _response_snapshot(self):
        # QuadratureField.values already owns a copy in cell-point order.
        tangent = self.tangent
        if isinstance(tangent, _FactoredJ2Tangent):
            return self.stress.values, tangent.factors.values, float(tangent.bulk.value)
        return self.stress.values, tangent.values, None

    def _set_response(self, stress, tangent, bulk=None):
        self.stress.assign(stress)
        if isinstance(self.tangent, _FactoredJ2Tangent):
            self.tangent.set_factors(tangent, bulk)
        else:
            self.tangent.assign(tangent)


def _j2_trial(material, points_per_cell, strain, pe, peeq, device, *, factored=False,
              workspace=None, plane_stress=False):
    """Group by material without changing cell order or touching accepted state."""
    from ._j2_batch import integrate

    if plane_stress and device != "cpu":
        raise ValueError("Plane-stress J2 currently requires AGENTFEM_J2_DEVICE=cpu.")
    if not plane_stress and _supports_j2_batch(material):
        return integrate(material, strain, pe, peeq, device=device,
                         factored=factored, workspace=workspace)
    if factored:
        raise ValueError("A different J2 law family requires rebuilding the material step.")
    n = len(strain)
    target = (np.empty_like(strain), np.empty((n, 3, 3, 3, 3)), np.empty_like(pe),
              np.empty_like(peeq), np.empty_like(peeq))
    if isinstance(material, QuadratureMaterialMap):
        regions = np.repeat(material.cell_regions, points_per_cell)
        if len(regions) != n:
            raise ValueError("Material regions do not match the integration points.")
        for tag, law in material.materials.items():
            rows = np.flatnonzero(regions == tag)
            if rows.size:
                result = _j2_trial(law, points_per_cell, strain[rows], pe[rows], peeq[rows],
                                   device, plane_stress=plane_stress)
                for column, values in zip(target, result, strict=True):
                    column[rows] = values
        return target
    if device != "cpu":
        raise ValueError("CUDA J2 requires linear or tabulated isotropic hardening in every region.")
    stress, tangent, trial_pe, trial_peeq, increments = target
    for index, value in enumerate(strain):
        try:
            old = J2PlasticState(pe[index], peeq[index])
            update = (_plane_stress_update(material, value, old)
                      if plane_stress else material.update(value, old))
        except Exception as exc:
            raise RuntimeError(f"local quadrature point {index}: {exc}") from exc
        stress[index] = update.stress
        tangent[index] = update.algorithmic_tangent
        trial_pe[index] = update.state.plastic_strain
        trial_peeq[index] = update.state.equivalent_plastic_strain
        increments[index] = update.plastic_multiplier_increment
    return target


@dataclass
class J2QuadratureState(_J2Operations):
    """Committed/trial integration-point state for 3D small-strain J2."""

    plastic_strain: QuadratureField
    equivalent_plastic_strain: QuadratureField
    trial_plastic_strain: QuadratureField
    trial_equivalent_plastic_strain: QuadratureField
    stress: QuadratureField
    tangent: QuadratureField
    degree: int
    scheme: str = "default"
    transaction: QuadratureTransaction = field(init=False)

    def __post_init__(self) -> None:
        self._device_batch = None
        self.transaction = QuadratureTransaction(
            committed={
                "plastic_strain": self.plastic_strain,
                "equivalent_plastic_strain": self.equivalent_plastic_strain,
            },
            trial={
                "plastic_strain": self.trial_plastic_strain,
                "equivalent_plastic_strain": (
                    self.trial_equivalent_plastic_strain
                ),
            },
            schema="agentfem.j2-small-strain-state",
            metadata={
                "integration": "radial_return",
                "tangent": "algorithmic_consistent",
            },
        )

    @classmethod
    def create(cls, domain, *, degree: int = 2, scheme: str = "default"):
        return cls._create(domain, degree=degree, scheme=scheme, factored=False)

    @classmethod
    def _create(cls, domain, *, degree, scheme, factored):
        common = {"degree": degree, "scheme": scheme}
        return cls(
            plastic_strain=QuadratureField.create(
                domain, name="PE", value_shape=(3, 3), **common
            ),
            equivalent_plastic_strain=QuadratureField.create(
                domain, name="PEEQ", **common
            ),
            trial_plastic_strain=QuadratureField.create(
                domain, name="PE_trial", value_shape=(3, 3), **common
            ),
            trial_equivalent_plastic_strain=QuadratureField.create(
                domain, name="PEEQ_trial", **common
            ),
            stress=QuadratureField.create(
                domain, name="S", value_shape=(3, 3), **common
            ),
            tangent=(_FactoredJ2Tangent(domain, **common) if factored else
                     QuadratureField.create(domain, name="DDSDDE", value_shape=(3, 3, 3, 3), **common)),
            degree=int(degree),
            scheme=scheme,
        )

    def update(
        self,
        strain_values,
        material: _J2IsotropicHardening | QuadratureMaterialMap,
        *,
        plane_stress: bool = False,
    ) -> dict[str, float | int]:
        """Update trial stress/state from the last committed state."""

        points_per_cell = len(self.stress.points)
        cells = self.domain.topology.index_map(self.domain.topology.dim)
        owned_points = int(cells.size_local) * points_per_cell
        local_problem = None
        try:
            strains = np.asarray(strain_values, dtype=float).reshape((-1, 3, 3))
            factored = isinstance(self.tangent, _FactoredJ2Tangent)
            borrow = factored and _supports_j2_batch(material)
            committed_pe = _integration_input(self.plastic_strain, borrow=borrow)
            committed_peeq = _integration_input(self.equivalent_plastic_strain, borrow=borrow).reshape(-1)
            if len(strains) != len(committed_pe):
                raise ValueError(
                    "Strain evaluation and quadrature-state layouts do not match."
                )
            execution = execution_device()
            if execution == "cuda" and factored and self._device_batch is None:
                from ._device_batch import DeviceBatch
                self._device_batch = DeviceBatch()
            if execution == "cpu":
                self._device_batch = None
            stresses, tangents, trial_pe, trial_peeq, increments = _j2_trial(
                material, points_per_cell, strains, committed_pe, committed_peeq, execution,
                factored=factored, workspace=self._device_batch, plane_stress=plane_stress,
            )
            owned = increments[:owned_points]
            plastic_points = int(np.count_nonzero(owned))
            maximum_increment = float(owned.max(initial=0.))
        except Exception as exc:
            local_problem = f"J2 material update failed: {type(exc).__name__}: {exc}"
        problems = self.domain.comm.allgather(local_problem)
        if any(problem is not None for problem in problems):
            rank = next(
                index for index, problem in enumerate(problems) if problem is not None
            )
            raise RuntimeError(f"Rank {rank}: {problems[rank]}")
        self._set_response(stresses, tangents, material.bulk_modulus if factored else None)
        self.trial_plastic_strain.assign(trial_pe)
        self.trial_equivalent_plastic_strain.assign(trial_peeq)
        self._last_device = execution
        return {
            "points": int(self.domain.comm.allreduce(owned_points, op=MPI.SUM)),
            "plastic_points": int(
                self.domain.comm.allreduce(plastic_points, op=MPI.SUM)
            ),
            "maximum_plastic_increment": float(
                self.domain.comm.allreduce(maximum_increment, op=MPI.MAX)
            ),
        }

    def restore(self, snapshot: dict[str, np.ndarray]) -> None:
        self.transaction.restore(snapshot)

    def summary(self) -> dict[str, object]:
        cell_map = self.domain.topology.index_map(self.domain.topology.dim)
        points_per_cell = len(self.stress.points)
        return {
            "kind": "j2_quadrature_state",
            "tangent_storage": ("isotropic_radial_return_8" if isinstance(self.tangent, _FactoredJ2Tangent)
                                else "full"),
            **({"device_transfers": dict(self._device_batch.stats)}
               if self._device_batch is not None else {}),
            "integration_device": getattr(self, "_last_device", None),
            "degree": self.degree,
            "scheme": self.scheme,
            "points_local": self.equivalent_plastic_strain.point_count,
            "points_owned": int(cell_map.size_local) * points_per_cell,
            "points_global": int(cell_map.size_global) * points_per_cell,
            "portable_cell_identity": "dolfinx_original_cell_index",
            "state_variables": ("plastic_strain", "equivalent_plastic_strain"),
            "trial_fields": ("stress", "algorithmic_tangent"),
            "transaction": self.transaction.summary(),
        }

    def output_fields(self) -> tuple[object, ...]:
        """Return presentation-ready cell averages of committed J2 fields."""

        return (
            self.stress.cell_average(name="S"),
            self.plastic_strain.cell_average(name="PE"),
            self.equivalent_plastic_strain.cell_average(name="PEEQ"),
            self.equivalent_stress().cell_average(name="MISES"),
        )


@dataclass
class ChabocheQuadratureState(_J2Operations):
    """Committed/trial integration-point state for combined-hardening J2."""

    plastic_strain: QuadratureField
    equivalent_plastic_strain: QuadratureField
    backstresses: QuadratureField
    dynamic_recovery_dissipation: QuadratureField
    backward_euler_dissipation: QuadratureField
    trial_plastic_strain: QuadratureField
    trial_equivalent_plastic_strain: QuadratureField
    trial_backstresses: QuadratureField
    trial_dynamic_recovery_dissipation: QuadratureField
    trial_backward_euler_dissipation: QuadratureField
    stress: QuadratureField
    tangent: QuadratureField
    degree: int
    backstress_count: int
    scheme: str = "default"
    transaction: QuadratureTransaction = field(init=False)

    def __post_init__(self) -> None:
        self.transaction = QuadratureTransaction(
            committed={
                "plastic_strain": self.plastic_strain,
                "equivalent_plastic_strain": self.equivalent_plastic_strain,
                "backstresses": self.backstresses,
                "dynamic_recovery_dissipation": (
                    self.dynamic_recovery_dissipation
                ),
                "backward_euler_dissipation": (
                    self.backward_euler_dissipation
                ),
            },
            trial={
                "plastic_strain": self.trial_plastic_strain,
                "equivalent_plastic_strain": self.trial_equivalent_plastic_strain,
                "backstresses": self.trial_backstresses,
                "dynamic_recovery_dissipation": (
                    self.trial_dynamic_recovery_dissipation
                ),
                "backward_euler_dissipation": (
                    self.trial_backward_euler_dissipation
                ),
            },
            schema="agentfem.chaboche-small-strain-state",
            metadata={
                "integration": "backward_euler_combined_hardening",
                "tangent": "discrete_algorithmic",
                "backstress_count": int(self.backstress_count),
            },
        )

    @classmethod
    def create(
        cls,
        domain,
        *,
        backstress_count: int,
        degree: int = 2,
        scheme: str = "default",
    ):
        count = int(backstress_count)
        if count < 1:
            raise ValueError("backstress_count must be positive.")
        common = {"degree": degree, "scheme": scheme}
        return cls(
            plastic_strain=QuadratureField.create(
                domain, name="PE", value_shape=(3, 3), **common
            ),
            equivalent_plastic_strain=QuadratureField.create(
                domain, name="PEEQ", **common
            ),
            backstresses=QuadratureField.create(
                domain,
                name="BACKSTRESSES",
                value_shape=(count, 3, 3),
                **common,
            ),
            dynamic_recovery_dissipation=QuadratureField.create(
                domain,
                name="DYNAMIC_RECOVERY_DISSIPATION",
                **common,
            ),
            backward_euler_dissipation=QuadratureField.create(
                domain,
                name="BACKWARD_EULER_DISSIPATION",
                **common,
            ),
            trial_plastic_strain=QuadratureField.create(
                domain, name="PE_trial", value_shape=(3, 3), **common
            ),
            trial_equivalent_plastic_strain=QuadratureField.create(
                domain, name="PEEQ_trial", **common
            ),
            trial_backstresses=QuadratureField.create(
                domain,
                name="BACKSTRESSES_trial",
                value_shape=(count, 3, 3),
                **common,
            ),
            trial_dynamic_recovery_dissipation=QuadratureField.create(
                domain,
                name="DYNAMIC_RECOVERY_DISSIPATION_trial",
                **common,
            ),
            trial_backward_euler_dissipation=QuadratureField.create(
                domain,
                name="BACKWARD_EULER_DISSIPATION_trial",
                **common,
            ),
            stress=QuadratureField.create(
                domain, name="S", value_shape=(3, 3), **common
            ),
            tangent=QuadratureField.create(
                domain, name="DDSDDE", value_shape=(3, 3, 3, 3), **common
            ),
            degree=int(degree),
            backstress_count=count,
            scheme=scheme,
        )

    def restore(self, snapshot: dict[str, np.ndarray]) -> None:
        self.transaction.restore(snapshot)
    def update(
        self,
        strain_values,
        material: ChabocheCombinedHardening | QuadratureMaterialMap,
        *,
        plane_stress: bool = False,
    ) -> dict[str, float | int]:
        strains = np.asarray(strain_values, dtype=float).reshape((-1, 3, 3))
        committed_pe = self.plastic_strain.values
        committed_peeq = self.equivalent_plastic_strain.values.reshape(-1)
        committed_backstress = self.backstresses.values
        committed_dynamic_recovery = (
            self.dynamic_recovery_dissipation.values.reshape(-1)
        )
        committed_backward_euler = (
            self.backward_euler_dissipation.values.reshape(-1)
        )
        if len(strains) != len(committed_pe):
            raise ValueError(
                "Strain evaluation and quadrature-state layouts do not match."
            )
        stresses = np.empty_like(self.stress.values)
        tangents = np.empty_like(self.tangent.values)
        trial_pe = np.empty_like(self.trial_plastic_strain.values)
        trial_peeq = np.empty_like(
            self.trial_equivalent_plastic_strain.values.reshape(-1)
        )
        trial_backstress = np.empty_like(self.trial_backstresses.values)
        trial_dynamic_recovery = np.empty_like(committed_dynamic_recovery)
        trial_backward_euler = np.empty_like(committed_backward_euler)
        plastic_points = 0
        maximum_increment = 0.0
        # Use the existing collective error exchange even if just one rank
        # requested an unavailable provider. Never publish a partial trial.
        local_problem = None
        if os.environ.get("AGENTFEM_J2_DEVICE", "cpu") != "cpu":
            local_problem = "Chaboche J2 currently requires AGENTFEM_J2_DEVICE=cpu."
        points_per_cell = len(self.stress.points)
        cell_map = self.domain.topology.index_map(self.domain.topology.dim)
        owned_points = int(cell_map.size_local) * points_per_cell
        if isinstance(material, ChabocheCombinedHardening) and not plane_stress:
            try:
                if local_problem:
                    raise ValueError(local_problem)
                batch = material._update_batch(
                    strains,
                    committed_pe,
                    committed_peeq,
                    committed_backstress,
                )
            except Exception as exc:
                local_problem = (
                    "Chaboche batch update failed: "
                    f"{type(exc).__name__}: {exc}"
                )
            problems = self.domain.comm.allgather(local_problem)
            if any(problem is not None for problem in problems):
                rank = next(
                    index
                    for index, problem in enumerate(problems)
                    if problem is not None
                )
                raise RuntimeError(f"Rank {rank}: {problems[rank]}")
            self.stress.assign(batch.stress)
            self.tangent.assign(batch.algorithmic_tangent)
            self.trial_plastic_strain.assign(batch.plastic_strain)
            self.trial_equivalent_plastic_strain.assign(
                batch.equivalent_plastic_strain
            )
            self.trial_backstresses.assign(batch.backstresses)
            self.trial_dynamic_recovery_dissipation.assign(
                committed_dynamic_recovery + batch.dynamic_recovery_dissipation
            )
            self.trial_backward_euler_dissipation.assign(
                committed_backward_euler + batch.backward_euler_dissipation
            )
            owned_increments = batch.plastic_multiplier_increment[:owned_points]
            return {
                "points": int(self.domain.comm.allreduce(owned_points, op=MPI.SUM)),
                "plastic_points": int(
                    self.domain.comm.allreduce(
                        int(np.count_nonzero(owned_increments > 0.0)),
                        op=MPI.SUM,
                    )
                ),
                "maximum_plastic_increment": float(
                    self.domain.comm.allreduce(
                        float(np.max(owned_increments, initial=0.0)),
                        op=MPI.MAX,
                    )
                ),
            }
        for index, strain in enumerate(strains):
            if local_problem:
                break
            selected_material = (
                material.material_for_point(index, points_per_cell=points_per_cell)
                if isinstance(material, QuadratureMaterialMap)
                else material
            )
            if not isinstance(selected_material, ChabocheCombinedHardening):
                local_problem = (
                    "Chaboche state received a non-Chaboche material at local "
                    f"quadrature point {index}."
                )
                break
            if selected_material.backstress_count != self.backstress_count:
                local_problem = (
                    "All materials in one Chaboche Step must use the same "
                    "number of backstress components."
                )
                break
            old = ChabocheState(
                committed_pe[index],
                committed_peeq[index],
                committed_backstress[index],
            )
            try:
                update = (_plane_stress_update(selected_material, strain, old)
                          if plane_stress else selected_material.update(strain, old))
            except Exception as exc:
                local_problem = (
                    "Chaboche material update failed at local quadrature point "
                    f"{index}: {type(exc).__name__}: {exc}"
                )
                break
            stresses[index] = update.stress
            tangents[index] = update.algorithmic_tangent
            trial_pe[index] = update.state.plastic_strain
            trial_peeq[index] = update.state.equivalent_plastic_strain
            trial_backstress[index] = update.state.backstresses
            trial_dynamic_recovery[index] = (
                committed_dynamic_recovery[index]
                + update.energy_increment.dynamic_recovery_dissipation
            )
            trial_backward_euler[index] = (
                committed_backward_euler[index]
                + update.energy_increment.backward_euler_dissipation
            )
            if index < owned_points:
                plastic_points += int(not update.elastic)
                maximum_increment = max(
                    maximum_increment,
                    update.plastic_multiplier_increment,
                )
        problems = self.domain.comm.allgather(local_problem)
        if any(problem is not None for problem in problems):
            rank = next(
                index for index, problem in enumerate(problems) if problem is not None
            )
            raise RuntimeError(f"Rank {rank}: {problems[rank]}")
        self.stress.assign(stresses)
        self.tangent.assign(tangents)
        self.trial_plastic_strain.assign(trial_pe)
        self.trial_equivalent_plastic_strain.assign(trial_peeq)
        self.trial_backstresses.assign(trial_backstress)
        self.trial_dynamic_recovery_dissipation.assign(
            trial_dynamic_recovery
        )
        self.trial_backward_euler_dissipation.assign(trial_backward_euler)
        return {
            "points": int(self.domain.comm.allreduce(owned_points, op=MPI.SUM)),
            "plastic_points": int(
                self.domain.comm.allreduce(plastic_points, op=MPI.SUM)
            ),
            "maximum_plastic_increment": float(
                self.domain.comm.allreduce(maximum_increment, op=MPI.MAX)
            ),
        }

    def total_backstress(self) -> QuadratureField:
        output = QuadratureField.create(
            self.domain,
            name="ALPHA",
            value_shape=(3, 3),
            degree=self.degree,
            scheme=self.scheme,
        )
        output.assign(np.sum(self.backstresses.values, axis=1))
        return output

    def summary(self) -> dict[str, object]:
        cell_map = self.domain.topology.index_map(self.domain.topology.dim)
        points_per_cell = len(self.stress.points)
        return {
            "kind": "chaboche_quadrature_state",
            "degree": self.degree,
            "scheme": self.scheme,
            "points_local": self.equivalent_plastic_strain.point_count,
            "points_owned": int(cell_map.size_local) * points_per_cell,
            "points_global": int(cell_map.size_global) * points_per_cell,
            "portable_cell_identity": "dolfinx_original_cell_index",
            "state_variables": (
                "plastic_strain",
                "equivalent_plastic_strain",
                "backstresses",
                "dynamic_recovery_dissipation",
                "backward_euler_dissipation",
            ),
            "backstress_count": self.backstress_count,
            "trial_fields": ("stress", "algorithmic_tangent"),
            "transaction": self.transaction.summary(),
        }

    def output_fields(self) -> tuple[object, ...]:
        return (
            self.stress.cell_average(name="S"),
            self.plastic_strain.cell_average(name="PE"),
            self.equivalent_plastic_strain.cell_average(name="PEEQ"),
            self.total_backstress().cell_average(name="ALPHA"),
            self.equivalent_stress().cell_average(name="MISES"),
        )


def _j2_solver_state(domain, material, *, degree, plane_stress=False):
    # The equilibrium form fixes its tensor convention for the whole solve.
    # Region maps, user laws and combined hardening keep their dense convention.
    # Creating a DOLFINx Function builds a collective scatter plan. Even a
    # rank-local external read of DDSDDE must be safe under MPI.
    # The plane-stress Schur complement is not the 3D radial-return tangent.
    if not plane_stress and domain.comm.size == 1 and _supports_j2_batch(material):
        return J2QuadratureState._create(domain, degree=degree, scheme="default", factored=True)
    return j2_quadrature_state(domain, material, degree=degree)


def j2_quadrature_state(domain, material, *, degree: int = 2, scheme: str = "default"):
    """Create the quadrature state matching one homogeneous J2 family."""

    materials = (
        tuple(material.materials.values())
        if isinstance(material, QuadratureMaterialMap)
        else (material,)
    )
    if all(isinstance(item, _J2IsotropicHardening) for item in materials):
        return J2QuadratureState.create(domain, degree=degree, scheme=scheme)
    if all(isinstance(item, ChabocheCombinedHardening) for item in materials):
        counts = {item.backstress_count for item in materials}
        if len(counts) != 1:
            raise ValueError(
                "Regional Chaboche materials must use one backstress count."
            )
        return ChabocheQuadratureState.create(
            domain,
            backstress_count=counts.pop(),
            degree=degree,
            scheme=scheme,
        )
    raise TypeError(
        "One J2 Step cannot mix isotropic and Chaboche state schemas."
    )


@dataclass
class CreepQuadratureState(_StressQuadratureOperations):
    """Committed/trial integration-point state for implicit 3D creep."""

    creep_strain: QuadratureField
    equivalent_creep_strain: QuadratureField
    trial_creep_strain: QuadratureField
    trial_equivalent_creep_strain: QuadratureField
    stress: QuadratureField
    tangent: QuadratureField
    degree: int
    scheme: str = "default"
    transaction: QuadratureTransaction = field(init=False)

    def __post_init__(self) -> None:
        self.transaction = QuadratureTransaction(
            committed={
                "creep_strain": self.creep_strain,
                "equivalent_creep_strain": self.equivalent_creep_strain,
            },
            trial={
                "creep_strain": self.trial_creep_strain,
                "equivalent_creep_strain": self.trial_equivalent_creep_strain,
            },
            schema="agentfem.power-law-creep-small-strain-state",
            metadata={
                "integration": "backward_euler",
                "tangent": "algorithmic_consistent",
            },
        )

    @classmethod
    def create(cls, domain, *, degree: int = 2, scheme: str = "default"):
        common = {"degree": degree, "scheme": scheme}
        return cls(
            creep_strain=QuadratureField.create(
                domain, name="CE", value_shape=(3, 3), **common
            ),
            equivalent_creep_strain=QuadratureField.create(
                domain, name="CEEQ", **common
            ),
            trial_creep_strain=QuadratureField.create(
                domain, name="CE_trial", value_shape=(3, 3), **common
            ),
            trial_equivalent_creep_strain=QuadratureField.create(
                domain, name="CEEQ_trial", **common
            ),
            stress=QuadratureField.create(
                domain, name="S", value_shape=(3, 3), **common
            ),
            tangent=QuadratureField.create(
                domain, name="DDSDDE", value_shape=(3, 3, 3, 3), **common
            ),
            degree=int(degree),
            scheme=scheme,
        )

    def evaluate_scalar(self, expression) -> np.ndarray:
        """Evaluate a scalar field at the creep quadrature identity."""

        selected = getattr(expression, "value", expression)
        cached = getattr(self, "_scalar_evaluation_cache", None)
        if cached is None or cached[0] is not selected:
            evaluator = _QuadratureExpressionEvaluator.create(
                selected, self.stress, value_shape=())
            self._scalar_evaluation_cache = (selected, evaluator)
        else:
            evaluator = cached[1]
        return np.asarray(evaluator.evaluate(), dtype=float).reshape(-1)

    def update(
        self,
        strain_values,
        material: IsotropicCreepMaterial | QuadratureMaterialMap,
        *,
        time_start: float,
        time_end: float,
        temperature_values=None,
        elastic_trial_values=None,
    ) -> dict[str, float | int]:
        """Update trial creep state, stress, and tangent from committed state."""

        if elastic_trial_values is not None and (
            not isinstance(material, IsotropicCreepMaterial)
            or material.requires_temperature or temperature_values is not None
        ):
            raise ValueError("Elastic-trial updates require a homogeneous isothermal creep material.")
        strains = np.asarray(
            strain_values if elastic_trial_values is None else elastic_trial_values,
            dtype=float,
        ).reshape((-1, 3, 3))
        committed_ce = self.creep_strain.values
        committed_ceeq = self.equivalent_creep_strain.values.reshape(-1)
        if len(strains) != len(committed_ce):
            raise ValueError(
                "Strain evaluation and creep quadrature layouts do not match."
            )
        stresses = np.empty_like(self.stress.values)
        tangents = np.empty_like(self.tangent.values)
        trial_ce = np.empty_like(self.trial_creep_strain.values)
        trial_ceeq = np.empty_like(
            self.trial_equivalent_creep_strain.values.reshape(-1)
        )
        maximum_increment = 0.0
        maximum_local_iterations = 0
        active_points = 0
        local_problem = None
        temperatures = None
        try:
            if temperature_values is not None:
                temperatures = np.asarray(temperature_values, dtype=float).reshape(-1)
                if len(temperatures) != len(strains):
                    raise ValueError("Temperature and creep quadrature layouts do not match.")
                if np.any(~np.isfinite(temperatures)) or np.any(temperatures <= 0.0):
                    raise ValueError("Arrhenius quadrature temperatures must be positive kelvin values.")
        except (ValueError, TypeError) as exc:
            local_problem = str(exc)
        if self.domain.comm.size > 1:
            problems = self.domain.comm.allgather(local_problem)
            if any(problem is not None for problem in problems):
                rank = next(i for i, problem in enumerate(problems) if problem is not None)
                raise ValueError(f"Rank {rank}: {problems[rank]}")
        elif local_problem is not None:
            raise ValueError(local_problem)
        points_per_cell = len(self.stress.points)
        cell_map = self.domain.topology.index_map(self.domain.topology.dim)
        owned_points = int(cell_map.size_local) * points_per_cell
        local_temperatures = (
            None if temperatures is None else temperatures[:owned_points]
        )
        if (
            not isinstance(material, QuadratureMaterialMap)
            and ((temperatures is None and not material.requires_temperature)
                 or (type(material) in (IsotropicCreepMaterial, IsotropicPowerLawCreepMaterial)
                     and not isinstance(material.elastic, TemperatureDependentThermoElasticProperties)))
        ):
            try:
                if elastic_trial_values is not None and np.any(~np.isfinite(committed_ce)):
                    raise ValueError("Committed creep strain must be finite.")
                batch = material.update_many(
                    strains,
                    time_start=time_start,
                    time_end=time_end,
                    creep_strain=(committed_ce if elastic_trial_values is None
                                  else np.zeros_like(committed_ce)),
                    equivalent_creep_strain=committed_ceeq,
                    **({"temperature_values": temperatures} if material.requires_temperature else {}),
                )
            except Exception as exc:
                local_problem = (
                    "Creep batch update failed: "
                    f"{type(exc).__name__}: {exc}"
                )
            problems = self.domain.comm.allgather(local_problem)
            if any(problem is not None for problem in problems):
                rank = next(
                    index for index, problem in enumerate(problems)
                    if problem is not None
                )
                raise RuntimeError(f"Rank {rank}: {problems[rank]}")
            self.stress.assign(batch.stress)
            self.tangent.assign(batch.algorithmic_tangent)
            self.trial_creep_strain.assign(
                batch.creep_strain if elastic_trial_values is None
                else committed_ce + batch.creep_strain
            )
            self.trial_equivalent_creep_strain.assign(
                batch.equivalent_creep_strain
            )
            local_increment = batch.equivalent_increment[:owned_points]
            local_iterations = batch.local_iterations[:owned_points]
            return {
                "points": int(self.domain.comm.allreduce(owned_points, op=MPI.SUM)),
                "creeping_points": int(
                    self.domain.comm.allreduce(
                        int(np.count_nonzero(local_increment > 0.0)),
                        op=MPI.SUM,
                    )
                ),
                "maximum_creep_increment": float(
                    self.domain.comm.allreduce(
                        np.max(local_increment, initial=0.0),
                        op=MPI.MAX,
                    )
                ),
                "maximum_local_iterations": int(
                    self.domain.comm.allreduce(
                        np.max(local_iterations, initial=0),
                        op=MPI.MAX,
                    )
                ),
                "minimum_temperature": (None if local_temperatures is None else float(
                    self.domain.comm.allreduce(np.min(local_temperatures, initial=np.inf), op=MPI.MIN))),
                "maximum_temperature": (None if local_temperatures is None else float(
                    self.domain.comm.allreduce(np.max(local_temperatures, initial=-np.inf), op=MPI.MAX))),
            }
        for index, strain in enumerate(strains):
            old = ImplicitCreepState(committed_ce[index], committed_ceeq[index])
            selected_material = (
                material.material_for_point(index, points_per_cell=points_per_cell)
                if isinstance(material, QuadratureMaterialMap)
                else material
            )
            try:
                update = selected_material.update(
                    strain,
                    time_start=time_start,
                    time_end=time_end,
                    state=old,
                    temperature=(
                        None
                        if temperatures is None or not selected_material.requires_temperature
                        else float(temperatures[index])
                    ),
                )
            except Exception as exc:
                local_problem = (
                    "Creep material update failed at local quadrature point "
                    f"{index}: {type(exc).__name__}: {exc}"
                )
                break
            stresses[index] = update.stress
            tangents[index] = update.algorithmic_tangent
            trial_ce[index] = update.state.creep_strain
            trial_ceeq[index] = update.state.equivalent_creep_strain
            if index < owned_points:
                maximum_increment = max(
                    maximum_increment, update.equivalent_increment
                )
                maximum_local_iterations = max(
                    maximum_local_iterations,
                    update.local_iterations,
                )
                active_points += int(update.equivalent_increment > 0.0)
        problems = self.domain.comm.allgather(local_problem)
        if any(problem is not None for problem in problems):
            rank = next(
                index for index, problem in enumerate(problems) if problem is not None
            )
            raise RuntimeError(f"Rank {rank}: {problems[rank]}")
        self.stress.assign(stresses)
        self.tangent.assign(tangents)
        self.trial_creep_strain.assign(trial_ce)
        self.trial_equivalent_creep_strain.assign(trial_ceeq)
        return {
            "points": int(self.domain.comm.allreduce(owned_points, op=MPI.SUM)),
            "creeping_points": int(
                self.domain.comm.allreduce(active_points, op=MPI.SUM)
            ),
            "maximum_creep_increment": float(
                self.domain.comm.allreduce(maximum_increment, op=MPI.MAX)
            ),
            "maximum_local_iterations": int(
                self.domain.comm.allreduce(maximum_local_iterations, op=MPI.MAX)
            ),
            "minimum_temperature": (
                None
                if local_temperatures is None
                else float(
                    self.domain.comm.allreduce(
                        np.min(local_temperatures, initial=np.inf), op=MPI.MIN
                    )
                )
            ),
            "maximum_temperature": (
                None
                if local_temperatures is None
                else float(
                    self.domain.comm.allreduce(
                        np.max(local_temperatures, initial=-np.inf), op=MPI.MAX
                    )
                )
            ),
        }

    def refresh_response(
        self,
        strain_values,
        material: IsotropicCreepMaterial | QuadratureMaterialMap,
        *,
        temperature_values=None,
    ) -> None:
        """Recover accepted stress without changing committed/trial state."""

        strains = np.asarray(strain_values, dtype=float).reshape((-1, 3, 3))
        committed_ce = self.creep_strain.values
        committed_ceeq = self.equivalent_creep_strain.values.reshape(-1)
        if len(strains) != len(committed_ce):
            raise ValueError(
                "Strain evaluation and creep quadrature layouts do not match."
            )
        stresses = np.empty_like(self.stress.values)
        points_per_cell = len(self.stress.points)
        tangents = np.empty_like(self.tangent.values)
        temperatures = None
        if temperature_values is not None:
            temperatures = np.asarray(temperature_values, dtype=float).reshape(-1)
            if len(temperatures) != len(strains):
                raise ValueError(
                    "Temperature and creep quadrature layouts do not match."
                )
            if np.any(~np.isfinite(temperatures)) or np.any(temperatures <= 0.0):
                raise ValueError(
                    "Creep quadrature temperatures must be positive kelvin values."
                )
        for index, strain in enumerate(strains):
            selected_material = (
                material.material_for_point(index, points_per_cell=points_per_cell)
                if isinstance(material, QuadratureMaterialMap)
                else material
            )
            stresses[index] = selected_material.stress_from_state(
                strain,
                ImplicitCreepState(committed_ce[index], committed_ceeq[index]),
                temperature=(
                    None
                    if temperatures is None or not selected_material.requires_temperature
                    else float(temperatures[index])
                ),
            )
            tangents[index] = selected_material.elastic_tangent(
                temperature=(
                    None
                    if temperatures is None or not selected_material.requires_temperature
                    else float(temperatures[index])
                )
            )
        self.stress.assign(stresses)
        self.tangent.assign(tangents)
        self.rollback()

    def restore(self, snapshot: Mapping[str, object]) -> None:
        self.transaction.restore(snapshot)

    def output_fields(self) -> tuple[object, ...]:
        return (
            self.stress.cell_average(name="S"),
            self.creep_strain.cell_average(name="CE"),
            self.equivalent_creep_strain.cell_average(name="CEEQ"),
            self.equivalent_stress().cell_average(name="MISES"),
        )

    def summary(self) -> dict[str, object]:
        cell_map = self.domain.topology.index_map(self.domain.topology.dim)
        points_per_cell = len(self.stress.points)
        return {
            "kind": "creep_quadrature_state",
            "degree": self.degree,
            "scheme": self.scheme,
            "points_local": self.equivalent_creep_strain.point_count,
            "points_owned": int(cell_map.size_local) * points_per_cell,
            "points_global": int(cell_map.size_global) * points_per_cell,
            "portable_cell_identity": "dolfinx_original_cell_index",
            "state_variables": ("creep_strain", "equivalent_creep_strain"),
            "trial_fields": ("stress", "algorithmic_tangent"),
            "transaction": self.transaction.summary(),
        }


__all__ = [
    "ChabocheQuadratureState",
    "CreepQuadratureState",
    "J2QuadratureState",
    "QuadratureField",
    "QuadratureMaterialMap",
    "QuadratureTransaction",
    "j2_quadrature_state",
    "load_portable_quadrature_state",
    "save_portable_quadrature_state",
]
