# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compact accepted motion and residual observations and CSV/JSON delivery."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import numpy as np
from mpi4py import MPI

from ._field_metadata import _motion_units


@dataclass(frozen=True)
class DynamicHistoryRequest:
    name: str
    variable: str
    component: object
    nodes: object = None
    at: object = None
    unit: str | None = None
    time_unit: str | None = None
    description: str = field(default="", kw_only=True)
    _sampling: dict = field(default_factory=dict, init=False, compare=False, repr=False)
    _bindings: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def _validate_model_units(self, units):
        if units is None:
            return
        expected = _motion_units(units.length, units.time)[self.variable]
        if ((self.time_unit is not None and self.time_unit != units.time)
                or (self.unit is not None and self.unit != expected)):
            raise ValueError(
                f"Dynamic history {self.name!r} conflicts with model units: "
                f"expected {expected} and {units.time}. Labels do not convert values."
            )

    def summary(self):
        record = {
            "kind": "dynamic_history",
            "name": self.name,
            "variable": self.variable,
            "component": self.component,
            "unit": self.unit,
            "time_unit": self.time_unit,
            **({"description": self.description} if self.description else {}),
            "selection": self.nodes.summary()
            if self.nodes is not None
            else {
                "coordinates": list(self.at),
                "method": "finite_element_interpolation_not_nearest_node",
            },
        }
        # Two sides of a seam can have the same coordinates. Persist the
        # input row, not the partition-local DOF, alongside the source label.
        if self.nodes is not None and self.nodes.labels:
            record["source_rows"] = [int(self.nodes.source.index(n)) for n in self.nodes.labels]
        return record

    def validate_transient(self, step):
        """Check the station and motion layout before the first increment."""
        from .. import fields

        state = getattr(step, "state", None)
        u = fields.unwrap(getattr(state, "u", None))
        space = getattr(u, "function_space", None)
        if space is None:
            raise ValueError("Motion histories require a second-order step.state.")
        comm = space.mesh.comm
        if comm.size > 1:
            from ..provenance import collective_canonical_record
            collective_canonical_record(self.summary(), comm=comm, label="Dynamic history")
            # An equivalent probe may have been rebuilt on only some ranks
            # between runs. Bind together once before reusing a local stencil.
            self._bindings.clear()
        if self.nodes is not None and self.nodes.labels and hasattr(step, "_restart_history"):
            saved = step._restart_history or {}
            channel = saved.get("channels", {}).get(self.name, {})
            if "source_rows" not in channel:
                raise RuntimeError(
                    f"Transient checkpoint history {self.name!r} lacks source_rows. "
                    "Cannot verify the original sensor node; rerun from the initial state."
                )
        value = fields.unwrap(getattr(state, self.variable.lower(), None))
        dim = space.mesh.geometry.dim
        valid = (getattr(value, "function_space", None) is space
                 and value.ufl_shape == (dim,) and space.dofmap.index_map_bs == dim
                 and (self.at is None or len(self.at) == dim)
                 and (self.component in ("magnitude", "cumulative_max")
                      or 0 <= self.component < dim))
        if not (comm.allreduce(valid, op=MPI.LAND) if comm.size > 1 else valid):
            raise ValueError("Motion field, point and component must match the displacement dimension.")

    def _station(self):
        if self.nodes is None:
            return ("point", tuple(self.at))
        nodes = self.nodes
        # Labels alone do not identify a node: retain the source-table row.
        source = tuple((nodes.source.index(n), tuple(nodes.source.coordinate(n)))
                       for n in nodes.labels)
        return ("nodes", nodes.points, nodes.labels, source, nodes.tolerance)

    def _stencil(self, value, station):
        space = value.function_space
        cache = self._bindings
        if cache.get("space") is not space or cache.get("station") != station:
            if self.nodes is None:
                dofs, weights, evidence = _bind_spatial_point(space, self.at)
            else:
                _, indices = self.nodes.bind(value)
                if len(indices) != 1:
                    raise ValueError("AFM-HISTORY-NODE: select one node per named station.")
                dofs = indices if indices[0] >= 0 else None
                weights, evidence = None, self.nodes.summary()
            cache.update(space=space, station=station, data=(dofs, weights, evidence))
        return cache["data"]

    def _sample(self, step, variables, station):
        """Share only geometry across frames. Always read the current motion."""
        from .. import fields

        state = getattr(step, "state", None)
        values = [fields.unwrap(getattr(state, key.lower(), None)) for key in variables]
        if any(v is None for v in values):
            raise ValueError(f"Motion history {self.name!r} requires step.state.{self.variable.lower()}.")
        space = values[0].function_space
        if any(v.function_space is not space for v in values):
            raise ValueError("Motion fields must share a displacement space.")
        dofs, weights, evidence = self._stencil(values[0], station)
        bs = space.dofmap.index_map_bs
        vectors = np.zeros((len(values), bs), dtype=np.result_type(
            float, *(value.x.array.dtype for value in values)
        ))
        if dofs is not None:
            for row, value in enumerate(values):
                data = value.x.array.reshape(-1, bs)
                vectors[row] = data[dofs[0]] if weights is None else weights @ data[dofs]
        comm = space.mesh.comm
        if comm.size > 1:
            comm.Allreduce(MPI.IN_PLACE, vectors, op=MPI.SUM)
        return dict(zip(variables, vectors)), evidence

    def evaluate_transient(self, step, time_value):
        vectors, evidence = self._sample(step, (self.variable,), self._station())
        return self._read(step, vectors[self.variable], evidence)

    def _read(self, step, vector, evidence):
        self._sampling.update(evidence)
        if self.component in ("magnitude", "cumulative_max"):
            scalar = float(np.linalg.norm(vector))
            if self.component == "cumulative_max" and step.history_records:
                scalar = max(
                    scalar, float(step.history_records[-1].get(self.name, scalar))
                )
        else:
            scalar = float(vector[int(self.component)])
        if not np.isfinite(scalar):
            raise ValueError("AFM-HISTORY-NONFINITE: invalid accepted response.")
        return scalar


def _transient_samples(requests, step, selected_time):
    """Batch adjacent motion requests, preserving order around other monitors."""
    from itertools import groupby

    def station(request):
        return request._station() if type(request) is DynamicHistoryRequest else None

    for site, rows in groupby(requests, key=station):
        if site is None:
            for request in rows:
                yield request.evaluate_transient(step, selected_time)
            continue
        group = tuple(rows)
        variables = tuple(dict.fromkeys(r.variable for r in group))
        vectors, evidence = group[0]._sample(step, variables, site)
        for request in group:
            yield request._read(step, vectors[request.variable], evidence)


@dataclass(frozen=True, eq=False)
class _DynamicResidualHistory:
    name: str
    on: object
    component: int
    initial: float | None
    unit: str | None
    _binding: dict = field(default_factory=dict, init=False, repr=False)
    description = "Signed boundary residual without inertia; user-specified initial value."

    def summary(self):
        return dict(kind="dynamic_residual_history", name=self.name, unit=self.unit,
                    boundary=self.on.name, selection=self.on.selection, tag=int(self.on.tag),
                    component=self.component, initial=self.initial, description=self.description)

    def validate_transient(self, step):
        from weakref import ref

        import ufl

        from .._transient_problems import ExplicitDynamicsStep
        from ..kernel import dofs
        from ..time.explicit import ExplicitDynamicsIntegrator

        if (type(step) is not ExplicitDynamicsStep
                or type(step.integrator) is not ExplicitDynamicsIntegrator
                or step.integrator.state is not step.state):
            raise ValueError("Boundary residual history requires ordinary central-difference Explicit.")
        u = step.state.u
        V = u.function_space
        comm = V.mesh.comm
        if comm.size > 1:
            from ..provenance import collective_canonical_record
            collective_canonical_record(self.summary(), comm=comm, label="Boundary residual")
        if not step.completed_steps and self.initial is None:
            raise ValueError("Supply initial= for the boundary residual; no initial force is assembled.")
        bs = V.dofmap.index_map_bs
        valid = (self.on.domain is V.mesh and not V.component() and V.dofmap.bs == bs
                 and u.ufl_shape == (bs,) and bs == V.mesh.geometry.dim
                 and V.ufl_element().sobolev_space == ufl.H1 and V.element.interpolation_ident
                 and self.component < bs)
        if not comm.allreduce(valid, op=MPI.LAND):
            raise ValueError("Select a displacement component on a boundary of this mesh.")
        if not self._binding or self._binding["step"]() is not step:
            owned = dofs.owned_size(u)
            ids = dofs.locate_component_dofs(V, self.component, self.on)
            selected = ids[ids < owned]
            if not comm.allreduce(len(selected)):
                raise ValueError("Boundary residual selection has no DOFs.")
            self._binding.update(step=ref(step), layout=(comm, owned, selected))

    def _observed_dofs(self):
        return self._binding["layout"][2]

    def evaluate_transient(self, step, time_value):
        if not self._binding or self._binding["step"]() is not step:
            self.validate_transient(step)
        comm, owned, ids = self._binding["layout"]
        if time_value != step.completed_steps * step.dt:
            raise ValueError("Only the current accepted residual is available.")
        if not step.completed_steps:
            return self.initial
        residual = step.integrator.last_residual_owned
        # Reduce even on ranks without a boundary DOF or with a broken cache.
        valid = (isinstance(residual, np.ndarray) and residual.shape == (owned,)
                 and residual.dtype.kind == "f" and not np.ma.isMaskedArray(residual))
        local = float(residual[ids].sum()) if valid else np.nan
        total = comm.allreduce(local) if comm.size > 1 else local
        if not np.isfinite(total):
            raise ValueError("Missing, mismatched or non-finite accepted explicit residual.")
        return total


def dynamic_residual_history(name, *, on, component, initial=None, unit=None):
    """Sum one signed component of the accepted explicit residual on a named boundary.

    Use in history=(...,) with ordinary central differences. The residual driving
    acceleration (normally internal minus applied force) excludes M a: it is not
    a general support reaction. No division by area or correction for thickness.
    For a unit-depth planar model in SI use N/m. Supply the known initial resultant
    explicitly; later observations never reassemble the force or reuse that value.
    """
    from numbers import Integral, Real
    from ..mesh import BoundaryRegion

    if not isinstance(name, str) or not name.strip() or name == "time":
        raise ValueError("Supply a history name other than 'time'.")
    if not isinstance(on, BoundaryRegion) or not on.name:
        raise ValueError("Select a named mesh boundary.")
    if not isinstance(component, Integral) or isinstance(component, bool) or component < 0:
        raise ValueError("Supply a zero-based component index.")
    if initial is not None:
        if not isinstance(initial, Real) or isinstance(initial, bool) or not np.isfinite(initial):
            raise ValueError("Supply a finite scalar initial residual.")
        initial = float(initial)
    return _DynamicResidualHistory(name, on, int(component), initial, unit)


def dynamic_history(
    name,
    *,
    nodes=None,
    at=None,
    variables=("U", "V", "A"),
    dimension=3,
    length_unit=None,
    time_unit=None,
):
    """Return scalar requests consumed by Step.solve_result(history=...).

    Records components, magnitude and the cumulative maximum at recorded
    accepted stations. No temporal interpolation or nearest-node substitution.
    Supply units explicitly; unspecified units remain unspecified.
    """
    if (nodes is None) == (at is None):
        raise ValueError("AFM-HISTORY: choose nodes or a spatial point.")
    if dimension not in (2, 3):
        raise ValueError("AFM-HISTORY: dimension must be 2 or 3.")
    if (
        not name
        or not variables
        or len(set(variables)) != len(variables)
        or any(v not in ("U", "V", "A") for v in variables)
    ):
        raise ValueError("AFM-HISTORY: name and distinct U/V/A variables required.")
    if at is not None:
        at = tuple(float(x) for x in at)
        if len(at) != dimension or not np.all(np.isfinite(at)):
            raise ValueError("AFM-HISTORY: invalid point.")
    if nodes is not None:
        from .._nodal import NodalSelection

        if not isinstance(nodes, NodalSelection):
            raise TypeError(
                "AFM-HISTORY: nodes must be a mesh.nodal_selection or imported nodeset."
            )
        identities = nodes.labels or nodes.points
        if len(identities) > 1:
            expanded = []
            for index, identity in enumerate(identities):
                selected = (
                    NodalSelection(
                        labels=(identity,),
                        source=nodes.source,
                        tolerance=nodes.tolerance,
                    )
                    if nodes.labels
                    else NodalSelection(points=(identity,), tolerance=nodes.tolerance)
                )
                suffix = f"N{identity}" if nodes.labels else f"P{index}"
                expanded.extend(
                    dynamic_history(
                        f"{name}[{suffix}]",
                        nodes=selected,
                        variables=variables,
                        dimension=dimension,
                        length_unit=length_unit,
                        time_unit=time_unit,
                    )
                )
            return tuple(expanded)
    units = _motion_units(length_unit, time_unit)
    result = []
    for v in variables:
        for c in (*range(dimension), "magnitude", "cumulative_max"):
            suffix = (
                str(c + 1)
                if isinstance(c, int)
                else ("MAG" if c == "magnitude" else "MAX")
            )
            result.append(
                DynamicHistoryRequest(
                    f"{name}.{v}{suffix}", v, c, nodes, at, units[v], time_unit
                )
            )
    return tuple(result)


def write_dynamic_history(result, path, *, metadata=None, names=None):
    """Write a CSV and JSON sidecar from identically sampled result histories."""
    if names is None:
        names = [
            x["name"]
            for x in result.metadata.get("transient", {}).get("history_requests", [])
        ]
        names += [
            x
            for x in (
                "kinetic_energy",
                "strain_energy",
                "external_work",
                "artificial_energy",
                "initial_mechanical_energy",
                "total_mechanical_energy",
                "external_force_1",
                "external_force_2",
                "external_force_3",
                "energy_balance_error",
            )
            if x in result.histories
        ]
    histories = tuple(result.histories[name] for name in names)
    if not histories:
        raise ValueError("AFM-HISTORY-EXPORT: result has no histories.")
    clock = histories[0]
    times = np.asarray(clock.abscissa)
    # A custom physical clock is legitimate. Do not silently relabel a
    # displacement or load curve as time in the fixed first CSV column.
    if clock.abscissa_name != "time" and clock.abscissa_unit not in (
            "ns", "us", "µs", "μs", "ms", "s", "min", "h"):
        raise ValueError(f"AFM-HISTORY-EXPORT: {clock.abscissa_name!r} is not a declared time axis.")
    for h in histories:
        if (h.abscissa_name != clock.abscissa_name or h.abscissa_unit != clock.abscissa_unit
                or not np.array_equal(times, h.abscissa) or np.asarray(h.values).ndim != 1):
            raise ValueError(
                f"AFM-HISTORY-EXPORT: {h.name!r} must be scalar with the same time samples "
                f"and unit as {clock.name!r} ({clock.abscissa_name!r}, {clock.abscissa_unit!r}); "
                f"got {h.abscissa_name!r} ({h.abscissa_unit!r})."
            )
    path = Path(path)
    sidecar = path.with_suffix(".json")
    if path.resolve() == sidecar.resolve():
        raise ValueError("AFM-HISTORY-EXPORT: CSV and JSON paths must differ.")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        path,
        np.column_stack([times, *[h.values for h in histories]]),
        delimiter=",",
        header=",".join(["time", *[h.name for h in histories]]),
        comments="",
    )
    sidecar.write_text(
        json.dumps(
            {
                "schema": "agentfem.dynamic-history",
                "time_unit": clock.abscissa_unit,
                **({"time_name": clock.abscissa_name} if clock.abscissa_name != "time" else {}),
                "columns": [{"name": h.name, "unit": h.unit} for h in histories],
                "samples": len(times),
                "processing": "raw accepted samples; no smoothing",
                "sampling": result.metadata.get("transient", {}).get(
                    "sampling_evidence", {}
                ),
                "requests": result.metadata.get("transient", {}).get(
                    "history_requests", []
                ),
                "metadata": metadata or {},
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return path, sidecar


def _bind_spatial_point(V, at):
    """Freeze a deterministic scalar-Lagrange interpolation stencil."""
    from ..provenance import collective_call, collective_canonical_record
    from ._point_location import _reference_coordinates, _scalar_weights, locate_owned, prepare_orientation

    comm = V.mesh.comm
    point = np.pad(np.asarray(at, dtype=V.mesh.geometry.x.dtype), (0, 3 - len(at)))[None, :]
    collective_canonical_record(point.tolist(), comm=comm, label="History station")

    def locate():
        if (
            V.element.basix_element.value_size != 1
            or V.dofmap.bs != V.dofmap.index_map_bs
        ):
            raise NotImplementedError(
                "AFM-HISTORY-SPACE: blocked nodal Lagrange interpolation required."
            )
        prepare_orientation(V)
        cells, reference = locate_owned(V.mesh, point, 1.e-10)
        return int(cells[0]), reference

    cell, site = collective_call(locate, comm=comm, label="History point location")
    owner = comm.allreduce(comm.rank if cell >= 0 else comm.size, op=MPI.MIN)
    if owner == comm.size:
        raise ValueError("AFM-HISTORY-POINT: station lies outside the mesh.")

    def stencil():
        if comm.rank != owner:
            return None, None, None
        reference = site if site is not None else _reference_coordinates(V.mesh, point, [cell])
        from ..elements._composite_tet_dolfinx import is_composite_space, interpolation_weights
        weights = (interpolation_weights(V, cell, point[0]) if is_composite_space(V)
                   else _scalar_weights(V, [cell], reference)[0].copy())
        dofs = V.dofmap.cell_dofs(cell).copy()
        evidence = {
            "method": "composite_piecewise_linear" if is_composite_space(V) else "finite_element_interpolation",
            "coordinates": point[0].tolist(),
            "owner_rank": int(owner),
            "input_cell": int(V.mesh.topology.original_cell_index[cell]),
            "global_dof_blocks": V.dofmap.index_map.local_to_global(dofs).tolist(),
            "reference_coordinates": reference[0].tolist(),
            "weights": weights.tolist(),
            "tie_break": "lowest rank, lowest owned cell; use node identity at a seam",
        }
        return dofs, weights, evidence

    dofs, weights, evidence = collective_call(
        stencil, comm=comm, label="History interpolation"
    )
    evidence = comm.bcast(evidence, root=owner)
    return dofs, weights, evidence
