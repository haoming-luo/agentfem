# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Co-located accepted histories, keyed by original cell and quadrature point.

No spatial interpolation or extremum selection is performed. A Step owns the
sampling and commit boundary; this module owns selection and result semantics.
"""

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np


@dataclass(frozen=True)
class MaterialPointHistoryRequest:
    """One fixed reference integration point, not a mesh node or a probe."""

    name: str
    cell: int | None = None
    point: int = 0
    at: tuple[float, ...] | None = None
    tolerance: float | None = None
    region: str | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ValueError("Material point name must be a nonempty identifier without punctuation or whitespace.")
        if self.at is not None:
            if self.cell is not None or self.point != 0:
                raise ValueError("Choose either cell and point or reference coordinates at.")
            xyz = np.asarray(self.at)
            if (xyz.ndim != 1 or not 1 <= xyz.size <= 3 or xyz.dtype.kind not in "iuf"
                    or not np.isfinite(xyz).all()):
                raise ValueError("at requires finite reference coordinates.")
            tol = np.asarray(self.tolerance)
            if tol.ndim or tol.dtype.kind not in "iuf" or not np.isfinite(tol) or tol <= 0.:
                raise ValueError("Coordinate selection requires a positive finite tolerance.")
            if self.region is not None and (not isinstance(self.region, str) or not self.region.strip()):
                raise ValueError("region must be a material region name.")
            object.__setattr__(self, "at", tuple(map(float, xyz)))
            object.__setattr__(self, "tolerance", float(tol))
            return
        if self.tolerance is not None or self.region is not None:
            raise ValueError("tolerance and region require a reference position at.")
        for key in ("cell", "point"):
            value = getattr(self, key)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f"Material point {key} must be a nonnegative integer.")
            object.__setattr__(self, key, int(value))

    def selection(self):
        """Stable request identity; preserve the original numbered checkpoint keys."""
        if self.at is None:
            return {"name": self.name, "cell": self.cell, "point": self.point}
        return {"name": self.name, "at": list(self.at), "tolerance": self.tolerance,
                "region": self.region}


def material_point(name, *, cell=None, point=None, at=None, tolerance=None, region=None):
    """Select by original cell and point, or nearest reference site within tolerance.

    Coordinates are in mesh units. For partitioned materials specify region by
    name. No averaging, interface crossing or interpolation of history variables.
    """
    if at is not None and point is not None:
        raise ValueError("Do not supply a point number with reference coordinates.")
    return MaterialPointHistoryRequest(name, cell, 0 if point is None else point, at, tolerance, region)


def _nearest_site(item, keys, coordinates, regions):
    if len(item.at) != coordinates.shape[-1]:
        raise ValueError(f"Material point {item.name!r}: expected {coordinates.shape[-1]} coordinates.")
    selected = np.arange(len(keys))
    if regions is not None:
        matches = [k for k, name in regions.region_names.items() if name == item.region]
        if item.region is None or len(matches) != 1:
            raise ValueError(f"Material point {item.name!r}: specify a unique material region "
                             f"from {tuple(regions.region_names.values())}.")
        selected = selected[regions.cell_regions[:len(keys)] == matches[0]]
    elif item.region is not None:
        raise ValueError(f"Material point {item.name!r} requests a region without a material map.")
    if not len(selected):
        raise ValueError(f"No integration points in region for {item.name!r}.")
    distances = np.linalg.norm(coordinates[selected] - item.at, axis=-1)
    d = float(np.min(distances))
    if not np.isfinite(d) or d > item.tolerance:
        raise ValueError(f"Material point {item.name!r}: nearest distance {d:g} exceeds "
                         f"tolerance {item.tolerance:g}.")
    scale = max(float(np.max(np.abs(coordinates[selected]))), d)
    cells, points = np.nonzero(distances <= d + 32*np.spacing(scale))
    if len(cells) != 1:
        options = [(int(keys[selected[i]]), int(j)) for i, j in zip(cells[:5], points[:5])]
        raise ValueError(f"Ambiguous material point {item.name!r}: tied (cell, point) {options}.")
    return int(selected[cells[0]]), int(points[0]), d


def _canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


class _MaterialPointRecorder:
    def __init__(self, requests, sampling, *, channels, time_unit, scientific_identity, regions=None):
        from .integration_points import _rule_key
        from ..checkpointing import mesh_portable_identity

        domain = sampling.function.function_space.mesh
        self._sampling = sampling
        self._reference_geometry = domain.geometry.x.copy()
        self._reference_points = sampling.points.copy()
        self._reference_weights = sampling.weights.copy()
        if domain.comm.size != 1:
            raise NotImplementedError("Accepted material-point histories currently require a serial Step.")
        requests = tuple(requests)
        if not all(isinstance(item, MaterialPointHistoryRequest) for item in requests):
            raise TypeError("material_points must contain results.material_point(...) requests.")
        if len({item.name for item in requests}) != len(requests):
            raise ValueError("Material point history names must be unique.")
        keys = sampling.owned_cell_keys
        coordinates = sampling.owned_physical_points
        count = len(sampling.points)
        self.indices = []
        points = []
        for item in requests:
            details = {}
            if item.at is not None:
                local, point, distance = _nearest_site(item, keys, coordinates, regions)
                details = {**item.selection(), "distance": distance}
            else:
                matches = np.flatnonzero(keys == item.cell)
                if matches.size != 1 or item.point >= count:
                    raise ValueError(f"Unknown material point {item.name!r}: cell={item.cell}, point={item.point}.")
                local, point = int(matches[0]), item.point
            self.indices.append(local * count + point)
            points.append({**details, "name": item.name, "cell": int(keys[local]), "point": point,
                           "reference_position": coordinates[local, point].tolist()})
        self.time_unit = time_unit
        self.channels = json.loads(_canonical(channels))
        self.identity = json.loads(_canonical({
            "schema": "agentfem.material-point-history.v1", "mesh": mesh_portable_identity(domain),
            "quadrature_rule": _rule_key(sampling), "points": points,
            "channels": self.channels, "time_unit": time_unit,
            "scientific_identity": scientific_identity,
            "sampling": "every_accepted_increment_no_unequilibrated_initial_sample",
        }))
        self.frames = []

    def validate_reference(self):
        sampling = self._sampling
        if (not np.array_equal(sampling.function.function_space.mesh.geometry.x, self._reference_geometry)
                or not np.array_equal(sampling.points, self._reference_points)
                or not np.array_equal(sampling.weights, self._reference_weights)):
            raise ValueError("Material point histories require unchanged reference geometry and quadrature.")

    def prepare(self, time, values, *, selected=False):
        """Detach one candidate; selected arrays follow the request order."""
        if not np.isfinite(time) or time <= 0 or (self.frames and time <= self.frames[-1]["time"]):
            raise ValueError("Material point history requires increasing positive accepted physical time.")
        if set(values) != set(self.channels):
            raise ValueError("Material point history channels changed during the Step.")
        frame_values = {}
        for name, data in values.items():
            array = np.asarray(data)
            shape = tuple(self.channels[name]["shape"])
            if array.ndim == 0 or np.iscomplexobj(array) or array.shape[1:] != shape:
                raise ValueError(f"Material point channel {name} has invalid shape or complex values.")
            if selected:
                if array.shape[0] != len(self.indices):
                    raise ValueError(f"Material point channel {name} has the wrong selected point count.")
            else:
                array = array[self.indices]
            if not np.all(np.isfinite(array)):
                raise ValueError(f"Material point channel {name} must be finite.")
            frame_values[name] = array.tolist()
        return {"time": float(time), "values": frame_values}

    def payload(self):
        body = {"identity": self.identity, "frames": self.frames}
        return {**json.loads(_canonical(body)), "sha256": sha256(_canonical(body).encode()).hexdigest()}

    def restore(self, payload, *, accepted_times):
        self.frames = self.validated_frames(payload, accepted_times=accepted_times)

    def _validate_identity(self, stored):
        # Cell and rule identify the integration point. Mapping it through
        # the same geometry may round differently in two compiled kernels.
        from ..checkpointing import _coordinate_key_policy

        changed = sorted(k for k in stored.keys() | self.identity.keys()
                         if k not in stored or k not in self.identity or stored[k] != self.identity[k])
        if not changed:
            return
        points = stored.get("points")
        expected = self.identity["points"]
        if changed != ["points"] or not isinstance(points, list) or len(points) != len(expected):
            raise ValueError(f"Material point checkpoint identity differs: {', '.join(changed)}.")
        _, tolerance = _coordinate_key_policy(self._sampling.function.function_space.mesh)
        for source, target in zip(points, expected):
            if isinstance(source, dict) and "distance" in target:
                # Offset is derived from the same mapped reference position.
                distance = source.get("distance")
                if (type(distance) not in (int, float) or not np.isfinite(distance)
                        or distance < 0 or abs(distance - target["distance"]) > np.sqrt(3)*tolerance):
                    raise ValueError("Material point checkpoint identity differs: point distance.")
                source = {**source, "distance": target["distance"]}
            if (not isinstance(source, dict) or "reference_position" not in source
                    or {**source, "reference_position": target["reference_position"]} != target):
                raise ValueError("Material point checkpoint identity differs: point selection.")
            xyz = np.asarray(source["reference_position"])
            reference = np.asarray(target["reference_position"])
            if (xyz.shape != reference.shape or xyz.dtype.kind not in "fiu"
                    or not np.allclose(xyz, reference, atol=tolerance, rtol=0.)):
                raise ValueError("Material point checkpoint identity differs: reference position.")

    def validated_frames(self, payload, *, accepted_times):
        """Validate and detach a candidate without changing accepted history."""
        if not isinstance(payload, dict) or not isinstance(payload.get("identity"), dict):
            raise ValueError("Material point checkpoint identity differs or history is missing.")
        body = {"identity": payload["identity"], "frames": payload.get("frames")}
        if payload.get("sha256") != sha256(_canonical(body).encode()).hexdigest():
            raise ValueError("Material point checkpoint history integrity mismatch.")
        self._validate_identity(body["identity"])
        frames = body["frames"]
        if not isinstance(frames, list) or [frame["time"] for frame in frames] != list(accepted_times):
            raise ValueError("Material point history must cover exactly the accepted increment ledger.")
        previous = 0.
        for frame in frames:
            if not np.isfinite(frame["time"]) or frame["time"] <= previous:
                raise ValueError("Material point checkpoint time is invalid.")
            previous = frame["time"]
            if set(frame["values"]) != set(self.channels):
                raise ValueError("Material point checkpoint channels differ.")
            for name, channel in self.channels.items():
                array = np.asarray(frame["values"][name])
                if (array.shape != (len(self.indices), *channel["shape"])
                        or np.iscomplexobj(array) or not np.all(np.isfinite(array))):
                    raise ValueError(f"Material point checkpoint channel {name} has invalid values.")
        return json.loads(_canonical(frames))

    def histories(self):
        from .core import HistoryResult

        time = np.asarray([frame["time"] for frame in self.frames])
        return tuple(
            HistoryResult(
                f"{point['name']}.{name}", time,
                np.asarray([frame["values"][name][i] for frame in self.frames]).reshape((len(time), *channel["shape"])),
                unit=channel["unit"], abscissa_unit=self.time_unit,
                description=f"{channel['measure']}; original cell {point['cell']}, quadrature point {point['point']}.",
            )
            for i, point in enumerate(self.identity["points"])
            for name, channel in self.channels.items()
        )
