# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Accepted-station histories for provider-owned constraint duals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class _Records:
    """Keep the public dataclass field mutable without leaking a saved prefix."""

    def __get__(self, history, owner=None):
        if history is None:
            return self  # dataclass constructor default: no caller-supplied list
        if history._owned:
            # A callback can first request records *after* the solver saved a
            # prefix. Detach before handing out the list, including nested data.
            history._records = history._validated(history._records)
            history._owned = False
        return history._records

    def __set__(self, history, records):
        history._owned = records is self
        history._records = [] if history._owned else records


@dataclass
class _DualHistory:
    """Only an unexposed, internally validated list can be append-only."""

    records: list[dict[str, object]] = _Records()

    def __copy__(self):
        # A shallow copy shares the public list, just as before.
        return type(self)(self.records)

    def _replace(self, records):
        if self._owned:
            self._records = records  # an existing savepoint may own the old list
        else:
            self._records[:] = records

    def clear(self):
        self._replace([])

    def _append(self, record):
        if not self._owned:
            # Even an old nested coordinate might have changed through an alias.
            self._replace(self._validated((*self._records, record)))
            return
        # Monotonicity and layout are transitive over a validated prefix.
        tail = self._records[-1:]
        checked = self._validated((*tail, record), start=len(self._records) - len(tail))
        self._records.append(checked[-1])

    def _savepoint(self):
        """Internal rollback token. Public snapshots always own a deep copy."""
        records = self._records if self._owned else self.snapshot_runtime_state()
        return records, len(records)

    def _restore_savepoint(self, token):
        records, size = token
        if self._owned and records is self._records:
            del self._records[size:]
        else:
            self.restore_runtime_state(records[:size])

    def snapshot_runtime_state(self) -> list[dict[str, object]]:
        return self._validated(self._records)

    def restore_runtime_state(self, records) -> None:
        self._replace(self._validated(records))

    def checkpoint_state(self) -> dict[str, object]:
        return {"schema": self._SCHEMA, "records": self._validated(self._records)}


class ConstraintDualHistory(_DualHistory):
    """Restartable force--coordinate evidence from accepted nonlinear states.

    Providers own each dual's physical definition.  This container validates,
    transports, and integrates accepted samples, so failed Newton attempts
    never enter the scientific work ledger.
    """

    _SCHEMA = "agentfem.constraint-dual-history.v1"

    def append(self, load_factor: float, evidence) -> None:
        record = {
            "load_factor": float(load_factor),
            "duals": [
                {
                    "constraint_name": item.constraint_name,
                    "role": item.role,
                    "force": np.asarray(item.force, dtype=float).reshape(-1).tolist(),
                    "coordinate": (
                        None
                        if item.coordinate is None
                        else np.asarray(item.coordinate, dtype=float)
                        .reshape(-1)
                        .tolist()
                    ),
                    "resultant": (
                        None
                        if item.resultant is None
                        else np.asarray(item.resultant, dtype=float)
                        .reshape(-1)
                        .tolist()
                    ),
                    "source": str(item.source),
                }
                for item in evidence
            ],
        }
        self._append(record)

    @classmethod
    def _validated(cls, records, *, accepted_factor: float | None = None, start=0):
        selected: list[dict[str, object]] = []
        previous = -np.inf
        layout = None
        for station_index, raw in enumerate(records, start=start):
            if not isinstance(raw, dict):
                raise TypeError("Constraint dual history stations must be mappings.")
            factor = float(raw["load_factor"])
            if not np.isfinite(factor) or factor <= previous:
                raise ValueError(
                    f"Invalid constraint dual history station {station_index}."
                )
            station = []
            names = set()
            for dual_index, item in enumerate(raw.get("duals", ())):
                if not isinstance(item, dict):
                    raise TypeError("Constraint dual history entries must be mappings.")
                name = str(item.get("constraint_name", "")).strip()
                role = str(item.get("role", "")).strip()
                source = str(item.get("source", "")).strip()
                force = np.asarray(item.get("force", ()), dtype=float).reshape(-1)
                raw_coordinate = item.get("coordinate")
                coordinate = (
                    None
                    if raw_coordinate is None
                    else np.asarray(raw_coordinate, dtype=float).reshape(-1)
                )
                raw_resultant = item.get("resultant")
                resultant = (
                    None
                    if raw_resultant is None
                    else np.asarray(raw_resultant, dtype=float).reshape(-1)
                )
                invalid = (
                    not name
                    or name in names
                    or not role
                    or not source
                    or force.size == 0
                    or not np.all(np.isfinite(force))
                    or (
                        coordinate is not None
                        and (
                            coordinate.shape != force.shape
                            or not np.all(np.isfinite(coordinate))
                        )
                    )
                    or (
                        resultant is not None
                        and (resultant.size == 0 or not np.all(np.isfinite(resultant)))
                    )
                )
                if invalid:
                    raise ValueError(
                        "Invalid constraint dual at station "
                        f"{station_index}, entry {dual_index}."
                    )
                names.add(name)
                station.append(
                    {
                        "constraint_name": name,
                        "role": role,
                        "force": force.tolist(),
                        "coordinate": (
                            None if coordinate is None else coordinate.tolist()
                        ),
                        "resultant": (
                            None if resultant is None else resultant.tolist()
                        ),
                        "source": source,
                    }
                )
            station.sort(key=lambda item: item["constraint_name"])
            current_layout = tuple(
                (
                    item["constraint_name"],
                    item["role"],
                    len(item["force"]),
                    item["coordinate"] is not None,
                    None if item["resultant"] is None else len(item["resultant"]),
                    item["source"],
                )
                for item in station
            )
            if layout is None:
                layout = current_layout
            elif current_layout != layout:
                raise ValueError(
                    "Constraint dual providers changed their accepted-path layout."
                )
            selected.append({"load_factor": factor, "duals": station})
            previous = factor
        if (
            selected
            and accepted_factor is not None
            and abs(selected[-1]["load_factor"] - float(accepted_factor)) > 1.0e-12
        ):
            raise ValueError(
                "Constraint dual history does not end at the accepted coordinate."
            )
        return selected

    def restore_checkpoint_state(self, payload, *, accepted_factor: float) -> None:
        if payload is None:
            self.clear()
            return
        if not isinstance(payload, dict) or payload.get("schema") != self._SCHEMA:
            raise ValueError("Unsupported constraint dual history schema.")
        self._replace(self._validated(
            payload.get("records", ()), accepted_factor=accepted_factor
        ))

    @property
    def factors(self) -> np.ndarray:
        return np.asarray([item["load_factor"] for item in self._records], dtype=float)

    @property
    def constraint_names(self) -> tuple[str, ...]:
        if not self._records:
            return ()
        return tuple(item["constraint_name"] for item in self._records[0]["duals"])

    def complete(self, *, accepted_factor: float) -> bool:
        return bool(
            len(self._records) >= 2
            and abs(float(self._records[0]["load_factor"])) <= 1.0e-12
            and abs(float(self._records[-1]["load_factor"]) - accepted_factor)
            <= 1.0e-12
        )

    def channel(self, name: str) -> dict[str, object]:
        selected = str(name)
        records = []
        for station in self._records:
            matches = [
                item
                for item in station["duals"]
                if item["constraint_name"] == selected
            ]
            if len(matches) != 1:
                raise KeyError(f"Unknown constraint dual history {selected!r}.")
            records.append(matches[0])
        return {
            "force": np.asarray([item["force"] for item in records], dtype=float),
            "coordinate": (
                None
                if any(item["coordinate"] is None for item in records)
                else np.asarray(
                    [item["coordinate"] for item in records], dtype=float
                )
            ),
            "role": records[0]["role"],
            "source": records[0]["source"],
        }

    def work(self, name: str) -> float:
        channel = self.channel(name)
        coordinates = channel["coordinate"]
        if coordinates is None:
            raise RuntimeError(
                f"Constraint dual history {name!r} has no work coordinate."
            )
        forces = channel["force"]
        return float(
            np.sum(0.5 * (forces[:-1] + forces[1:]) * np.diff(coordinates, axis=0))
        )


__all__ = ["ConstraintDualHistory"]
