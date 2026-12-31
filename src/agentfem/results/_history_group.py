# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Several ordinary transient histories sampled by one physical observation."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from weakref import ref

from .plan import HistoryRequest, _sample_callback


@dataclass(frozen=True)
class _Channel(HistoryRequest):
    members: tuple[str, ...] = ()

    def evaluate_transient(self, step, time_value):
        return self.evaluate(step, time_value)[self.name]

    def summary(self):
        # A shared callback is one collective, not one per scalar.
        return {**super().summary(), "group": self.members}

    def advance_transient(self, step, time_value):
        self.evaluate(step, time_value)

    def apply(self, context):
        raise TypeError("A history group samples live transient states, not saved snapshots.")


class _HistoryGroup:
    def __init__(self, evaluate, units):
        if not callable(evaluate) or not isinstance(units, Mapping) or not units:
            raise TypeError("Supply a callable and a nonempty mapping of channel names to units.")
        if any(not isinstance(k, str) or not k.strip() or k == "time" for k in units):
            raise ValueError("Each observation needs a nonempty name other than 'time'.")
        self._evaluate = evaluate
        self._names = frozenset(units)
        self._maximum = {}
        self._values = None
        self._station = None
        members = tuple(sorted(self._names))
        self._channels = tuple(
            _Channel(name, self._sample, unit=unit, members=members)
            for name, unit in units.items()
        )

    def __iter__(self):
        return iter(self._channels)

    @property
    def current(self):
        if self._values is None:
            raise RuntimeError("No accepted observation is available.")
        return self._values

    @property
    def maximum(self):
        """Largest signed samples, including accepted rows not retained."""
        if not self._maximum:
            raise RuntimeError("No accepted observation is available.")
        return MappingProxyType(self._maximum)

    def _sample(self, step, time):
        if self._station is not None:
            owner, index, t = self._station
            if owner() is not step or index > step.completed_steps:
                raise ValueError("Use a fresh history group for a new analysis.")
            if index == step.completed_steps and time == t:
                return self.current
        self._station = self._values = None

        def checked(row):
            if not isinstance(row, Mapping) or row.keys() != self._names:
                raise ValueError(f"Expected exactly the observation channels {self._names}.")
            return {c.name: c._scalar(row[c.name]) for c in self._channels}

        values = _sample_callback(step, time, self._evaluate, checked, label="History group")
        for name, value in values.items():
            self._maximum[name] = max(value, self._maximum.get(name, value))
        self._station = ref(step), step.completed_steps, time
        self._values = MappingProxyType(values)
        return self.current


def history_group(evaluate, *, units, sources=None):
    """Observe several scalar channels together on a transient Step.

    `evaluate(step, time)` returns a mapping with exactly the keys of
    `units`. It runs at the initial station and once per accepted increment,
    including those not retained by history_every. Pass the group as
    `history=group` or `history=(*group, other_request)`. Read
    `group.current["name"]` in a stop rule. `group.maximum["name"]` includes
    the initial value and all accepted samples. Use a fresh group per analysis;
    external state inside an evaluator is not included in checkpoints.
    When sources is a mapping of names to scalar HistoryRequests, their
    values are passed to evaluate as keyword arguments at each station.
    Multiple aliases of one request share one observation per station.
    """
    if sources is None:
        return _HistoryGroup(evaluate, units)
    if not isinstance(sources, Mapping) or not callable(evaluate):
        raise TypeError("Supply named transient history requests and a callable.")
    bound = dict(sources)
    if any(not isinstance(k, str) or not k.isidentifier()
           or not callable(getattr(v, "evaluate_transient", None)) for k, v in bound.items()):
        raise TypeError("Expected valid keyword names and transient history sources.")

    unique = {id(request): request for request in bound.values()}

    def derived(step, time):
        samples = {key: request.evaluate_transient(step, time) for key, request in unique.items()}
        return evaluate(step, time, **{k: samples[id(v)] for k, v in bound.items()})

    return _HistoryGroup(derived, units)
