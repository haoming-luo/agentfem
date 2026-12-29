# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Project accepted contact observations onto standard, comparable histories."""
from math import isclose, isfinite


_COMMON = {"maximum_penetration": "length", "active_point_count": "count"}
_CHANNELS = {
    "rigid_contact": {**_COMMON, "contact_force_on_structure": "force",
                      "contact_motion_work": "energy", "friction_dissipation": "energy"},
    "deformable_contact": {**_COMMON, "secondary_force": "force",
                           "active_reference_area": "area"},
}


def _sample(key, value):
    def scalar(v):
        return type(v) in (int, float) and isfinite(v)

    if key in ("contact_force_on_structure", "secondary_force"):
        if isinstance(value, (list, tuple)) and len(value) == 3 and all(map(scalar, value)):
            return tuple(value)
    elif scalar(value):
        return value


def collect_contacts(channels, observations, time):
    """Consume the existing callbacks once; do not retain other observer data."""
    seen = set()
    for records in observations.values():
        for item in records if isinstance(records, (tuple, list)) else (records,):
            if not isinstance(item, dict) or item.get("schema") != "agentfem.accepted_contact_observation.v1":
                continue
            name, kind = item.get("name"), item.get("kind")
            if (not isinstance(name, str) or not name.strip()
                    or not isinstance(kind, str) or kind not in _CHANNELS):
                continue
            # Preserve custom journals even when a pair is duplicated or
            # observed only occasionally. Never shift data to a new time.
            stale = (type(item.get("time")) not in (int, float)
                     or not isclose(item["time"], time, rel_tol=1e-12, abs_tol=0.))
            for key in _CHANNELS[kind]:
                if key in item:
                    channel = (name, kind, key)
                    value = _sample(key, item[key])
                    if stale or channel in seen or value is None:
                        channels[channel] = None
                    seen.add(channel)
                    values = channels.setdefault(channel, [])
                    if values is not None:
                        values.append(value)


def register_contacts(result, step, times, channels):
    """Publish only complete curves; never fill an absent station with zero."""
    from ._transient_step import _time_unit
    from .lifecycle import execution_context

    context = execution_context(step)
    time_unit = _time_unit(step)
    units = getattr(context.model, "unit_system", None) if context else None
    labels = {"count": "1"}
    if units is not None:
        labels.update(length=units.length, force=units.force, energy=units.energy,
                      area=f"{units.length}^2")
    for (name, kind, key), values in channels.items():
        channel = f"contact.{name}.{key}"
        if not values or len(values) != len(times) or channel in result.histories:
            continue
        result.add_history(channel, times, values,
                           unit=labels.get(_CHANNELS[kind][key]),
                           abscissa_unit=time_unit,
                           description=f"{kind}: {key} at accepted observation stations.")
