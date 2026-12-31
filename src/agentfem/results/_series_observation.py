# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Record successful field writes without owning the solver's clock."""


class ObservedSeries:
    def __init__(self, writer):
        self.writer = writer
        self.times = []

    def __enter__(self):
        self.active = self.writer.__enter__()
        return self

    def write_fields(self, time, *fields):
        self.active.write_fields(time, *fields)
        self.times.append(float(time))

    def __exit__(self, *exception):
        return self.writer.__exit__(*exception)


class _DisplayPairs(tuple):
    """Preserve iteration over requested (field, unit) pairs only."""

    def __new__(cls, pairs, geometry_displacement):
        result = super().__new__(cls, pairs)
        result.geometry_displacement = geometry_displacement
        return result


class FrameRequest:
    """One display-field request; the explicit procedure owns all frame scheduling."""

    def __init__(self, writer, evaluate):
        self.writer = writer
        self.evaluate = evaluate
        self.units = None

    def bind(self, callback):
        if self.writer._frame_count:
            raise ValueError("Use a fresh display writer.")
        if callback is not None and not callable(callback):
            raise TypeError("on_frame must be callable.")

        def on_frame(info):
            self.write(info)
            if callback is not None:
                callback(info)

        return on_frame

    def write(self, info):
        from ..fields import _warp_role, _warp_vector

        requested = self.evaluate(info)
        geometry = getattr(requested, "geometry_displacement", None)
        pairs = tuple(requested)
        if not pairs:
            raise ValueError("A display frame requires at least one field.")
        # Only a declared displacement takes precedence. Never infer a role
        # from vector shape or reorder an unmarked legacy primary.
        marked = [i for i, (field, _) in enumerate(pairs) if _warp_role(field) is True]
        if len(marked) + (geometry is not None) > 1:
            raise ValueError("Choose one displacement for the display geometry.")
        if marked:
            i = marked[0]
            pairs = (pairs[i], *pairs[:i], *pairs[i + 1:])
        elif geometry is None and _warp_vector(pairs[0][0]):
            # Low-level writers historically assume any untyped primary
            # vector is U. A managed request must not silently make that bet.
            if pairs[0][0].name not in ("U", "Displacement"):
                raise ValueError("Undeclared display vector: supply a displacement or use motion_fields().")
        fields, units = zip(*pairs, strict=True)
        if any(not isinstance(unit, str) or not unit.strip() for unit in units):
            raise ValueError("Declare a unit for each display field.")
        if self.units is not None and units != self.units:
            raise ValueError("Display field units changed between frames.")
        self.writer.write_fields(info.time, *fields, geometry_displacement=geometry)
        self.units = units

    def attach_to(self, result):
        writer = self.writer
        names = [name for name, _, _ in writer._saved_fields()]
        units = self.units
        if writer._warp_primary:
            units = (units[0], *units)  # U and generated UMAG
        writer.attach_to(result, units=dict(zip(names, units, strict=True)))
        result.metadata["transient"].update(output_start_time=0., output_scope="complete")
