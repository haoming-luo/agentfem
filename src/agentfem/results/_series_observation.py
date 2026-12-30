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
        pairs = tuple(self.evaluate(info))
        if not pairs:
            raise ValueError("A display frame requires at least one field.")
        fields, units = zip(*pairs, strict=True)
        if any(not isinstance(unit, str) or not unit.strip() for unit in units):
            raise ValueError("Declare a unit for each display field.")
        if self.units is not None and units != self.units:
            raise ValueError("Display field units changed between frames.")
        self.writer.write_fields(info.time, *fields)
        self.units = units

    def attach_to(self, result):
        writer = self.writer
        names = [name for name, _, _ in writer._saved_fields()]
        units = self.units
        if writer._warp_primary:
            units = (units[0], *units)  # U and generated UMAG
        writer.attach_to(result, units=dict(zip(names, units, strict=True)))
        result.metadata["transient"].update(output_start_time=0., output_scope="complete")
