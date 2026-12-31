# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Stream committed frames using an existing field writer and state provider."""


from contextlib import contextmanager


class AcceptedFields:
    """Callback for providers implementing write_accepted_fields and accepted_time.

    Write the starting state explicitly. Use on_path for fixed travel, or pass
    this object directly to solve(accepted=...) for every accepted increment.
    The caller owns the writer lifetime and the checkpoint naming policy.
    """

    def __init__(self, write_fields, *, section_fields=None):
        self.write_fields = write_fields
        self.section_fields = section_fields
        self.processing = {}
        self.times = []
        self.checkpoints = []

    @classmethod
    @contextmanager
    def shell_series(cls, result, path, *, length_unit, section_fields=None):
        """Attach one closed shell series, including per-layer recovery metadata.

        The caller writes the starting state explicitly. Equivalent plastic
        strain and the current J2 norm both receive dimensionless units.
        """
        from .output import UnifiedXDMFTimeSeries

        with UnifiedXDMFTimeSeries(path, primary_name="U", primary_semantic_name="Displacement") as writer:
            frames = cls(writer.write_fields, section_fields=section_fields)
            yield frames
        # A director is not a cell rotation. Only label quantities the provider wrote.
        known = {"U": length_unit, "UMAG": length_unit, "UR_CELL": "rad"}
        units = {name: known[name] for name, _, _ in writer._saved_fields() if name in known}
        units.update({name: "1" for name, info in frames.processing.items()
                      if info.get("variable") in {"equivalent_plastic_strain", "plastic_strain_J2_norm"}})
        writer.attach_to(result, units=units, processing=frames.processing)
        for checkpoint in frames.checkpoints:
            result.add_checkpoint(checkpoint)

    def __call__(self, state, fraction=None):
        metadata = state.write_accepted_fields(self.write_fields, section_fields=self.section_fields)
        self.processing.update(metadata)
        self.times.append(state.accepted_time)

    def with_tools(self, step, directory, *, result, prefix=""):
        """Record tool geometry and motion. Use a distinct artifact prefix per stage."""
        from ._shell_points import tool_recorder
        return tool_recorder(self, step, directory, result, prefix=prefix)

    def on_path(self, path, *, every, until=None, checkpoint=None, checkpoint_every=None):
        """Capture typed checkpoint returns, independent of output cadence."""
        from .core import CheckpointRecord
        end = path.index(path.extent if until is None else until)
        frames = path.index(every)
        saves = frames if checkpoint_every is None else path.index(checkpoint_every)
        if min(end, frames, saves) <= 0 or (checkpoint_every is not None and checkpoint is None):
            raise ValueError("Use positive intervals and supply a checkpoint callback for checkpoint_every.")

        def record(state, fraction):
            travel = path.travel(state.accepted_time)
            tick = path.index(travel)
            if tick > end:
                raise ValueError("Accepted travel exceeds the requested stop.")
            if tick == end or tick % frames == 0:
                self(state)
            if checkpoint is not None and (tick == end or tick % saves == 0):
                saved = checkpoint(state, travel)
                if isinstance(saved, CheckpointRecord):
                    self.checkpoints.append(saved)

        return record
