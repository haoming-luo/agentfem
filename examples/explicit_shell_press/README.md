# Dynamic press and release

A clamped trapezoid touches two offset spherical tools. The upper tool presses,
slides and lifts in 4 µs. The lower tool stays fixed. This is a short dynamic
test, not a prediction of the static springback angle.

In this directory, use a serial JIT-enabled installation:

```sh
agentfem check
agentfem run --name press -- --until 200
agentfem run --name release -- --resume outputs/001-press/restart/press.json
agentfem run --name continuous
agentfem show outputs/003-continuous --summary --json
agentfem verify outputs/003-continuous --json
```

Use the printed directories if the numbers differ. Verification of the run
record does not establish physical accuracy. Keep all
files beside the checkpoint. The first stop is halfway through the clock,
not the end of the process. Compare accepted increments 201–400 with the
continuous run. The first field frame of the resumed run is the saved state.

Read positive Z upward. `punch_Fz` and `die_Fz` are forces on the sheet in N
after each accepted increment. `sheet.xdmf` records displacements, rotations
and five plastic strain layers. `tools/history.jsonl` contains tool motion,
forces, moments and the work ledger at field times. Energy is in N mm.

For a check, set friction to zero in `build` and run a **new** trajectory.
Sliding dissipation should vanish, but normal pressure can still exert a
horizontal force on a curved face. Do not reuse a checkpoint after changing
the physics. The independent time-step and restart checks are in
[`validation/spatial_shell/explicit.py`](../../validation/spatial_shell/explicit.py).
