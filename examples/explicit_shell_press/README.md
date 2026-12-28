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

Use the printed directories if the numbers differ. Keep all files beside
the checkpoint. At increment 200 the punch is sliding at full depth.
The resumed force histories cover increments 201–400. The first resumed
field frame repeats the saved state at 2 µs. Count that frame once when
joining the two runs.

## What the contact test measures

Each sphere starts 0.01 mm from its sheet face. At increment 260 the
distance between the sphere surfaces reaches 0.06653 mm, below the fixed
nominal sheet thickness of 0.10 mm. This makes the response sensitive to
the penalty stiffness and contact sampling. The sphere clearance alone
does not give the penetration at a sheet integration point.

The default 400-step run on macOS recorded peak penetration of 0.01582 mm
at the punch (increment 260) and 0.01950 mm at the die (273). Both tools
were clear at the end, with the sheet still moving. Use this example for
contact and restart checks. A forming accuracy study would also need
independent checks of tool clearance, thickness and mesh convergence.

Read positive Z upward. `punch_Fz` and `die_Fz` are forces on the sheet in N
after each accepted increment. `sheet.xdmf` records displacements, rotations
and five plastic strain layers. `tools/history.jsonl` contains tool motion,
forces, moments and the work ledger at field times. Energy is in N mm.
The default 20-increment frame spacing misses the die peak. To measure
all accepted increments, inspect `step.contact_samples(name)["gap"]` in
`observe` before the frame filter. For these two complete spheres, the
penetration is the positive part of the negative gap.
With PyVista installed, `results.read_shell_scene("outputs/003-continuous", frame=10)`
returns the physical sheet, both spheres and the recorded state at 2 µs.
The sheet includes the displacement once. Do not warp it again.

For a check, set friction to zero in `build` and run a **new** trajectory.
Sliding dissipation should vanish, but normal pressure can still exert a
horizontal force on a curved face. Do not reuse a checkpoint after changing
the physics. The independent time-step and restart checks are in
[`validation/spatial_shell/explicit.py`](../../validation/spatial_shell/explicit.py).

For narrow contact, try `build(contact_degree=8)` (5 × 5 samples per
face instead of 3 × 3). Start from rest. Each `shell_surface` also
accepts its own `quadrature_degree`.
Compare force and moment at the same travel. Refine the mesh separately.
Contact samples are distinct from the five material layers.

To test loading rate, compare the default with
`build(duration=8.e-6, steps=800)`. Both take 10 ns steps, but the second
tool path takes twice as long. The two responses need not agree.
