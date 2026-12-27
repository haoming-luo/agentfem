# Editable cases · installed macOS review, 2026-12-27

Development build, CPython 3.11, macOS arm64, PETSc/JIT, one rank. Wheel
SHA256 `c4ab96b1da4e9bf14da038701bd66a2bbac1496f56b7fac3c78891bcc070a0e5`.
Each project ran outside the checkout. Read its own execution record, require
a published result in that directory, inspect the attached files, then
run `agentfem show outputs/001-proof --summary --json` and
`agentfem verify outputs/001-proof --json`. Adjust the path to the command
receipt. All 24 records passed. This is not a claim of experimental accuracy,
Windows support, or a rerun of the full release matrix.

* Templates: static-solid, steady-heat, structural-dynamics, static-results,
  dynamic-results, nonlinear-results and heat-campaign (3 samples).
* Examples: spatial_shell_press, norton_constant_load, norton_relaxation,
  tabulated_j2, small_strain_relaxation, history_material, field_review,
  composite_tet_dynamics, geometric_elastic_cantilever, linear_buckling_column,
  imperfect_column, geometric_elastic_column, shallow_arch_arc_length,
  thermal_creep_life, creep_heat_feedback, reentrant_honeycomb and
  explicit_shell_press. The new dynamic press requires serial JIT; do not
  count it against the older precompiled inventory as a pass.

## Checks beyond publication

* At 450 K, the five wall probes matched 315, 345, 375, 405 and 435 K to
  within 1.2e-12 K. The normalized cantilever history has 55 points; the
  arch keeps 80 points in accepted order, not sorted or labelled seconds.
* The off-centre press has 84 distinct frame times. At coordinate 1 the
  punch is down 4 mm and its force on the blank is −2330.704 N in Z.
  At 2 all three tools exert zero force. Raw pressure and friction traction
  carry MPa with scalar and three-component shapes, respectively.
* The independent dynamic press probe is
  `python validation/spatial_shell/explicit.py`. It compares two time
  steps and a half-run restart. Peak plastic strain remains mesh sensitive.
* Regressions in `test_project_cli.py` cover a missing result after success,
  failure after publication and two projects with identically named local
  modules. The pulse project rejects a separate output directory before
  solving. Do not redirect an ordinary standalone script to project storage.


## Separate numerical comparisons during development

These are earlier measurements on this branch, not additional runs of the
wheel above. Keep the case, not the solver, responsible for the reference.

* In the constant-load example doubling the Norton coefficient from 1e-4
  to 2e-4 doubled the final axial creep strain from 0.0002 to 0.0004;
  each transverse strain is −0.5 times the axial strain. A stale reference
  fails. In the Maxwell hold, changing the relaxation time from 1 s to 2 s
  slows decay and invalidates the first checkpoint.
* The same explicit pulse before and after migration gave byte-identical
  sensor CSVs per element (970 samples for Tet10 HRZ, 1,223 for Tet15).
  The first run was unchanged after switching elements and running again.
* In a separate copy of the 28 × 28 square cup, change only the station
  from 15 mm to 12 mm. Stop there, resume through 40 mm, and compare with
  an uninterrupted run at the **same** station. All 83 + 157 saved frames,
  times, geometry, displacement, rotation and five cell-average plastic
  strain layers matched (2,918,160 stored numbers); tool histories matched
  byte for byte. At 40 mm, (Dx, Dy, Dd) in mm was
  (29.13693230, 29.21567027, 17.58779253) vs
  (29.13677100, 29.21597832, 17.58782055) at the original station.
  Changing stations changes the accepted increments. It is not a restart
  equivalence or an experimental fit. A coarse diagnostic failed its line
  search at 33.28248 mm on both paths and is not a successful full draw.


## Edit one physical input at a time

From the installed public dynamic press example, rerun the same 400 steps
from rest. Force here is on the sheet, +Z upwards. Peak PEEQ is the maximum
over committed layer samples at the endpoint. These responses demonstrate
that the inputs take effect, not a reference for another mesh.

| One change from default | Minimum punch Fz (N) | Maximum die Fz (N) | Peak PEEQ |
| --- | ---: | ---: | ---: |
| None | −58.93594 | 60.64378 | 0.072692 |
| Friction 0.15 → 0 | −62.04770 | 63.55067 | 0.074889 |
| Thickness 0.100 → 0.095 mm | −46.97469 | 41.25876 | 0.065586 |
| Both tabulated yield stresses +100 MPa | −58.13183 | 60.38241 | 0.070186 |
| Punch travel 0.09 → 0.08 mm | −42.57978 | 30.30140 | 0.059579 |

Only the frictionless run had zero accumulated slip dissipation on both
faces. Neither a zero tangential force component in world axes nor a given
ordering of vertical forces is implied by zero friction.


## Follow-up · db095ba0

Built a fresh source distribution, then its native wheel, and installed
the wheel into an empty target outside the checkout. No site-package
overlay or project-specific extension. CPython 3.11 / macOS arm64 wheel
SHA256 `5bddae2c3e468481c5835159ba025bcd6fd384526ef327db2188fe8515ea5247`.
All 7 templates and 17 projects listed above published 24 distinct runs.
All attachments existed. Both show and verify passed for each explicit run
directory. Compared with the first installed review, 2,681 dynamic and
150,575 static shell field/geometry values were identical.

A separate reader with only the public dynamic press case identified a
4 μs press, slide reversal at increment 180, lift from 260, moving punch,
fixed die and no body force. Their predicted frictionless control was zero
tangential traction and zero friction dissipation, not zero lateral force
on a sloping tool. The installed edit check above confirmed zero friction
work. This is an input-readability test, not experimental validation.

Run `python validation/spatial_shell/explicit.py` against the installation.
The public two-tool example completed 400 steps, the same path split at
200 with two material workers, and 800 steps on the original mesh. At the
same times, 400 vs 800 steps gave relative L² differences of 0.0372% in
final displacement and 0.0491% / 0.0499% in the force histories (gates 1%
and 3%). The relative work defect fell from 5.69e-5 to 1.40e-5. The frozen
tangent screen passed at reversal, lift and end. The peak layer strain at
800 steps changed from 0.07270 to 0.09136 on doubling spatial resolution;
local peak convergence is not established.

The installed review covered 52 test files: 1,118 passed and five skipped.
The three multi-rank checks passed separately on two ranks. The two NVIDIA
checks still require hardware. Focused controls include changed clock
history, partial commit, mixed transverse return times, unequal triangle
features, genuine projection ambiguity, power balance and mass budget.
These gates do not qualify distributed or GPU shell forming.
