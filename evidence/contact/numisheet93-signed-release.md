# Where the draw-bend comparison first goes wrong

Right half of the strip, material centre to free end, global X outward,
Z upward; lengths in mm. Nothing below uses the experimental angle as
an input. The original coarse 70 mm run is **not** an accepted springback prediction.

**Corrected full-stroke result:** −16.5853° on both width edges after full
tool removal, 0.5147° from the published Standard angle in the same
orientation. The [released contour](numisheet93-reference-pitch-released.csv)
is the FE output, not a shape reconstructed from layer histories.

## A sign matters

The [Abaqus example and Figure 6](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEEXARefMap/simaexa-c-springback.htm)
give an *unsigned* Standard flange angle of 17.1° (experimental range 9–23°).
The [released right-hand contour](https://docs.software.vt.edu/abaqusv2025/English/SIMA3DXRefImages/exxdrawbend-blank-std.png)
descends outwards. The original coarse AgentFEM contour rises. Thus −14.67°
is the error in **magnitude**; the **signed** discrepancy is approximately
+19.53°. A plotted outline establishes orientation, not nodal coordinates.
The pinned raster gives a right-hand flange slope of −17.48°; over the
middle wall its horizontal change per vertical rise is +0.157 vs −0.086
in our contour. Moving each raster endpoint by one pixel changes the
first slope ratio by at most 0.040 if the sampled rows are fixed.

The independent construction in [Flores & Oñate (2006), Fig. 12b,d](https://doi.org/10.1016/j.cma.2005.08.021)
also distinguishes wall and flange tilt. From the centre height, go up
15 mm to A; follow the profile to B, chord AB = 35 mm. Take C on the
profile equidistant from A and B. Compute the circle through A,C,B.
Use our preregistered 130–165 mm material window for the outer flange;
do **not** identify it with the paper's E–F construction in general.
Graphical experimental values are not an extra precision target.

| Right half, edge y=0 | Loaded, 70 mm | Released FE | Independent unloaded strip |
|---|---:|---:|---:|
| Wall angle θ1 (degrees) | 89.606 | 85.165 | 85.211 |
| Sidewall radius (mm) | 731.98 | 285.02 | 286.87 |
| Signed outer flange (degrees) | — | +2.4344 | +2.4112 |

The y=5 edge gives 85.1654° and +2.4344° after release. The mild-steel
experiments in Fig. 12d place θ1 near 99°, on the *other* side of 90°.

## Independent unloading, no contact or Newton solve on the sheet

Read the five plastic deformation gradients at the accepted 70 mm station.
Use the plastic log stretch, half the matrix log of FpᵀFp, to obtain axial
and transverse plastic strains. In each independent plane-strain section
find the axial stretch and director gradient for which axial force and
bending moment both vanish. Integrate the resulting natural curvature
and length from the centre to recover the contour. This is an independent
reduced strip model: plastic history is frozen, transverse shear neglected,
and strain through the thickness follows unsheared director kinematics.
It does not read the released contour, fit a rotation, apply a tool or
reuse the FE unloading solver. A manufactured laminate with prescribed
natural stretch/curvature tests the inverse calculation.

The agreement above places the wrong sign in the **formed layer histories**.
Changing just the global unloading iterations or angle convention will not
recover the benchmark. This does not establish whether all forming errors
are due to contact or all are due to a particular shell element.

## Follow material, not a fixed position on the die

For material initially at 45–50 mm, the free curvature (positive =
counterclockwise from centre to edge) is −0.139/mm at 30 mm punch travel,
−0.004/mm at 36 mm, **+0.008/mm at 38 mm**, and +0.007/mm at 70 mm.
At the sign change the material has already left the die fillet:
the edge band centre is about 10–12 mm below the original sheet. The same
sign reversal occurs for 35–40 and 55–60 mm, not for all of the outer strip.
This identifies the **straightening and reverse bending at the entrance to
the punch/die channel** as the place to compare, rather than the peak of
the initial bend or the free tip after unloading. The commercial deck
does not supply layer histories at these stations.

Use the saved edge director (not the mesh normal) and the nominal 0.78 mm
thickness to reconstruct the punch-side face. Its clearance to the
straight punch wall for the 45–50 mm band is −0.341, −0.189 and −0.080 mm
at strokes 33, 36 and 38 mm; negative means geometric overlap. The original
zero-thickness softened contact **allows** this. It is not evidence that
the Coulomb law leaked or that the commercial result has zero overlap.

**Kinematic ablation.** Replay the same 358 records in an independent
plane-strain Hill fiber update. For the control use all five saved axial
stretches. In the second replay, only after a material interval has
visited the die arc and while it is between the two vertical tangent
stations, replace a *positive* bend by the actual mid-layer stretch at
all five depths. Keep the membrane stretch and preceding negative bend.
The calculated free flange changes from **+2.373° to −35.331°**.
This isolates a 37.70° sensitivity to reverse bending and restores the
direction but **overshoots** the reference. Never clip curvature in the
solver, choose a fraction of this correction, or call it a validated
solution. The necessary next discrimination is how much reverse bending
tool contact and the moving mesh physically permit. Reproduce with
`tools/isolate_draw_bend_reverse.py CHECKPOINT_ROOTS...`.
Requiring an upstream flat *before* visiting the die arc, hence excluding
intervals that started on the die corner, gives **−24.634°** for the
same ablation. The direction finding survives this stricter selection.

## Discriminating controls

* Holding the saved forming kinematics fixed, independently replaying 358
  stations and integrating the estimated elastic rotation ∫M/D dS gives
  2.352° (Gauss 5), 1.327° (Simpson 5), 1.711° (Gauss 15) and 1.682°
  (Gauss 31); the checkpoint resultant gives 2.386°. This is a section
  sensitivity on a prescribed path, **not** four global solutions.
* With the same local cut motions, 1 mm mesh and 10→17 mm stroke, applying
  gap, slip and virtual work at fixed physical faces rather than at the
  midsurface changes the 35–40 mm band moment from 23.476 to 23.506 N
  at 17 mm. Arc slip over the last mm changes from 33.56 to 30.94 mm³.
  No double counting of half-thickness in the flat pressure law. This is
  not identical to the Standard zero-thickness contact deck.
* On the 55–105 mm material cut, last 40 increments from 65→70 mm,
  original vs 1 mm mesh: integrated moment at the terminal station is
  −376.96 vs −420.69 N mm. The difference amounts to −0.28° in the elastic
  rotation estimate on this cut only. Refining *after* plastic history
  has formed is not equivalent to forming on the refined mesh.
* Holding the 1 mm mesh and initial cut history fixed, changing the
  tangential penalty from constant 20 MPa/mm to an elastic slip limit
  of 0.01118 mm gives 23.462 rather than 23.476 N in the 35–40 mm band
  at 17 mm. The diagnostic length is 0.005√(1 mm × 5 mm); it is not
  asserted to be Abaqus's internal characteristic length. The signed
  traction limit remains µp under both laws.

Reproduce with `tools/measure_draw_bend_wall.py PROFILE.csv`,
`tools/audit_draw_bend_free_section.py CHECKPOINT`,
`tools/audit_draw_bend_quadrature.py CHECKPOINT_ROOTS...` and
`tools/trace_draw_bend_free_curvature.py CHECKPOINT_ROOTS... --interval 45 50`.
Use the reference path, checkpoint precedence and original material inputs
recorded in [the benchmark log](2026-12-03-bm3-foundation.md).

## Which changes move the answer?

The [local comparisons](numisheet93-channel-reversal.csv) report *free turn of
a fixed material interval*, not a flange angle. Replay the 25 mm material
cut X=35–60 from 30 to 40 mm punch travel with measured end motion. At
40 mm the 45–50 mm band's free turn is +2.252° on the parent mesh. Halving
the punch increment gives +2.255°; using pressure-dependent elastic slip
gives +2.254°. An independently balanced outboard wrench in place of the
right displacement (midsurface contact) gives +2.237°. A trial stiffer
channel wall (300 MPa/mm) gives **+10.201°**, further in the wrong direction.
It is not a proposed pressure law.

At the same stroke the 1 mm physical-face cut gives +1.046° on X=45–50
but **−5.322° instead of +0.297°** on X=40–45. Across the entire cut
the free turn changes from −46.544° to −50.235°. Mesh/history is a
demonstrable contributor, not a demonstrated explanation for 19.53°.
Sampling only triangle vertices on the same fine contact surface gives
+1.065° on X=45–50. In the separate 10→30 mm midsurface cut the X=35–40
band gives +1.413° with area integration and +1.420° with P2 lumped
contact. Simply switching contact sampling does not recover the angle.
In a longer traversing cut (X=45–105 mm, starting at 30 mm, driven by
the recorded cut motions), the fine-minus-parent integral of M/D over
that cut reaches **−2.57°, −4.69°, −7.28° and −9.26°** at 45, 50,
55 and 60 mm respectively, reaching **−11.61° at 70 mm** (−1885.00
versus −70.46 N mm). Here D=Eh³/[12(1−ν²)], the elastic
plane-strain bending stiffness per width. These are incremental evidence
for a different moment history on a moving strip, not predictions of the
entire flange angle. Reproduce using
`tools/summarize_draw_bend_refinement.py LOCAL_JSONL --traverse CHECKPOINT_ROOTS...`.
On the early X=20–55 mm cut, plastic work added from 11 to 17 mm
is 0.3901 J with 1 mm spacing vs 0.4037 J on the original sheet.
Improved resolution does not automatically increase dissipation.
A separate 1 mm cut driven by the outboard wrench from 15 mm stopped
after its accepted 38.625 mm station; it supplies **no** 40 mm result.
Nor does suppressing within-interval membrane strain variations (+2.364°)
or imposing mean channel membrane force (+2.386°) in the frozen fiber replay.

## Independent forming work, before release

The [5 m/s Abaqus energy figure](https://docs.software.vt.edu/abaqusv2025/English/SIMA3DXRefImages/exxdrawbend-energy-5.png)
belongs to **Explicit, hard contact**, not the Standard softened-contact
run. The source deck has the same strip width, Hill table, 175 N holder and
0.144 friction coefficient. The first millisecond applies the holder;
the next 28 ms follow a smooth velocity pulse. Integrate that pulse before
comparing curves at a common punch travel. The [seven-station data](numisheet93-forming-energy.csv)
contain whole-model work, friction, reference internal energy and directly
integrated FE layer energy. Plot resolution is about 0.037 J per vertical
pixel; do not interpret the last decimal places as source precision.

| Travel | External work, reference / FE | Friction loss, reference / FE | Internal energy (reference) / work less friction (FE) |
|---|---:|---:|---:|
| 10 mm | 0.93 / 0.72 J | 0.32 / 0.25 J | 0.58 / 0.46 J |
| 30 mm | 4.37 / 3.68 J | 1.78 / 1.74 J | 2.53 / 1.94 J |
| 70 mm | 11.49 / 9.81 J | 4.80 / 4.82 J | 6.65 / 4.99 J |

These are **different observables**, not estimates of a single unknown
plastic dissipation. In the last FE column the directly integrated plastic
and elastic parts are 4.868 and 0.051 J at 70 mm. The plot establishes
that the forming-work deficit grows well before tool removal, while terminal
friction loss is within one plot pixel. It does not establish pointwise
traction agreement, identify an erroneous constitutive coefficient, or
provide a Standard ODB. Reproduce with
`tools/compare_draw_bend_energy_figure.py FIGURE CHECKPOINT_ROOTS...`.

## Fixed comparison and remaining acceptance

Fresh full-stroke comparisons now use the source's **1 mm longitudinal mesh
pitch everywhere**. The elements are still triangles, not S4Rs. The old
mesh may be explicitly selected for reproduction; a restart must match its
saved mesh and controls. The fine strip's first contact seating passes the
same residual tolerance (opposed reactions 0.2528515 N). Only its Newton
iteration limit was raised. Restarting the old 70 mm state **without further
forming** gives a released free residual of 8.81e−8 and reproduces all 202
profile coordinates within 2.8e−10 mm. The code writes the contour, then
returns a failure if either width edge or either flange window is outside
the signed experimental range. The old contour correctly fails. Being inside
this range would not by itself establish agreement with Abaqus/Standard.

The full-stroke check below kept material, contact law and angle windows
frozen. No coarse plastic history was transferred to the new mesh.

### Numerical accuracy on the fine strip

At the 38.375→38.5 mm increment the joint solve stalled at a sheet residual
of 1.22e−7, with holder error below 1e−12 N; a separate nested force solve
also stalled (1.28e−7). The frozen absolute limit is 1e−7. Merely changing
how the tool force is solved did not resolve it. The opt-in accurate shell
path subtracts a rigid translation **within each cell** before evaluating
the internal displacement gradient, and retains the low bits lost when a
Newton correction is added to a large total translation (TwoSum). The
external contact geometry is still in the physical frame. Tail values
are committed, rolled back and checkpointed with the displacement.
The material, penalty, friction, increment and convergence criteria do
not change. The same checkpoint then crossed 38.5 mm. Tests compare
internal work, tangent and energy under rigid translation, and compare
continuous and restarted moment-loaded strips against elastic recovery.

At 45 mm, material intervals 40–45, 45–50 and 50–55 mm have free turns
of +0.31°, +2.31°, +0.88° in the coarse global run and −1.43°, −1.07°,
−1.13° in the 1 mm global run. These are whole-sheet solutions, measured
on matching material coordinates; they are not three measurements of
the final flange angle.

### Full forming ledger (reference pitch)

All 560 forming increments of 0.125 mm reached equilibrium through 70 mm.
Maximum absolute deviations across those increments: holder force from
175 N, 4.2e−11 N; vertical force balance, 5.8e−8 N; moment balance,
1.5e−6 N mm. The largest work discrepancy was 0.000477 J.
At 70 mm the five saved layer histories, independently released as a free
strip, predict a signed flange of −16.586° and wall angle 98.940°.
This reconstruction does not solve the unloaded structural equilibrium.

[Energy at common strokes](numisheet93-reference-pitch-energy.csv) separates
direct layer plastic dissipation from work minus friction. Our tool work at
70 mm is 9.470 J and frictional loss 4.698 J; the published **Explicit**
plot gives approximately 11.49 J and 4.80 J. Those are separate comparisons,
not a Standard ODB or evidence that both forming histories are identical.

### Zero-load result and reproduction

The 70 mm checkpoint was unloaded with the two prescribed anchors and
frozen final tool tractions reduced to zero. The secant predictor only
seeds the next equilibrium. Final free residual: 3.26e−9 (limit 1e−7);
net support [Fx, Fz, My]: [1.21e−11 N, 2.52e−13 N, −7.16e−10 N mm].

| Right flange or wall | Original FE | Reference-pitch FE | Independent check |
|---|---:|---:|---|
| Signed flange, degrees | +2.4344 | −16.5853 | Standard −17.1 (orientation from Fig. 6); five-layer free-strip prediction −16.5859 |
| Wall angle θ1, degrees | 85.165 | 98.941 | Mild-steel measurements near 99 (graphical); free-strip prediction 98.940 |
| Sidewall radius, mm | 285.02 | 248.05 | Free-strip prediction 248.09 |

Both edges and both preselected flange windows give −16.5853° (experimental
range −23 to −9°). The wall also tilts the correct way: in three bands
from bottom to top the predicted outward tilts are 6.76°, 10.02°, 13.57°
vs approximately 6.59°, 9.51°, 12.73° from the published drawing.
Do not treat raster slopes as ODB nodal data. The large signed error
fell from 19.5344° to 0.5147° without fitting the unloading shape.

To check without a solver, run `python tools/measure_draw_bend_wall.py
evidence/contact/numisheet93-reference-pitch-released.csv --check-experiment`
as one command. The CSV gives 351 ordered points per edge in mm.
For a fresh calculation use `tools/verify_draw_bend_seating.py DECK
--full-stroke --reference-pitch --coupled-holder --slip-stiffness 20
--holder-increments 16 --audit-steps --checkpoint-dir STATES
--released-profile PROFILE.csv` in the finite-element environment.
The 560 checkpoints span 3 h 09 min from first to last, including
the diagnostic interruption at 38.375 mm; median interval 17.0 s.

### Same-state performance check: material and section reuse

On the 1 mm mesh, restart from the accepted 39.75 mm checkpoint. Run this
driver with the same controls above, adding `--restart STATES/stroke-39.75
--timings --stop-after 40.125` and a **new** checkpoint directory. Serial
fenicsx-env, one BLAS/OpenMP thread, warmed FFCx cache. Baseline d8a6a3a0;
same machine, same diagnostic timers, consecutive independent processes.

| End stroke (mm) | Baseline equilibrium (s) | Retained implementation (s) | Newton iterations / material refreshes, both |
|---:|---:|---:|---:|
| 39.875 (first after restart) | 30.06 | 27.13 | 10 / 21 |
| 40.000 | 15.23 | 13.51 | 5 / 8 |
| 40.125 | 22.23 | 19.70 | 6 / 12 |

The timed intervals include the coupled solve but exclude process startup
and checkpoint publication. The total is 67.52 vs 60.34 s (10.6% lower in
this probe); no claim about the full 70 mm runtime. At all three stations
all 84 arrays in the section, portable field and tool archives matched
elementwise. Measured wrenches, cumulative work and all five layer histories
also matched; the holder remained at 175 N.

* Keep constitutive iteration and tangent conventions unchanged. On residual-only
  probes Hill48 needs the Mandel stress, not the nominal stress; defer the
  latter until actually requested, on both single-point and batched paths.
* Reuse thickness quadrature and basis matrices across integration points.
  These depend on thickness, offset and layer count, not material or strain;
  callers still own their returned coordinates. Never cache mutable trial history.
* Reuse the bound forms for one shell and the same tool/work/reaction objects.
  Reassemble their **values** at each trial; changing a form rebinds it.
* Rejected experiment: a batched Newton retry before the bounded single-point
  solver improved these three timings and matched the global reactions, but
  failed the existing rotated mixed-point tangent comparison (maximum absolute
  difference about 5.5e−4 among violating entries). It was not retained.

### Deep-stroke check: equilibrated surface points

Repeat the same three-increment protocol at **60→60.375 mm**, baseline
9a73ecff. The material point law, bounded return, plane-stress tolerance,
Newton predictor and friction history are unchanged. The section now
condenses first trials in batches when conservative bounds prove the
normal traction is small and transverse stiffness is positive. All other
lanes resume the original scalar iteration with the already evaluated
response. This is not a frozen tangent or reuse of stress across increments.

| Stroke (mm) | Baseline solve (s) | Candidate solve (s) | Newton / section evaluations |
|---:|---:|---:|---:|
| 60.125 (restart) | 20.53 | 19.36 | 8 / 17 |
| 60.250 | 16.11 | 15.21 | 7 / 10 |
| 60.375 | 13.16 | 12.57 | 5 / 8 |

Instrumented solve total: 49.81→47.14 s. The inclusive section update
fell from 49.34 to 46.68 s; its nested material provider took 37.27 vs
37.77 s. The measured saving is **outside the constitutive return**, not
an observed improvement to that return. The bounded single-point least
squares still accounts for around 23 s across the three increments.
Identical iteration counts at each station; tool forces, moments, work and
five-layer histories agree elementwise, as do all 84 arrays of the three
checkpoint pairs. No full-forming or springback recomputation for this check.

A reverse-order check removed `--timings` and used external process wall
time (including startup, restore and three writes). The candidate ran first
in 47.92 s, followed by the baseline in 53.08 s (9.7% less in this pair).
Both used one BLAS/OpenMP thread. No single increment reached ten seconds
in the instrumented comparison. Neither timing is a full-run speed claim.

### Steady deep stroke: independent plastic returns and fewer equilibrium trials

Baseline: `25e99173`. Restore the accepted 60 mm reference-pitch checkpoint
with the same five layers, 175 N clamp, 0.125 mm increments and friction law.
Discard the first increment (60.125 mm) in every timing below. No experimental
angle enters the solver. No full forming or unloading rerun.

| End stroke (mm) | Original solve (s) | Revised solve (s) | Original → revised section evaluations |
|---:|---:|---:|---:|
| 60.250 | 14.84 | 8.91 | 10 → 9 |
| 60.375 | 12.04 | 6.63 | 8 → 7 |
| 60.500 | 13.29 | 8.54 | 9 → 9 |
| 60.625 | 20.64 | 9.26 | 14 → 10 |

* Material change alone (same 246,939 point evaluations): attempt a batched
  Newton correction on unresolved smooth hardening segments. Keep positive
  multipliers and the original eight-epsilon residual test. Route corner
  crossings, table extrapolation and stalled lanes to the bounded scalar
  solver. Its inclusive time fell **32.04 → 14.23 s**; total provider time
  **50.35 → 29.63 s**. Whole solves at this stage: 60.80 → 40.41 s.
* The guarded residual line search and larger quadrature batches took the
  sum to 33.47 s. A rejected full step supplies a quadratic estimate of the
  next step size; every trial must still pass the original merit test. No
  stress, tangent or accepted history is reused across Newton iterates.
* Reuse the 11 plastic-gradient inverses and 19 total-gradient inverses in
  the 30 tangent probes. At the same 210,859 evaluations, batch tangent time
  went **1.44 → 1.15 s**. Final four-solve total **33.35 s** (45.2% less).
  Differences of tenths of a second in whole-run timings alone are not
  enough to establish the benefit of the derivative kernel.
* Compare all five checkpoints using `tools/compare_draw_bend_stations.py`.
  The largest discrepancies in tool force, moment and work are below
  3.5e-11 N, 1.3e-9 N mm and 1e-11 N mm respectively. Five-layer PEEQ
  and plastic-gradient component differences are below 2.5e-13. The mixed
  rotated-history test remains in place. A separate material-point test
  checks the new return against the scalar solution and checks its tangent
  against centered differences of independently solved stresses.
* Cross-check without timing probes: run revised then original, one
  BLAS/OpenMP thread, comparing elapsed time between consecutive completed
  tool checkpoint writes. Four steady intervals: **62.31 → 32.98 s**
  (47.1% less, including result recording and checkpoint writes).
  Revised intervals were 8.87, 6.55, 8.44 and 9.13 s. This is evidence
  for this deep-stroke window, not a 70 mm performance extrapolation.
