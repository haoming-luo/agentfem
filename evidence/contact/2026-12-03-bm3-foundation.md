# NUMISHEET BM3: room-temperature path and software gates

**Status: input audit and isolated mechanics verification, not a cup prediction.**
The [organizers' specification](https://doi.org/10.1088/1742-6596/734/2/022003)
is the process reference, not an AgentFEM acceptance certificate.

| Item | Evidence / decision |
| --- | --- |
| Blank | AA5086-H111, 60 mm disk, nominal 0.8 mm sheet; use room-temperature branch only. Not the NIST AISI 1010 specimen. |
| Process | Tool geometry in Fig. 2; nominal holder force 5 kN is not the measured force history. Punch speed 5 mm/s; recommended friction coefficient 0.09 is not a measured material constant (Table 4). |
| Material and process inputs | The organizers identify AA5086-H111.xlsx and BM3_Process.xlsx. Original tables not obtained in this audit. Do not relabel literature fits or plotted curves as those tables. |
| Observables | Compare punch force against stroke; thickness along midsurface arc length in RD, TD and DD at 1 mm intervals; cup height every 5 degrees from RD. Cut with wire EDM and slit along RD; compare the straight gap at ring mid-height (the ring can be conical), not an arc. Sections 2.1–2.3 and 4.2. |
| Room-temperature material checks | Tables 1–2: E=71.7 GPa, Poisson ratio 0.31; reported RD/DD/TD yield strengths 138.5/135.0/138.8 MPa. These three tensile yields do not determine a complete hardening or unloading law. |
| Separation | No observed opening is used to identify material parameters, choose mesh, or tune friction. Isotropic J2 alone is not an acceptance model for anisotropic earing. |

## Route inventory

- Existing: section-level plane stress and through-thickness histories; global
  plastic bending/unloading on a prescribed test path; same-mesh flat restart;
  curved initial chart verification; analytical curved release and elastic
  Scordelis–Lo tests. Reuse these rather than building a project solver.
- Concrete gaps found in inspection: external load stiffness was absent from
  the private Newton route; the original face-position helper implicitly used
  parameter coordinates, inappropriate for a chart embedded elsewhere. Use
  the section's own reference placement and normal for physical-face loads.
- An affine reference chart also exposed a reproducible DOLFINx error:
  simplification removed the coordinate domain from constant metric entries.
  Preserve the domain when compiling the one-off geometry expression.
- Still distinct: an actual tool-contact forming procedure, thickness evolution
  at the contact faces, and transferring accepted material history to the
  extracted/slit ring. A same-mesh restart is not a cut-state transfer.

## Independent local check

Use a unit square chart with physical placement (x,y,3+0.75x), initial normal
(-0.6,0,0.8), area factor 1.25 and either signed offset +/-0.05. At a rotation
of 0.4 rad about Y, check the height, virtual work and second variation of a
unit vertical traction against direct trigonometry on each side. Neither
the NIST nor BM3 gap appears in these tests. This tests supplied UFL virtual
work, not a fully assembled drawing simulation.

The free-translation test uses pressure 2 and normal support stiffness 100.
Its restoring stiffness comes from the external load alone. The actual
Newton solve reaches displacement 0.02; this is not just a formula check.

Curved-chart same-mesh restore now also checks the fixed reference placement
expression in addition to the existing mesh, field, section and load-path
identities. A translated chart with identical metric is rejected before the
target state is touched. On the matching chart we loaded the plastic state,
continued the unloading deformation and compared every trial field with
the uninterrupted run. Both this test and the free-translation test passed
in serial, with two ranks, and with four ranks (same rank count per restart).
Flat checkpoint schema is unchanged. Equivalent but differently written
chart expressions are not promised interchangeable.

The separate driver `tests/portable_curved_plastic_shell_driver.py` wrote
a plastically strained curved patch on 2 ranks. Fresh runs read the same
checkpoint on 4 ranks and on 1 rank. Both matched an independently rebuilt
path on the reader partition after the next unloading deformation, comparing
every layer and trial field (relative and absolute tolerance 1e-10).

Retained-cell point ordering: the private gather takes explicit parent cell
indices and matches quadrature coordinates only inside each named cell. It
permits point permutations and rejects duplicate or moved points instead of
interpolating them. A coincident-cell fixture with five distinct layers and
six components checks exact identity; an actual DOLFINx 20-cell submesh
checks the native topology map and reference positions. Both tests passed
in serial and at four ranks (`tests/test_submesh_material_points.py`).
The shell can now stage the accepted section history for a native submesh.
It checks the source and target topologies of the actual entity map, chart
signature, material parameters, and thickness and quadrature rules. It reads
committed values only, and does not overwrite the receiver. The test loaded
a curved sheet, committed it, then applied a stronger *unaccepted* trial.
For the retained half, every staged field matched an independent solve of
the prescribed deformation on the child to rtol 1e-10, atol 1e-9. A moved
chart and changed layer count were rejected. All three submesh tests passed
in serial and at 4 ranks. The retained mixed-DOF map now separates P2
translation from CR rotation even at a shared midpoint, and checks that
neighboring retained elements agree on shared DOFs. Gathering the parent
translation and rotation on a real half-sheet matched both independently
constructed child fields to 2e-15 absolute tolerance (serial and 4 ranks).
The private assembly now keeps accepted translations and rotations with
the accepted section and time. Checkpoints and retained-child initialization
read this state rather than the current Newton probe. The child test applies
a stronger unaccepted parent deformation, extracts the last accepted state,
then prescribes 10% unloading. All child fields match the separately loaded
child, in serial and at four ranks; changing the chart or layer count leaves
the child untouched. This prescribed unload is not a free cut-ring solve.
We then removed the imposed displacements, keeping only the opposite edge
anchored at its accepted pose. At zero external load the new edge was free
to move. Both the inherited patch and the independently loaded child solved
for equilibrium: the state changed by more than 1e-4 in at least one DOF,
and the final fields and histories matched at rtol/atol 1e-8 (displacement
and rotation atol 1e-9). Serial and four-rank tests passed. This separates
state-transfer errors from unloading errors but is not an independent
constitutive validation or a radial slit.

In a separate pre-slit cylinder, two unit-length edges of a single chart
map to the same physical line. Their P2 displacement and CR rotation DOFs
are disjoint. Prescribing a tangential shift of 0.02 at one end, zero at the
other, gives the expected 0.02 straight-line gap and no motion of the
stationary lip. The width-average equals the mid-height value for this
width-uniform fixture only. Serial and four-rank runs passed
(`tests/test_shell_slit_lips.py`). A second test builds the whole elastic
ring with two bit-identical lip coordinates but independent connectivity.
It applies equal and opposite couples while holding both lips fixed, then
removes those restraints (the diametrically opposite support stays fixed).
The signed lip displacement difference changes from 0 to -0.0241231 mm;
the slender circular beam gives -0.0241274 mm (0.018% difference).
Serial and four ranks passed. These two static solves verify seam freedom,
load sense and elastic compliance, not the history of the forming process.
An independent serial test pairs each P2 translation and CR rotation across
the seam and uses the existing affine reduction, without grounding either
lip. A finite rigid rotation plus translation is reproduced to 1e-13;
equal and opposite end moments have nonzero full load but reduced load
norm below 1e-13. This is a kinematic and virtual-work test, not yet a
plastic solve that switches constraints. The full elastic ring now also uses
those relative constraints in a serial equilibrium test. With the opposite
support translated by 0.1 mm the tied ring follows without opening;
the seam carries nonzero reaction. Release the tie, keep the support and
applied moments unchanged, and solve the correction from the negative full
residual. Every final displacement and rotation matches the independent
direct open-ring PETSc solve after subtracting the rigid translation
(absolute tolerance 2e-8). Three slit tests passed. This fixture alone does not split a
previously connected mesh or predict experimental springback.
Do not relax ordinary checkpoint mesh identity to accomplish this.

Measurement guard (BM3 §4.2): on a manufactured warped lip with tangential
opening 0.02 + 0.04 h² across unit height, the two material-point probes at
h=0.5 give a straight chord of 0.0300. Width-averaging the same geometry gives
0.03333, over 11% larger. Both agree with their own analytic answers, but
only the former is the BM3 observable. The two chart points share an initial
physical location but not displacement DOFs. The existing public
`results.probe` suffices; no extra result API is needed. Serial and four
ranks checked. This is a measurement test, not an error estimate for BM3.

Thickness observable: integrate the accepted transverse stretch projected
onto each layer's current normal, using its original Gauss weight. A flat
elastic Hencky patch rotated by a finite rotation and stretched by 1.06
and 1.02 reproduced `t0*(1.06*1.02)^(-nu/(1-nu))` to rtol 1e-11; on
unloading it returned to its original thickness. A trial evaluation never
changed the accepted output. Serial and four-rank checks passed. This
private material-point diagnostic does not change tool geometry or claim a
validated experimental cup-wall thickness distribution.

Permanent thinning check: under equal biaxial logarithmic strain, isotropic
J2 plastic flow gives principal plastic strains (p/2,p/2,-p). Combining this
with elastic plane stress and linear hardening gives a scalar closed-form
reference. Initial, peak and stress-free thicknesses were 0.080000,
0.07462637 and 0.07521453 in the same length unit. All three layers matched
the reference plastic strain, the unloaded resultant vanished, and the
accepted thickness agreed to rtol 1e-10 in serial and at four ranks.
The stress-free in-plane strain was prescribed from the analytic solution;
this tests material recovery, not unconstrained cup springback.

Local regression (fenicsx-env, checkout under test): 15 passed running
`tests/test_plastic_shell_assembly.py`, `tests/test_curved_shell_release.py`
and `tests/test_linear_shell_foundation.py::test_scordelis_lo_roof`.
MPI subsets cover face work, free translation, failure rollback and resume;
they do not certify a distributed tool-contact forming solve.
Do not issue an end-to-end accuracy claim until the intermediate outputs and
their input histories can be independently audited.

Batch regression, 2026-12-04: 50 passed in 187.25 s in `fenicsx-env`
at `3ba9c752`. Reproduce from this checkout with:

```sh
python -m pytest -q tests/test_submesh_material_points.py tests/test_shell_slit_lips.py tests/test_plastic_shell_assembly.py tests/test_curved_shell_release.py tests/test_linear_shell_foundation.py tests/test_finite_shell_candidate.py
```
This run checks the shell and history-transfer changes together. It does
not include the physical draw, trim and release of the NUMISHEET cup.

**Transfer check for offset meshes.** A large X coordinate used to inflate
the matching tolerance along Y as well. In a two-point test at X = 1e12,
the points at Y = 0.001 and 0.002 could not be distinguished. Axis-specific
tolerances now accept the unchanged points in reverse order and reject a
0.0001 shift in Y. All four transfer tests passed, including the curved
submesh unload. This addresses an input-coordinate issue, not a material fit.

**Room-temperature process input.** Figure 4 of the
[organizers' paper](https://doi.org/10.1088/1742-6596/734/2/022003)
shows 5.258 and 5.265 kN at 0.000 and 0.005 s, respectively. These two
rows can check units and identify the start of a candidate table; they
cannot supply the missing force history. Use measured stroke if available;
do not infer contact onset from the first row.

**Two-face contact work.** A unit-area patch travels in both directions
between fixed parallel planes, with 0.01 clearance on each side. With
penalty stiffness 1000, a travel of 0.02 gives a reaction magnitude of 10
and stored energy 0.05. The assembled face energy and integrated reaction
work agree with the analytic value at all nine positions (absolute tolerance
1e-12); both return to zero after the closed path. Serial and four-rank
runs passed. This tests frictionless work under prescribed motion, not tool
contact search or thinning-dependent contact surfaces.

**Partial contact and bending moment.** With a director tilted by 0.4 rad
and a plane crossing the unit patch at its middle mesh line, only half
of the patch presses against the plane. Integrating the linear penalty
traction gives a force of -1/8 and a moment of
`(-1/8) * signed_offset * cos(0.4)`. Swapping faces reverses the moment,
not the force. Both face checks passed at absolute tolerance 1e-12 in
serial and on four ranks. The contact boundary follows a mesh line in
this check; it does not establish accuracy for a boundary cutting a cell.

**Edge cutting through a cell (2026-12-05).** Put the contact edge at
x = 0.4 in a unit square, with unit penalty and a 0.4-radian director
tilt. The exact force is −0.4²/2, the signed moment is that force times
0.05 cos(0.4), and the stored energy is 0.4³/6. Refining each side from
1 to 6 to 36 subdivisions preserves the fractional cut position. Force
and moment relative errors were 11.11%, 0.309%, and 0.00857%; energy
errors were 11.46%, 0.0530%, and 0.000246%. Reproduce with
`tests/test_plastic_shell_assembly.py::test_contact_edge_inside_elements_converges`
in serial or with two or four MPI ranks. At commit `b3308423`, the
two-rank run also passed `test_rejected_global_increment_restores_fields_and_history`
in the same invocation. This checks integration of a known
contact boundary, not prediction of an unknown boundary in a forming solve.

**Independent ring energy and restart checks (2026-12-05).**
For the unit-width elastic slit ring with opposing end couples, the analytical
strain energy is `(2πR) M²/(2EI)`. The serial result was 6.03078e-6 versus
6.03186e-6 in consistent work units (0.018% error); internal energy also
matched half the final external work pairing. The same assertions passed
with four ranks. This is the prescribed-couple reference in
`tests/test_shell_slit_lips.py::test_moment_release_of_restrained_circular_seam`,
not the NIST measured opening.

In `tests/test_plastic_shell_assembly.py`, the checkpoint and rejected-step
tests now start from an accepted, plastically deformed shell and deliberately
change the next trial. Both restore the accepted motion, layer history and
physical time, without accepting the predictor (serial and four ranks).
A separate two-rank check rejects a checkpoint with the wrong physical
thickness even when path and displacement space match; the receiving state
is unchanged. When only rank zero has the wrong thickness, all four ranks
must reject the checkpoint before any rank starts the next collective;
the same test passed with that asymmetric fault.

**Force-controlled two-plane check (2026-12-06).** In
`test_two_sided_contact_under_reversing_force`, the normal displacement is
unknown. On a unit-area patch, the centering spring has stiffness 100, each
rigid plane has penalty stiffness 1000, and the clearance is 0.01 per face.
At applied forces +0.5, +3, +0.5, −3, 0 the expected sequence is open,
upper contact, open, lower contact, open. At ±3 the translation is ±13/1100
and the active reaction magnitude is 20/11. Each face reaction and every
nodal normal displacement matched the independent equilibrium law in serial
and on four ranks. This verifies contact switching under force control, not
a spatially varying contact patch or plastic forming.

**Installed workflow.** A non-editable macOS arm64 wheel built from
`7bfb84a6` was installed in a separate Python environment reusing FEniCSx.
Outside the source tree the elastic roof example wrote XDMF and a result
manifest. In the installed viewer, selecting SM → XX displayed the
section-moment legend. The beam, plate and shell standard-field tests passed
with the installed reader. Separately, the curved plastic shell restart
driver wrote on one rank, restored on two, and reproduced the continuous
run's subsequent unloading trial. These are separate gates, not yet a
single public project that restarts and exports its layer histories.

**Section-point output convention (2026-12-06).** The
[Abaqus shell element reference](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEELMRefMap/simaelm-c-shelloverview.htm)
distinguishes surface samples from the nearest interior Gauss points.
For three-point Gauss integration the locations in a centered section are
−sqrt(3/5), 0, +sqrt(3/5) in normalized thickness coordinates. Keep the
point number, normalized coordinate, signed reference offset and recovery
method with the field; do not label these samples as surface stresses.
The DG0 recovery averages within the parameter-mesh cell at a single
section point, never through the thickness. The separate
[NIST cup study](https://doi.org/10.1016/j.msea.2003.08.059) relates intact
ring stress to opening after slitting: this is a different observable from
a local integration-point value and not an oracle for field serialization.

**Installed five-point strip, 2026-12-06.** Run the three commands at the
top of `examples/plastic_shell_strip.py` in separate processes, then
`python tools/verify_shell_strip_restart.py full unloaded`. With the
non-editable macOS arm64 development wheel, the continuous file had 15
stations; the resumed file had stations 10 through 14. VTK read back U,
cell rotation and all five equivalent plastic strains. The largest absolute
difference across every compared station and field was zero on this machine
(test tolerances rtol 1e-9, atol 1e-10). At the final station the maxima
in order were 0.00242028, 0, 0, 0, 0.00239423. The installed interactive
viewer listed each point separately at frame 5/5; selecting SP5 showed a
legend ending at 0.00239. These are in-plane cell averages at interior
section points, not through-thickness averages. The peak files are restart
archives, separate from the viewable XDMF. This example uses the experimental
shell API, not a finished general-purpose forming provider.

**Moving contact patch.** `test_wedge_tools_moving_contact_patch` uses two
inclined planes, a centering spring and a manufactured distributed load.
Normal translations are solved; rotations and lateral translations are
restrained. The analytical triangular pressure extends over width 0, 1/4
or 3/4 of the patch as load increases, retreats and changes face. The
test integrates each face force, its signed moment about the global Y axis,
contact energy and active area. It compares spring plus penalty energy
against the integral of applied force and checks the zero-load residual
displacement. The two-rank run passed (atol 1e-10, rtol 1e-8 for the face
integrals). This test expects zero residual shape; permanent plastic
springback is tested by the bent strip, not inferred from this patch.
The same moving-patch test also passed at four MPI ranks (17.61 s).
With `--peak peak` the installed strip comparator additionally checks
every loading frame, including both copies of the peak. Across all 15
stations the seven exported fields matched the continuous XDMF exactly
on the tested machine.

**Independent draw-bend comparison:** the original coarse run below missed
the experimental range. The [corrected 1 mm run and released contour](numisheet93-signed-release.md)
complete 70 mm and unload to −16.5853°, with both edges and both measurement
windows inside the signed experimental range. The failed runs below are
retained for diagnosis.
[Abaqus Example Problems: springback of two-dimensional draw bending](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEEXARefMap/simaexa-c-springback.htm)
provides public input decks, including the [static forming and release deck](https://docs.software.vt.edu/abaqusv2025/English/SIMAINPRefResources/springback_std_both.inp)
whose header specifies mild steel and a 2.45 kN blank-holder force, for one
NUMISHEET '93 configuration. This is a different geometry from the split
ring. Compare the released outside flange angle relative to horizontal:
the reported 22° and 17.1° are predictions from different numerical routes,
not two experimental replicates or an acceptance interval. Before using
the angle as evidence, match the material law, tool radii, friction, holder
force and release configuration to the selected deck. A pair of edge tools
on a cantilever does not reproduce this process.

For the full 70 mm stroke, the same Abaqus example separately reports an
**experimental mean of 17.1° and observed range of 9°–23°**. The mean
happens to equal the Standard numerical prediction; they are distinct
records. The reported range is neither a confidence interval nor a
solver tolerance. Compare the unloaded outside flange to the horizontal
axis and report both the signed difference from the mean and whether the
prediction lies inside the observed range. The study does not provide
individual replicate values on that page. Its model uses Hill anisotropy,
not isotropic J2. The holder-force scaling follows from modeling half
the blank and 5 mm of its 35 mm width: 2450 × 0.5 × 5/35 = 175 N.

Two checks before adopting a published residual shape: the
[NUMISHEET sensitivity study](https://www.sciencedirect.com/science/article/pii/S0924013604003577)
uses a 19.6 kN blank holder, not the 2.45 kN deck above; do not pool their
angles. The [independent analytical U-bending model](https://www.sciencedirect.com/science/article/abs/pii/S0927025606001212)
includes sidewall curl in the definition of its angles. Record the reference
axis, measurement segment and unloaded profile before comparing degrees.

**Reproduction trap in the published static deck.** The enabled punch step
ends at 0.004; the full-stroke line is commented out. Integrating the deck's
piecewise-linear velocity amplitude (peak speed 15 m/s at 0.00466667 s)
gives 25.71 mm travel by the enabled stop, versus 70.00 mm for the full
triangle. Do not compare a default-deck run against a full-stroke angle.
The header's 2.45 kN is not the nodal holder force: the modeled strip uses
175 N. The deck specifies 0.78 mm thickness, five section points, tabulated
hardening and directional yield ratios, friction 0.144 and exponential
normal contact. It removes all three contact pairs for release. These are
inputs from the linked deck, not independently measured material properties
or a result of our solver.

**Frozen input and profile measurement.** The downloaded 2025 input file
has SHA-256 `f272237f167b0f92e053cdf26f9a33ea293d98c97898fbf69fb8ed1d44924e27`.
Activate the commented full-duration line and comment its short alternative;
these are the only two changed lines. Integration of each active amplitude
against the prescribed punch velocity yields 25.71429 and 70.00000 mm,
respectively. The complete stroke is an input check, not a solved profile.
For a released profile, export ordered current x,z stations on the outer
straight flange (exclude the shoulder and side wall). Fix the stations
before inspecting angles and use the same material locations across meshes.
`python tools/measure_unloaded_flange.py flange.csv` reports the acute angle
and RMS departure from a line, using arc-length weighting to avoid bias
from nonuniform mesh spacing. This is our measurement convention; the
published example identifies the flange and horizontal axis but does not
specify an identical regression window. No physical profile has yet passed
this comparison. In particular the strip's J2 law and frictionless planar
tools do not match the benchmark's Hill yield surface and frictional radii.

**Component qualification (not a flange prediction).** Run
`pytest -q tests/test_draw_bend_inputs.py`. The private Hill48 measure uses
the deck ratios in material axes and the [documented shear normalization](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEMATRefMap/simamat-c-anisoyield.htm).
All six yield intercepts, all six directional derivatives, pressure
invariance and the Mises limit pass. It is not a finite-strain return map.
The actual analytical cylinder projection and normal penalty law on the
5 mm punch corner reproduce the integrated quarter-circle reaction and
moment about the origin. A separate two-pad force equilibrium test applies
175 N, recovers 137.5 and 37.5 N, and releases both pads. That test uses
linear penalty, not the forming deck's exponential contact law.
Still required before interpreting a 70 mm solution: carry material axes
and hardening through finite rotation, qualify the local update and tangent
on reverse bending, and couple joined straight/rounded tool faces,
sliding friction and the force-controlled holder to the same shell solve.

**Finite-strain material-point follow-up.** The separate private point
provider now advances isochoric plastic history with a backward exponential
update in the intermediate material axes. A load/unload/reverse path
preserves the old state and is invariant to a superposed rigid rotation.
On both unloading and reverse yielding, all nine nominal-stress tangent
columns were compared to independent perturbed returns. The existing
surface reduction also passes all six reduced tangent columns with
zero transverse traction on a reverse-loaded layer (first three tabulated
hardening entries). These are point/layer tests, not an assembled draw-bend run.

A five-Gauss-layer 0.78 mm section was bent and reverse-bent at prescribed
curvatures ±0.02/mm. The section moment changed sign; the mid-layer stayed
elastic and the other four accumulated additional plastic strain. A separate
2D profile projection follows a straight face, 5 mm arc and tangent exit face.
Using the ordinary normal penalty and Coulomb history interfaces at μ=0.144,
the prescribed sliding path retains its tangential spring across both joins.
Accumulated dissipation matches projected sliding work less the elastic-slip
correction; the analytical quarter-arc length checks the discretized work.
Neither test prescribes nor predicts the free flange angle.

**Force-controlled holder on an assembled blank.** The private shell
driver brackets one scalar travel coordinate. At every trial position it
solves the shell equilibrium from the same accepted increment and sums
the contact reaction over MPI ranks; only the position that meets the
requested force is accepted. Failure to bracket restores position,
shell degrees of freedom, layer histories and physical time.
`test_assembled_holder_follows_moving_supported_blank` applies 175 N
to a 0.78 mm five-layer Hill shell on a translating elastic support.
The test footprint is 50 × 5 mm, giving 0.7 MPa mean pressure. The
support stiffness is 5000 MPa/mm; its 0.01 mm motion must change tool
travel by 0.01 mm without changing the force. Two laws are checked:
linear penalty, and the [exponential normal contact law](https://docs.software.vt.edu/abaqusv2026/English/SIMACAETHERefMap/simathe-c-contactpress.htm)
using the frozen deck's 0.39 mm clearance and 5 MPa pressure at touch.
Both have an independent scalar equilibrium; force tolerance is 1e−7 N
and tool travel tolerance 1e−10 mm. This verifies the force controller
on structural degrees of freedom, not a 50 mm contact footprint in the
actual die. The manufactured support undergoes rigid translation, not
plastic bending. No punch travel or experimental angle enters this test.

**Avoid double-counting thickness.** In the selected Standard node-to-surface
finite-sliding route, the shell still has its full structural thickness but
the [contact calculation ignores the shell face offset](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEITNRefMap/simaitn-c-contpairsurfacesstd.htm).
The unloaded blank midsurface is 0.39 mm from each flat tool; the exponential
law gives zero pressure there. Applying the same law to the physical faces
at ±0.39 mm would instead generate 5 MPa on each flat at zero travel:
1250 N per side over the 50 × 5 mm footprint, before applying the specified
175 N. The footprint forces oppose each other, so checking only net blank
force would miss this error. This convention belongs to this deck; do not
change the physical-face default for other shell applications.

**Three-tool seating diagnostic (N, mm, MPa).** Run
`python tools/verify_draw_bend_seating.py FULL_STROKE_DECK --seat-only`.
The driver checks the SHA-256 of the deck, reads all 51 hardening
points, and integrates a five-layer Hill section on the 175 × 5 mm half
strip. The holder flat ends at x=31 mm; its back face and sharp lip must
not be replaced by the infinite continuation of the flat. This coarse
26-triangle model uses area quadrature, not the original solver's slave
nodes. The three unloaded vertical forces are each below 2e-27 N.
With the center free to move vertically and the holder moved down
0.014 mm, the die/punch/holder vertical forces **on the blank** were
+0.251980475, 0, −0.251980473 N. Their corresponding moments about
the global y axis were −14.60704, 0, +14.62038 N mm (the symmetry
constraint also carries moment). No load or moment was inferred from
the target holder force.

Without `--slip-stiffness`, later probes use normal contact only. Set
`--slip-stiffness 20` (MPa/mm, **numerical trial choice**, not measured)
to use the deck's Coulomb coefficient 0.144 with an elastic tangential
spring. Store signed shear on material quadrature points only after
the holder-force search accepts. From the same deck, the frictional
run reached 175 N at holder travel 0.333912 mm. At punch travel 0,
0.3 and 0.65 mm the holder remained within 4e-10 N of target, but the
punch reaction was **zero throughout**. Those stations are clearance
travel, not evidence of sliding or bending.
At 0.8 mm the punch first carried load among these sampled stations:
vertical die/punch/holder forces on the blank were +175.309399,
−0.309399 and −175.000000 N respectively. No previously loaded flat
quadrature point had entered the die arc. Punch contact alone therefore
does not pass the short-stroke gate either.

At 1.0, 1.25 and 1.5 mm, punch vertical reaction magnitudes rose to
5.258951, 14.044339 and 22.355574 N. Holder force stayed at 175 N;
at 1.5 mm the die returned 197.355574 N. No loaded flat-to-arc
crossing was detected. The attempted 2 mm increment with the original
0.014–0.39 mm holder bracket failed inside a trial equilibrium solve
(25 Newton iterations, residual 3.71871). Its state is not a result.
The diagnostic now probes near the accepted holder travel once forming
starts. Using ±0.01 mm about the accepted travel reproduced the three
forces at 1.5 mm but still failed on the 1.5-to-2 mm step (25 iterations,
residual 5.69535). This rules out a wide bracket as the sole cause.
At 1.5 mm the net support-plus-tool moment was below 2e-10 N mm.
The one-increment holder force ramp already contributed a work discrepancy
of 9.61 N mm before punch travel; its coarse trapezoidal work estimate
must not be used to accept full-stroke energy balance.

With the same bracket, friction, material and convergence tolerances,
four increments of 0.125 mm instead of one 0.5 mm increment reached
2 mm. Vertical forces on the blank (die, punch, holder) were
+208.529182, −33.529182 and −175.000000 N. The net tool-plus-support
moment was −5.5e-11 N mm. Total integrated tool work was 50.352043 N mm,
versus 40.640147 N mm stored and dissipated: the work gate is **not**
met. No loaded flat-to-arc point crossing was detected. This is evidence
for increment sensitivity, not evidence to proceed to a full stroke.

Changing only the force ramp to 16 equal increments gives 18.555824 N mm
of tool work versus 18.417188 N mm stored plus dissipated when the holder
first reaches 175 N, before punch travel. The difference is 0.138636 N mm
(0.75% of external work), versus 9.609681 N mm (34.28%) for one increment.
The final holder position changes by only 0.00000128 mm. Thus accurate
force equilibrium alone is a poor test of integrated work.
At 2 mm with this refined force ramp, total external work was 40.874102
N mm versus 40.633327 N mm stored plus dissipated (0.589% endpoint
difference). The punch carried 33.529184 N, holder 175 N. Force and
moment residuals were below 5e-11 N and 2e-10 N mm respectively.
No loaded material quadrature point crossed the die's flat-to-arc join.

In the extended run on the same coarse mesh the first sampled crossing
occurred between 3.000 and 3.125 mm. Two quadrature points were loaded
on the flat at the previous station and loaded on the arc at the next.
At 3.125 mm the die/punch/holder vertical forces on the blank were
+229.092680, −54.092680 and −175.000000 N; the support-inclusive moment
residual was −6.21e-11 N mm. Integrated external work was 90.656657
N mm versus 90.455023 N mm stored plus dissipated (0.222% difference).
These are computed material-point crossings, not measured slip distances
or a mesh-converged onset stroke.
The coarse 4 mm run completed: die/punch/holder vertical forces were
+240.687231, −65.687231, −175.000000 N. Net moment including support
was 6.09e-9 N mm. Work was 142.743924 N mm versus 142.567474 N mm
stored plus dissipated (0.124% difference). One point crossed the
loaded join in the final interval. For a local resolution comparison,
repeat with `--refine-shoulder`; this bisects only the six intervals
between x=20 and 33 mm and leaves the punch stations unchanged.
With the locally refined shoulder, the last accepted station was 1.875 mm:
punch force magnitude 30.885336 N versus 30.841513 N on the coarse mesh
(0.14% difference), with holder force 175 N. At the 2 mm trial a section
update in the nonlinear residual callback failed (PETSc error 101).
No refined-mesh crossing or 4 mm result was obtained in this run.
Splitting just the next increment into four also failed, at the first
1.90625 mm probe. The initiating exception (before PETSc code 101)
was the local plane-stress line search, not a failure of the global
holder-force tolerance. Further cutbacks alone do not diagnose this.
Replaying the rejected first layer in isolation reproduced a transverse
residual of 6.46e-8 MPa against a 6.24e-8 MPa limit. Starting from
the previously accepted thickness did not fix it. Scaling the local
Hill return unknowns and residual by the elastic overstress divided
by Young's modulus, with the Jacobian evaluated in physical variables,
passes the captured-point regression at the original tolerance. This
does not count as a completed refined-mesh forming simulation.
The subsequent refined run accepted the formerly failing 1.90625 mm
station. Two loaded material quadrature points crossed from flat to arc
between 2.375 and 2.500 mm and one more crossing was detected in the
following interval. At 2.500 mm, vertical die/punch/holder forces were
+217.786071, −42.786071 and −175.000000 N; net moment including support
was −1.84e-10 N mm. External work was 59.958464 N mm versus 59.749494
N mm stored plus dissipated. Both meshes show loaded crossing, but the
first **sampled** crossing differs by 0.625 mm. It is not a converged
physical onset: the meshes have different material quadrature stations.

The refined run completed the 4 mm stroke. Die/punch/holder vertical
forces on the blank were +239.912014, −64.912014 and −175.000000 N;
the punch reaction magnitude changed by 1.19% relative to the refined
value. Including supports, force imbalance was below 2e-10 N and
moment imbalance below 6e-10 N mm at 4 mm. Integrated external work
was 140.395274 N mm versus 140.233491 N mm stored plus dissipated
(0.115% discrepancy relative to external work). These are short-stroke
checks, not predictions of the released flange angle.

Independent seating check: add `--seat-only --seating-increments 8`.
The end-of-seating tool work from integrated reaction vs travel was
0.001188094 N mm; the separately evaluated material, shell stabilization,
normal/tangential contact storage and frictional loss totaled
0.001178933 N mm. Difference relative to tool work: 0.77%
(one increment: 33.2%). The final wrench imbalance including support
reactions from the unmodified shell residual was below 4e-11 N and
2e-10 N mm. This work check ends **before** the application of 175 N.
Do not extrapolate it to the force ramp, punching or unloading.

Before a 70 mm prediction: track
the same material stations over the die shoulder with friction active;
check the 175 N force, independently assembled support reactions and
moments, tool work against stored and dissipated energy, and increment
and mesh sensitivity. Experimental angles are not solver inputs.

**Full-stroke comparison protocol, before computing a released angle.**
Use original material coordinates (mm) to identify the outer flange:
primary window x = 130–165, leaving 10 mm clear of the free tip. Report
both strip edges separately, their line-fit RMS, and the complete ordered
released profiles. Use x = 135–160 as a window-sensitivity check, not
as an alternative chosen to improve agreement. Check that each window
is still on the outer flange after forming; otherwise mark the angle
comparison inconclusive. The short-stroke diagnostic has a single
element interval from x = 86 to 175: subdivide this region for the
full-stroke comparison. Require at least four element intervals in each
fit window; interpolating more samples on one element is not refinement.
These windows specify our reproducible measurement, not the locations
of unpublished experimental measurements.

**Release path smoke check.** On the coarse strip, using four clamp
increments and punch stations 0.65, 0.875 and 1 mm, the final punch
reaction magnitude was 5.25926 N with 175 N holder force. Removal
ramps the frozen tool tractions to zero in ten increments with both
center-end vertical displacements held. The residual support wrench
after release was (−2.44e−10 N, 2.29e−12 N, 9.93e−11 N mm), the free
residual norm was 4.89e−8, and both width-edge profiles were written.
This checks release and extraction, not full-stroke springback.
The full-stroke trial uses `--full-stroke --refine-shoulder
--slip-stiffness 20 --holder-increments 16 --released-profile profile.csv`,
0.125 mm punch increments and additional 5 mm material stations.

First full-stroke attempt (commit `d2a225c7`): last accepted stroke
3.375 mm, vertical punch reaction magnitude 53.896667 N and holder
force 175 N. On the next 3.500 mm trial a Hill material-point return
was rejected at section layer index 4 during a force-control probe.
PETSc error 101 was downstream. Neither a released profile nor a flange
angle was produced. The old exception recorded neither the trial state
nor the local residual, so it does not identify the numerical cause.

**Captured yield-boundary replay.** The repeat captured the same rejected
layer: trial strength excess 1.87e-10 MPa at E = 206000 MPa, residual
4.19e-17, 120 evaluations. Replaying that point alone reproduced the
rejection. The elastic trial test now accounts for floating-point noise
in O(1) elastic stretches mapped to stress by E. The regression uses the
captured deformation and prior history in MPa and Pa, keeps history
unchanged at the boundary, and checks that a distinct loading increment
yields. The plastic solver's convergence criteria are unchanged.

For the elastic branch only, differentiate the logarithmic elastic
stress at fixed plastic history instead of evaluating 18 perturbed
stresses. Compare all nine columns against stress differences for
rotated, repeated and separated stretches after prior shear history.
Local exploratory timing (single BLAS thread, 100 changing small shear
states, forward/reverse order): reference 658/652 µs, analytic 77/75 µs
per call. Not an end-to-end speedup. Use the same 3.375 mm checkpoint
and `--timings` for structural checks: each holder search includes its
sheet solves; each sheet solve includes its material updates. Do not add
these inclusive times.

3.375 → 3.500 mm (same checkpoint, 0.125 mm punch advance, serial):
the analytic elastic tangent required 8 sheet solves and 1180.87 s,
versus 1457.73 s with the previous tangent in concurrent runs. The
accepted holder travel was 0.33208024828 mm in both, holder compression
175 N, punch reaction magnitude 55.62128833 N. Tool work was 106.69128
N mm versus 106.57786 N mm stored plus dissipated. No flat-to-arc points
were reported loaded yet. This is a short-stroke comparison only.

The next bounded probe starts from the accepted 3.500 mm checkpoint and
stops at 3.625 mm: reuse a section evaluation only for an exactly
identical serial iterate within one sheet solve, and accept an equilibrated
tool probe once its assembled reaction satisfies the original force gate.
There is no cross-increment history cache or relaxation of sheet equilibrium.
Ten seconds per 0.125 mm would require over 118× the measured throughput;
it is not an estimate for these changes.

**3.500 → 3.625 mm, same saved starting state.** Both bounded runs used
the same equations, material, 5 layers, SNES and 1e-5 N force tolerance.
Endpoint Brent search with the exact-iterate section cache and physical
force stop: 5 sheet solves, 371.10 s, 224943 material calls. Safeguarded
local secant probes with displacement/rotation warm starts: 4 sheet
solves (74.24, 23.72, 23.29, 15.62 s), 137.17 s total, 77254 material
calls. Restore committed history before every probe; use only the
previous iterate as a guess. Concurrent serial runs, not isolated
throughput measurements. Total here is the holder search through force
acceptance, not startup, checkpoint I/O or unloading.

Bracket vs local: holder compression 174.999999930 vs 175.000001400 N;
punch reaction magnitude 57.348645382 vs 57.348645492 N. Largest tool
moment difference below 0.00009 N mm. Local cumulative tool work
113.685332351 N mm, stored plus dissipated 113.575627590 N mm (0.097%
discrepancy). Total work differed by less than 2.4e-7 N mm between paths.
Matched checkpoint cell keys: maximum absolute equivalent-plastic-strain
differences for layers 0–4 were 4.38e-11, 2.70e-11, 0, 2.32e-11 and
4.07e-11 (rounded upper bounds); largest plastic-gradient entry difference
below 3.32e-11. 300 material locations per layer. No loaded flat-to-arc
point yet. This demonstrates minutes for this increment, not later deep
draw or a 10-second increment.

Independent continuation of the old force-bracket path reached 4 mm.
Accepted holder-search seconds at 3.625 / 3.750 / 3.875 / 4.000 mm
were 1458.53 / 1360.84 / 1361.36 / 1198.96; local force search with
iterate reuse gave 137.17 / 129.36 / 131.53 / 133.75. At 4 mm:
old vs local punch force magnitudes 62.61625889 vs 62.61625901 N;
holder compression 175.00000000 vs 175.00000140 N. Total tool work
135.97570940 vs 135.97570966 N mm; local stored plus dissipated energy
135.87918461 N mm. Same cell keys, maximum absolute equivalent plastic
strain differences by layer (0–4), rounded up: 4.44e-11, 2.74e-11, 0,
2.39e-11, 4.17e-11; maximum plastic-gradient entry difference 3.37e-11.
Zero loaded flat-to-arc points at 4 mm: this comparison does not verify
tool passage, 70 mm, or springback.

The old path accepted 5.750 mm before a positive-overstress plastic
return failed during the next station. Unlike the earlier first-yield
roundoff case, this point must accumulate plastic strain: the excess
is 0.00575354 MPa. A material-point regression checks positive plastic
strain increment, volume preservation, finite tangent and a separate
reconstruction of the final Mandel equivalent stress against hardening.

Replay from the same 3.625 mm checkpoint, same three 0.125 mm increments.
For 3.750 / 3.875 / 4.000 mm, accepted holder-search times in seconds:
previous local path 129.36 / 131.53 / 133.75; secant material solve
and previous-increment displacement/travel predictor 121.89 / 80.49 /
75.27; adding batched centered plastic derivatives 84.69 / 62.30 /
57.96. First station has no prior increment available to predict from.
These are overlapping serial exploratory runs, not exclusive-machine
or full-route speed claims. At 4 mm the new first probe took 26.78 s
(21210 calls), followed by 15.61 and 15.56 s. The residual, tangent
convention, load schedule and force gate are unchanged. An unsuccessful
secant material guess falls back to the bounded local return solve.

At 4 mm the final variant gives holder compression 174.9999957743 N,
punch reaction magnitude 62.6162585245 N, cumulative tool work
135.9757087815 N mm and stored plus dissipated 135.8791836983 N mm.
Compared with the original slow bracket reference, the maximum layer
equivalent-strain differences at matched cell keys (0–4) are below
1.33e-10, 8.20e-11, 1e-15, 7.15e-11 and 1.25e-10; maximum plastic
gradient entry difference 1.02e-10. No full-stroke claim.

**Continued drawing, 4 to 17 mm.** 104 accepted 0.125 mm advances,
71.79 to 207.21 s per accepted holder search, mean 100.81 s. At 17 mm
the punch reaction magnitude was 153.424344 N, holder compression
174.999999966 N, tool work 1716.773855 N mm and stored plus dissipated
1717.247823 N mm. The following station aborted in MPICH communicator
duplication (0/2048 contexts available), not a rejected physical
equilibrium. Restart uses the complete 17 mm shell/tool checkpoint.

A callback held the DOLFINx nonlinear problem that owned its PETSc SNES;
the problem destructor therefore could not reclaim the solver at scope
exit. A weak-reference regression observes all problem owners following
accepted and rejected holder probes: it fails on the previous method
and passes when callbacks retain only the assembly forms. This fixes
the observed ownership cycle; a full-length run remains a separate gate.
Two MPI ranks also passed the four success/rollback cases. A serial
stress check alternating local and bracketed force control completed
605 nonlinear-problem lifetimes in one process (including rollback
checks); no forced garbage collection or increase in MPI limits.

Bounded speed probe from 16 mm: reuse the previous accepted station's
observed force/travel slope only to propose the next travel for the same
reaction form. Never accept on that prediction. Cold restart to 16.125
mm took 235.49 s (no prior motion predictor); the original continuous
run took 91.02 s there. For 16.125 to 16.250 mm, with predictor history
available, 3 sheet trials / 77.47 s vs 4 / 138.41 s originally. New
holder compression 174.999998706 N, punch magnitude 162.414241216 N,
total tool work 1600.054597346 N mm, vs 174.999999495 N, 162.414241507 N
and 1600.054597510 N mm. Timings overlap other processes and one
station does not establish a general speedup. The resumed main run
accepted 17.125 and 17.250 mm.

**Ordered material-point batching, same 16 mm restart.** No changes to the
mesh, schedule, force gate or time integration. The surface reduction
sends outstanding requests from independent points to the existing
finite-strain batch provider; Newton, backtracking and condensation
remain per point. Providers without the batch operation stay scalar.
Hill48 batches elastic trials and independent plastic corrections; lanes
near the yield switch or without a converged fast correction retain the
existing bounded point solver. No point borrows another point's history.

| Accepted holder search (s) | Scalar | Batch elastic only | Batch elastic and plastic |
|---|---:|---:|---:|
| 16.000 to 16.125 mm, cold predictor | 235.49 | 225.86 | 200.64 |
| 16.125 to 16.250 mm, predictor available | 77.47 | 75.26 | 71.76 |

Exploratory timings on the same host with overlapping jobs; no full-run
speedup claim. At 16.25 mm scalar vs full batch: holder compression
174.999998705669 vs 174.999998705670 N, punch magnitude
162.414241216273 vs 162.414241216279 N, total tool work
1600.054597345954 vs 1600.054597345956 N mm. Batched stored plus
dissipated energy 1600.581737249665 N mm. Matched 100 cell keys, three
points/cell on each of five layers: maximum absolute equivalent-plastic-
strain differences by layer below 6.35e-14, 4.20e-14, 1.20e-14,
3.38e-14 and 5.60e-14; maximum plastic-gradient entry difference
4.80e-14. A separate logarithmic J2 loading/reversal regression compares
each section coefficient with the scalar route; collective late failure
tests confirm that no partial trial state survives. Neither result is a
speed claim for other materials. The ongoing full-stroke job still uses
the pre-batch build.

**One coupled sheet/tool solve, 16.125 → 16.250 mm.** Both runs loaded
the same 16 mm checkpoint, then used the same batched material and the
same outer force search up to 16.125 mm; printed reactions, travel and
work there agreed. Only the next increment changed. With the bounded
outer search, three equilibrated sheet probes took 71.76 s. One coupled
Newton solve took 35.36 s including first-use form compilation: five
Newton updates, six section evaluations. Each update factors the free
sheet tangent once and uses two linear right-hand sides to eliminate
one scalar tool unknown. Residual and force equations retain separate
absolute acceptance gates (1e-7, 1e-5 N). This serial SciPy sparse-LU
prototype is opt-in; it is not a measured MPI or full-stroke speedup.

Outer vs joint: holder compression 174.999998706 vs 175.000000000 N;
punch magnitude 162.414241216 vs 162.414241693 N; total tool work
1600.054597346 vs 1600.054597618 N mm; stored plus dissipated
1600.581737250 vs 1600.581737550 N mm. The largest tool moment
difference is below 0.00009 N mm. Matching all 300 point IDs per layer,
maximum absolute equivalent plastic strain differences (0–4) below
8.47e-11, 4.96e-11, 1.27e-11, 4.17e-11 and 7.14e-11; maximum plastic
gradient entry difference below 6.67e-11. Two analytical supported-blank
cases also check final travel and restoration of the tool, sheet and
all layers after rejection. The independent long run was not interrupted.

**Three consecutive increments from one 16.250 mm checkpoint (serial).**
Use the frozen full-stroke deck and the same checkpoint for all paths:
`--full-stroke --refine-shoulder --slip-stiffness 20 --holder-increments 16
--audit-steps --timings --stop-after 16.625`, with separate checkpoint
directories and released-profile paths. The reference uses the outer force
search and `--reference-normal`; the other paths use `--coupled-holder`
with and without `--reference-normal`. The latter uses the exact elastic
plane-stress trial normal for the committed plastic map. It is an initial
guess only: no change to plastic correction, tangent, or acceptance gates.

| Punch (mm) | Joint, old guess (s) | Joint, new guess (s) | New: material (s) | New: linear (s) | Material point calls, old → new |
|---:|---:|---:|---:|---:|---:|
| 16.375 | 106.48 | 34.36 | 30.66 | 0.0064 | 84,066 → 32,531 |
| 16.500 | 35.34 | 17.11 | 15.96 | 0.0031 | 28,953 → 11,779 |
| 16.625 | 42.69 | 18.85 | 17.61 | 0.0035 | 33,645 → 13,674 |

For the first old-guess step, an empty cache gave 3.175 s inside FFCx
compilation out of 4.873 s preparing joint forms. The new-guess run had a
warm cache; only the last two rows compare warm runs. Both joint paths
took 8/5/6 Newton updates and 17/6/7 section evaluations. Timings cover
the increment solve, not verification output or checkpoint writes. Runs
shared the machine with the full-stroke job; these are observations, not
throughput guarantees. Material time is part of section time, not an
additional cost. Linear time includes factorization and both right-hand sides.

The new path gave punch reaction magnitudes 161.360896, 160.099488 and
158.650010 N. Holder compression was within 3e-12 N of 175 N at all
three stations. Cumulative punch work was 1611.124466, 1631.215740 and
1651.137583 N mm; holder work was 8.638224, 8.172118 and 7.782581 N mm.
Against the old joint path, maximum absolute differences across the three
stations, all five layers and all 300 points per layer were 5.04e-12
in equivalent plastic strain and 3.80e-12 in the plastic gradient.
The separate outer force search took 288.21, 64.42 and 79.76 s. Against
that reference the respective maximum differences over tools/layers were:

| Punch (mm) | Force (N) | Moment (N mm) | Work (N mm) | Equivalent plastic strain | Plastic gradient entry |
|---:|---:|---:|---:|---:|---:|
| 16.375 | 7.45e-8 | 3.59e-6 | 1.01e-8 | 3.94e-12 | 2.96e-12 |
| 16.500 | 7.60e-7 | 3.63e-5 | 1.02e-7 | 2.28e-11 | 1.77e-11 |
| 16.625 | 1.15e-6 | 5.46e-5 | 1.56e-7 | 5.02e-11 | 3.77e-11 |

These checks are numerical parity at forming stations, not validation
of springback or the 70 mm stroke.

**Bounded Hill return, same three checkpoints.** Repeating the above joint
protocol (warm forms, single BLAS/OpenMP thread, independent long job
running), the original *batched* return and tangent took only 0.09 and
0.07 s at 16.500 mm. Reusing maps in that batch tangent alone did not
improve the step and was not retained. Instead batch the twelve centered
Jacobian probes of the bounded single-point fallback. Only eleven plastic
maps and three hardening values are distinct. The table provider uses this
in both scalar and batch dispatch; the general callable scalar reference
is unchanged. Keep the bounded optimizer, perturbations and acceptance
tests. A table-knot regression compares against independent scalar differences.

| Stroke (mm) | Same-session original (s) | Reuse (s) | Repeat (s) | Repeat: bounded correction (s) | Repeat: batch + scalar plastic tangent partials (s) |
|---:|---:|---:|---:|---:|---:|
| 16.375 | 23.44 | 13.60 | 13.97 | 6.23 | 0.39 + 0.54 |
| 16.500 | 13.48 | 6.68 | 7.26 | 3.95 | 0.09 + 0.34 |
| 16.625 | 17.05 | 8.00 | 8.62 | 4.72 | 0.10 + 0.41 |

The bounded correction timer includes the optimizer's residuals and
Jacobian; it excludes preliminary secant iterations. Scalar tangent
partials exclude the final 6-by-6 linear solve. No recompile, same Newton
updates, section refreshes and material lane counts as above. Compared
per station with the outer-force-search reference, tool force, moment and
cumulative work differ by at most 1.15e-6 N, 5.46e-5 N mm and 1.56e-7
N mm; compression differs from 175 N by less than 3e-12 N. At all
300 points of each of five layers the maximum absolute differences in
equivalent plastic strain and plastic gradient are 5.01e-11 and 3.77e-11.
The original joint solve gives even closer agreement (both history errors
below 1e-13). A restart without a motion predictor is still over ten seconds.

**Deep-stroke check before promoting the joint run.** Restart from the same
accepted 28 mm state of the outer long run, with the same flags as the
16.250 mm experiment, changing the stop to 28.375 mm. All three paths used
one BLAS/OpenMP thread and warm forms. First step has no previous motion
predictor; the next two reuse accepted motion. Times exclude checkpoint
writes and coexist with the original long run.

| mm | Outer, 27a6265b (s) | Joint, 27a6265b (s) | Joint, 6f81addb (s) | Joint Newton updates |
|---:|---:|---:|---:|---:|
| 28.125 | 43.42 | 14.86 | 7.90 | 8 |
| 28.250 | 15.12 | 6.14 | 2.95 | 4 |
| 28.375 | 12.24 | 6.14 | 2.94 | 4 |

Against the old outer solution, maxima over three tools and all five
layers (300 material points per layer), rounded upwards:

| mm | Force (N) | Moment (N mm) | Cumulative work (N mm) | Equivalent plastic strain | Plastic gradient entry |
|---:|---:|---:|---:|---:|---:|
| 28.125 | 1.20e-8 | 5.75e-7 | 1.64e-9 | 1.20e-13 | 9.18e-14 |
| 28.250 | 1.07e-5 | 5.14e-4 | 1.45e-6 | 1.10e-10 | 8.49e-11 |
| 28.375 | 2.15e-6 | 1.04e-4 | 3.43e-7 | 2.77e-11 | 2.13e-11 |

Both methods met the 1e-5 N holder target gate at each station; the new
one differed from 175 N by less than 6e-13 N. Run
`python tools/compare_draw_bend_stations.py OUTER JOINT 28.125 28.25 28.375`
with the checkpoint roots and matching sibling log files. Repeating the
comparison with the old joint solve isolates the material change: maximum
absolute history difference below 1e-14. This supports using the new route
for a separate 29–70 mm continuation and tool removal; these three
stations alone do not verify full-stroke runtime or the released shape.

**Continuous joint forming from the old 29 mm checkpoint.** Unlike the
28 mm restart screen, the histories here are from two independent
continuations over many increments. Keep the existing comparison gates.
For the older checkpoint naming scheme pass the original solve log via
`tools/compare_draw_bend_stations.py ... --reference-log OLD_LOG`.

| Punch (mm) | Old / joint solve (s) | Max force diff (N) | Max moment diff (N mm) | Max work diff (N mm) | Max equivalent plastic strain diff | Max plastic gradient diff |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 60.40 / 3.58 | 8.97e-6 | 4.49e-4 | 1.10e-6 | 1.28e-10 | 9.54e-11 |
| 31 | 64.88 / 3.66 | 1.87e-7 | 5.34e-6 | 9.07e-7 | 1.53e-11 | 1.15e-11 |
| 32 | 63.82 / 4.10 | 9.03e-7 | 4.29e-5 | 9.97e-7 | 2.04e-11 | 1.56e-11 |
| 33 | 57.30 / 2.89 | 9.03e-6 | 4.36e-4 | 1.30e-6 | 9.00e-11 | 6.95e-11 |

**70 mm reached; zero-tool release passed equilibrium but not the physical
angle comparison.** In the 29–70 mm continuation (328 accepted 0.125 mm
steps), median solve 4.07 s, 95th percentile 6.74 s, maximum 10.05 s at
65.375 mm, 327/328 below 10 s. Sum 1439.78 s excludes checkpoint writes,
output and unloading, and is not the time for 0–70 mm. At 70 mm the
vertical die/punch/holder reactions were +330.57451/−155.57451/−175 N.
Cumulative tool work was 9811.73792 N mm against 9810.77136 N mm stored
plus dissipated. The older long run was not stopped to produce this result.

The original ten-step removal reached 90% removal; the final step hit
the 25-iteration limit with residual 2.49. Restarting only from the
accepted 70 mm state, keep the same frozen tractions, two vertical
anchors, terminal zero load and SNES tolerances. Bisections after rejection
accepted 95%, 97.5%, 98.75%, then 100% removal. Final free residual norm
8.81e-8; net support (Fx,Fz,My) = (−9.59e-14 N, −2.90e-10 N,
−1.85e-9 N mm). No artificial force was retained to stabilize the shape.

[Both released mid-surface edge profiles (mm)](numisheet93-full-stroke-released.csv)
are tabulated in material order (101 points per edge). Run
`python tools/measure_unloaded_flange.py evidence/contact/numisheet93-full-stroke-released.csv --draw-bend-edges`.
The primary window contains seven 5 mm elements and 15 edge DOFs;
the secondary has five elements and 11 DOFs. Both lie on the straight
outboard flange, beyond the sidewall and die shoulder. Both edges and
both windows yield 2.43439°; fitted line RMS below 1e-7 mm. This RMS
measures straightness, not agreement with an experimental contour.
On the y=0 edge, the tip moves from (111.633, 0.146) mm under the tools
to (108.316, 2.874) mm released. The predicted flange remains nearly
horizontal. Relative to the experimental mean, the angle error is −14.666°;
it is 6.566° below the lowest reported experiment. The official Figure 6
is a numerical profile illustration, not a table of measured x,z positions.
No pointwise experimental contour error is claimed. Material, contact
parameters and measurement windows were not changed to fit this result.

**Why is the calculated flange almost horizontal?** In the primary window
(reference x = 130–165 mm, y = 0), the same arc-length-weighted line fit
gives +0.38936° under the tools and +2.43439° after release. The change
during unloading is **+2.04503°**, not +2.43439°.

Run `python tools/audit_draw_bend_section.py <checkpoint>/stroke-70`.
Using only the saved total and plastic deformation gradients, this reconstructs
the layer stresses and integrates the nominal membrane forces and bending
moments. All components agree with the saved resultants at all section
stations (rtol 1e-10, atol 1e-7 in the N/mm unit system). This is a check
of stored-state consistency, not an independent test of the forming model.
Following the **same material interval** (initial x = 80–81 mm) gives:

| Stroke (mm) | Current midpoint x,z (mm) | Rolling-direction bending moment per reference width (N mm/mm) | Five rolling-direction Cauchy stresses, bottom to top (MPa) |
| ---: | --- | ---: | --- |
| 50 | 37.03, −0.10 | +10.81 | −86, −47, +10, +68, +107 |
| 60 | 27.49, −1.88 | +25.32 | −135, −199, +86, +204, +156 |
| 70 | 25.23, −11.20 | −59.17 | +441, +393, +125, −389, −433 |

Thus the section bends and then reverse-bends across the die shoulder.
At full stroke, the signed elastic rotation estimates over successive
material spans 0–25, 25–60, 60–90 and 90–130 mm are −1.37°, +7.05°,
−5.83°, +2.54°. Their unrounded sum is +2.386° up to the **start** of the
measurement window. This uses the rolling-direction moment times reference
interval length divided by plate rigidity E h³/[12(1−ν²)]; it is a first-order
scale estimate, not a second nonlinear solution or an experimental prediction.
Opposing moments account for a small net rotation in this calculation.

Independent check: `tests/test_plastic_shell_assembly.py::test_moment_loaded_strip_unloading`
(serial rerun, five-layer J2 strip, prescribed end moment) gives mean
curvature recovery 0.374557 versus M/(EI) = 0.375000 (0.118% error;
existing limit 2%). This checks elastic unloading from a plastic state,
not anisotropic reverse yielding or the draw-bend contact history.
The experimental angle gate remains open. Next discriminating check: replay
the saved layer deformation path across the shoulder against an independent
reverse-bending material-point reference, before attributing the error to
the hardening law or changing any global solver behavior.

**Independent point replay (2026-12-10).** Run
`python tools/replay_draw_bend_shoulder.py <joint-checkpoint-directory>`.
Freeze the initial 80–81 mm material interval (original triangles 56,57);
initialize once at 30 mm, then replay every accepted 0.125 mm increment to
70 mm. Six in-plane quadrature points times five layers times 320 increments
give 9,600 point updates. Only total layer gradients are prescribed; no
intermediate plastic history is reset to the saved answer. The offline
reference uses right elastic metric eigendecomposition, Hill's stress
differences and a central-difference Newton solve. It does not import
production material or shell routines. Material constants are read from
the saved identity; no measured angle enters the calculation.

| Layer (bottom to top) | Peak absolute Cauchy-component difference (MPa) | Peak absolute equivalent plastic strain difference |
| ---: | ---: | ---: |
| 1 | 1.41e-8 | 6.81e-14 |
| 2 | 1.27e-9 | 4.28e-15 |
| 3 | 6.52e-10 | 1.29e-15 |
| 4 | 1.35e-9 | 5.72e-15 |
| 5 | 1.50e-8 | 7.13e-14 |

Each stress comparison is against the stress recovered from the corresponding
saved plastic gradient. Integrating the replayed nominal stresses gives a
maximum bending moment difference of 3.66e-10 N mm/mm against the stored
resultant (all six components, all stations). Limits: 1e-3 MPa, 1e-8 strain
and 1e-4 N mm/mm respectively. This rules out a significant material update
discrepancy on this prescribed path, **not** uncertainty in the chosen law,
plane-stress kinematics, contact or mesh. Next inspect the recorded contact
arc, slip and discrete curvature before changing either the model or mesh.

**Commercial cross-check and runtime budget (2026-12-10).** Compare first
against the full-stroke Standard node-to-surface deck above, not against
the 22° Explicit result. The published Standard result is 17.1°; the
current 2.43439° is a failed numerical comparison (−14.66561°).
This is a magnitude-only comparison: the right flange moves in the
opposite direction. See the [signed contour and independent unload](numisheet93-signed-release.md).
Matching thickness, hardening table, yield ratios, nominal friction, tool
radii, holder force and stroke is necessary but insufficient:

* Standard uses 175 S4R quadrilaterals along the half strip (1 mm pitch).
  This mesh has 50 axial intervals, two triangles each and nonuniform spacing.
* The deck sets five section points without overriding Simpson integration.
  Our five Gauss–Legendre points are internal: outermost z = ±0.3534 mm,
  versus ±0.3900 mm in the deck. Compare resultants or stresses at the
  same physical depth, never section-point indices. See the
  [Abaqus shell section reference](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEELMRefMap/simaelm-c-usingshellsection.htm).
* Our tool traction acts on midsurface translations, integrated over
  reference area; tangential slip stiffness is 20 MPa/mm. Equal friction
  coefficients and normal pressure parameters do not prove equal pressure
  arcs, tracking, slip or bending moments to the Standard contact pairs.
* To localize the first divergence, retain the full-stroke Standard job
  version, input hash and ODB. Request results at matched punch travel:
  holder and punch reactions; contact pressure, separation and slip; sheet
  draw-in; section moments and layer stresses with depth/axes/units;
  loaded and released edge coordinates. Apply the same frozen window
  measurement on both edges. Request all thickness points explicitly.
  First reproduce the published angle with the commercial deck; only then
  compare implementations at common stations. The published figure is not
  a station-wise numerical oracle. No Abaqus ODB was used for this report.

The 328 measured forming timers total 1439.78 s; the successful release
log has 58.95 s of sheet solves **including its rejected trials**. For a
budget, with early-stroke mean cost t seconds/increment, total solve
minutes = (232t + 1439.78 + 58.95)/60: 44.3, 63.6, 102.3 min for t =
5, 10, 20 s. Not a measured full-run time or statistical bounds;
seating, setup, output and job overhead must be added. Measure from process
start through final output on the same identified build before publishing
an end-to-end performance figure.

**Reusable optimization rule.** If one force-controlled scalar repeatedly
triggers full equilibrium solves, attempt one coupled Newton correction.
The internal `operators._bordered_step` accepts a factored field solve and
independent row and column derivatives; one call handles two right-hand
sides. It has no shell, contact or material dependency. Leave line search,
acceptance, rejection and rollback in the owning procedure. Compare against
the original at the same load stations (including failures) and measure
wall time there before enabling a new consumer. Material batching remains
provider-specific; neither the paired speedups nor serial support transfer
automatically to other solvers.

**Saved die contact history (2026-12-10)** — [358 stations, units in headers](numisheet93-die-contact-stations.csv).
The [official example](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEEXARefMap/simaexa-c-springback.htm)
supplies input and an illustrated terminal shape, not material-labelled
coordinate pairs or tool histories. No publicly retrievable ODB for the
specified Standard full-stroke deck was found. A [separate LLNL report,
Table 2](https://digital.library.unt.edu/ark:/67531/metadc1413779/m2/1/high_res_d/15007612.pdf)
lists 17.20° isotropic and 17.57° kinematic for the mild-steel 2.45 kN
case. These are corroborating terminal angles for other material models,
not the Standard ODB or a measurement on our frozen window.

Run `PYTHONPATH=src python tools/audit_draw_bend_contact.py EARLY_ROOT ... JOINT_ROOT`
in the numerical environment. Source precedence for overlapping strokes was early
outer, local 4 mm, batch, slope, joint. Values are stitched by accepted punch
travel; do not difference friction histories across a change of run. P2
coordinates are evaluated at the original six die quadrature points per
triangle. Reconstructed loaded-flat point IDs reproduce the checkpoint list
at each station, and saved shear stays within the reconstructed Coulomb cap.
Arc angles are extrema of positive-pressure samples (from flat toward wall);
they are not exact patch endpoints. Draw-in is the inward x displacement
of the original 175 mm edge tip. Where consecutive checkpoints from one
run exist, the die slip increment is tangential relative motion less change
in stored shear divided by slip stiffness; the CSV reports its largest
absolute value on the currently active fillet. Blank entries are unobserved,
not zero. Moment denotes the 80–81 mm material band throughout.

At the saved 10/11/15/17 mm stations the maximum active axial material
pitch is 2/5/5/5 mm and 6/7/2/2 intervals support the loaded arc. At
17 mm both intervals span 5 mm, versus the 5 mm tool radius. Reintegrating
the unchanged P2 geometry at degrees 4, 16 and 28 isolates quadrature
from geometry. The largest absolute relative changes vs degree 28 in the
**whole die vertical normal force only** were 1.127% (degree 4, 13 mm)
and 0.00770% (degree 16, 67.625 mm). Not a bound on local stress, slip
or springback error. First investigate 10–17 mm resolution/contact history;
do not infer Abaqus first diverges there. On this trajectory the later
reverse-bending moment crosses zero between 61.250 and 61.375 mm.

**Local die shoulder experiment (no parent rerun).** Retain the full 5 mm
width and the reference-material interval x=20–55 mm. Prescribe all P2
translations and CR rotation on the two cut edges, retaining the original
plane-strain restrictions. Prescribe all three tool motions from the parent;
do *not* reapply the whole strip's 175 N to the cut patch. Leave interior
DOFs free. A displacement predictor, when used, is an initial Newton
iterate only. Same five-layer Hill law, thickness, rounded tools, pressure
law, tangential stiffness, friction coefficient and integration degrees.
On the fine mesh subdivide each original axial interval to at most 1 mm,
retaining original station boundaries. This does not reproduce Abaqus S4R.

Examples of recorded cut-edge midpoint motions (ux,uz in mm, rotation
about y in rad); the [complete nonzero-component boundary trace](numisheet93-local-cut-motion.csv)
includes all three P2 nodes across each cut, not only the midpoint:

| Punch mm | x=20 | x=55 |
| ---: | --- | --- |
| 10 | −0.061739, −9.331254, −0.229461 | −3.866391, −0.160053, +0.001263 |
| 17 | −0.039249, −16.205872, −0.201727 | −10.665048, −0.120007, +0.008329 |

Only integer stations were saved throughout the 10–17 interval on the
batch path. Interpolate recorded cut displacements, rotations and tool
travel in stroke and take the original 0.125 mm increments. For an
independent control, use the continuous 16.250–16.625 mm restart segment
with a record at *every* increment: local original mesh vs parent gives
identical active area at all three stations; at 16.375 mm the integral
of absolute irreversible die slip over the active arc is 4.177906700 vs
4.177906699 mm³ and the three band moments are −42.0311, +49.6989 and
+42.2070 N mm/mm in both. The final station likewise gives −43.9572,
+48.6286 and +43.3094. This checks extraction, state transfer and boundary
driving independently of long-window interpolation.

Same-mesh history transfer matches physical quadrature coordinates.
For the refinement experiment only, seed each new quadrature point with
the closest stored history in its containing parent triangle; keep all
five plastic states and all three friction memories. This transfer is not
an equilibrated general remeshing algorithm. A direct fine restart at
16.250 mm without a predictor rejected the trial for nonpositive
transverse stiffness; do not use this as a physical comparison. The
report pairs accepted equilibrium states, compares moment averages over
identical material bands and integrates absolute slip rather than comparing
the maximum over different point sets.

Reproduce with the original accepted-checkpoint directories in the
numerical environment (the full strip mesh is reconstructed for point
lookup only). Root arguments below identify saved data, not new full jobs:

```sh
python tools/local_draw_bend_mesh.py INTEGER_STATIONS --predict > coarse.jsonl
python tools/local_draw_bend_mesh.py INTEGER_STATIONS --fine --predict > fine.jsonl
python tools/compare_local_draw_bend.py INTEGER_STATIONS coarse.jsonl fine.jsonl
python tools/local_draw_bend_mesh.py EXACT_STEPS --start 16.25 --stop 16.625 --predict
python tools/local_draw_bend_mesh.py INTEGER_STATIONS --extra SHALLOW_START --start 1 --fine --predict > shallow.jsonl
```

The [paired station results](numisheet93-local-mesh-pair.csv) cover all
seven intervals from 10 to 17 mm. At each endpoint the original-mesh
replay recovers the archived active reference area to roundoff; its largest
moment difference from the parent across the three material bands is
0.657 N·mm/mm. At 17 mm refinement changes:

| Die shoulder quantity | Original mesh | Refined mesh |
| --- | ---: | ---: |
| First–last active quadrature angle (degrees) | 7.99–70.81 | 1.15–76.61 |
| Active reference area (mm²) | 31.92 | 34.73 |
| Accumulated absolute irreversible slip × reference area, **10–17 mm** (mm³) | 229.62 | 234.79 |
| Section moment, reference x=30–35 / 35–40 / 40–45 mm (N·mm/mm) | −47.09 / +45.29 / +44.76 | −49.65 / +23.48 / +42.89 |

The sampled angle range is not an exact contact edge, and the slip integral
is not a sliding distance. The 35–40 mm moment changes by 48.2%, whereas
integrated slip changes by 2.25%. The effect is local, not a uniform
reduction in bending. At stroke 12 mm in the 40–45 mm band the original
and refined moments are +4.55 and +17.82; an independent refined run
initialized earlier (stroke 1 mm) gives +18.10 at the same station.
Prioritize a further local mesh refinement before changing the contact law.
This comparison alone does not establish convergence or predict the
unloaded flange angle.

**Early-start control and contact-law audit.** The 1 mm axial mesh
initialized at stroke 1 mm reached 17 mm without resetting its plastic or
friction history. At strokes 15, 16 and 17, its x=35–40 mm section moments
were 41.733, 33.674 and 22.959 N·mm/mm, versus 41.915, 34.097 and
23.476 from the 10 mm start. At 17 both give 34.725 mm² active reference
area, and their last-interval slip integrals are 33.710 vs 33.560 mm³.
This bounds observed start sensitivity on the 1 mm mesh, not uncertainty
in the whole-sheet imposed cut motions.

The released angle fails both the commercial comparison and the experimental
range. There is a specific friction difference independent of the target
angle. The public Standard deck specifies only the friction coefficient;
the [Standard friction formulation](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEITNRefMap/simaitn-c-friction.htm)
defaults to an allowable elastic slip of 0.005 times a characteristic
contact dimension. The frozen local model instead uses a constant shear
stiffness of 20 MPa/mm. At the original 17 mm peak arc pressure of
14.593 MPa its elastic slip at the Coulomb limit is 0.1051 mm
(0.144 × 14.593 / 20); this is a constitutive threshold, **not** a measured
irreversible slip. Actual Standard characteristic length requires its
printed contact-pair data; axial pitch is not a substitute. After the
mesh check, isolate stick, forward sliding, reversal and separation on a
known normal-pressure path before changing the benchmark contact law.
Keep surface offsets/virtual work distinct from friction regularization.

On the original mesh at 16.25→16.625 mm, reconstruct the die shear from
the prior accepted traction and actual point motion with
`tools/check_draw_bend_sliding.py EXACT_STEPS`. The maximum discrepancy
across 1,800 point-increments is 4.42e−14 MPa; four samples shed a
previously nonzero shear traction on separation. All 54 active rounded-arc
samples are sliding (not an area fraction). This argues against an
accidentally stuck die arc **at those stations**. It does not validate
the pressure distribution, the hardening model or the commercial trajectory.
The original 35–40 mm material band's integrated current normal thickness,
recovered from the five accepted layer gradients, ranges from 0.7743 to
0.7833 mm across 15–17 mm (nominal 0.7800 mm; rounded). No large local
thickness collapse is evident; this test does not establish where the
traction should act. The targeted draw-bend inputs, contact friction,
implicit friction tangent and moment-loaded strip unloading suite passed
49 tests independently of the local replay.

Before observing the 0.5 mm results at strokes 15–17, define a local
screen, not an industry tolerance: call the target band's moment
insensitive at this resolution only if the 1→0.5 mm difference at
**each** station is at most 5% of the absolute 1 mm value and is smaller
than the original→1 mm difference. Report absolute differences as well;
zero denominators do not pass a relative gate. Independently tabulate
both arc endpoints, active area and slip integral. This screen is not
an error bound on the released shape.

**Result:** the predeclared local moment screen passed all three stations.
For 1→0.5 mm the 35–40 mm moment differences are −0.1125, −0.0796
and +0.0247 N·mm/mm (absolute relative changes 0.27%, 0.23%, 0.11%).
The corresponding area changes are −0.03%, −1.27%, −2.42%; the two
irreversible slip integrals over stroke 15→17 are 66.2011 and 66.1275 mm³.
The maximum shift in either sampled arc endpoint over these stations is
less than 0.48°. For all measurements and both start controls see
[four-run station table](numisheet93-shoulder-refinement.csv).
Reproduce with the same 10 mm initial state and `--fine --spacing 0.5 --predict`,
then `python tools/summarize_draw_bend_refinement.py LOCAL_RESULTS`.
Do not prioritize further axial refinement of this driven patch. Check
the pressure/slip and section bending under a known wrap/slide load with
independent forces first; separate midsurface/face traction moments from
frictional stiffness. These local prescribed motions cannot correct the
parent trajectory or predict a new terminal angle.

**Capstan and shell force-arm isolation, 2026-12-10.**
Run `python tools/verify_capstan.py`. For a flexible belt at steady sliding
the [belt equilibrium derivation](https://engineeringstatics.org/pdf/statics.pdf#page=351)
gives T=T_in exp(±μθ), p=T/(bR), |τ|=μp. With R=b=5 mm, θ=π/2,
T_in=100 N and μ=0.144, solve vector force balance on 32 sectors for each
unknown contact indentation and downstream tension using the library's rigid
cylinder projection, linear normal penalty and Coulomb return, then compare
to the analytical field. This is a membrane equilibrium fixture with known
wrap, not a free-contact-boundary shell solve or the case's exponential law.

| Sliding direction | Outlet (N) | Signed resistance integral (N) | μ from outlet/inlet | Max pressure error |
| --- | ---: | ---: | ---: | ---: |
| Forward | 125.38779 | 25.38014 | 0.1440295 | 0.00935% |
| Reverse | 79.75258 | −20.24132 | 0.1440295 | 0.01398% |

Pressure, signed shear, integrated resistance and inferred μ meet 0.1%
relative tolerance in both directions. The inversion is closure on computed
reactions, not an independent identification on experimental data. At fixed
p=5 MPa and k_t=20 MPa/mm the reversible slip limit is 0.036 mm.
The separate forward-stick/slide, reverse, separation and recontact path
returned signed shear −0.40, −0.72, −0.32, +0.72, 0, 0 MPa, with the
expected elastic slips. This checks the implemented constant-stiffness law,
not equivalence to Standard's pressure-dependent default.

In `tests/test_capstan_shell_work.py`, integrate a prescribed capstan
traction against the variation of the actual shell-face position under a
unit director rotation. Midplane tangential torque is zero; ±0.39 mm offsets
give equal and opposite moments, ±0.39×100×expm1(0.144π/2) N·mm; radial
pressure contributes zero in this aligned test. Both force arms and the
midplane meet 1e−9 N·mm absolute tolerance.

In the frozen forming case all tractions act on translational test functions.
Reconstruct the lower-face lever from saved CR rotations and keep the saved
tractions and reference quadrant weights fixed:
`python tools/audit_draw_bend_face_arm.py CHECKPOINT ...`. Difference in
die-arc torque about y, lower face minus midplane (N·mm for the 5 mm strip):

| Stroke (mm) | Pressure contribution | Friction contribution |
| ---: | ---: | ---: |
| 15 | +0.530 | −11.728 |
| 16 | +0.256 | −13.887 |
| 17 | +0.737 | −14.429 |
| 70 | +0.792 | −11.156 |

These are integrated external torque differences, not internal section
moments per unit width. The core can transfer face work; the case does not
use it. This distinguishes a modeling choice from an observed failure of
the common primitives. It does **not** establish that this choice explains
the terminal angle or that Standard's softened node-to-surface deck uses
the physical-face model. Do not switch just the load arm in production:
compare two consistent local routes (gap, surface motion, work, offset and
pressure onset together); no double counting of half thickness as clearance.

The plastic tangent also reuses the nominal stress already computed for
each residual perturbation, with unchanged perturbations, equations and
state. Its benefit is not included in the elastic timings above.

**Serial restart before release.** On the coarse strip, four holder
increments and punch stations 0.65, 0.875, 1 and 1.125 mm, save at 1 mm
with `--checkpoint-dir DIR`. Repeat with `--restart DIR/stroke-1`
and the same schedule. Continuous and restarted runs gave identical
1.125 mm tool wrenches and cumulative work in the logs. After removal,
both width-edge profile CSVs were byte-identical (SHA-256
`9e8820f7e5975190cd755ee387c09a61c6fc57401e37ff9a80e809ae7fa8a7fb`).
This tests restarting the frictional strip, not its 70 mm prediction.

**Reversing edge-tool work, private plastic shell.**
`test_plastic_strip_between_reversing_edge_tools` translates both tools
through 74 increments. Their signed force times tool travel is integrated
by the trapezoidal rule. Independently sum elastic strain energy, hardening,
plastic dissipation, shell stabilization and contact penalty energy. On the
serial run, the largest discrepancy at any station divided by the total
absolute incremental tool work was 0.1065% (gate: 1%). The unloaded end
displacement after reverse bending was −0.0216123 for a unit-length strip,
with both contact forces zero. This is a measured numerical residual shape,
not an experimental target. The support force and moment balance are
checked separately from this work measure.
Both this test and the original moment-loaded unloading/restart test
also passed together on four ranks (85.21 s); they share only the
through-thickness energy accounting helper.

**Distributed two-face tools.** The `[face]` variant uses the same
74-station travel history, but integrates the unilateral penalty over the
outer half of the strip's reference area. Neither active area nor tip motion
is prescribed. The lower and upper tools attained 7 and 15 distinct
positive quadrature areas respectively; both released completely. The
residual tip displacement was −0.04317843 (unit strip length); maximum
work discrepancy was 0.06623% of total absolute incremental tool work.
Serial, two- and four-rank solves passed. Between two and four ranks, the
largest absolute difference in the tip/force/moment histories was below
3e−15, and that in contact area was below 6e−17. This checks equilibrium
and partition independence on a fixed mesh, not contact-area convergence
or agreement with a measured residual profile.

Holding the 74 load increments, material, three section layers and penalty
fixed, spatial refinement gave (serial except where noted):

| Subdivisions | Released tip | Lower / upper peak force | Maximum lower / upper active area | Work discrepancy |
| ---: | ---: | ---: | ---: | ---: |
| 4 | −0.0463733 | 0.0228129 / 0.0339609 | 0.289780 / 0.500000 | 0.0788% |
| 8 | −0.0455965 | 0.0221689 / 0.0330492 | 0.305201 / 0.500000 | 0.0691% |
| 16 (4 MPI ranks) | −0.0459310 | 0.0220277 / 0.0329476 | 0.302555 / 0.500000 | 0.0731% |

The change from 4 to 8, relative to the finer result, was 1.70% in
residual tip and up to 2.91% in peak force. The lower maximum active area
changed by 5.05%; it is an integral of a discontinuous contact indicator.
These are sensitivity measurements, not continuum error bounds.
From 8 to 16 the residual tip change fell to 0.73%, the largest peak
force change to 0.65%, and the lower active-area change to 0.88%.
The tip change reverses sign between refinements, so no convergence
order or extrapolated tip position is assigned.
