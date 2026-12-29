# Cast3M engineering workflow · 0.6.3 refactor plan

**Decision:** a reader should be able to locate the loaded region, change the
load, and name the output position and independent comparison without knowing
a backend's memory layout. The measure is not lines deleted. A case is a
model, not a call to a benchmark solver. Keep each download self-contained.

[Per-entry decisions](decisions.md) · [Architecture rules](../../../../docs/reference/benchmark_architecture.md)

## 0. Freeze the input

Use the 128 script digests in [the previous audit](../2026-12-29/api-map.json):
78 original, 40 later and 10 platform scripts, substituting the reviewed source
where a ZIP is available. There are 119 gallery cards, not 119 downloads.
The release inventory of 164 input decks is a separate coverage target.

The 75 editable cases have 8,366 lines. Screening the frozen sources finds
29 mentioning low-level layout (coordinates, raw fields, collapse, DOF or
index maps, subspaces or backend spaces), 13 tabulating DOF coordinates, 48
writing numeric tables with NumPy, 22 calling from_arrays and 8 importing
Basix, DOLFINx or PETSc directly. Overlap is expected. A selector or an
explicit topology can be correct. These counts identify review work, not
defects. The joint wheel at 75f680c2 is the before-state. Do not change a
source, compare its new answer to itself and call it a regression test.

## 1. Geometry, controls and solution

- Mesh owns ordered line connectivity and **explicit** per-span grading.
  Reuse mapped_grid and from_arrays; preserve ordering, tags, midsides and
  duplicated crack faces. No automatic welding of coincident nodes. Test
  a bent member and a meridian; preserve a branch junction as connectivity.
- A varying prescribed component is neither a rigid coupling nor a time
  callback. Keep the spatial expression, component, region and load scale
  visible. Reuse Dirichlet constraints and the accepted load path. Prove
  free transverse motion, load reversal, rejected steps, and invalid data;
  otherwise keep the explicit constraints. Do not silently change the
  constrained space, especially at corners.
- Keep material properties, tangent trial data, history knots, solver
  options and unloading explicit. Reuse material-point histories and
  existing temporal sampling. Never evaluate a real history at a convenient
  nearby index or substitute interpolation without a physical reason.

## 2. Observables before reporting

- Separate the *address* of an observation (node, element, side, integration
  point, section, physical probe, time, eigenmode) from the measured field.
  Reuse sample_points, section_resultant, sample_quadrature, material_point
  and at_station. Only add missing layouts: pair coordinates with values for
  nodal fields and unreduced modes. Check Q8 and mixed subspace maps. Do
  not expose ghosts as additional physical nodes or report a partition's
  local extremum as a global one.
- Preserve tensor measure and frame. Sample raw stresses without projection;
  name the original and transformed quantities separately. Do not mistake
  the second-Piola reporting convention for a finite-strain equilibrium law.
  Test an off-diagonal load, rigid rotation and degenerate input. Preserve
  distinct extrapolation, averaging and direct sampling contracts.
- Use existing joint traces and J-integral paths. Retain individual contour
  terms and the physical units of K. A scalar equivalent cannot stand in
  for signed mixed modes. Leave case-specific non-cancelling guards and
  independent equations in the project.

## 3. Deliver evidence once

Read a named stored quantity when it really is the checked observable. Route
it through VerificationClaim.compare and the existing cumulative report.
Retain direct claims for independently measured arrays, nonstandard
denominators, or correlations across observables. Do not add success flags.
Check table shape and labels before writing; keep filenames, precision and
required-artifact policy. Text tables remain explicit. Do not grow Step,
add benchmark dispatch, synthesize a second project format, or require a
gallery helper module.

## 4. Pilot, migrate, replay

Start with a complete 3D offset contact project, a plane-stress edge-average
control, prescribed bending, and a modal subspace. Then migrate by family:
contacts and joints, structural dynamics, heat and elasticity, materials,
fracture. Each capability needs a second configuration and a negative
control before it is recommended. Reject unsupported mappings explicitly.
Keep one reader responsible for model choices and a separate numerical
comparison. If parity breaks, isolate that operation, keep the old case
and record the unresolved difference rather than weakening the gate.

Rebuild one wheel. Run every reviewed ZIP outside the checkout, with
check and run --require-verified. Compare all claims (including strictness,
names, observations, reference values, limits, units), required attachments,
tables and field histories against the before-state; inspect drift rather
than accepting a green CLI alone. Preserve dyna8 and other failing controls.
Check mesh ownership in MPI, installation-only discoverability and inspection
by run ID. Publish separate receipts for numerical parity and for original
physical agreement; keep remaining cross-platform release gates open.

## Workflow references

[Abaqus displacement fields](https://docs.software.vt.edu/abaqusv2026/English/SIMACAECAERefMap/simacae-t-lbibceditorsdisplacement.htm)
distinguish spatial assignment from histories.
[Abaqus output positions](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEOUTRefMap/simaout-c-dboutput-elementoutput.htm)
separate integration-point and recovered values.
[Ansys probe scoping](https://ansyshelp.ansys.com/public/Views/Secured/corp/v261/en/wb_sim/ds_probe_Scoping.html)
links measurements to physical regions and conditions.
[Cast3M postprocessing](https://www-cast3m.cea.fr/html/ManuelCastemEnsta/node75.html)
distinguishes fields, components and resultants. These are design references,
not evidence of matching formulations or answers.
