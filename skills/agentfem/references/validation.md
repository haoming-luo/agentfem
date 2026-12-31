# Validation Reference

Minimum validation after code changes:

1. Compile/import touched modules.
2. Check mesh summaries and required tags when a workflow depends on labels.
3. Run `model.validate()` and report issue codes and paths when public modeling
   assets changed.
4. Check AF-IR JSON safety and determinism when serialization changed.
5. Run a small serial case when the change affects execution.
6. Run a small MPI case when the change affects parallel behavior.
   Use `agentfem mpi-run -n 2 -- ...` (or `agentfem run --mpi 2` for a
   project) so the launcher family is verified against the active `mpi4py`;
   do not assume the first bare `mpiexec` on `PATH` is compatible.
7. Report untested assumptions and unsupported backend capabilities.
8. Keep computed/converged/verified/validated claims distinct. Use named
   quality presets for routine checks; use `verification.VerificationClaim`
   and record the reference validity domain for scientific promotion.
9. For mesh/time accuracy, require an ordered coarse-to-fine
   `verification.ConvergenceStudy`; one converged solve is not convergence.

For modeling changes, also check units, boundary-condition type, and output
availability.

For an editability review, predict a response and an invariant before changing
one input. Reopen the baseline and changed run by ID. A negative control must
fail the intended check, not just return a nonzero exit. Never rescale an
independent target to match the edited model. For example, moving a load can
preserve its total while changing its moment or nodal distribution.
`verify` checks file integrity. Read the recorded scientific verdict separately,
including the names of failed checks. Use `compare --settings` only with
model-settings snapshots. Without them, review the input diff and compare
named physical quantities or histories from the exact two runs.

For local creep/fatigue histories, retain original cell identity, quadrature
rule/index, tensor measures, units and physical time for the same location.
Use the supported Step's `material_points` option rather than stitching spatial
maxima or creating a project sampling loop. Verify accepted-only sampling and
full history restart; missing past samples cannot be reconstructed. The first
consumer is serial Cartesian 3D creep, not universal user-material/MPI support.
For axisymmetric changes, verify radial regularity when the mesh reaches the
axis, full `(r,theta,z)` tensor output, the `2*pi*r` measure in stiffness,
loads, energy and results, analytical Lamé response, and at least one stateful
thick-cylinder path. Do not interpret an integrated radial meridian component
as a Cartesian vector resultant around the complete circumference.

For constitutive changes, record one of these maturity levels:

- `material_point_verified`: formula, state, and local load-path evidence;
- `fem_integrated`: quadrature/global state and nonlinear/time solve evidence;
- `postprocessor`: consumes results but does not alter the FEM equilibrium.

Every advancement requires a benchmark-registry entry and automated test.
Run `benchmarks.audit_capability_evidence()` before changing a catalog
maturity label. The audit must satisfy the evidence required by the declared
maturity; a passing audit does not promote an experimental capability or erase
its stated limitations.
For external meshes, verify both volume and boundary named-set preservation.
For external scientific benchmarks, pin the upstream commit, retain the exact
public input view, classify execution/accuracy/time failures separately, and
stratify incompatible or inconsistent dataset subsets rather than adding
case-specific exceptions. Never use withheld reference fields to select a
mesh, formulation, or answer.
For Abaqus equation-driven workflows, additionally verify source node-label
mapping, unique/cycle-free slave equations, exact post-solve equation
mismatch, positive sampled `det(F)`, and scale-one deformed output. A serial
equation backend must reject MPI execution explicitly.
For periodic-cell output, distinguish one analysis step from its load
increments, verify every requested XDMF field at every saved factor, normalize
effective stresses by the complete cell volume, and compare direct
first-Piola integration with the transformed Cauchy-stress integral. Verify
that the homogenized history contains every accepted increment even when XDMF
is sparse. Check the stress-state validity channel before consuming
triaxiality or normalized Lode values, and audit microscopic versus
macroscopic first-Piola work through the Hill--Mandel residual.
Keep accepted increment size, Newton iterations, final residual, periodic
equation mismatch and accepted attempt aligned with the same macro frame; do
not reconstruct this evidence from output-frame indices.
For finite-strain output, resolve the conventional `E` request to `LE` and
require `GREEN` explicitly. Verify the unified XDMF/HDF5 series: frame count,
time values, shared topology, retained reference coordinates,
`x + scale*u`, point/cell field presence, and physical scale metadata.
Treat UMAT/UHYPER support as an interface specification until quadrature state,
trial/commit/rollback, tensor conventions, compiler ABI, and consistent-tangent
comparisons are executable. Require a stable `MaterialStateSchema`, including
the correct scalar or tensor initial values, and an explicit
`MaterialTangentConvention`; reject schema/convention drift through
`validated_material_update(...)`. A callable shared library or an undeclared
6-by-6 array alone is not FEM compatibility.
When a material schema is lowered to `MaterialQuadratureState`, verify scalar
and tensor initial values, public output aliases, atomic commit/rollback,
schema-drift rejection, and two-rank-write/changed-partition-read equivalence.
For a declared first-Piola/deformation-gradient tangent, compare the discrete
update against fixed-old-state numerical differentiation over all nine
deformation-gradient components. Include elastic, plastic and near-yield path
locations; a single check at the identity is insufficient.
For campaigns, verify `SimulationResult -> declared QoIs -> ScientificDataset`
without serializing live fields. Use `quality="engineering"` for ordinary
simulation-to-learning admission and `quality="release"` only when every
sample carries release-grade scientific evidence.
Review the campaign scientific-input manifest: files must be content-hashed,
public objects must expose an IR/summary contract, and opaque paths must remain
an explicit coverage gap. For convergence, require explicit fixed coordinates
for all non-refined parameters and retain failed or missing cases as
inconclusive evidence.
For response experiments, verify every baseline/perturbation case, parameter
bound, output shape, step convention, and missing-case decision. Check
finite-difference step sensitivity before interpreting a derivative. Preserve
event brackets and censoring; interpolation does not replace local time-step
refinement for discontinuous events.
# Review without starting a solve

Use only the relevant check. Confirm new options in the installed command's
`--help`; a development guide may describe a newer build.

- Saved model: `agentfem check --review review.json --json` checks the
  supplied snapshot, not whether it matches today's case. For
  `AFM-REVIEW-EMPTY-LOAD`, check the named region, units and bounds. Refresh
  the snapshot after fixing the selector; do not just remove the load.
- Completed run: `agentfem inspect RUN --evidence --json` reports recorded
  checks. `agentfem verify RUN --evidence --json` checks integrity. A missing
  force or moment is unknown. State the external reference separately.
- Local comparison: match units, direction, layer, region and material point.
  Viewer indices identify a saved mesh, not the same particle after remeshing.
  Compare the original samples first. Name any interpolation and avoid
  interpolating a damage threshold, contact switch or missing restart interval.

# Mass scaling and damage onset

Start with `agentfem show RUN --summary --json`. Read `numerical_inertia` and
`saved_cell_scalars` before opening large files. Missing evidence is unknown,
not zero. Use `agentfem capabilities --task "damage onset" --json` for the
threshold recipe. Give the last unaffected and first affected frame times;
if the restart begins above threshold, look in the previous segment.

Hold the mesh, material, tools and output stations fixed. Change one of step
size, numerical mass or loading duration per control. Start each changed mass
from the same physical initial state. At matching tool travel **and loading
direction**, compare tool forces, penetration, work, kinetic energy, onset and
affected reference volume per mode. Check local fields for shifted damage.
Low terminal kinetic energy or a closed energy balance alone cannot establish
response agreement. Report mixed changes as a screen, not an isolated effect.

# Long-run performance and evidence

Compare identical physical stations, state identities, inertia, contact law,
output cadence and stopping criteria. Separate preparation, accepted advance,
checkpoint and export time. Measure early, nonlinear and late segments and
repeat a segment before projecting whole-run time. A projection is not a
completed run. Compare hidden state, damage and work as well as displacement.
Use `results.AcceptedHistoryJournal` for append-only accepted reports where
appropriate; retain its final digest tip and ordinary solver checkpoints.
Never promote case-specific mass scaling or thread counts into global defaults.
