# 0.5.4 core review — second track

The [roadmap](../product_roadmap.md) sets release scope. This review supplements
the [benchmark inventory](benchmark_architecture.md). It does not change 0.5.3.
Starting point: f174cd21 plus e6f4b41e (implicit Hill shell). Compare the
separate workflow track again at integration, not just at its first commit.

## How to review a change

Read a case as a mechanics problem. Can a reviewer locate geometry, mesh and
element, material and axes, interface sides, controls, loading and unloading,
units, requested results and measurement positions? Change one of them without
editing a solver. Keep the published reference, frozen inputs, extraction
locations and tolerances independent of the computed answer.

| Owner | Decides | Must not decide |
| --- | --- | --- |
| Model | Named problem data, regions, fields and interactions. `model.step` delegates via the existing option contract. | Element kernels, PETSc setup, file formats or benchmark selection. |
| Step / procedure | Load and physical time, trial boundary, acceptance, rollback, stopping and restart. | Constitutive equations, duplicated residual assembly or how to serialize fields. |
| Operator | Kinematics, discrete residual and tangent, contact contributions on the specified side. | When to commit history, choose a case, or publish. |
| Solver / backend | Linear algebra, nonlinear search, convergence diagnostics and failure signals. | Silently alter a physical load, accept a failed trial or edit the model. |
| Material / state / results | Local law and derivative; separate trial and committed memory; publish accepted fields and units. | Infer missing physical assumptions or turn execution into independent verification. |

Prefer a small function next to an existing owner over a new base class.
For a proposed extraction, name two consumers and one independent check.
Retain useful lower-level entry points. Route old methods to the same owner
without changing arguments, results or error semantics. A new spelling is
not a migration plan. Test a rejected step as well as a successful one.

## Disposition, not an automatic rewrite list

The initial static screen counted 526 Python files under `src/agentfem`,
1,018 top-level classes and 7,148 direct synchronous functions/methods.
17 cross-file groups had equal argument/body syntax after skipping docstrings
(7+ source lines). This is triage, not evidence of equivalent semantics.
Priority by size and mixed roles: FiniteStrainJ2StandardProblem (53 methods),
ImplicitCreepStep (41), Model (83 including internals), J2PlasticityStep (29)
and FiniteStrainMaterialStep (36). Follow ownership, not line-count targets.

| Decision | Concrete site | Boundary, next check or rollback |
| --- | --- | --- |
| Keep | `elasticity_3d.nafems_le10_3d_benchmark`, `nafems_le10_mesh` | LE10 already uses Model and Step. Preserve point D, stress recovery convention and independent comparison. Do not compare projected stress to a different cell average. |
| Keep | `lefm.center_crack_lefm_mesh`, `cyclic_plasticity._abaqus_316_unsymmetric_stress_path`, `ratcheting_structure.simulia_316_shouldered_specimen_mesh` | Specimen, reversal sequence, digitized data and loads are the problem. Reuse mesh and path primitives underneath; preserve input hashes and turning points. |
| Merge now | DCB, ENF and MMB propagation observers | `fracture.damage_lengths` measures uniform facets, including precrack. `damage_weighted_mode_ii` excludes precrack, not an energy ratio. Thresholds and reporting mode remain visible. Compare independent lengths, mixed fractions, work and failures. |
| Merge now | Five material Step reaction fields | `_problem_fields.compiled_reaction_field` assembles once, accumulates ghost contributions, scatters and releases the vector even on error. Keep the accepted-state checks at the caller. Test the signed end forces of a bar, interior zeros and MPI ghosts. Do not substitute the reduced residual for full reactions under MPC/contact. |
| Merge now | `mechanics.modal._positive_integer` | Use the identical dynamics validator. Keep `solvers._positive_integer` separate: it returns a boolean instead of raising. |
| Migrate next | `dynamic_fracture._quadratic_peak_time`, `_equilibrated_plane_stress_interface_preload` | Extract peak interpolation only with a second time series and tests for endpoints and flat peaks. Keep preload physics in the problem; compare stress-free transverse response before sharing local equilibrium. |
| Migrate with workflow owner | `contact_sliding._single_contact_residual`, `_global_facet_crossing_count` | Replace private wrapper traversal with accepted evidence; compare stable point IDs across ranks. Retain the protocol plane, known crossings and friction-work checks separately. |
| Deprecate in new examples only | Compatibility factories such as `model.j2_plasticity_step` and `model.creep_step` | Use `model.step` in new cases. Keep all 17 compatibility methods callable, including registration for extension authors. No automatic replacement of material, time or solver options. |
| Investigate | `thermal_cylinder.assess_thermal_cylinder`, `thermoelastic_coupling._ThermoelasticPrototype` | Preserve analytical radial and hoop stresses and the zero-temperature-difference check. Compare prototype vs production time stepping and restart before moving any digest code. Never use the production answer as its own oracle. |
| Investigate | Mixed-contact snapshots, material source summaries, `_legacy_strip_model` | Identical syntax may mask different state ownership or evidence identity. Test failure/retry, old imports and restart before changing; leave shared workflow files to their owner. |

## Repeatable interface check

Run `python tools/audit_public_surface.py old.json` with the release installed,
then `python tools/audit_public_surface.py new.json --against old.json` with
the candidate installed. Use fresh paths, outside the source import path.
This developer check imports public modules and uses the existing callable
discovery contract. No case is run. It flags removals and changed records
for review, lists additions and opaque constructors. It cannot prove semantics,
inspect every nested class method, or distinguish arbitrary runtime object
defaults of the same type. Check extension users separately.

Run the architecture, API discovery, reaction, cohesive and benchmark tests
before integration. Repeat the bar on 2 and 4 ranks. A shared-file conflict
or a changed accepted history sends the corresponding extraction back for
review; revert the extraction, not the reference. Rebuild and exercise the
installed combined branch before release, including a fresh project, rejected
increment, restart, result verification and viewer. Do not transfer approval
from another commit.

### Local evidence, 2026-12-12 (before workflow integration)

On macOS arm64, CPython 3.11, compare the installed 0.5.3 release with a
separate install of this branch. Across 57 public modules: 1,718 existing
inspectable records unchanged, eight opaque exception constructors still
present, two new fracture functions. No removed modules or call names.
This is a compatibility screen, not release certification.

- Source selection: 427 passed; the one skipped serial feedback rejection
  passed at four ranks. Signed bar and vector cleanup passed at 1/2/4 ranks.
  Installed selection: 82 passed including native Hill, J2, reactions
  and delamination. Selections overlap.
- Outside the checkout, run `check`, `run`, `inspect` and `verify` on
  `examples/tabulated_j2` and `examples/thermal_cylinder`. Independent J2
  uniaxial relative error 7.91e-16. Cylinder relative L2 errors: temperature
  3.31e-7, hoop stress 2.71e-4, radial stress 5.95e-3. Both reference checks
  passed independently of the provenance seal.
- J2 screen: use `tools/benchmark_j2_spectral_reuse.py` with its reference
  revision set to e6f4b41e for this comparison only, 4,096 points, 3 and
  5 cells per edge, seven paired repeats after warm-up, one BLAS thread,
  NumPy 2.4.6. Median batch 18.31 → 16.23 ms. Median complete solves
  0.605 → 0.577 s and 1.815 → 1.723 s. Maximum absolute difference zero
  across compared arrays, forces, iterations and states. Solve timings
  exclude setup, JIT and export. These are workload-specific observations.

## Combined workflow and native build, 2026-12-14

Integrated workflow `01d6fc69` and core `d3cab05d`. The 127-line project and
steel data match the previous continuous run at `31b66c17`. No change to
Step, element, integration rule, solver tolerances, or loading schedule.
This local build retains the 0.5.3 version metadata from main. Identify it
by the revisions above and wheel SHA256
`6d864f02eb828dbbe8fb6ae54fee3398e3bb43d6ee3412c5410096d9a138865c`.
It is not the published 0.5.3 package.

Built a CPython 3.11 arm64 wheel with AGENTFEM_BUILD_NATIVE=1 and installed
it into a fresh virtual environment sharing the FEniCSx dependencies.
Verified the native Hill extension's installed location. Outside the
checkout with PYTHONPATH unset, one thread per math runtime and a new
XDG_CACHE_HOME, the CLI took **189.97 s** including initial JIT and
output, excluding installation, check and verify. The original 560 fixed
draw increments on the 70 mm path and adaptive unload completed. Restart
from the new 69 mm checkpoint took **30.05 s**. Both manifests verified.
The 72 overlapping frames had equal times and zero point/cell array
differences. Released CSV files were byte-identical. The installed reader
recovered U, UMAG, UR_CELL and five equivalent plastic strain fields.

Against the archived 31b66c17 reference, compare by absolute stroke
(1 to 70 mm), layer, and field at identical accepted coordinates.
Verify checkpoint payload digests before reading. Compare the full
141-frame HDF5 sequence (1,129 datasets) and both profile edges (702 points).
The two implementations use different local return algorithms. This is
a numerical comparison, not a paired performance experiment.

| Quantity | Maximum absolute difference |
| --- | ---: |
| Five-layer equivalent plastic strain at saved stations | 1.781e-11 |
| Five-layer plastic deformation gradient | 1.072e-11 |
| Three tool work histories | 1.202e-8 N mm |
| Tool forces at peak | 7.608e-9 N |
| Tool moments at peak | 4.468e-7 N mm |
| Stored displacement and released profile | 5.051e-9 mm |
| Signed right flange angle (−16.585344876 degrees) | 3.084e-9 degrees |

The prior workflow-only 1e-8 absolute screen flagged two internal arrays.
Section resultants differed by up to 6.542e-8 and the tangent by 6.209e-4
in stored units. Dividing each station's maximum difference by the larger
of 1 and the reference maximum absolute entry gave at most 1.065e-9
and 3.517e-9 respectively. These diagnostics do not replace the independent
3D and central-difference tests in tests/test_hill_surface_native.py.
See [kernel scope and reference tolerances](../../evidence/contact/numisheet93-condensed-hill.md).

Installed regression selection: 289 serial tests passed. The MPI-only
rank disagreement test skipped in serial and passed with the signed bar
and path export on two and four ranks. A pytest temporary-directory cleanup
warning on four ranks did not affect the assertions. The public surface
screen against the prior installed workflow found no removals. Two fracture
helpers were added. The UpgradeReport runtime_version default followed the
upstream change from 0.5.3.dev0 to 0.5.3. Eight opaque exceptions remain.

## Numerical tracks and stop conditions

1. Keep the [implicit shell acceleration](../../evidence/contact/numisheet93-condensed-hill.md)
   separate from the workflow rewrite. On integration compare the frozen 560
   increments, holder force, reactions, work, section history, release and
   restored solution. No retuning to the final angle.
2. Reuse algebra, not a material model. In logarithmic J2 the second product
   in the principal variation is the first product transposed. The diagonal
   derivative is a batched matrix multiply. Keep the 3D spectral law,
   independent differences, repeated stretches, rollback and chunk boundaries.
   Compare full Newton steps, not only point updates.
3. Coordinate four-node shell work with the shell owner before modifying any
   shared files. Start with the elastic assumed-shear operator, not an alias
   for P2/CR1 or a claim of S4R equivalence. Require six rigid modes and no
   other zero modes, membrane and constant-bending patches, a thin-limit
   sweep, distorted cells and the same curved roof / pinched cylinder
   references as the triangular element. Then verify thickness state,
   surface offsets, field locations and recovery before forming use.
4. Assess explicit forming separately. Use a shared specimen and constitutive
   data. Compare with implicit at the same tool positions; check stable step,
   kinetic/internal energy histories, reactions, friction work and sensitivity
   to loading rate and mass scaling. Verify transfer of deformation and all
   layer states into static release. If the transfer or energy gate fails,
   do not replace the implicit workflow. Do not use a shell timing as an
   estimate for explicit solid damage.

For any speed claim distinguish cold execution, accepted steps and publication;
alternate reference and candidate on the same input. Time overlapping work
separately and report wall time. Do not add inclusive phase timers. Require
state, force, work, energy and output parity before adopting a faster default.
