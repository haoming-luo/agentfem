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
