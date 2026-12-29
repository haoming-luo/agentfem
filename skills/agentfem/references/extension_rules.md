# Extension Rules Reference

Add a helper to AgentFEM only when it is a reusable FEM concept or workflow
operation.

Keep problem-specific geometry, source histories, benchmark constants, and paper
parameters in application packages or examples.

Use `materials/` for reusable SI-unit material-property records. Use
`constitutive/` for equations that map state to stress, flux, tangents, or other
responses.

Use `elements/`, `operators/`, and `benchmarks/` only for reusable asset
families. Keep first-level modules focused on the standard FEM workflow.

Use operator-level language for beginner application tutorials. Use weak-form
language only when the tutorial is teaching formulation details.

When a new concept is added, update:

- `CONCEPTS.md`
- `WORKFLOW.md` if the workflow changes
- `docs/module_map.md`
- The relevant skill reference

For a new constitutive capability, also add:

- an entry in `constitutive/catalog.py`;
- a benchmark obligation in `benchmarks/registry.py`;
- material-point evidence before any global FEM convenience step;
- explicit state/tangent/increment-control evidence before marking it
  `fem_integrated`.

For a stateful material, reuse `constitutive.quadrature` and prove
trial/commit/rollback plus restart equivalence. Do not create a case-local
history array or mutate committed state during Newton.

For a new transient route, add or reuse a `SolutionProcedure`; do not encode
the algorithm by renaming the physical Study. Standard/Explicit, time
integration, nonlinear solver, incrementation, and output cadence are
different decisions.

## New equations

1. Ask the installed CLI for a recipe: `agentfem capabilities --task "mixed transient" --json`.
   Inspect its entry points with `agentfem capabilities --api MODULE.CALLABLE --json`.
   Reuse the Study, operators and boundary helpers that already fit.
2. Supply just the missing integrated UFL term with `operators.from_ufl`.
   Keep field names, units, sign conventions and initial data visible.
   For nonzero essential conditions start with a compatible field and check
   the material range. Keep the mixed bundle when handing off to the solver.
3. On precompiled targets, query `missing-forms` and plan all residuals,
   tangents and diagnostic integrals before solving. Missing coverage needs a
   trusted matching operator pack or an explicitly chosen compatible host.
4. Compare each field with an independent reference. A reversed pressure term
   can pass the velocity check. Repeat with a smaller mesh size or time step
   and one deliberately wrong input. Compare continued frames with the same
   uninterrupted calculation. Never weaken a check to accept convergence.

## GPU execution

For an explicit request, run `agentfem doctor --gpu --json` on the intended
host. Require `execution.gpu_probes[provider].status == "passed"` for each
requested operation. Report a failed or unavailable probe with its reason.
Do not change device, solver or precision without agreement.

- `nvidia_cudss`: sparse direct solve, including supported Newton corrections.
- `j2_cuda`: material-point updates, separate from the linear solver.
- `resident_explicit_cuda`: supported explicit solids. Check
  `resident_finite_graph` separately for finite-strain graph replay.

Model steps default to `compute="auto"`. For eligible workloads, ordinary
solves establish CPU reference timings before trying the optional device.
Check `result.metadata["execution_context"]["compute"]` for the operation,
device and reason. The implicit policy selects only the sparse solver.
Resident explicit solids require `time.ResidentExecution()`. The experimental
explicit plastic shell requires a single CPU rank with JIT.

CUDA routes use one rank and FP64. Inspect actual run metadata and
compare fields, reactions, energy and relevant histories with the CPU path.
Probe success alone establishes neither physical accuracy nor speedup.
