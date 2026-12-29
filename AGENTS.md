# AgentFEM Repository Instructions

AgentFEM is a FEniCSx-first finite-element platform. Keep one readable public
Python workflow for humans, terminals, GUI clients, and AI agents.
Runtime package code lives under `src/agentfem/`; keep repository-level tools,
examples, tests, and public documentation at the repository root.

## Environment and checks

- Start release/refactor work at the ordered program in `docs/product_roadmap.md`.
  Follow its gates in order; record passed checks separately from proposals.

- For the 0.5.1 high-temperature work, start with
  `docs/release_051_verification_plan.md` and
  `docs/reference/high_temperature_evidence.md`. Reuse existing benchmark
  implementations, retain source provenance, and keep P92 parameter fitting
  paused unless the user changes that scope.

- Use the `fenicsx-env` conda environment for local numerical tests.
- Run targeted tests before the full suite.
- Keep intermediate experiments local; batch a coherent, tested change before
  pushing. Do not push each parameter trial or repeatedly dispatch full CI.
  Merge only after the latest PR revision passes its impact-selected gate.
  Record scientific acceptance separately from CI success; see
  `docs/development_testing.md` for scope and evidence reuse.
- Run examples from the source parent or install the built wheel; do not rely
  on source-path insertion in new installed-use templates.
- Preserve user changes in `README.md`, `CITATION.cff`, and unrelated files.
- Follow the [README rules](CONTRIBUTING.md#product-principles-and-the-readme).
  Keep the six principles and conviction intact. Link to details instead of
  expanding the first-use path. Check with `python build_docs.py --check`.

## Architecture rules

- `Study` states the physical analysis; `SolutionProcedure` states the
  numerical route.
- Start ordinary cases with the physical Study factories: `static_solid`,
  `steady_heat_transfer`, `transient_heat_transfer`, `dynamic_solid`, or
  `creep_solid`. Bounded two-way thermoelasticity uses experimental
  `coupled_thermoelastic`; creep dissipation feedback stays on `creep_solid`
  with its declared temperature/heat options. Keep generic analysis-order
  factories for formulation work.
- Keep materials, constraints, loads, boundary models, steps, and outputs as
  distinct concepts.
- Keep surrogates, neural operators, neural-field solvers, and learned
  constitutive models distinct under the public `learning` umbrella. A
  neural-field solver is a SolutionProcedure lowered by a Step provider, not
  a surrogate and not an operator-assembly backend.
- Core owns learning semantics, result evidence, and extension compatibility;
  optional frameworks and confidential domain assets belong in separately
  installed extension packages.
- Add common finite-element functionality to its reusable module, not to one
  example.
- GUI and agent integrations call the public Python API or the structured CLI;
  they must not depend on private DOLFINx objects.
- `case.py` is the modeling source of truth. `agentfem.toml` contains only
  operational project metadata.
- Every machine-facing command needs stable JSON, addressable failure, and a
  non-zero exit code on failure.
- A completed solver call is not automatically a scientifically verified
  result. Preserve the `SimulationResult` trust distinction.

## Native operator coverage

- Share weak forms across backends. Keep coefficients live, reuse existing
  integral kernels and follow [the operator checks](docs/development_testing.md#native-operator-coverage).
  Add a new family only when existing signatures cannot represent the law.
- Exercise each new public weak-form helper through a factory or an independent
  control. Run `python -m pytest -q tests/test_native_operator_contract.py`.
  Never add a case-specific kernel or a silent fallback to runtime compilation.

## Public workflow

Prefer `studies -> mesh -> models -> fields -> materials -> constraints/loads
-> step -> SimulationResult`. Use `model.step(target=...)`, named regions,
`project.current_run()`, and `RunContext.publish(result)` in new application
templates.

Use `models.model_api("core")` as the generated application vocabulary.
Methods reported under `"compatibility"`, including material/procedure-specific
`*_step` factories, are not the vocabulary for new application cases.
Query the installed capability contract for availability.
Every built-in Step provider must publish and enforce a
`StepOptionContract`; capability inspection and execution must consume the
same contract.

For each accepted physical option, prove with an independent small problem
that changing it changes the expected observable. Reject unsupported
combinations before the first increment. Include a failing trial when state
is involved. Do not fix a mismatch by silently picking another material.

For an agent workflow, test from outside the checkout. A request to read a
result must not run the case. Report by run identity, not by newest file.
Prefer a short answer with units and a path to the full record. Measure
commands and returned bytes alongside accuracy and elapsed time.

Read `WORKFLOW.md`, `CONCEPTS.md`, `AGENT_GUIDE.md`, and focused files under
`docs/` before extending a scientific concept.

## Editing cases and benchmarks

Follow the review matrix in `docs/reference/benchmark_architecture.md`.
Use `docs/guide/case_writing.md` for the eight review scores. Record the
source revision and numerical verdict separately; a score cannot clear a failed check.
Before growing an API, apply its five reuse checks: independent use, editable
combinations, visible physics, existing primitives first, and transfer by a
new reader. Record a second configuration and an independent failing control.
Audit the project sources and the exact distributed copies separately.
Keep physical assumptions and the measured quantity visible in the project.
Reuse existing public vocabulary before adding helpers. Do not move case
policy into Step. Preserve independent reference implementations. Run
`tests/test_benchmark_public_workflow.py` and the affected numerical checks.

For an editable case, ask a second reader to reconstruct the load path and
predict the effect of one input change from `case.py` alone. Run both inputs
from an installed package. Check each run ID, observable, units and independent
reference; include a deliberately wrong control. See the same review matrix
for ownership, exceptions and the evidence to retain.
