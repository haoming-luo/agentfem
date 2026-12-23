# AI-Native Campaigns and Scientific Learning

This document defines the first AgentFEM interface from finite-element
simulation collections to surrogate, reduced-order, neural-operator, and
physics-informed workflows.

The central decision is:

> AgentFEM does not become a machine-learning framework. It provides the
> scientific contract that makes learning from finite-element analyses
> traceable, reviewable, and safe to reconnect to simulation.

PyTorch, scikit-learn, Gaussian-process libraries, neural-operator packages,
and future training services may supply learning algorithms. AgentFEM owns the
meaning of inputs and outputs, case identity, simulation evidence, validation,
applicability, and high-fidelity fallback.

### Move a learned field onto a new mesh

For a **serial**, single-valued, real scalar or vector nodal field:

```python
from agentfem import fields, learning

nodes = learning.nodal_output(
    u, name="u", unit="m", coordinate_unit="m", components=("x", "y")
)
snapshot = nodes.sample()  # a detached array, shape (components, nodes)
problem = learning.FieldSignature(
    inputs=(learning.FieldEncoding("pressure", "input", "Pa", shape=()),),
    outputs=(nodes.encoding,),
    layout="plate:plane-strain:global-xy:v1",
)
model = problem.bind(predict, revision=revision, signature=author_signature)
seed = nodes.predict(model, {"pressure": [1e6]}, domain=inside_training_domain)
transfer = fields.nodal_transfer(seed, target=fine_u)
fine_seed = transfer.apply()
```

The author supplies the signature saved at training time. Output shape,
mesh coordinates, element and ordering, components and units must agree
before the callable runs. Use a distinct layout description for distinct
physical conventions. `nodes.predict` checks exactly one **batched** request
and returns a new Field, not a solution. It rejects offline answer tables.
A classic `datasets.fem_field_sample` stores **node-major** detached values;
transpose those values for the component-first convention here. The signature
does not make an untrusted implementation safe to run.

The separate transfer also works between distributed FEM fields. All ranks
enter together on communicators with matching rank order. Reuse the plan by
updating the source's values, not its grid or DOF layout. `apply()` always
returns a new Field in the target space. Use `transfer.summary()` to retain
coverage and partition-specific layout evidence. In serial, compare
`transfer.summary()["source_layout"]` to the recorded output encoding's
`metadata["nodal_layout"]` before attributing the seed to a model. An
identical layout does not prove identical field values. The plan does not alter a
live solution. No interpolation is inferred by copy or prescribed-field APIs.

Scope: continuous P1/P2, affine triangles or tetrahedra, real float64, common
coordinate frame. Points outside the source, coincident vertices, mixed or
discontinuous fields and moved meshes are rejected. An owner rank is not
proof of containment: check each assigned interpolation point in barycentric
coordinates (tolerance 1e-12 on the reference simplex). This checks sampled
locations, **not** whole-cell overlap, conservation, mesh validity or
applicability to a different topology. Require conforming nonoverlapping
meshes and separate physical checks. Do not use it to transfer crack sides,
cell stresses, integration point history or reactions. See DOLFINx 0.11
[interpolation](https://docs.fenicsproject.org/dolfinx/v0.11.0/python/generated/dolfinx.fem.html)
and [point ownership](https://docs.fenicsproject.org/dolfinx/v0.11.0/python/generated/dolfinx.geometry.html).

Try `python examples/nodal_field_start.py results/heat/result.json` from the
source tree (serial DOLFINx, PETSc and Gmsh). It interpolates between two
temperature-rise fields, then checks a new load on the original grid, a
jittered grid and a plate with an insulated hole. The model cannot answer
the last request. Instead, restrict an **intact** prediction as an optional
starting field, recompute the solution and compare with a cold solve.
The report separates seed and final errors, signed support balance, target
and source identities, and iterations. The seed can cost **more** than zero.

### Use a model as a starting field, not as the answer

For a linear stationary heat or solid Step on PETSc, provide a field
on the **exact target space**. Create the field with `fields.empty_like(target)`
and fill it in the project's physical units and DOF order. A previous solution,
a coarse solve or a model can supply the values. No companion package is needed.

```python
from agentfem import solvers

options = solvers.LinearSolverOptions(
    ksp_type="cg", pc_type="jacobi", rtol=1e-9, atol=1e-12, max_it=2000
)
step = model.step(target=target, solver_options=options)
start = solvers.LinearStart(seed, source=revision, retry_from_zero=True)
result = step.solve_result(start=start)
checks = result.metadata["step"]["problem"]["linear_lifecycle"]["checked_solve"]
```

Compare with `solvers.LinearStart()` for zero free DOFs. Omitting `start`
preserves the original solver path. To reuse one operator over changed loads:

```python
with step.problem.prepare() as prepared:
    for start in starts:  # update RHS coefficients before yielding each start
        step.problem.solve_prepared(prepared, start=start)
        report = prepared.summary()["checked_solve"]
```

Keep mesh, coefficients of the left-hand side, constrained DOFs and solver
settings fixed; vary the right-hand side or prescribed values only. Every
rank must choose the same path and source ID. Use CG with an SPD system and
compatible preconditioner, or right-preconditioned GMRES. This experimental
path does not handle MPC, native serial-only backends or nonlinear state.
The caller owns domain, unit, layout and transfer checks; array length alone
does not establish field identity.

Each attempt imposes current strong boundary values, stages the candidate
separately and checks both a positive solver reason and the **recomputed**
unpreconditioned residual of the lifted system:
`norm(A x - b) <= max(atol, rtol * norm(b))`. Convergence of that discrete
system is not a discretization error bound. A numerical rejection raises
unless the caller explicitly permits one zero-free-DOF retry. Both attempts
and their iteration costs are retained. Invalid inputs and backend exceptions
are not retried. On failure the target remains unchanged; never publish an
old target as a fresh result. See PETSc's
[initial guess](https://petsc.org/release/manualpages/KSP/KSPSetInitialGuessNonzero/),
[norm](https://petsc.org/release/manualpages/KSP/KSPSetNormType/) and
[convergence](https://petsc.org/release/manualpages/KSP/KSPConvergedDefault/)
contracts. Do not normalize accuracy by the model-dependent starting residual.

To check a completed record offline, even on a machine without PETSc:

```python
from agentfem import results

work = results.audit_linear_solve(
    checks, solver={"ksp_type": "cg", "rtol": 1e-9, "atol": 1e-12, "max_it": 2000},
    source=revision, retry_from_zero=True,
)
```

Supply the **planned** tolerances, iteration cap, method, source and retry
policy. For a zero start pass `source=None` and omit the retry flag. This
replays acceptance and charges failed iterations, without recomputing the
matrix, validating the preconditioner, authenticating the record or reading
the producer's code. Older summaries lacking these checks are not upgraded.

### Review a model you already own

Run `python examples/field_model_review.py` with AgentFEM installed. It
compares two NumPy approximations on a rod with nonuniform conductivity.
The analytical temperature rise is the reference. No companion package,
weights, model download or training is needed.

1. Define the project's `learning.FieldSignature` using named
   `FieldEncoding` objects. Shape excludes the leading batch axis.
   Pin units, location, component order and a layout ID that identifies
   probe coordinates **and their order**. Bind an explicitly trusted
   function with `problem.bind(predict, revision=..., signature=...)`.
   The model author supplies the second signature and a revision covering
   the implementation and weights. The platform compares declarations;
   it cannot infer a true unit or revision from raw arrays.
2. Run `learning.evaluate_fields` without a test loader. It checks repeat,
   reversed-batch and individual predictions, selects on validation data
   and calibrates the winner. A frozen plan has **not** passed the test.
   Batch comparisons use `rtol=1e-7`, `atol=0` against the original batch.
   Passing a custom tolerance to `model.check` is diagnostic only; a relaxed
   report cannot authorize review, answer submission or deployment. If the
   inference policy changes, give the candidate a new revision and reassess.
   Use disjoint group IDs, keeping frames of one specimen in the same split.
   For prospective reviews, also supply `partition_inputs`: a mapping from
   `training`, `validation`, `calibration`, `test` to named batched inputs,
   **without** reference fields. Their content is frozen before prediction;
   a loader returning different values, dtype or order is rejected. Identical
   inputs under different group IDs are rejected even across signed zeros
   or exact numeric type conversions. This does not detect near-duplicates
   or infer specimen identity. Without that mapping, only inputs actually
   opened can be screened; training inputs remain unaudited. Reviewers must
   define a meaningful grouping (see [grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)).
   A failing predictor stops the review with `status="predictor_failed"`,
   candidate, stage and exception class (no exception text). Invalid protocols
   and exceptions from reference loaders still raise.
3. The reviewer keeps the original `plan_id`. Confirm separately with
   `expected_plan` and a test loader. The example combines the steps for
   convenience. In a study, keep labels outside the model author's
   environment and retire a test set after using its results for tuning.
   Plan matching is not a security boundary or proof of independent testing.
4. Use `learning.route_fields` for one case at a time. In this example one
   request is answered directly, one uses the analytical reference and
   the third is deferred. Share a `SolveBudget` across calls. It counts
   attempted reference calls in this process, not jobs across machines.
   Supplying a reference alone never authorizes a call. Inspect
   `decision.summary()` even if no prediction is returned.

### Require physical bounds independently of accuracy

A small relative field error can hide a negative equivalent stress. Declare
hard limits **before** binding a model, fitting or opening test labels:

```python
problem = learning.FieldSignature(
    layout="coupon:material-probes:v1",
    inputs=(learning.FieldEncoding("load", "input", "N", shape=()),),
    outputs=(learning.FieldEncoding("vm", "output", "Pa", shape=(192,)),),
    output_bounds={"vm": (0.0, None)},
)
checked = problem.validate_outputs({"vm": [[0.0] * 192]}, count=1)
```

These are inclusive limits in the output's declared unit, at **every**
sample of a real field. Use `None` for an unbounded end. Leave signed
quantities such as shear stress unrestricted unless justified. No rounding,
clipping, absolute value or hidden tolerance is applied. A violation raises
`learning.FieldBoundsError` with the field, zero-based case of the offending
extremum and side. Check transformed or rescaled arrays again before use.

Bound predictors, submitted fields and evaluation references use this
same rule. A hard violation fails a routed call without buying another
solve. Use the separate `check` callback for a **reviewable** quality
concern that may consume an authorized reference call. Omitting bounds
preserves v1 signatures; adding bounds produces a new v2 signature, so a
previously reviewed model cannot silently inherit a different contract.
Passing a range check alone says nothing about field accuracy or equilibrium.

### Review submitted answers without running someone else's model

For a small public challenge, the author calls
`answers = model.submit(requests)`. Supply each distinct validation,
calibration and prospective input **once**, not the training samples.
Submit performs local batch-independence checks and returns a standard
`ScientificFieldDataset`. Use `answers.write("answers")` in a fresh folder.
Transfer only the manifest and array file after inspecting their contents.
Record `answers.fingerprint` separately. Array files must be local regular
files in the same directory. Use trusted data sources and local storage
limits; checksums are not signatures or a resource sandbox.

If an external solver has **already** produced the fields, submit those
arrays directly. For example, given a problem with a scalar input `q`
and a point-sampled output `rise`:

```python
answers = problem.submit_samples(
    {"q": loads}, {"rise": sampled_rise}, revision="reference-mesh-48-v1"
)
answers.write("sampled")
```

Sample each mesh at the **same ordered physical probes** first. Neither
node numbers nor a matching array shape guarantee that correspondence.
Supply complete rows (at least two), with one answer per distinct input.
Use a new revision when changing the solver, mesh, units or extraction.
This path checks all fields, including bounds, but calls **no** model.
It records `source="sampled_fields"` instead of author-side runtime checks.
The review checks batch independence of the **replay** only. It cannot
attest how an outside code generated the numbers or infer a unit conversion.

The reviewer uses their own definition of the problem and the exact
requests announced before scoring. No reference values go to the author:

```python
submitted = problem.read_submission(
    "answers", requests=requests, expected_fingerprint=recorded_pin,
    max_bytes=8 * 1024**2,
)
report = learning.evaluate_fields(
    {"candidate": submitted}, partition_inputs=public_inputs, **review_options
)
```

This small exchange accepts the two regular files written by
`ScientificFieldDataset.write` in a dedicated folder (ordinary numeric
[NPY v1](https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html)
members only). Publish a byte budget for the manifest plus the larger of
the on-disk and uncompressed archive. Duplicate JSON keys, ambiguous
members, stale IDs and mismatched shapes are rejected. Use trusted,
stationary local files; the payload limit is not a process memory cap.
Keep using `problem.bind_submission(dataset, expected_fingerprint=...)`
for already loaded datasets. Neither path verifies authorship.

The submitted rows, their order-independent request identities, declared
conventions and frozen content are checked. Reordering the stored file
changes its fingerprint. The review requires exactly the planned non-training
requests. Missing inputs, extra cases and changed dtype cannot be filled by
interpolation. Report scope: **submitted answers only**. The author's
conformance record is an assertion, not independent proof of runtime
behavior, secrecy of test labels or generalization. Replays cannot be
routed as live predictions or solver references. Re-evaluate the actual
callable with fresh hidden cases before deployment.

### Share the test outcome, not the project

Keep `result.json` with the reviewer. It can contain local paths, parameter
names, project labels and links to private artifacts. During confirmation
record the evaluation ID and the result seal separately. For a later
offline check of **your own** local result:

```python
from agentfem import learning, provenance

record = provenance.read_verified_manifest(path, expected_seal=recorded_seal)
if record["schema"] != "agentfem.simulation-result" or record["status"] != "completed":
    raise ValueError("Require a completed result.")
summary = learning.field_review_summary(
    record["metadata"]["field_evaluation"],
    expected_evaluation=recorded_evaluation,
)
```

The pinned reader checks the manifest identity **before** following its
registered artifacts, then returns the same checked observation. A seal is
not authentication; never use this to inspect an untrusted project. The
summary requires all four partition input sets pinned before the review.
It recomputes the selection and outcome from recorded checks, **not** the
physical fields. Missing or changed evidence, unconfirmed plans and early
failures raise instead of producing a misleading zero-test report.

The new dictionary contains only the schema, winner scope, status,
group counts, requested and observed coverage, count above the calibrated
bound, count above application limits and worst test error divided by its
limit. Multiple rows of one specimen contribute one group maximum. A
`test_failed` result is still reportable: an error can be under the hard
limit but outside a tighter calibrated bound. For `submitted_answers_only`
the result covers just those answers. For `callable` it records a test
of the selected executable, not its current deployment status.

Review the numbers before sharing. No labels, model or case identifiers,
digests, paths or free text are copied; small groups and exact aggregates
can still reveal information. Nothing is transmitted. The summary cannot
replace the full local confirmation or authorize a model release.

### Replace, withdraw, or review a project model

Use `learning.ModelReleases` when several users or jobs must agree on a
particular reviewed revision. This is an **optional local controller**,
not a remote service or an automatic switch in existing workflows.

```python
from agentfem import learning

# One time only. The reviewer owns the path, policy and trusted pins.
channel = learning.ModelReleases.create(
    "project.sqlite", project="rod", policy_id=reviewed_policy_id,
)
current = channel.activate_fields(confirmed, expected_evaluation=reviewer_pin)
decision = current.route(request, model=model, domain=inside, check=physical)
result.metadata.update(releases=current.summary(), decision=decision.summary())
paused = current.withdraw(model.model_id, reason="outside validated load range")
```

1. Pin the policy (including grouping, domain, checks, solver and cost
   rules) and actual implementation, training and weights in the model
   revision. A callable cannot prove these declarations. Retain the head
   after **every** change separately from the local database. Reopen via
   `learning.ModelReleases(path, trusted_head)`; a stale writer fails.
2. Admission requires a live winner from `evaluate_fields`, all four
   `partition_inputs` pins and a **confirmed** evaluation ID from a trusted
   reviewer. A plan ID, submission-only winner or changed test report
   cannot authorize execution. Replacements must satisfy the same field
   signature, metrics, regions, coverage, confidence and validation,
   calibration and test group counts. Use fresh hidden groups, not the
   same labels for tuning. Manage a changed problem as another channel.
3. `current.route` has the same checks and explicit reference allowance as
   `route_fields`. The release head is its `policy_id`, so identical inputs
   after rollback cannot silently reuse an earlier review. It checks the
   head at entry and after the call. An intervening change discards the
   answer without refunding reference work. It cannot cancel running work
   or affect callers bypassing this opt-in path.
4. Activating another reviewed model replaces the active one. Withdrawal
   is permanent for that identity **in this journal**. Withdrawing the
   active version leaves no default. To roll back, activate a previously
   accepted, nonwithdrawn model with its original evidence and pin.
   Never infer authorization from the newest file.
5. Archive the snapshot, decisions, evaluation and outputs under a sealed
   `SimulationResult`. Verify the seal and its independent pin first. Use
   `learning.ModelReleases.replay(snapshot, expected_head=pin, decision=row,
   evaluation=original_report)` to inspect the active revision **then**.
   It does not rerun a model, certify output values or restore permission.
   Without a decision it checks the whole snapshot. The paired companion's
   `examples/model_releases` illustrates a separate physical recomputation.

For an implicit small-strain material, inspect a sealed result without
opening or changing a journal:

```python
receipt = learning.ModelReleases.review_material(
    result_path, expected_seal=pin, check=review,
)
```

The receipt identifies a model, contract and evidence, **not** permission
to run. The companion's `examples/learned_constitutive_denim/cyclic_patch`
shows a trusted project check that recomputes all 12 reversal stations
without importing a model runtime. The initial implementation requires a
fresh review after a change in integration controls, precision, device or
framework version. Keep the result manifest with its referenced artifacts;
include both the checkpoint index and its underlying state files.

To admit the model, use a separate channel and
`activate_material(result_path, expected_seal=pin, check=review)`. The
verified manifest must include scientific claims, accepted increments,
in-domain point diagnostics, a matching provider and consistent tangent
mode. The trusted reviewer supplies `review(record) -> bool` for the actual
specimens, tangent, path, restart, applicability and structure criteria.
The admission check requires an ordered, complete solve ledger with
global owned-point counts at **each** accepted increment. Earlier warnings,
missing stations, legacy rank-local counts and point-only results are not
eligible. Old reports remain readable; recompute before admission.
All ranks respect the smallest requested time scale. Call
`current.require_material(bound_material)` before the solve and again
before publication. Keep the returned head in evidence. Framework,
version, device, precision, tangent mode and integration controls are
part of the admission and bound checkpoint identities. Regenerate a
checkpoint if it lacks these controls. Do not migrate hidden state between
versions. This controller does not coordinate MPI ranks; use it on the
trusted project controller, not in a material-point loop.

Use a local trusted disk, not a shared network filesystem. Store no
private details in project labels or withdrawal reasons. Neither file
digests nor the journal authenticate authors or detect rollback of **both**
the database and its external pin. Keep reviewed inputs independently;
never restore a stale copy as current. The version / active reference
distinction follows [MLflow](https://mlflow.org/docs/latest/ml/model-registry/);
updates use a local [SQLite write transaction](https://sqlite.org/lang_transaction.html)
and [read-only inspection](https://www.sqlite.org/uri.html).

### Audit an entire request set

Before running, record `expected = [problem.request_id(q) for q in requests]`
for the **whole** planned set. Preserve each decision's `summary()`, including
deferred requests and execution failures. Keep independent checks of direct
predictions separately. Never generate the denominator from successful runs.

```python
audit = learning.audit_field_decisions(
    summaries, expected_requests=expected, direct_checks=reviewed,
)
result.metadata["field_decisions"] = audit
```

`reviewed` maps direct request IDs to `True`, `False`, or `None` for an
inconclusive reference. An absent ID is unreviewed. The miss fraction among
all planned requests stays unknown unless the cohort is complete and all
direct answers have conclusive checks. When **no** direct answer was given,
both error fractions are unknown. Compare like-for-like: use one policy,
one predictor and one reference per audit. Missing and duplicate outcomes
are different: missing rows lower reported coverage; duplicates are rejected.
Separate repeated measurements into blocks instead of counting each as a
new independent case. The audit is descriptive, not a verification claim.

`reference_calls` counts attempted calls into the reference, even if they
fail. Count mesh refinements, retries inside that callable and independent
checks separately. Report elapsed wall time over the actual run, including
startup and output. Do not sum overlapping per-request timers.

### What can zero misses tell us?

By default, only counts and empirical rates are returned. For a **fixed**
selector and a **fixed-size, independently sampled IID** trial declared in
advance, request joint upper confidence limits explicitly:

```python
audit = learning.audit_field_decisions(
    summaries, expected_requests=expected, direct_checks=reviewed,
    iid_confidence=0.95,
)
risk = audit["iid_miss_limits"]
if risk["status"] == "computed":
    print(risk["among_direct"], risk["among_planned"])
else:
    print(risk["reasons"])
```

Both numerators count a wrong direct answer. The first denominator counts
direct answers (conditional risk), the second counts all planned requests
(probability of a wrong direct release). Deferring every hard case may reduce
the second without improving the first. **Always report direct fraction too.**
Missing or failed decisions, no direct answers, unchecked direct answers and
inconclusive direct checks withhold both limits. The software cannot verify
independence or the physics of a check. Do not use after adaptive sampling,
selecting on this cohort, tuning thresholds or stopping when a target is met.
Repeated times, probes, meshes and training seeds for one geometry are not
independent geometries.

At joint confidence 95%, each one-sided
[Clopper–Pearson](https://doi.org/10.1093/biomet/26.4.404) limit uses 2.5%
tail mass by the [Bonferroni inequality](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm).
With no misses the upper limit is `1 - 0.025 ** (1 / trials)`: it falls
below 1% at 368 trials per denominator, not at 100. A single prespecified
95% limit would need 299. For nonzero misses below the trial count the
implementation uses [inverse beta tails](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.betainccinv.html).
The optional analysis shares the evidence ID of the counts; preserve the
confidence choice and study design separately. It does not change the
model status or result seal. The same opt-in argument is available on
`learning.field_run_summary(record, expected_run=pin, iid_confidence=0.95)`.

### Read a released model's decisions in a result

For a live field release use one dedicated call allowance per cohort. Keep
the planned IDs before starting. Finish recording before changing the
release. Record one nonempty set of observations, even if some answers are
missing. Save actual fields, their units and the request-to-field mapping
separately with the usual result methods.

```python
expected = [problem.request_id(q) for q in requests]
budget = learning.SolveBudget(1)
rows = [
    current.route(q, model=model, domain=domain, check=check,
                  reference=reference, reference_check=check_reference, budget=budget)
    for q in requests
]
pin = current.record_fields(
    result, rows, expected_requests=expected, evaluation=confirmed,
    budget=budget, direct_checks=reviewed,
)
path = result.write_manifest("result.json", include_histories=True)
```

Here `confirmed` is the exact callable evaluation admitted by `current`;
`reviewed` contains only independent decisions for this cohort, not the
runtime screen. Omit it if none exist. Omit the budget in **both** calls
to withhold permission. Supply the live decisions, not copies reconstructed
from a file. For separate processes or mixed policies use separate cohorts
and keep the standalone decision audit above.

`agentfem show result.json --summary --json` and
`agentfem inspect result.json --evidence` distinguish today's outcomes
from the historical holdout. The viewer shows the cohort under **Result
details** when opening the manifest, not a neighboring field file. A
completed run may still have unresolved requests. Counts describe a run,
not a particular pixel. A direct answer can still fail an independent check.
Neither the counters nor an intact file seal change scientific acceptance.

Keep both pins outside the deliverable. On a trusted review machine:

```python
from agentfem import learning, provenance

saved = provenance.read_verified_manifest("result.json", expected_seal=trusted_seal)
brief = learning.field_run_summary(saved["metadata"]["field_run"], expected_run=pin)
```

This rechecks the history, admission, confirmation and counts, without
opening a model, a database or a solver. Reviews with a confidence target
also require SciPy. Ordinary summaries report unavailable or invalid
evidence instead of filling in zeros. Keep the full archive local unless
approved: it includes group names, diagnostics, scores and the project
release journal. Only a dedicated budget's routed attempts are counted,
not timing, financial cost, review calls or work inside the reference.
These checks cannot prove which executable ran, that the planned set
was fixed in advance, or that all answers are correct. Historical decisions
do not grant permission to rerun a withdrawn model.

### Ask for a separate finite element review

Run the steps in `examples/field_review/README.md` for one deferred heat
transfer problem. `learning.FieldReviews.plan` binds the request, model and
policy IDs to a reference project, declared assets and arguments. Only
`submit(..., authorize=True)` can start a new run. Use a single persistent
local ledger per allowance; this is separate from the in-process
`SolveBudget`. A failure or uncertain reply consumes a reservation.

Create a new allowance **once**, then reopen it by the separately saved ID.
Creating the local database does not authorize execution.

```python
book = learning.FieldReviews.create("reviews.sqlite", calls=3)
original = book.ledger_id  # retain with the original plan outside the ledger
# In a later session, using the saved value:
book = learning.FieldReviews("reviews.sqlite", calls=3, expected_ledger=original)
print(book.summary())  # reservation states, not worker activity or acceptance
```

The constructor never initializes a missing or truncated file. Existing
development ledgers without an ID are for offline inspection only. A
reservation can join a matching receipt, then a checked local publication;
neither proves the numerical answer. Keep the controller and its files on
trusted local storage. Never reset the budget by restoring a backup.

Save the plan summary before submission. Use `FieldReviews.restore` with the
same inputs to recover a receipt or inspect a fetched result without loading
the predictive model. The project must independently compute and publish
`metadata["field_request_id"]` from its actual inputs. A matching receipt or
an intact publication alone is not an acceptance decision. Supply an
independent scientific check and require `accepted` before using the answer.
For delayed returns under a release journal, use
`book.inspect(job, decision=current_decision, release=current, check=check)`.
The request, model and policy must match. The journal must still admit this
model under that exact head before and after the check, even if a newer
release reinstates the same model. Recheck the head at any later use.
Without `release` this checks a historical job only; `decision` still detects
a mismatched request or policy. Inspection never authorizes a new prediction.

### Guarded prediction of named fields

Use `learning.predict_fields(request, predict=..., domain=...,
output_shapes={"temperature": (1, 1, 36)}, check=..., fallback=...)` for an
already trained field operator. The request is passed unchanged to each
callable. Declare a boolean domain test covering the geometry, units, load,
boundary conditions and input representation. The optional independent
`check(request, outputs)` can reject a prediction even inside that domain.
Neither test is an uncertainty estimate. Treat requests as read-only.
Both acceptance checks receive read-only views of the submitted fields;
returned fields own their storage even when a solver reuses scratch arrays.

Rejection routes the **whole batch** to an explicitly configured high-fidelity
solver, or raises without one. Exceptions, wrong field names, non-finite
values and invalid shapes are errors, not reasons to conceal model failures.
Report `Prediction.source` and `diagnostics["fallback_trigger"]` alongside
`in_domain`: a result can be in-domain but computed by FEM. The application
can enforce its separate FEM acceptance rule using
`fallback_check(request, outputs)`. A failed FEM check raises immediately;
there is no recursive retry. The two diagnostic fields
`prediction_check_passed` and `fallback_check_passed` are null for checks
that did not run. Set `source="pod"` or another explicit model name for
non-neural predictors. No companion is required.

### Known proportional loading

For a homogeneous degree-one response, evaluate a reference load once and
apply `learning.scale_linear_response(prediction, load_ratios=ratios,
target_in_domain=domain_ok, assumption="linear elastic, fixed load direction")`.
The ratios must be positive, one per case. The caller checks the physical
domain of the target, including topology and loading. The result records
the assumption and factors. Checks on the original response are retained
under `linear_response.reference_checks`, not reported as checks of the
scaled result. Scaling does not validate a model. Compare it
against independent target-load cases. Do not scale energies, residual
stress offsets, mixed nonlinear histories, or uncertain or fallback outputs.

### Selecting a field model

`learning.select_field_model(candidates, training_ids=..., validation=...,
held_out=..., limits=..., objective=("stress_MPa", "worst_l2"))` compares
already fitted predictors. Each split is a tuple of group IDs, a request,
and named reference arrays (case axis first). Use the same group ID across
loads on the same geometry or specimen. Ensure case order, units and probes
are identical. The caller owns the group declarations and training isolation.

To leave the test files unopened until selection, pass just the planned
group IDs as `held_out` and a `load_held_out(ids)` callable returning
`(ids, request, references)` in that order. The loader runs once for a
validation winner and never on abstention. Report `held_out_loaded`
separately from acceptance.

If test simulations do not exist yet, supply the planned group IDs and
`validation_only=True` without a loader. Save the decision and input
fingerprints **before** generating labels. This mode always returns
`accepted=False`. Recheck the frozen selection at confirmation. For a
hotspot-led choice use `objective_regions=("left", "right")`: rank by the
worse regional value of the objective. Declare its limit for both regions
as well as globally. Other field and region limits still apply.

For a two-stage comparison, pass stable `candidate_ids` for **all**
predictors. Use an independently pinned model seal or a content digest
covering the exact fitting data, training recipe and seed. This example
uses the same selection call in two processes:

```python
options = dict(
    training_ids=fit_groups, validation=validation_split, held_out=future_groups,
    limits={"stress_MPa": {"worst_l2": 0.10}},
    objective=("stress_MPa", "worst_l2"), candidate_ids=identities,
)
plan = learning.select_field_model(models, **options, validation_only=True)
# Store plan before computing labels. In the confirmation process use
# the original, independently saved selection_id, not a newly generated ID.
report = learning.select_field_model(
    models, **options, expected_selection=plan["selection_id"],
    load_held_out=load_fem_references,
)
```

The selection ID covers validation inputs, references, masks, scores,
candidate identities, group order, decision and gates. A mismatch stops
before calling the loader, even if the winning name did not change.
With candidate IDs, both splits must be fingerprintable. Confirmation
records a separate `held_out_id` for test inputs, labels and masks; changing
those values cannot influence selection. Predictors must not modify inputs.
Use deterministic predictors: scores must reproduce exactly. The ID cannot
prove that the caller's candidate identity is honest or that planned group
labels correctly describe future observations. Bind units, probe order and
the physical protocol to the study and check them in the loader.

Use named limits, e.g. `{"stress_MPa": {"worst_l2": 0.1}}`. Eligibility
requires all limits; the objective then breaks ties by candidate name.
Only the validation winner sees the held-out request. Report both
`selected` and `accepted`; the selected candidate can fail. Never reselect
on that same test set. Peak errors compare absolute component maxima at
the supplied probes, not a mesh-wide maximum or the location of a hot spot.

Two fields can have identical peaks at different locations. Add
`worst_linf` to bound the maximum absolute pointwise error divided by
the reference absolute peak for each case. In contrast, `peak_relative`
compares only the two absolute maxima, normalized by the reference peak.
Both report the worst case. Use `learning.sampled_field_errors(reference,
predicted, regions={"rim": rim_mask})` on aligned scalar or vector probes
to audit the same scores globally and per region. Boolean masks may vary
per geometry; each region needs a nonzero reference norm in every case.

For data sampled on independent meshes, pass both `reference_points=x`
and `predicted_points=x_hat` to `sampled_field_errors`. Supply one shared
`(points, dimension)` array per side or two arrays of shape
`(cases, points, dimension)`. The ordered physical coordinates, precision
and shapes must match exactly. There is no sorting, interpolation or
distance tolerance. Use one declared set of physical queries on both meshes.
Score opposing traces separately when points coincide. Coordinate checks
cannot establish units, basis, side, case identity or boundary conditions;
compare these independently. Omitting both arrays preserves the original
caller-aligned behavior.
These are equally weighted probe comparisons, not domain integrals.

If a local failure must rule out a candidate, pass both options to
`select_field_model` before opening the test set:

```python
regions = lambda request: {"rim": request["rim_mask"]}
region_limits = {"rim": {"stress_MPa": {"worst_l2": 0.05, "worst_linf": 0.08}}}
```

The callback runs once per evaluated split, not once per predictor. It
receives the request, not the reference answers. Use geometry-defined masks
on aligned probes, shaped as points or cases × points. Every local limit
applies in addition to the global limits; by default the global objective ranks
eligible candidates. Inspect `report["held_out"]["regions"]` if a winner
was tested. Failing one region rejects that model without a second test.

### Calibrate a frozen predictor on independent groups

After selection, collect a **new** calibration split. Keep the model,
thresholds, sampling distribution and geometry ID convention fixed.

```python
audit = learning.calibrate_field_errors(
    predictors[report["selected"]],
    model_id=frozen_model_digest,
    development_ids=all_previously_used_geometry_ids,
    calibration=(calibration_ids, request, reference_fields),
    limits=report["limits"],
    regions=regions,
    region_limits=report["region_limits"],
    coverage=0.90,
    held_out=prospective_ids,
    load_held_out=load_prospective_split,
)
```

For each case compute the maximum error divided by its positive limit
across all specified metrics, fields and regions. Each independent group
contributes its worst case. The bound is the order statistic of rank
`ceil((n_groups + 1) * coverage)` (one-based, no interpolation); an
unattainable rank raises an error rather than clipping to the maximum.
With exchangeable calibration and future groups this split-conformal
bound has marginal coverage for one new group. It is not conditional on
the design, a simultaneous guarantee over a parameter search, or an
error bound between probes. See [Angelopoulos and Bates](https://arxiv.org/abs/2107.07511).

`within_limits` checks whether the calibrated ratio is at most one.
Check `held_out` separately: its empirical coverage can differ from the
target, and exceeding the bound differs from exceeding the original
limits. The driver records identify the controlling case and metric.
Do not use these labels to pick another model without fresh calibration.
Callers own group identity, immutable model provenance and exchangeability.

For deferred confirmation first omit both `held_out` and `load_held_out`.
Save the report and pass its `calibration_id` as `expected_calibration`
on the second call with the loader. A changed calibration request, reference,
mask, group order, model ID, limit, or score aborts before label access.
Prospective inputs have a separate `held_out["input_id"]`; keep the planned
prospective IDs separately as they are not part of the calibration decision.
Use trimmed IDs and fingerprintable inputs, not object arrays or opaque
handles. The fingerprint records what was supplied, not independence.

### Decide whether a sampled peak needs a new solve

For a previously accepted predictor and a verified calibration, use
the same field, units and probe registration at inference:

```python
def check(request, outputs):
    bounds = learning.calibrated_peak_interval(
        outputs["vm"], field="vm", calibration=report,
        model_id=deployed_model_id, expected_calibration=frozen_id,
        regions=regions(request),
    )
    return learning.threshold_clear(bounds, threshold=level, guard=margin)
```

Use this as the optional `check` in `predict_fields` to route the entire
batch to the configured solver if any interval touches or crosses the
closed band `[level - margin, level + margin]`. Choose the nonnegative
margin in field units **before** evaluation, e.g. a separately justified
numerical resolution allowance. With the default zero guard, even exact
equality requests review. Two cases can be clear on different sides.
This predicate does not classify cases or authorize computation. In
`route_fields` an absent or depleted budget means defer, not override
the check. A reference resolution conflict can still give
`reference_inconclusive`. Do not silently drop masked samples: use an
explicitly registered layout without the missing probes and revalidate.
This assumes the predicted field has passed any separate physical checks.
Pin the ID independently; an ID is not a signature or authorization.
The check binds the calibration, not the optional prospective observations.
Review confirmation separately before deployment.

The peak is the maximum absolute component at the sampled points; for a
vector resultant calibrate its norm as a scalar field. If the error
relative to the **reference** peak is bounded by `e < 1`, a predicted
peak `p` gives `[p/(1+e), p/(1-e)]`. Each `peak_relative` or
`worst_linf` allowance is the metric limit times the calibrated bound.
Use the tighter available global or full regional cover; for a cover
use its loosest regional allowance. L² alone is insufficient. Omit
`regions` to use only global bounds. No interval is returned for a
zero prediction or an invalid calibration. The caller owns the region
semantics. Neither case selection by predicted value nor the subset
that passes this check inherits marginal coverage guarantees.

The separation of a threshold and a review band borrows the decision
concept from [JCGM 106](https://doi.org/10.59161/JCGM106-2012);
the statistical model here is not a calibration of a measuring instrument.
For extreme scales, sampled relative norms use independently scaled sums
of squares (see [LAPACK's scaling principle](https://www.netlib.org/lapack/explore-html/d8/d76/group__lassq_gae8f40b0a34771b4f2d9c863de3af7be5.html)).
Scores are floating-point diagnostics, not proof that a zero residual is exact.

### Confidence in a frozen error bound

For **independent, identically distributed groups**, pass an optional
`confidence` to request a one-sided nonparametric tolerance limit. Unlike
the default marginal statement, this controls the probability over new
calibration sets that the resulting bound covers less than the requested
population fraction. It is still not an accuracy guarantee for a particular
input. See [NIST on tolerance limits](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/tolelimi.htm).

For coverage `p`, take the smallest one-based rank `r` no smaller
than the marginal rank for which
`scipy.stats.binom.sf(r - 1, n_groups, p) <= 1 - confidence`.
Missing the population quantile requires at least that many independent
scores strictly below it. Ties make this bound conservative. The returned
`failure_probability_upper` is that binomial tail, not an observed error.
If even the maximum is insufficient, the call fails before prediction.

For example, fix three radius bands **before sampling**, and calibrate
each separately with `coverage=0.90, confidence=1 - 0.05 / 3`. With 59
independent groups per band the rank increases from 54 to 58. By the
union bound, the chance that any of the three population coverage targets
is missed is at most 5% under the assumptions above. This does not make
the next 60 test cases a deterministic 90% pass, nor justify relaxing the
original engineering limits or applying the result to optimized designs.

The public `learning` namespace is the umbrella for this boundary. It keeps
four roles explicit:

```text
surrogate             parameter or reduced coordinates -> declared response
neural operator       input functions -> output functions
neural-field solver   one physical problem -> optimized continuous field
learned constitutive  local state/history -> local material response
```

The established `surrogates` module remains public throughout 0.2.x and is
also available through `learning`. This additive entry improves the conceptual
map without breaking released projects.

## The End-to-End Contract

```text
ParameterSpace
      |
      v
SamplingPlan -> CampaignPlan -> immutable case variants
                                    |
                                    v
                         FEniCSx/PETSc execution
                                    |
                                    v
                      case records + AF-IR provenance
                                    |
                                    v
                         ScientificDataset
                           /      |       \
                          v       v        v
                    classical   neural   external
                    ROM/QoI     models   trainers
                          \       |        /
                           v      v       v
                    independent validation
                              |
                              v
                   applicability-domain guard
                       /                   \
                      v                     v
             surrogate prediction     FEM fallback
```

This separation matters. A folder of arrays is not yet a scientific dataset,
and a trained network is not yet a reliable simulation asset.

## Implemented First Phase

### Typed parameter spaces

`agentfem.campaigns` provides:

- `RealParameter` with bounds, units, nominal value, and linear/log scale;
- `IntegerParameter`;
- `ChoiceParameter`;
- ordered `ParameterSpace`;
- explicit, random-uniform, Latin-hypercube, and full-factorial plans.

Every sample is validated before it becomes a case. Sampling is reproducible
from a seed. Case IDs are hashes of the campaign identity, schema version, and
canonical parameter values.

```python
from agentfem import campaigns

space = campaigns.ParameterSpace.create(
    campaigns.RealParameter("young", 150e9, 250e9, unit="Pa"),
    campaigns.RealParameter("traction_y", -2e6, -0.2e6, unit="Pa"),
    name="cantilever_design",
)
sampling = campaigns.latin_hypercube(space, 64, seed=2026)
```

### Campaign execution

A campaign requires two small functions:

- `build(parameters)` creates a fresh case;
- `evaluate(case)` executes it and returns declared quantities.

Fresh construction is deliberate. Mutating one live FEniCSx model repeatedly
can leak state, compiled objects, boundary conditions, or solver history from
one sample into another. A factory makes variants immutable by construction
even though runtime objects themselves remain mutable.

```python
campaign = campaigns.create(
    name="cantilever_sweep",
    parameter_space=space,
    outputs=(
        datasets.Quantity("tip_displacement", unit="m"),
    ),
    build=build_case,
    evaluate=evaluate_case,
)
report = campaign.run(
    sampling,
    output_directory="campaign_output",
    comm=MPI.COMM_WORLD,
)
```

The serial execution policy runs cases sequentially. When an MPI
communicator is provided, all ranks cooperate on each FEniCSx solve while rank
zero alone writes evidence. This is **within-case parallelism**.
Case completion is agreed across ranks: a failure reported by any rank becomes
a failed campaign record rather than being hidden by rank zero's outcome.

For **case-level parallelism**, `campaigns.local_processes(workers=...)` uses
independent spawned workers; see [scientific experiments](scientific_experiments.md).
Do not nest that policy inside a within-case MPI communicator.
`CampaignPlan.shard(index, count)` also creates
deterministic disjoint plans for separate MPI jobs, scheduler allocations, or
services. AgentFEM does not use Python threads as an implicit FEM executor.
MPI communicators, PETSc state, JIT compilation, and filesystem output make
that shortcut unsafe.

Completed case records are resumed by deterministic ID. Failed cases remain
explicit records with error type and message. Although successful cases can be
materialized as a partial dataset, `report.require_dataset()` refuses to feed
that dataset downstream by default until failures are reviewed and
`allow_partial=True` is chosen explicitly. The returned dataset records that
acceptance and the failed case IDs in its metadata.

### Scientific datasets

`agentfem.datasets` retains:

- the parameter schema and units;
- named scalar, curve, vector, or sampled-field outputs;
- exact output shapes;
- field-encoding metadata;
- case IDs;
- provenance, including available AF-IR model records;
- artifact links;
- deterministic train/validation splits.

Numeric arrays are stored in compressed NPZ form. A JSON manifest preserves
their scientific interpretation. Continuous and integer inputs use normalized
parameter coordinates; categorical inputs use explicit one-hot features rather
than an invented ordinal distance. The manifest records the feature names and
encoding so every value round-trips to its declared parameter.

```python
dataset = report.require_dataset(minimum_samples=4)
split = dataset.split(validation_fraction=0.2, seed=2026)
dataset.write("campaign_dataset")
restored = datasets.ScientificDataset.read("campaign_dataset")
```

When PyTorch is installed, the same reviewed dataset becomes an ordinary
`TensorDataset`/`DataLoader` without losing its scientific column schema:

```python
bundle = dataset.to_torch()
loader = bundle.loader(batch_size=64, seed=2026)
```

For field learning, `datasets.fem_field_sample(field, encoding)` exports owned
nodal coefficients and coordinates under an explicit `FieldEncoding`. The
first adapter is deliberately serial and `mesh_dofs` only. It rejects a
distributed concatenation until global dof identities and a partition
manifest exist; it also refuses to call unstructured dofs a structured FNO
grid. PyTorch remains responsible for tensors, autodiff, optimization, and
model architecture.

### Transparent baselines before neural complexity

The first built-in models are:

- `RidgeSurrogate` for parameter-to-QoI and small vector outputs;
- `PODRidgeSurrogate` for curves and sampled fields;
- optional `TorchMLPSurrogate` for parameter-to-QoI/vector mappings.

The ridge and POD baselines depend only on NumPy and write portable manifests
plus numerical state. They are not included because linear models are always
adequate. They provide a transparent reference that more complex models should
outperform on independent evidence.

```python
trained = surrogates.PODRidgeSurrogate(
    energy=0.999,
    max_modes=32,
).fit(split.train)

validation = trained.validate(
    split.validation,
    thresholds={"max_relative_l2": 0.02},
)
print(validation.format())
trained.write("trained_surrogate")
```

The optional PyTorch MLP imports PyTorch only during training. AgentFEM records
its architecture and scientific schema, but PyTorch remains responsible for
autodifferentiation and optimization. The first adapter is an in-memory
training template; portable, non-pickle model export remains a subsequent
adapter task.

The current residual-scale uncertainty is explicitly labeled as such. It is
not presented as epistemic uncertainty. Future Gaussian-process, ensemble, or
Bayesian adapters may provide stronger uncertainty estimates through the same
prediction contract.

### Applicability and high-fidelity fallback

A surrogate should not extrapolate merely because a tensor operation permits
it. `BoxApplicabilityDomain` records a first conservative envelope in
normalized parameter space. `GuardedSurrogate` either predicts inside that
domain, rejects the request, or invokes an explicit high-fidelity fallback.

```python
domain = surrogates.BoxApplicabilityDomain.from_dataset(split.train)
guarded = surrogates.GuardedSurrogate(
    trained,
    domain,
    fallback=run_one_fenicsx_case,
)
prediction = guarded.predict(candidate)
print(prediction.source, prediction.in_domain)
```

The box is only a first guard. It does not detect holes, sparse corners,
geometry changes, phase changes, bifurcations, or unrepresented boundary
conditions. Future domains should combine distance/density models, categorical
compatibility, physics diagnostics, and uncertainty. The public API already
makes the decision visible. Categorical inputs are stricter than padded numeric
bounds: a category absent from training is out of domain even when numeric
padding is requested.

For the common split-fit-validate-guard sequence, a small convenience workflow
keeps the evidence together without taking training ownership away from the
estimator:

```python
training = surrogates.train(
    dataset,
    estimator=surrogates.RidgeSurrogate(),
    validation_fraction=0.2,
    seed=2026,
)
guarded = training.guard(fallback=run_one_fenicsx_case)
print(training.validation.format())
```

This workflow does not require an AgentFEM estimator class. A laboratory-owned
surrogate may implement `fit(ScientificDataset)` and return an object exposing
`validate(dataset, thresholds=...)`; alternatively, call `dataset.to_torch()`
and retain the existing training loop unchanged. The stricter protocol is
needed only when the model should participate in AgentFEM's common split,
validation, applicability, and FEM-fallback workflow.

## Three Roles for Learned Models

### 1. Substitute within a declared domain

The learned model replaces repeated FEM solves only for a declared mapping and
applicability domain. This is the common use in optimization, uncertainty
quantification, real-time estimation, and interactive design.

### 2. Accelerator inside FEM

A learned component may improve, rather than replace, deterministic solves:

- initial guesses;
- preconditioner or reduced-space selection;
- local constitutive updates;
- closure terms for multiscale models;
- mesh/adaptivity indicators;
- error estimators.

These integrations require backend-specific evidence. The optional checked
linear start above consumes nodal fields; local material updates have a
separate stateful contract. Neither enables a generic neural preconditioner.

### 3. Hybrid decision system

The surrogate screens many candidates. Cases with high uncertainty, physical
diagnostic failure, or out-of-domain inputs return to FEM. Their new evidence
can be reviewed and appended to a later training campaign. This is the natural
route to active learning without treating every automatic retraining event as
scientifically approved.

## Neural Operators

A neural operator learns a map between functions rather than only between a
small parameter vector and scalar quantities. Examples include:

```text
material/load/boundary fields -> displacement or temperature field
initial state + forcing history -> transient solution field
geometry encoding + coefficients -> PDE solution field
```

The difficult part is not naming FNO, DeepONet, graph neural operators, or mesh
networks. It is specifying:

- input/output field units and components;
- mesh, grid, graph, sensor, or basis encoding;
- geometry and coordinate encoding;
- boundary-condition representation;
- projection between FEM spaces and learning tensors;
- treatment of changing meshes;
- held-out field error;
- boundary and conservation/balance errors;
- out-of-distribution behavior.

`FieldEncoding` and `NeuralOperatorSpec` define the learning contract.
`ObservationGrid` and `datasets.fem_observation_sample(...)` make the
structured-grid branch executable in serial and MPI, including coordinates,
layout, units, and an optional geometry mask. `ScientificFieldDataset` then
collects complete input/output fields without collapsing them into an ordinary
tabular response. An elementary FNO or TFNO specification is rejected when its
fields are not represented on structured grids. This avoids attaching a
fashionable architecture name to incompatible data.

AgentFEM core does not depend on a neural-operator framework. The optional
AgentFEM-Learning companion binds the maintained NeuralOperator package to the
same `model.step(...) -> SimulationResult` lifecycle. User-owned trainers can
consume the public field dataset and specification directly. In both cases,
held-out field error, unresolved physical checks, model state, training
history and exact dataset identity remain explicit result evidence.

For repeated builds, compare `dataset.sample_fingerprint` to check the same
ordered case IDs, encodings, arrays, masks and coordinate unit/system despite
different run timings. This excludes other metadata, including solver settings.
Compare scientific contracts separately and always bind model artifacts and
partitions to the full `dataset.fingerprint`.

## PINNs and Physics-Informed Learning

PINNs do not serve the same role as ordinary surrogates.

For selected equations, `TorchPINNAdapter` makes a reviewed `PINNSpec`
executable without pretending to translate arbitrary UFL. Residual and
condition callables use ordinary PyTorch/autograd; the adapter verifies that
their names exactly match the scientific contract, applies declared weights,
reports each loss contribution, and can run a minimal Adam loop. Network
architecture, autodiff, and optimization remain PyTorch responsibilities.

This changes the boundary from “PINN vocabulary only” to “one-stop execution
for explicitly bound equations.” Automatic UFL-to-PINN translation,
identifiability, collocation adequacy, and independent FEM validation remain
separate evidence obligations.

They are most attractive for:

- inverse parameter or source identification;
- sparse observation/data assimilation;
- data--physics fusion;
- selected problems where a differentiable residual is explicit and tractable.

They are not a default replacement for established FEM in complex geometry,
discontinuous media, high-frequency waves, contact, strong nonlinearity, or
industrial-scale systems.

Most importantly, an arbitrary UFL weak form cannot be assumed to become a
correct strong-form PINN residual. Boundary terms, regularity, discontinuities,
constitutive state, and integration-by-parts choices carry scientific meaning.

`PhysicsResidual`, `PhysicsCondition`, and `PINNSpec` therefore require an
explicit strong, weak, or discrete residual and explicit conditions. A spec
remains `contract_only` until every named term is bound to reviewed executable
callables. `TorchPINNAdapter` provides that binding mechanism; reusable
strong-, weak-, and discrete-residual libraries remain future work.

## Neural-field contracts

`learning.NeuralFieldSpec` generalizes the residual-only PINN contract without
claiming a universal trainer. It composes:

- named `FieldEncoding` records;
- one or more `NeuralRepresentation` records stating which fields share a
  network and which physical features or enrichments alter its approximation
  space;
- residual, energy, data, and constraint `ObjectiveTerm` records;
- conditions with explicit hard, penalty, multiplier, Nitsche, or data
  enforcement semantics;
- inspectable domain, boundary, interface, observation, or quadrature sampling;
- bounded, unit-aware physical parameters for inverse and hybrid workflows;
- independent reference, condition, balance/energy, sampling-convergence, and
  optimization-repeatability checks.

For variational neural fields, the contract may also carry one
`IntegrationPlan`. The training rule, independent validation rule, and
refinement rules remain distinct scientific inputs with stable fingerprints.
`integration_consistency_check(...)` reports disagreement and possible
training-quadrature exploitation without treating optimizer loss as validation.

Predefined fracture providers share the method-neutral assets exposed by
`agentfem.fracture`: named straight cracks, stable crack-tip identities, local
orientation, admissible integration-ring clearance, and ring-resolved
stress-intensity evidence. PyTorch representations and Williams enrichment
remain companion-provider responsibilities. Future FEM, XFEM, cohesive,
phase-field, and neural-field consumers can therefore exchange fracture
results without importing one another's solver architecture.

The core also supplies an independent LEFM verification foundation. A straight
central crack under a declared remote stress gives an analytical per-tip
`StressIntensityReference`; every tip uses an explicit right-handed local
frame. `WilliamsField2D` provides the leading mixed-mode analytical field, and
`InteractionIntegralSamples2D` accepts solver-generated quadrature samples.
The common reducer implements the straight-crack, homogeneous, traction-free
interaction domain integral and the normalization

\[
K_I=\frac{E'}{2}I_I,\qquad
K_{II}=\frac{E'}{2}I_{II},\qquad
J=\frac{K_I^2+K_{II}^2}{E'},
\]

where \(E'=E\) in plane stress and \(E'=E/(1-\nu^2)\) in plane strain.
Multiple integration radii remain in the result, and both SIF and J variation
participate in acceptance. The current formula deliberately excludes curved
cracks, inhomogeneous materials, body forces, thermal eigenstrains, and applied
crack-face tractions because those cases require additional integral terms.
This scope follows established interaction-integral formulations rather than
silently extending a convenient expression beyond its derivation; see
[Gosz and Moran (2002)](https://doi.org/10.1016/S0013-7944(01)00080-7) and
[Walters, Paulino, and Dodds (2005)](https://doi.org/10.1016/j.engfracmech.2005.01.002).

The physical coefficient of an objective is distinct from its positive
optimization weight. For example, external work carries a negative physical
coefficient in a total-potential-energy objective; changing loss balance must
not change that sign.

`NeuralFieldSpec.from_pinn(...)` lifts the existing `PINNSpec` into this general
contract. A declarative specification is not an executable solver. Execution
may come from a user-owned callable or an installed provider for PyTorch,
DeepXDE, PhysicsNeMo, DEM, XDEM, or a future framework. Both routes participate
in the Step lifecycle and return a `SimulationResult` with provider,
optimization, field, and verification evidence.

XDEM is therefore an optional neural-field provider, not a fracture-specific
special case in the open core. Its discontinuity and Williams crack-tip terms
belong to `NeuralRepresentation`; its energy, work, phase-field, and
irreversibility contributions use the shared objective contract.

## Learned constitutive materials

Learned constitutive models cross a narrower and more demanding boundary than
ordinary surrogates: they execute at material points inside a nonlinear finite-
element procedure. AgentFEM therefore owns the mechanics contract while an
explicitly activated extension owns the executable runtime.

The core contract is deliberately framework-neutral:

```text
strain_old, strain_new, state_old, named parameters
                         |
                         v
              provider batch update
                         |
                         v
Cauchy stress, consistent tangent, state_new, energy, diagnostics
```

`MaterialParameterSchema` gives every parameter a stable name, unit, bounds,
and optional default. `MaterialStateSchema` identifies the provider-owned
history. `LearnedConstitutiveSpec` records the provider and architecture,
artifact revision and SHA-256, parameter and state schemas, tensor convention,
required inputs, capabilities, applicability domain, and dataset provenance.
It contains no live executable object.
`spec.write("model-spec.json")` and `LearnedConstitutiveSpec.read(...)`
round-trip that contract without a learning runtime and reject a manifest whose
stored fingerprint no longer matches its content.

```python
from agentfem import constitutive, learning, materials, steps

parameters = constitutive.MaterialParameterSchema(
    "laboratory.material_parameters",
    (
        constitutive.MaterialParameter("young", unit="Pa", lower=0.0),
        constitutive.MaterialParameter(
            "poisson", unit="1", lower=-0.999, upper=0.499
        ),
    ),
    version="1.0",
)

spec = learning.learned_constitutive(
    provider="laboratory.constitutive",
    architecture="laboratory.model.v1",
    artifact="local-cache://laboratory.model.v1",
    revision="fixed-revision",
    artifact_sha256="0" * 64,  # Replace with the prepared artifact digest.
    parameter_schema=parameters,
    parameters={"young": 190e9, "poisson": 0.30},
    state_schema=my_state_schema,
    tangent_convention=constitutive.small_strain_tangent_convention(),
)

# The provider is discovered only after its extension is explicitly activated.
material = materials.learned(spec)
```

For a rate-independent three-dimensional nonlinear-static solid, that material
uses the same public Step entry point as a native constitutive law:

```python
step = model.step(
    target=displacement,
    material=material,
    incrementation=steps.automatic(initial=0.1),
)
result = step.solve_result()
```

The extension performs one batched update for the integration points local to
each MPI process. AgentFEM owns global Newton equilibrium, increment cutback,
trial/commit/rollback, portable restart and result evidence. A provider request
for a smaller increment is fail-closed and becomes a solver cutback; an
out-of-domain or invalid point is never silently extrapolated or replaced.

The first protocol is explicitly three-dimensional small strain with Cauchy
stress and a declared 6-by-6 tangent using `xx, yy, zz, xy, yz, xz` order. The
tensor-versus-engineering shear convention is mandatory. This avoids disguising
a small-strain model as a finite-deformation update.

Batch update is the formal integration-point path. A scalar update remains a
compatibility and testing fallback, but a specification that declares batch
execution must receive a real provider batch kernel. The core validates the
complete response before trial state is exposed; a rejected point, non-finite
value, schema drift, or rank-local failure rolls the whole local transaction
back. State is committed only after the enclosing structural increment
converges.

Applicability is part of the result rather than an informal warning. Providers
return `in_domain`, `warning`, `out_of_domain`, or `invalid_state` per point.
The latter two fail closed. A provider may suggest a smaller increment, but it
cannot silently extrapolate or substitute a different material.

The open core never imports a machine-learning framework, downloads weights
during a solve, or deserializes an executable model. Providers own weight
loading, device and precision, automatic differentiation, and runtime caches.
Prepared artifacts may be verified by streaming SHA-256 before provider
execution. `SimulationResult` evidence retains the specification fingerprint,
provider/runtime identity, tangent-generation method, applicability counts,
diagnostics, cutbacks, and timing without serializing the live model.

Current maturity is intentionally precise: the material-point protocol,
validated scalar/batch execution, atomic DOLFINx quadrature state, portable
state schema, extension discovery, artifact identity, and result-evidence
boundary are implemented. Promotion to an implicit global structural Step
requires a real external provider whose fixed-old-state consistent tangent,
rollback, checkpoint/restart, MPI behavior, and structure-level benchmark all
pass jointly. Until that gate is met, successful material-point execution is
not presented as a verified global solver capability.

### Bring your own model

No official learning package is required to execute a user-owned neural model.
The smallest integration is an ordinary callable receiving one immutable
`NeuralFieldExecutionRequest` and returning `SimulationResult`:

```python
from agentfem import results


def solve_with_my_model(request):
    # Build or train any PyTorch, JAX, DeepXDE, or laboratory model here.
    result = results.SimulationResult(request.name)
    result.add_quantity("relative_l2_error", 0.012)
    result.add_artifact("weights", "my_model.safetensors")
    return result


step = model.step(
    target=neural_field_spec,
    executor=solve_with_my_model,
    executor_name="laboratory.my_model",
    executor_version="1.0",
    executor_options={"epochs": 2000},
    output="results/my_neural_field",
)
simulation = step.solve_result()
```

The executor owns tensors, architecture, optimization, devices, and framework
checkpoints. AgentFEM owns the scientific request, executor identity, common
result schema, evidence, and portable result manifest. `executor_options` is a
single explicit mapping rather than an open collection of framework keywords;
this keeps `model.step(...)` typo-checkable as providers and frameworks evolve.

An executor object may expose `solve(request)` and optional `executor_name` and
`executor_version` attributes. It does not inherit an AgentFEM model class.
For a mesh-backed MPI model, `request.comm` exposes the model communicator and
the executor is called collectively on every rank. The executor owns
collective training and artifact semantics; AgentFEM creates the output
directory collectively and writes the scalar result manifest on rank zero.
Installed provider packages remain useful when a method needs reusable
lowering, dependency checks, standard artifacts, reference examples, and
independent benchmarks, but they are accelerators rather than gatekeepers.

The optional official companion project is
[AgentFEM-Learning](https://github.com/haoming-luo/agentfem-learning). It uses
method-specific subdomains such as `neural_fields.xdem`: one broad repository
shares packaging and evidence infrastructure while each provider keeps a
narrow scientific identity. Neural operators remain separate from
neural-field solvers even when both happen to use PyTorch.

## What Is Not Yet Claimed

The first phase does not claim:

- asynchronous scheduling;
- Slurm/Kubernetes/cloud execution;
- automatic graph construction or basis encoding for arbitrary meshes;
- a production neural-operator trainer;
- a general UFL-to-PINN compiler;
- calibrated epistemic uncertainty;
- automatic active-learning approval;
- arbitrary model mutation or AF-IR round-trip reconstruction;
- surrogate validity outside independent tests and declared domains.
- an implicitly verified global learned-material Step before external-provider
  tangent and structure-level evidence pass.

These omissions are public boundaries, not hidden placeholders.

## Next Implementation Stages

1. Add a formal execution-service protocol so local shards, Slurm jobs, and
   hosted runners write the same case record.
2. Link each dataset sample to a content-addressed AF-IR document and run
   record rather than embedding large records.
3. Build on implemented probes, integrals, strong-constraint resultants,
   projected fields, and structured observation grids with affine/weak
   reactions, broader energy curves, graph encodings, and reduced bases.
4. Add dataset merge/deduplication and explicit training/validation/test
   partitions.
5. Add Gaussian-process and uncertainty-calibrated ensemble adapters.
6. Add active-learning proposal records with human approval policy.
7. Add graph/basis field encodings and reviewed NeuralOperator data-processor
   adapters without taking ownership of external model architectures.
8. Add selected, reviewed physics-residual libraries on top of the executable
   PyTorch binding adapter.
9. Expose campaign planning, status, diagnostics, comparison, and artifact
   retrieval through tool-service/MCP operations.
10. Jointly qualify the first external learned-constitutive provider through
    material-point, tangent, rollback, restart, MPI, and global-structure gates.

## Reference Example

Run:

```bash
python examples/static_elasticity_surrogate_campaign.py
```

The example performs actual FEniCSx linear-elasticity cases, resumes completed
case records, builds a scientific dataset, trains and independently validates a
ridge baseline, writes the model artifact, and creates a guarded predictor with
FEM fallback.
