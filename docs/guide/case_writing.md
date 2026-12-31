---
title: Writing and reviewing a finite-element case
description: How to write a readable AgentFEM case.py and assess its engineering content separately from its numerical evidence.
---

# Writing and reviewing a finite-element case

A reader should be able to sketch the specimen, point to the loaded region,
predict a signed response and find the check for that response in `case.py`.
If the only instruction is “call the solver for benchmark X”, the reader cannot
tell which problem was solved.

## Write the model in physical order

1. **Question.** Name the object, units, frame, idealization and observable.
   Distinguish a static load parameter from elapsed time. State what the
   approximation excludes.
2. **Model.** Group editable dimensions and material data with their units.
   Name regions by role. Identify the elements, fields, laws and integration
   rules that matter. A mesh reader can return connectivity and named sets;
   select the heated cells or the contact side here, not in the reader.
3. **History.** Show supports, initial state, signs, contact, load sequence
   and what is retained between steps. Use the public operations in the
   [modeling guide](model_setup.md). Keep run settings in `agentfem.toml`.
   Expose a missing weak term or physical transformation when it matters.
4. **Observation.** Specify location, time, frame, units and reduction. Distinguish
   nodal, quadrature and projected values. Use a physical time or location
   rather than a row number. Publish through the normal result lifecycle.
5. **Test.** Cite the reference and its scope. Show the error formula, scaling
   near zero, tolerance and rejection condition. Keep reference data out of
   the solver. For exploratory work, state which quantities remain unchecked.

Example: a prescribed tensile displacement can be wrong even when the
stress–strain curve is right. With a uniform bar, one end fixed and a linear
ramp, check `axial_strain = travel / original_length` at each accepted station
**as well as** the constitutive curve. In a test copy, remove the displacement
but retain the target. The strain check must fail. An unrelated crash is not
a successful negative test.

Use small helpers for a physical mapping, schedule or independent calculation.
Reuse platform sampling, history and table writers. Before adding shared code
show a second distinct configuration, a changed input and a rejected input;
see the [architecture review](../reference/benchmark_architecture.md#review-a-new-case-or-a-migration).

## Change the model without moving the goalposts

Keep dimensions, material constants, supports and loads close to their use.
Derive dependent locations and units from those inputs. Label the quantities
held fixed by the reference, such as the load in a published test.

For example, double only the width of a uniformly compressed block. At fixed
overtravel and thickness the mean stress stays the same and the resultant
doubles. Then halve the stroke below first contact. The unloaded solution
may converge, but must fail the original reaction check. Include both runs
when reviewing a new interface.

When a workflow needs machine-readable inputs, pass the existing values to
`result.add_scientific_inputs(...)`; do not maintain a second set of defaults.
When comparing saved runs, `scientific_inputs_equal: null` means
insufficient declarations. Even a match refers only to the declared inputs.
Bind tables to files created by the run. File verification checks integrity;
`agentfem run --require-verified` also requires passing numerical claims.

## Explicit engineering inputs

Treat a standard `case.py` like an engineering input deck. Give each
dimension, material property, support, load, preset, measurement window and
output choice one clear source with units or a dimensionless scale. For
example, set `young = 2.1e11  # Pa` once and pass `young=young` to the law.
Changing that assignment in a copy must change the model without editing
a second table, a launcher or the independent reference.

- Prefer named assignments and direct public operations. Formulas, named
  tables with a recorded revision and helpers that express real physics are
  welcome. Do not add `argparse`, a private wrapper or a duplicate parameter
  registry for hypothetical extensions.
- Use [campaigns](../results_and_campaigns.md) for actual sweeps. Only when
  a workflow needs command-line options, pass them after `agentfem run --`
  and retain the arguments and effective values. An ordinary case can earn
  full credit without any flags. Reject invalid inputs before solving.
- Environment variables may configure the runtime, resources or backend.
  Neither `getenv`, an alias, a launcher nor an imported helper may silently
  select a load, mesh, time path, measurement, output policy or pass limit.
  A runtime option that changes the experiment is an engineering input.

## Review card · v2.3

Keep previous reviews under their original rubric. Record the rubric version
with new reviews. The eight dimensions and 32-point maximum are unchanged.

Read the script before running it. Give **one point per evidenced item** in
each row. Count an inapplicable item only if the reason is clear from the
model (a static problem has no transient history). An unexplained default,
a comment that contradicts the implementation, or information available only
in another script earns no credit. Length and comment count carry no points.

| Dimension | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| A · Scope | Object and question | Dimension or frame | Units or scales | Idealization and limits |
| G · Discretization | Dimensions or source | Critical regions | Elements, orientation, integration and mesh controls | Stable physical selections |
| M · Fields and laws | Unknowns | Law or equation | Parameters and units | Assignment, state or validity |
| B · Conditions | Supports and initial state | Excitation and path | Location, sign, free motion and coupling | Independent supports bind regardless of order |
| S · Procedure | Analysis and method | Order and state transfer | Sampling, increments and termination | Output cadence cannot move physical events |
| O · Observations | Quantity, location, layer and frame | Units, sign, reduction and trace | Field and unit bound once | Platform manages standard output lifecycle |
| V · Verification | Independent basis and target | Formula, normalization, limit and rejection | Discriminating control | Separate model and measurement scope |
| E · Editability | Named inputs with units; one edit takes effect | Physical decisions visible | Reuse public operations; no duplicate input machinery | Routine edits independent of internal layout |

**E1** asks where an engineer edits the value and whether it reaches the
model. **E3** asks whether the case leaves shared work to the platform.
Judge actual responsibilities, not length or the presence of a keyword.
An optional parser serving a real workflow neither earns nor loses a point.

Score a hidden override once, under **E1**. A silent change cannot earn
32/32. Flag hidden decisions **H**, contradictory execution **F**, or a
false pass **V** as applicable. Only deduct a separate point for a defect
that persists after the override is removed. An environment read is a
review lead, not an automatic deduction.

Record the eight scores in **A G M B S O V E** order, total out of 32, source
digest, a literal excerpt, a concrete gap, action and remaining limitation.
Review the weakest row first. A 4 in V means the check is specified, **not**
that the measured value passed.

**Hold publication for review** regardless of score when the active model
differs from the stated physics (F), another script hides a material modeling
decision (H), the check can claim success without testing its target (V), or
the project or required output is unusable (R). Correct the cause and rerun.
Preserve out-of-tolerance results as evidence; never adjust the reference to
improve a score.

## Separate measurement, stopping and acceptance

A reader should be able to change a station, signal, output interval,
stop condition or reference directly in `case.py`. A recorder class, DOF
permutation or CSV exporter should not stand between the load and the check.

- State the coordinate, side, component and sign. For a loaded edge,
  check position or moment as well as total force. If local load transfer
  matters, also check the distribution: equal resultants and moments can
  still hide the wrong nodal forces. Move a support with the geometry and
  measure displacements relative to it, not a hard-coded origin.
- For a crack, the end
  of a connected zone and the farthest isolated crossing are different
  observations. Name them separately.
- Use an [accepted history](results.md#stop-on-a-measurement-not-on-the-output-schedule)
  for a stop rule. Change the output interval once. An event and an
  every-increment peak must not move. Check the initial load and the
  last state, including a stop between scheduled frames.
- Reject invalid input or a failed solve. For a valid change outside the
  published reference, keep the computed fields and report the failed
  comparison. Preserve strict inequalities (for example, `strict=True`
  for a limit of **less than** 5%). Do not recalculate a published target
  from the new solution. If the reference no longer applies, name the
  missing comparison explicitly.

A study can have both a fixed benchmark and a parameter-dependent check.
For example, halving a linear load should halve the displacement. Passing
that scaling test does not make the half-load result a match to the
full-load reference.

## Handoff

For demonstration status, require all 32 items, no holds, passing claims
within the stated scope and an independent reader's edit checks. Mark missing
evidence pending. Do not regrade a frozen review in place.

1. Run the default twice with the same installation and backend: clear
   candidate overrides, then set conflicting values including old aliases.
   Compare effective inputs, signed results and individual verdicts. Record
   the names tested, not the host environment.
2. In a copy, edit one named assignment in `case.py`. Predict a change and an
   invariant first. Run both versions without case flags. Keep the input diff
   or snapshots, run IDs, values with units and signed measurements. No
   second registration is required. A reference outside its scope must not
   pass; keep unaffected checks. Separately test invalid input and a changed
   measurement window where applicable, even if the readings coincide.
3. Change only the output interval. Check the saved frames really changed,
   while the solution, accepted history, peak and stopping step did not.
   When applicable, add a field and verify its location, units and sign;
   add an independent support and swap registration order to check binding.

Record the exact version and input, run the installed project in a fresh
directory, and compare physical values, histories, fields and claim definitions.
Change one input and check the expected change or invariant. Test one
deliberately wrong control against a named check. Keep the run ID and distinguish
source review, execution, provenance checks and numerical acceptance. A source
edit invalidates the earlier review until the changed lines are read again.
