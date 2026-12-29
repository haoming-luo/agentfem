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

Use `result.add_scientific_inputs(...)` for the actual choices, with units or
scales. When comparing saved runs, `scientific_inputs_equal: null` means
insufficient declarations. Even a match refers only to the declared inputs.
Bind tables to files created by the run. File verification checks integrity;
`agentfem run --require-verified` also requires passing numerical claims.

## Review card · v1

Read the script before running it. Give **one point per evidenced item** in
each row. Count an inapplicable item only if the reason is clear from the
model (a static problem has no transient history). An unexplained default,
a comment that contradicts the implementation, or information available only
in another script earns no credit. Length and comment count carry no points.

| Dimension | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| A · Scope | Object and question | Dimension or frame | Units or scales | Idealization and limits |
| G · Discretization | Dimensions or source | Critical regions | Elements and mesh controls | Orientation, integration or resolution |
| M · Fields and laws | Unknowns | Law or equation | Parameters and units | Assignment, state or validity |
| B · Conditions | Supports or initial state | Excitation | Location and sign | Free motion, interactions or coupling |
| S · Procedure | Analysis type | Path and order | Sampling, increments or termination | State transfer or method assumptions |
| O · Observations | Quantity | Location, layer or frame | Units, sign and reduction | Traceable saved output |
| V · Verification | Independent basis | Target or formula | Normalization and limit | Rejection or explicit scope |
| E · Editability | Inputs grouped | Physical decisions visible | Shared operations reused | Clear controls and run/output path |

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

Record the exact version and input, run the installed project in a fresh
directory, and compare physical values, histories, fields and claim definitions.
Change one input and check the expected change or invariant. Test one
deliberately wrong control against a named check. Keep the run ID and distinguish
source review, execution, provenance checks and numerical acceptance. A source
edit invalidates the earlier review until the changed lines are read again.
