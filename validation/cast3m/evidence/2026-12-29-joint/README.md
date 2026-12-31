# One installed runtime for the Cast3M library

[Plan](plan.md) · [128 decisions](decisions.md) · [Engineering conventions](../../../../docs/reference/benchmark_architecture.md) · [Replay](../../README.md#replay-the-downloads-with-one-installed-wheel)

The unit of reuse is an operation on a region, a field, a loading path
or an observation. It is not an input deck. The first pass froze the
sources and controls. The second established the scope of shared operations
and where to keep explicit physics. After the pilots, all 75 editable
projects were revised. The other 53 scripts were exercised as controls;
they were not overwritten with the answers being checked.

## Installed evidence

macOS arm64, Python 3.11.15, one installed 0.6.3.dev0 wheel built through
the source distribution. Runtime [7c4d34d8](https://github.com/haoming-luo/agentfem/commit/7c4d34d8c3d72160281b890c74c242ae7edaaec9).
[Downloads at 81a0bdb](https://github.com/haoming-luo/agentfem.com/tree/81a0bdb0efbb6daa37452cc12ddade76770a5177/benchmarks/assets)
retain the separate original figure and comparison provenance. The
[prior audit](../2026-12-29/README.md) describes the two pre-integration
wheels. This run unifies their code; it does not change the archive.

| Sample | Result | Comparison |
| --- | --- | --- |
| [Downloads](downloads.json) | 75/75 projects, 234/234 claims passed | Each ZIP unpacked to a new directory; installed bytes, project check, required verification and saved evidence checked. All claim names, thresholds, references and strictness preserved. |
| [First nine batches](nine-batches.json) | 78 projects, 80 runs, 234/234 original checks, including 34 strict inequalities | Separate input campaign. 68 script revisions differ between copies. No numerical changes between the two joint campaigns, including 3,161 HDF5 datasets and 288 histories. |
| [Later work](additional.json) | 40 projects, 99 runs, 58 accepted, 41 outside their limits | All 395 measured claim values and 99 verdicts unchanged. Includes diagnostics and failed original comparisons. Two restart metadata files differ in generated identifiers. |
| [Platform controls](controls.json) | Ten projects, 65 runs, 41 accepted, 24 expected rejections | Independent readers, perturbed inputs and original discrepancies. Counts exclude an additional loose-tolerance patch rejection. |

Do not add the rows: the gallery overlaps the other samples. All 241 direct
AgentFEM call spellings in the revised 128 inputs resolved on this wheel
(102 in one project each). This is a discovery check, not proof that every
option works. The selected installed suite passed 636 tests, with three
two-rank tests skipped in serial. The two-rank set passed 61 tests with
one serial checkpoint test skipped. See the file lists in the controls.

## Decisions an engineer can check

- [Contact3Djeu](https://github.com/haoming-luo/agentfem.com/blob/81a0bdb0efbb6daa37452cc12ddade76770a5177/benchmarks/assets/Contact3Djeu/case.py)
  keeps the physical plane, offset, compliance, stress convention and
  independent uniaxial solution visible. 512 nodes and 2,744 integration
  points. At 0.101 travel the reaction is 9.999900, non-cancelling
  error 1.10874e-5, limit 1e-4. It tests a penalty plane, not exact
  equivalence to discrete strong Cast3M pairing.
- A separate installation reader using project code and CLI help tried
  1% more travel (reaction 20.099799), a softer 2D edge penalty, a longer
  2D stroke and four times the modal density (six frequencies halved).
  All four solve but fail the fixed nominal checks with exit 3. This
  pilot preceded import and mapping syntax cleanup and comment edits;
  the 75 final ZIPs were run again afterward.
- `plas1/6/7` prescribe one spatial component; reactions are paired with
  each nodal target when computing work. The original three planar
  controls in `plas4` are clearer than a continuous profile. `plas2` and
  `pore1` keep their maps because a substitute structured mesh changed
  numbering or connectivity. Preserve the explicit displacement block
  in `pore1` and the two beam projection rows in `dyna6` and `vibr13`.
- The tensile creep comparison was active at ten samples. Reducing the
  load by a factor of ten in a separate copy triggered the empty-sample
  guard. For `norton_cis1`, changing the traction on a restrained edge
  changes the reaction, not the free equations. The existing histories
  alone do not validate that switch.
- `ther4m` keeps 890 W. The 800 W cell-source variant fails even though
  a reported temperature looks closer. In the insulated thermal-shock
  controls the wall conserves heat but fails the target profiles.

## Migration, not calibration

Against the original 75 downloads on joint wheel 75f680c2, 70 projects
have equal numerical records. Five show roundoff differences. The largest
scaled difference in observables, physical histories, arrays or table
columns is 1.240e-12 (limit 1e-9). The separate Newton residual histories
differ by up to 1.533e-8; they are iteration diagnostics, not physical
histories. No solver tolerance or deck criterion changed. Integer topology,
history coordinates, frame times, field descriptors and contracts must
agree. The comparison uses the same per-array normalization as the
original audit, not a pointwise relative error.

The gallery moved from 8,366 to 7,455 source lines. Mentions of low-level
layout fell from 29 projects to three, explicit DOF coordinate tables
from 13 to zero, direct backend imports from eight to zero. Two text
tables retain their existing writers. Line count is descriptive, never an
acceptance rule.

**Open comparisons.** Keep the earlier signed-field and numerical
migration exceptions against b8c04b5a (`vibr6`, `dyna7`), the
[six archive differences above 1%](../../diagnostics/README.md), and
[DYNA8 at 1/6](../../diagnostics/dyna8/README.md) visible. The original
`ther3` independent checks and near-incompressible pure T3 do not become
passes because a different formulation works. `testICT3` passes only its
broad original tolerance. This is an AgentFEM replay, not a new Cast3M
run, Windows/Linux certification or completion of the 164-deck target.
